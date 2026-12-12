"""The knowledge probe: the closed book's facts read off log-probabilities."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from eullm_forge.eval.closed_book import build_suite
from eullm_forge.eval.knowledge_probe import build_probes, summarize, verdicts

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PAD = " La disposizione si applica secondo le regole generali del presente codice." * 3


def rec(n, heading, text, code="codice_penale"):
    return {"code": code, "article_num": "", "chunk_index": 0,
            "text": f"Art. {n}. \n \n ({heading}). \n \n {text}{PAD}"}


RECORDS = [
    rec("624", "Furto", "Chiunque s'impossessa della cosa mobile altrui e' punito con la "
        "reclusione da sei mesi a tre anni."),
    rec("640", "Truffa", "Chiunque, con artifizi o raggiri, procura a se' un ingiusto profitto "
        "e' punito con la reclusione da sei mesi a cinque anni."),
    rec("628", "Rapina", "Chiunque, mediante violenza alla persona, s'impossessa della cosa "
        "mobile altrui e' punito con la reclusione da cinque a dieci anni."),
    rec("646", "Appropriazione indebita", "Chiunque si appropria del denaro altrui e' punito "
        "con la reclusione da due a cinque anni e con la multa."),
    rec("161", "Effetti della sospensione", "La querela deve essere proposta entro trenta "
        "giorni dalla notizia del fatto."),
    rec("124", "Termine per proporre la querela", "Il diritto di querela si esercita entro "
        "novanta giorni dalla notizia del fatto."),
]


def items():
    return [it.to_dict() for it in build_suite(RECORDS, per_kind=10, n_rulings=2)]


def test_every_probe_puts_the_true_fact_first_among_endings_of_its_kind():
    suite = items()
    probes = build_probes(suite)
    kinds = {p.kind for p in probes}
    assert {"rubrica", "numero", "pena"} <= kinds
    by_id = {it["id"]: it for it in suite}
    for p in probes:
        it = by_id[p.id]
        kw = it["keywords"][0]
        assert kw in p.options[0], (p.kind, p.options)
        assert len(p.options) == len({o.lower() for o in p.options}) >= 2
        assert all(kw.lower() not in o.lower() for o in p.options[1:])
        # the prompt names the article, never its answer
        assert kw not in p.prompt or p.kind == "numero"
    rub = next(p for p in probes if p.id == "cb-rubrica_da_numero-codice_penale-624")
    assert rub.prompt == "L'art. 624 del codice penale ha per rubrica «"
    assert rub.options[0] == "Furto»"
    num = next(p for p in probes if p.kind == "numero")
    assert num.prompt.endswith("è disciplinata nel codice penale dall'art.")
    pena = next(p for p in probes if p.kind == "pena")
    assert pena.prompt.startswith("Il reato previsto dall'art. ")


def test_the_draw_depends_on_the_item_alone():
    suite = items()
    whole = {p.id: p.options for p in build_probes(suite)}
    one = suite[:1] + [it for it in suite if it["metadata"]["tipo"] == suite[0]["metadata"]["tipo"]]
    for p in build_probes(one):
        assert set(p.options) <= set(whole[p.id]) | {p.options[0]}
    assert whole == {p.id: p.options for p in build_probes(suite)}


def test_made_up_articles_rulings_and_regimes_are_not_probed():
    kinds = {p.id.split("-")[1] for p in build_probes(items())}
    assert not kinds & {"esiste_falsa", "sentenza_falsa", "procedibilita", "abrogato"}


def test_a_tie_is_not_knowing_and_per_byte_does_not_favour_short_endings():
    assert verdicts([-1.0, -2.0, -3.0], [5, 5, 5]) == (True, True)
    assert verdicts([-2.0, -2.0], [5, 5]) == (False, False)
    # the true ending is long: lower in sum, higher per byte
    assert verdicts([-6.0, -3.0], [30, 5]) == (False, True)


def test_the_summary_counts_by_kind_and_in_all():
    probes = build_probes(items())
    results = {p.id: (p.kind == "rubrica", True) for p in probes}
    rows = {r["kind"]: r for r in summarize(probes, results)}
    assert rows["rubrica"]["acc"] == 1.0 and rows["numero"]["acc"] == 0.0
    assert rows["all"]["n"] == len(probes) and rows["all"]["acc_norm"] == 1.0
    assert 0 < rows["all"]["chance"] < 1


def _script():
    spec = importlib.util.spec_from_file_location("knowledge_probe_cli",
                                                  SCRIPTS / "knowledge_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_continuation_alone_is_scored():
    torch = pytest.importorskip("torch")
    cli = _script()

    class Tok:  # one token a character, a BOS first
        def __call__(self, text, add_special_tokens=True):
            ids = [ord(c) % 50 + 1 for c in text]
            return type("E", (), {"input_ids": ([0] if add_special_tokens else []) + ids})()

    class Model(torch.nn.Module):  # every next token is "b" (id ord("b") % 50 + 1)
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids):
            logits = torch.full((1, input_ids.shape[1], 64), -20.0)
            logits[..., ord("b") % 50 + 1] = 0.0
            return type("O", (), {"logits": logits})()

    sums = cli.continuation_logprobs(Model(), Tok(), "aaaa", ["bb", "bc", "cc"])
    assert sums[0] > sums[1] > sums[2]
    assert abs(sums[0]) < 1e-3  # the prompt's own unlikely tokens are not counted


def test_a_model_not_there_is_skipped_and_nothing_written_when_none_is(tmp_path):
    cli = _script()
    f = tmp_path / "cb.jsonl"
    f.write_text("".join(json.dumps(it) + "\n" for it in items()), encoding="utf-8")
    out = tmp_path / "probe.csv"
    assert cli.main(["--items", str(f), "--models", f"x={tmp_path / 'none'}",
                     "--out", str(out)]) == 1
    assert not out.exists()
