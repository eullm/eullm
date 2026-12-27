"""The practical answer's requirements a program checks (M1)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from eullm_forge.eval.requirements import check, context_articles, requirements

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_requirements.py"
CPC = "codice_procedura_civile"
APPELLO = ("Art. 325.\n(Termini per le impugnazioni).\nIl termine per proporre l'appello, "
           "la revocazione e l'opposizione di terzo è di trenta giorni, salvo quanto "
           "disposto dall'art. 360-bis.\nIl termine decorre dalla notificazione della sentenza.")
REF = ("L'appello si propone entro trenta giorni dalla notificazione della sentenza "
       "(art. 325 c.p.c.), e il termine è perentorio (art. 326 c.p.c.).\n\n"
       "Testi degli articoli necessari:\nCodice di procedura civile, art. 325\n" + APPELLO)


def _item(rid="norm-pratica-codice_procedura_civile-325", ref=REF, articoli=(f"{CPC}:325",)):
    return {"id": rid, "domain": "legal", "lang": "it",
            "question": "Fino a quando posso impugnare la sentenza notificata ieri?",
            "reference": ref, "rubric": "", "keywords": [], "category": CPC,
            "metadata": {"tipo": "pratica", "code": CPC, "articolo": "325",
                         "articoli": list(articoli), "gruppo": [f"{CPC}:325", f"{CPC}:326"],
                         "split": "dev"}}


def test_what_an_item_asks_is_read_from_its_metadata_and_texts():
    req = requirements(_item())
    assert req["needed"] == {(CPC, "325")}
    assert req["group"] == {(CPC, "325"), (CPC, "326")}
    assert req["figures"] == {(30, "giorni")}             # stated by the reference and art. 325
    no_texts = requirements(_item(ref="Entro trenta giorni (art. 325 c.p.c.)."))
    assert no_texts["figures"] == set()


@pytest.mark.parametrize("answer, want", [
    ("Entro trenta giorni dalla notificazione (art. 325 c.p.c.).",
     {"articoli": True, "nel_gruppo": True, "cifre": True, "testi": None}),
    # an article the needed text itself names is not outside the group
    ("Entro trenta giorni (art. 325 c.p.c.), salvo l'art. 360-bis c.p.c.",
     {"articoli": True, "nel_gruppo": True, "cifre": True, "testi": None}),
    # the figure left to a reference, as the answers read on 23-12 did
    ("Nei termini di cui all'art. 325 c.p.c., che sono perentori (art. 326 c.p.c.).",
     {"articoli": True, "nel_gruppo": True, "cifre": False, "testi": None}),
    # the neighbouring article and another code
    ("Entro trenta giorni (art. 327 c.p.c.; art. 2946 c.c.).",
     {"articoli": False, "nel_gruppo": False, "cifre": True, "testi": None}),
    # a deadline denied is not one given
    ("Il termine non è di trenta giorni ma di sessanta (art. 325 c.p.c.).",
     {"articoli": True, "nel_gruppo": True, "cifre": False, "testi": None}),
])
def test_each_requirement_is_met_or_missed(answer, want):
    assert check(answer, requirements(_item())) == want


def test_a_requirement_the_item_does_not_ask_is_none():
    req = requirements(_item(ref="Si veda l'art. 325 c.p.c.", articoli=()))
    assert check("Art. 325 c.p.c.", req) == {"articoli": None, "nel_gruppo": True, "cifre": None,
                                             "testi": None}


def test_the_texts_given_are_read_from_the_context_labels():
    assert context_articles(["codice civile, artt. 1120-1122", "codice civile, art. 1136"]) == ({
        ("codice_civile", "1120"), ("codice_civile", "1121"), ("codice_civile", "1122"),
        ("codice_civile", "1136")}, False)
    assert context_articles(["codice procedura civile, artt. 360-360-bis"]) == (
        {(CPC, "360"), (CPC, "360-bis")}, False)
    # a continuation chunk is labelled with its code alone; a note is no text
    assert context_articles(["codice civile", "Nella raccolta normativa non è presente "
                             "l'art. 3434."]) == (set(), True)
    assert context_articles([]) == (set(), False)
    assert context_articles(None) is None
    req = requirements(_item())
    answer = "Entro trenta giorni (art. 325 c.p.c.)."
    assert check(answer, req, ["codice procedura civile, art. 325"])["testi"] is True
    assert check(answer, req, ["codice procedura civile, art. 326"])["testi"] is False
    # retrieval found nothing: missed; a chunk whose article is not said: unknown
    assert check(answer, req, [])["testi"] is False
    assert check(answer, req, ["codice procedura civile, art. 326",
                               "codice procedura civile"])["testi"] is None
    # the articles legal_eval.py records since 24-12 come first
    assert check(answer, req, ["codice procedura civile"],
                 [f"{CPC}:325", f"{CPC}:326"])["testi"] is True
    assert check(answer, req, None, [f"{CPC}:326"])["testi"] is False


def test_a_range_label_covers_its_articles_up_to_thirty_and_no_further():
    arts, partial = context_articles(["codice civile, artt. 100-130"])
    assert not partial and len(arts) == 31
    assert ("codice_civile", "115") in arts and ("codice_civile", "130") in arts
    req = {"code": "codice_civile", "needed": {("codice_civile", "115")},
           "allowed": {("codice_civile", "115")}, "figures": set()}
    assert check("Art. 115 c.c.", req, ["codice civile, artt. 100-130"])["testi"] is True
    # A wider range is a list or an index, not the texts of its articles:
    # whether article 115 was given is not known, so testi is None.
    arts, partial = context_articles(["codice civile, artt. 100-131"])
    assert partial and ("codice_civile", "100") in arts
    assert ("codice_civile", "115") not in arts
    assert check("Art. 115 c.c.", req, ["codice civile, artt. 100-131"])["testi"] is None


def _load():
    spec = importlib.util.spec_from_file_location("score_requirements", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_scorer_counts_compares_and_shows(tmp_path, capsys):
    items = tmp_path / "practical-dev.jsonl"
    second = _item(rid="norm-pratica-codice_procedura_civile-326")
    items.write_text(json.dumps(_item()) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    good = "Entro trenta giorni (art. 325 c.p.c.)."
    vague = "Nei termini dell'art. 325 c.p.c."
    files = []
    hand = (["codice procedura civile, art. 325"], ["codice procedura civile, art. 326"])
    for label, answers in (("base", (vague, vague)), ("new", (good, vague))):
        f = tmp_path / f"answers-{label}-q4-hyb.jsonl"
        f.write_text("".join(json.dumps({"id": i, "answer": a, "context": c}) + "\n"
                             for i, a, c in zip((_item()["id"], second["id"]), answers, hand,
                                                strict=True)),
                     encoding="utf-8")
        files.append(str(f))
    mod = _load()
    assert mod.main([str(items), *files, "--baseline", "base-q4-hyb",
                     "--show", "1", "--requirement", "cifre"]) == 0
    out = capsys.readouterr().out
    rows = {ln.split()[0]: ln for ln in out.splitlines()[1:3]}
    assert "0/2" in rows["base-q4-hyb"] and "1/2" in rows["new-q4-hyb"]
    # testi: the second item's texts lacked art. 325; art_testi: articoli on the first alone
    assert rows["new-q4-hyb"].split()[-4:] == ["1/2", "50%", "1/1", "100%"]
    assert rows["base-q4-hyb"].split()[-4:] == ["1/2", "50%", "1/1", "100%"]
    assert "cifre 1:0 p=1.000" in out
    assert "missed cifre: asked [(30, 'giorni')]" in out
    assert "-> Nei termini dell'art. 325 c.p.c." in out


def test_show_is_refused_on_held_out_answers(tmp_path):
    items = tmp_path / "practical-heldout.jsonl"
    items.write_text(json.dumps(_item()) + "\n", encoding="utf-8")
    f = tmp_path / "answers-x.jsonl"
    f.write_text(json.dumps({"id": _item()["id"], "answer": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _load().main([str(items), str(f), "--show", "1"])
    assert _load().main([str(items), str(f)]) == 0         # counts only: allowed
