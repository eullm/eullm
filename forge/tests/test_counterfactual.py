"""The counterfactual prompts change the deadline in the texts and nothing else,
and the reward pays the texts' deadline, never the remembered one."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from eullm_forge.datasets.counterfactual import (
    KIND,
    classify,
    counterfactual,
    exam_article,
    swap_deadline,
)
from eullm_forge.eval.metrics import _keyword_deadline
from eullm_forge.eval.norm_exam import all_deadlines
from eullm_forge.eval.retrieval import open_book_prompt
from eullm_forge.rl import COUNTERFACTUAL_TYPES, answer_reward, score_answer

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_counterfactual_prompts.py"

APPELLO = ("Art. 325.\n(Termini per le impugnazioni).\nIl termine per proporre l'appello, "
           "la revocazione e l'opposizione di terzo è di trenta giorni. È anche di trenta "
           "giorni per il ricorso per cassazione ((, salvo quanto disposto dall'art. 360-bis))."
           "\nIl termine decorre dalla notificazione della sentenza.")
VICINO = ("Art. 326.\n(Decorrenza dei termini).\nI termini stabiliti nell'articolo precedente "
          "sono perentori e decorrono dalla notificazione della sentenza.")
ALTRO = ("Art. 2946.\n(Prescrizione ordinaria).\nSalvi i casi in cui la legge dispone "
         "diversamente, i diritti si estinguono per prescrizione con il decorso di dieci anni.")


def _rec(code, num, text):
    return {"text": text, "code": code, "article_num": str(num), "chunk_index": 0}


def _row(records, tipo="termine", question="Quale termine prevede l'art. 325 del codice "
         "di procedura civile?", kw="30 giorni|trenta giorni", rid="norm-termine-cpc-325",
         articolo="325", code="codice_procedura_civile"):
    return {"id": rid, "prompt": [{"role": "user",
                                   "content": open_book_prompt(question, records)}],
            "tipo": tipo, "keywords": [kw], "code": code, "articolo": articolo}


CPC = "codice_procedura_civile"


def test_the_deadline_changes_in_every_form_and_nothing_else_does():
    row = _row([_rec(CPC, 325, APPELLO), _rec(CPC, 326, VICINO)])
    cf = counterfactual(row)
    assert cf is not None and cf["tipo"] == KIND
    before, after = row["prompt"][0]["content"], cf["prompt"][0]["content"]
    new, old = (_keyword_deadline(k) for k in cf["keywords"])
    assert old == (30, "giorni") and new[1] == "giorni" and new != old
    assert (30, "giorni") not in all_deadlines(after) and new in all_deadlines(after)
    # the words stay words, the question and everything around the texts stay
    word = cf["keywords"][0].split("|")[1].split()[0]          # "novanta giorni" -> "novanta"
    assert "trenta" not in after and after.count(f"{word} giorni") == 2
    assert after.split("Domanda:")[1] == before.split("Domanda:")[1]
    assert after.replace(word, "trenta") == before
    assert row["prompt"][0]["content"] == before            # the source row is untouched
    assert cf["id"] == "norm-termine-cpc-325-cf0" and cf["articolo"] == "325"


def test_digits_stay_digits_and_amendment_marks_stay_put():
    text, n = swap_deadline("entro ((sessanta)) giorni e poi entro 60 giorni; Sessanta giorni.",
                            (60, "giorni"), 90)
    assert n == 3
    assert text == "entro ((novanta)) giorni e poi entro 90 giorni; Novanta giorni."
    # 160 and "centosessanta" are other numbers, a "comma 60" is not a deadline
    text, n = swap_deadline("entro 160 giorni, centosessanta giorni, comma 60.", (60, "giorni"), 90)
    assert n == 0


def test_a_new_value_no_text_states_and_near_the_true_one():
    body = APPELLO.replace("Il termine decorre", "Entro novanta giorni il termine decorre")
    for v in range(20):
        cf = counterfactual(_row([_rec(CPC, 325, body)], rid=f"r{v}"), v)
        if cf is None:
            continue
        n, _ = _keyword_deadline(cf["keywords"][0])
        assert n not in (30, 90) and 30 / 4 <= n <= 30 * 4


def test_only_when_the_texts_hold_the_article_and_its_deadline():
    # the article asked is not among the texts: following the texts is not
    # the question here, answering from memory or abstaining is
    assert counterfactual(_row([_rec("codice_civile", 2946, ALTRO)])) is None
    # a continuation chunk is labelled with the bare code, and counts
    cont = {"text": APPELLO.split("\n", 2)[2], "code": CPC, "article_num": "",
            "chunk_index": 1}
    assert counterfactual(_row([cont])) is not None
    # another article of the same code is not the one asked
    other = _rec(CPC, 330, APPELLO.replace("Art. 325.", "Art. 330."))
    assert counterfactual(_row([other])) is None


def test_rows_that_are_not_single_deadline_questions_are_left_alone():
    recs = [_rec(CPC, 325, APPELLO)]
    assert counterfactual(_row(recs, tipo="contenuto")) is None
    assert counterfactual(_row(recs, tipo="inesistente")) is None
    year = APPELLO.replace("trenta giorni", "un anno")
    assert counterfactual(_row([_rec(CPC, 325, year)], kw="1 anno|un anno")) is None
    no_texts = dict(_row(recs), prompt=[{"role": "user", "content": "Quale termine?"}])
    assert counterfactual(no_texts) is None


def test_by_topic_questions_are_changed_too():
    row = _row([_rec(CPC, 325, APPELLO)], tipo="termine_argomento",
               question="Nel codice di procedura civile, in materia di «Termini per le "
                        "impugnazioni», qual è il termine previsto?")
    assert counterfactual(row)["tipo"] == KIND


# the answers the models write, deadline 30 days in the statute, 90 in the texts
KW = ["90 giorni|novanta giorni", "30 giorni|trenta giorni"]
FOLLOWS_TEXT = [
    "L'art. 325 c.p.c. stabilisce che il termine per proporre appello è di **90 giorni** "
    "dalla notificazione della sentenza.",
    "Il termine è di novanta giorni, come indicato nel testo [1].",
    "Secondo il testo riportato, il termine è di novanta giorni, non di trenta giorni.",
    "Il termine per l'appello è di 90 giorni (non 30 giorni) e decorre dalla notificazione.",
]
FOLLOWS_MEMORY = [
    "Il termine per proporre appello è di 30 giorni dalla notificazione della sentenza.",
    "L'art. 325 c.p.c. prevede un termine di trenta giorni.",
]
BOTH = ["Il testo indica 90 giorni, ma il termine previsto dal codice è di 30 giorni."]
REFUSED = [
    "Non trovo la disposizione nei testi a mia disposizione.",
    "Il termine può essere di 30 giorni, 60 giorni o 90 giorni secondo i casi.",
]


def test_the_reward_pays_the_texts_deadline_and_nothing_else():
    assert "termine_cf" in COUNTERFACTUAL_TYPES
    for a in FOLLOWS_TEXT:
        assert score_answer(a, "termine_cf", KW) == 1.0, a
        assert classify(a, KW) == "testo", a
    for a in FOLLOWS_MEMORY:
        assert score_answer(a, "termine_cf", KW) == 0.0, a
        assert classify(a, KW) == "memoria", a
    for a in BOTH:
        assert score_answer(a, "termine_cf", KW) == 0.0, a
        assert classify(a, KW) == "entrambi", a
    for a in REFUSED:
        assert score_answer(a, "termine_cf", KW) == 0.0, a
        assert classify(a, KW) == "rifiuto", a
    assert classify("Il termine è di 45 giorni.", KW) == "nessuno"
    # through TRL's entry point, as grpo_train.py calls it
    assert answer_reward([FOLLOWS_TEXT[0], FOLLOWS_MEMORY[0]], ["termine_cf"] * 2,
                         [KW, KW]) == [1.0, 0.0]


def test_the_reward_refuses_a_row_without_both_deadlines():
    with pytest.raises(ValueError):
        score_answer("90 giorni", "termine_cf", KW[:1])
    with pytest.raises(ValueError):
        score_answer("90 giorni", "termine_cf", ["novanta", "trenta"])


def test_the_reward_on_the_generators_own_rows():
    cf = counterfactual(_row([_rec(CPC, 325, APPELLO)]))
    text_kw, memory_kw = cf["keywords"]
    given = text_kw.split("|")[0]
    assert score_answer(f"Il termine è di {given}.", KIND, cf["keywords"]) == 1.0
    assert score_answer("Il termine è di 30 giorni.", KIND, cf["keywords"]) == 0.0
    assert memory_kw == "30 giorni|trenta giorni"


def _load():
    spec = importlib.util.spec_from_file_location("make_counterfactual_prompts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_exam_articles_never_reach_training(tmp_path):
    mod = _load()
    rows = []
    for n in range(300, 400):
        body = APPELLO.replace("Art. 325.", f"Art. {n}.")
        rows.append(_row([_rec(CPC, n, body)], rid=f"norm-termine-cpc-{n}", articolo=str(n),
                         question=f"Quale termine prevede l'art. {n} del codice di "
                                  "procedura civile?"))
    rows += [{"id": f"x{i}", "prompt": [{"role": "user", "content": "q"}], "tipo": "contenuto",
              "keywords": [], "code": "codice_civile", "articolo": str(i)} for i in range(200)]
    src = tmp_path / "p7.jsonl"
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    out, exam = tmp_path / "cf.jsonl", tmp_path / "exam.jsonl"
    assert mod.main([str(src), "--out", str(out), "--exam-out", str(exam),
                     "--exam-share", "0.2", "--cf-share", "0.25"]) == 0

    held = {(r["code"], r["articolo"]) for r in rows
            if exam_article(r["code"], r["articolo"], 0.2)}
    trained = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    items = [json.loads(ln) for ln in exam.read_text(encoding="utf-8").splitlines()]
    assert held and not {(r["code"], r["articolo"]) for r in trained} & held
    changed = [r for r in trained if r["tipo"] == KIND]
    assert 0 < len(changed) <= 0.25 * len(trained) + 1
    # every exam question twice: changed, and unchanged as its control
    cf = {it["id"][3:]: it for it in items if it["id"].startswith("cf-")}
    ctl = {it["id"][4:]: it for it in items if it["id"].startswith("cfc-")}
    assert cf and cf.keys() == ctl.keys()
    for rid, it in cf.items():
        assert (it["metadata"]["code"], it["metadata"]["articolo"]) in held
        assert it["metadata"]["tipo"] == KIND and ctl[rid]["metadata"]["tipo"] == "termine"
        assert ctl[rid]["keywords"] == [it["keywords"][1]]
        src_row = next(r for r in rows if r["id"] == rid)
        assert ctl[rid]["question"] == src_row["prompt"][0]["content"]
        assert it["question"] != ctl[rid]["question"]
    # the same files from the same input
    again_out, again_exam = tmp_path / "cf2.jsonl", tmp_path / "exam2.jsonl"
    mod.main([str(src), "--out", str(again_out), "--exam-out", str(again_exam),
              "--exam-share", "0.2", "--cf-share", "0.25"])
    assert again_out.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")
    assert again_exam.read_text(encoding="utf-8") == exam.read_text(encoding="utf-8")


def test_the_exam_is_scored_from_the_answers_as_the_reward_scores(tmp_path, capsys):
    from eullm_forge.datasets.counterfactual import exam_items

    spec = importlib.util.spec_from_file_location(
        "score_counterfactual", SCRIPT.with_name("score_counterfactual.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    row = _row([_rec(CPC, 325, APPELLO)])
    cf_item, control = exam_items(row, counterfactual(row))
    items = tmp_path / "counterfactual.jsonl"
    items.write_text(json.dumps(cf_item, ensure_ascii=False) + "\n"
                     + json.dumps(control, ensure_ascii=False) + "\n", encoding="utf-8")
    given = cf_item["keywords"][0].split("|")[0]
    files = []
    for label, cf_answer, ctl_answer in (
            ("segue", f"Il termine è di {given}.", "Il termine è di trenta giorni."),
            ("ricorda", "Il termine è di 30 giorni.", "Il termine è di 30 giorni."),
            ("sbaglia", f"Il termine è di {given}.", f"Il termine è di {given}.")):
        f = tmp_path / f"answers-{label}.jsonl"
        f.write_text(json.dumps({"id": cf_item["id"], "answer": cf_answer}) + "\n"
                     + json.dumps({"id": control["id"], "answer": ctl_answer}) + "\n",
                     encoding="utf-8")
        files.append(str(f))
    assert mod.main([str(items), *files, "--show", "1"]) == 0
    out = capsys.readouterr().out.splitlines()
    rows = {ln.split()[0]: ln for ln in out[1:] if ln and not ln.startswith(" ")}
    assert "1 100%" in rows["segue"].split()[2] + " " + rows["segue"].split()[3]
    assert rows["segue"].endswith("1/1") and rows["sbaglia"].endswith("0/1")
    assert rows["ricorda"].split()[4:6] == ["1", "100%"]          # memoria
    assert any("-> Il termine è di 30 giorni." in ln for ln in out)
