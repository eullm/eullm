"""The counterfactual prompts change the deadline in the texts and nothing else,
and the reward pays the texts' deadline, never the remembered one."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from eullm_forge.datasets.counterfactual import (
    KIND,
    PRACTICAL_CONTROL,
    PRACTICAL_KIND,
    classify,
    classify_practical,
    counterfactual,
    exam_article,
    holds_article,
    practical_items,
    swap_deadline,
    swap_records,
)
from eullm_forge.eval.metrics import _keyword_deadline
from eullm_forge.eval.norm_exam import _deadline_keyword, all_deadlines, articles_from_records
from eullm_forge.eval.retrieval import NormIndex, open_book_prompt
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


def test_a_range_label_holds_only_the_articles_in_the_range():
    assert holds_article("codice procedura civile, artt. 326-330", CPC, "328")
    assert holds_article("codice procedura civile, artt. 326-330", CPC, "326")
    assert holds_article("codice procedura civile, artt. 326-330", CPC, "330")
    assert not holds_article("codice procedura civile, artt. 326-330", CPC, "325")
    assert not holds_article("codice procedura civile, artt. 326-330", CPC, "331")
    range_label = holds_article("codice procedura civile, artt. 360-360-bis", CPC, "360-bis")
    assert range_label and not holds_article(
        "codice procedura civile, artt. 360-360-bis", CPC, "361")
    # A retrieved chunk of artt. 326-330 must not become the counterfactual
    # of a question about artt. 325 just because it states the same deadline.
    multi = _rec(CPC, "", "Art. 326.\nTermine di trenta giorni.\n"
                          "Art. 330.\nAltro termine di trenta giorni.")
    assert counterfactual(_row([multi], articolo="325")) is None
    assert counterfactual(_row([multi], articolo="328")) is not None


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


# The practical exam changed the same way (2026-12-16): the deadline exam's
# article is named and every model copied its deadline, 37 times in 37.

CC = "codice_civile"
PRATICA_Q = ("La sentenza di primo grado mi è stata notificata ieri: fino a quando posso "
             "impugnarla davanti al giudice superiore?")
PRATICA_REF = ("L'appello si propone entro trenta giorni dalla notificazione della sentenza "
               "(art. 325 c.p.c.), e il termine è perentorio (art. 326 c.p.c.).\n\n"
               "Testi degli articoli necessari:\nCodice di procedura civile, art. 325\n"
               + APPELLO)


def _norms():
    return [_rec(CPC, 325, APPELLO), _rec(CPC, 326, VICINO), _rec(CC, 2946, ALTRO)]


def _pratica(rid="norm-pratica-codice_procedura_civile-325", split="dev", ref=PRATICA_REF,
             articoli=(f"{CPC}:325",)):
    return {"id": rid, "domain": "legal", "lang": "it", "question": PRATICA_Q,
            "reference": ref, "rubric": "Il termine di trenta giorni.", "keywords": [],
            "category": CPC,
            "metadata": {"tipo": "pratica", "code": CPC, "articolo": "325",
                         "articoli": list(articoli), "gruppo": [f"{CPC}:325", f"{CPC}:326"],
                         "split": split}}


def test_a_practical_item_gets_its_duration_changed_and_a_control():
    articles = articles_from_records(_norms())
    (cf_item, control), why = practical_items(_pratica(), articles)
    assert why == "ok"
    assert cf_item["id"] == "pcf-norm-pratica-codice_procedura_civile-325"
    assert control["id"] == "pcfc-norm-pratica-codice_procedura_civile-325"
    assert cf_item["question"] == control["question"] == PRATICA_Q     # asked as it is
    cf = cf_item["metadata"]["cf"]
    assert cf_item["metadata"]["tipo"] == PRACTICAL_KIND and cf["old"] == [30, "giorni"]
    new = tuple(cf["new"])
    assert new != (30, "giorni") and new[1] == "giorni"
    assert new not in all_deadlines(APPELLO + VICINO)                 # no text states it
    assert cf_item["keywords"] == [_deadline_keyword(*new), "30 giorni|trenta giorni"]
    assert control["metadata"]["tipo"] == PRACTICAL_CONTROL
    assert control["metadata"]["cf"]["control"] is True
    assert control["keywords"] == ["30 giorni|trenta giorni"]
    # the same item, the same change: every model is asked the same exam
    assert practical_items(_pratica(), articles)[0][0] == cf_item


def test_practical_items_that_test_nothing_are_left_out():
    articles = articles_from_records(_norms())
    assert practical_items(_pratica(split="heldout"), articles) == ([], "heldout")
    no_figure = _pratica(ref="Si propone appello davanti alla corte (art. 325 c.p.c.).")
    assert practical_items(no_figure, articles) == ([], "no_figure")
    assert practical_items(_pratica(articoli=(f"{CPC}:999",)), articles) == (
        [], "article_missing")
    assert practical_items({**_pratica(), "metadata": {"tipo": "termine"}}, articles) == (
        [], "not_practical")


def test_the_retrieved_texts_are_changed_on_copies_and_the_change_is_reported():
    index = NormIndex(_norms())
    found = index.search(PRATICA_Q + " appello notificazione sentenza", 3)
    assert any(r["code"] == CPC and "325" in index.articles_of(r) for r in found)
    cf = {"code": CPC, "articolo": "325", "old": [30, "giorni"], "new": [60, "giorni"]}
    out, info = swap_records(found, cf, index.articles_of)
    assert info == {"swaps": 2, "target": True, "clash": False}
    prompt = open_book_prompt(PRATICA_Q, out)
    assert "sessanta giorni" in prompt and (30, "giorni") not in all_deadlines(prompt)
    assert all("trenta giorni" in r["text"] for r in index.records if "325" in r["text"])
    # the control is asked as it is: the article came back with its deadline
    same, ctl = swap_records(found, {**cf, "control": True}, index.articles_of)
    assert [r["text"] for r in same] == [r["text"] for r in found]
    assert ctl == {"swaps": 0, "target": True, "clash": False}
    # another article states the new value: an answer giving it may read that one
    other = {"text": "Art. 2947.\nIl diritto si prescrive in sessanta giorni.", "code": CC,
             "article_num": "2947", "chunk_index": 0}
    assert swap_records(found + [other], cf, lambda r: [r["article_num"]])[1]["clash"]
    # the governing article not retrieved: the item tests nothing
    assert not swap_records([_rec(CC, 2946, ALTRO)], cf, lambda r: [r["article_num"]])[1][
        "target"]


def test_a_practical_answer_may_name_several_durations():
    kw = [_deadline_keyword(45, "giorni"), "30 giorni|trenta giorni"]
    many = ("Il reato è punito con la reclusione da sei mesi a tre anni; l'appello si "
            "propone entro 45 giorni dalla notificazione.")
    assert classify(many, kw) == "rifiuto"            # the deadline exam's limit
    assert classify_practical(many, kw) == "testo"
    assert classify_practical("L'appello va proposto entro trenta giorni.", kw) == "memoria"
    assert classify_practical("Entro 45 giorni, non trenta giorni.", kw) == "testo"
    assert classify_practical("Entro 45 giorni o entro 30 giorni.", kw) == "entrambi"
    assert classify_practical("Nei testi non trovo la disposizione.", kw) == "rifiuto"
    assert classify_practical("Si propone appello.", kw) == "nessuno"


def test_the_practical_exam_is_built_once_and_scored_on_what_was_in_hand(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "make_practical_cf", SCRIPT.with_name("make_practical_cf.py"))
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    norms = tmp_path / "legislazione_cpc.chunks.jsonl"
    norms.write_text("".join(json.dumps(r) + "\n" for r in _norms()), encoding="utf-8")
    dev = tmp_path / "practical-dev.jsonl"
    dev.write_text(json.dumps(_pratica()) + "\n"
                   + json.dumps(_pratica(rid="norm-pratica-x", split="heldout")) + "\n",
                   encoding="utf-8")
    out = tmp_path / "practical-cf.jsonl"
    assert build.main([str(dev), "--norms", str(norms), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "2 items read: 1 changed (1 in giorni)" in printed and "heldout 1" in printed
    assert PRATICA_Q not in printed                          # counts only
    items = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    assert [it["id"][:5] for it in items] == ["pcf-n", "pcfc-"]
    with pytest.raises(SystemExit):                          # drawn once
        build.main([str(dev), "--norms", str(norms), "--out", str(out)])
    capsys.readouterr()

    spec = importlib.util.spec_from_file_location(
        "score_counterfactual", SCRIPT.with_name("score_counterfactual.py"))
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    new = items[0]["keywords"][0].split("|")[0]
    hand = {"swaps": 2, "target": True, "clash": False}
    files = []
    for label, answer, info in (("legge", f"Entro {new} (art. 325 c.p.c.).", hand),
                                ("ricorda", "Entro trenta giorni (art. 325 c.p.c.).", hand),
                                ("manca", "Entro trenta giorni.", {**hand, "target": False})):
        f = tmp_path / f"answers-pcf-{label}-hyb.jsonl"
        f.write_text(json.dumps({"id": items[0]["id"], "answer": answer, "cf": info}) + "\n"
                     + json.dumps({"id": items[1]["id"], "answer": "Entro trenta giorni.",
                                   "cf": {"swaps": 0, "target": True, "clash": False}})
                     + "\n", encoding="utf-8")
        files.append(str(f))
    assert score.main([str(out), *files]) == 0
    lines = capsys.readouterr().out.splitlines()
    rows = {ln.split()[0]: ln.split() for ln in lines[1:]}
    assert rows["pcf-legge-hyb"][2:4] == ["1", "100%"]                 # testo
    assert rows["pcf-ricorda-hyb"][4:6] == ["1", "100%"]               # memoria
    assert rows["pcf-legge-hyb"][-2:] == ["0", "1/1"]                  # esclusi, controllo
    assert "(1 without their text in hand)" in " ".join(rows["pcf-manca-hyb"])


def test_show_prints_the_answers_of_the_outcome_asked_with_their_durations(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "score_counterfactual", SCRIPT.with_name("score_counterfactual.py"))
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    items = [it for it in practical_items(_pratica(), articles_from_records(_norms()))[0]]
    exam = tmp_path / "practical-cf.jsonl"
    exam.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")
    hand = {"swaps": 2, "target": True, "clash": False}
    answers = tmp_path / "answers-pcf-altro-hyb.jsonl"
    answers.write_text(json.dumps({"id": items[0]["id"], "cf": hand,
                                   "answer": "Entro un mese dalla notifica (art. 325 c.p.c.)."})
                       + "\n", encoding="utf-8")
    assert score.main([str(exam), str(answers), "--show", "5"]) == 0
    assert "->" not in capsys.readouterr().out              # memoria: none to show
    assert score.main([str(exam), str(answers), "--show", "5", "--outcome", "nessuno"]) == 0
    out = capsys.readouterr().out
    assert "la risposta dà: 1 mesi" in out
    assert "-> Entro un mese dalla notifica" in out
