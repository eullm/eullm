"""practical_sft.py: the teacher answers, the judge keeps the correct ones."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "practical_sft.py"
_spec = importlib.util.spec_from_file_location("practical_sft", _PATH)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

ROW = {"id": "pr-1", "tipo": "pratica", "code": "cp", "articolo": "165",
       "prompt": [{"role": "user", "content": "TESTI [1] art. 165 ... DOMANDA: concussione?"}],
       "question": "concussione?", "reference": "art. 165", "rubric": "cita 165"}


def test_the_best_correct_answer_becomes_a_pair_without_the_directive():
    asked = []
    answers = iter(["lunga risposta corretta con art. 165 [1] e passi", "breve: art. 165 [1]"])

    def ask(msgs):
        asked.append(msgs)
        return next(answers)

    out = ps.process(ROW, ask, lambda q, r, a, rub: 1.0, n=2)
    assert out["pair"]["output"] == "breve: art. 165 [1]"           # the shorter correct one
    assert out["pair"]["instruction"] == ROW["prompt"][0]["content"]  # no directive in it
    assert asked[0][0]["role"] == "system" and "quattro passi" in asked[0][0]["content"]
    assert out["log"] == {"id": "pr-1", "grades": [1.0, 1.0], "kept": True,
                          "chars": [len("lunga risposta corretta con art. 165 [1] e passi"),
                                    len("breve: art. 165 [1]")]}


def test_nothing_is_kept_without_a_correct_grade_and_errors_are_missing_answers():
    def ask(msgs):
        raise OSError("teacher down")

    out = ps.process(ROW, ask, lambda *a: 1.0, n=2)
    assert out["pair"] is None and out["log"]["grades"] == [None, None]
    out = ps.process(ROW, lambda m: "art. 317", lambda *a: 0.5, n=1)
    assert out["pair"] is None and out["log"]["kept"] is False
