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


def test_shards_split_the_questions_without_overlap():
    ids = [f"norm-pratica-{i}" for i in range(300)]
    parts = [{i for i in ids if ps.in_shard(i, f"{k}/3")} for k in range(3)]
    assert set().union(*parts) == set(ids)
    assert sum(len(p) for p in parts) == len(ids)          # each in exactly one
    assert all(len(p) > 50 for p in parts)                 # and roughly even
    assert all(ps.in_shard(i, "") for i in ids)


def test_a_malformed_shard_is_refused_before_reading_the_prompts(tmp_path, capsys):
    import pytest
    for bad in ("1/0", "3/3", "x", "1/2/3", "-1/2"):
        with pytest.raises(ValueError):
            ps.in_shard("q0", bad)
    with pytest.raises(SystemExit) as refused:
        ps.main(["--prompts", str(tmp_path / "missing.jsonl"),
                 "--out", str(tmp_path / "s.jsonl"), "--shard", "1/0"])
    assert refused.value.code == 2
    assert "shard" in capsys.readouterr().err


def test_a_shard_skips_what_the_old_run_did(tmp_path, capsys):
    import json
    prompts = tmp_path / "p.jsonl"
    rows = [{"id": f"q{i}", "tipo": "pratica"} for i in range(40)]
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    old_log = tmp_path / "old.log.jsonl"
    old_log.write_text("".join(json.dumps({"id": r["id"]}) + "\n" for r in rows),
                       encoding="utf-8")
    # every question done by the old run: nothing to do, no server started
    assert ps.main(["--prompts", str(prompts), "--out", str(tmp_path / "s1.jsonl"),
                    "--shard", "1/3", "--done-from", str(old_log)]) == 0
    out = capsys.readouterr().out
    assert "0 to do" in out
    # the words status.sh takes for a spare link of a finished chain
    assert "nothing left to do" in out


def test_a_shard_with_no_questions_does_not_say_it_is_finished(tmp_path, capsys):
    """No practical question at all is a wrong file, not a finished shard:
    status.sh must go on flagging the link."""
    import json
    prompts = tmp_path / "p.jsonl"
    prompts.write_text(json.dumps({"id": "q0", "tipo": "norma"}) + "\n", encoding="utf-8")
    assert ps.main(["--prompts", str(prompts), "--out", str(tmp_path / "s.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "0 practical prompts" in out
    assert "nothing left to do" not in out


def test_count_only_says_what_is_left_and_starts_nothing(tmp_path, capsys):
    import json
    prompts = tmp_path / "p.jsonl"
    rows = [{"id": f"q{i}", "tipo": "pratica"} for i in range(10)]
    rows.append({"id": "j1", "tipo": "scadenza"})          # a judge prompt: not asked
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "s.jsonl"
    out.with_suffix(".log.jsonl").write_text(
        "".join(json.dumps({"id": f"q{i}"}) + "\n" for i in range(4)), encoding="utf-8")
    # questions are left, yet nothing is served: the count line and out
    assert ps.main(["--prompts", str(prompts), "--out", str(out), "--count-only"]) == 0
    assert "10 practical prompts, 4 done already, 6 to do" in capsys.readouterr().out


def test_a_link_given_two_gpus_puts_one_teacher_and_the_judge_on_them():
    # the three-GPU layout is kept where it fits
    assert ps.fit_gpus("0,1", "2", 3) == ("0,1", "2")
    assert ps.fit_gpus("0,1", "2", None) == ("0,1", "2")
    # a link moved to two GPUs in the queue: one teacher, the judge beside it
    assert ps.fit_gpus("0,1", "2", 2) == ("0", "1")
    assert ps.fit_gpus("0,1", "2", 4) == ("0,1", "2")


def test_one_gpu_is_not_enough_for_a_teacher_and_a_judge():
    import pytest
    with pytest.raises(SystemExit):
        ps.fit_gpus("0,1", "2", 1)


def test_the_gpus_are_counted_from_what_slurm_gives(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert ps.visible_gpus() == 2
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert ps.visible_gpus() is None
