"""lanes.sh rx_exam: an exam with texts added, its judge behind it, queued once."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LANES = Path(__file__).resolve().parents[1] / "scripts" / "leonardo" / "lanes.sh"

pytestmark = pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None,
                                reason="needs POSIX bash")


def _exe(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _setup(tmp_path: Path, queued: str = "") -> tuple[dict, Path, Path]:
    work = tmp_path / "work"
    (work / "eval").mkdir(parents=True)
    items = work / "eval" / "practical-dev.jsonl"
    items.write_text("".join(json.dumps({"id": f"q{i}"}) + "\n" for i in range(3)),
                     encoding="utf-8")
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "config.json").write_text("{}", encoding="utf-8")
    gguf = tmp_path / "m-q4_k_m.gguf"
    gguf.write_text("gguf", encoding="utf-8")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    log = tmp_path / "sbatch.log"
    # each call: its id, arguments and the exam variables; ids 100, 101, ...
    _exe(bin_ / "sbatch", f"""#!/usr/bin/env bash
n=$(( $(wc -l < "{log}" 2>/dev/null || echo 0) + 100 ))
printf '%s|%s|TAG=%s|ARGS=%s|ITEMS=%s|OUT=%s\\n' "$n" "$*" "${{EXAM_OPEN_TAG:-}}" \\
    "${{EXAM_OPEN_ARGS:-}}" "${{EXAM_ITEMS:-}}" "${{EXAM_OUT:-}}" >> "{log}"
echo "$n"
""")
    # %j: the names queued; -n <name> -o %i: that job's id
    _exe(bin_ / "squeue", f"""#!/usr/bin/env bash
case "$*" in
  *%j*) printf '%s\\n' '{queued}' ;;
  *-n*) echo 77 ;;
esac
""")
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "WORK": str(work)}
    return env, log, tok


def _rx(env: dict, tok: Path, tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    call = " ".join(f'"{a}"' for a in ("m", tok, tmp_path / "m-q4_k_m.gguf", *args))
    return subprocess.run(["bash", "-c", f'source "{LANES}" && rx_exam {call}'], env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def test_the_exam_is_queued_with_its_options_and_the_judge_behind_it(tmp_path):
    env, log, tok = _setup(tmp_path)
    r = _rx(env, tok, tmp_path, "p", "exp3", "--expand 3")
    assert r.returncode == 0, r.stderr
    # only the judge's id on stdout, for a summary queued behind every judge
    assert r.stdout.strip() == "101"
    exam, judge = log.read_text(encoding="utf-8").splitlines()
    assert "-J eullm-rx-p-exp3-m " in exam and "sbatch_norm_exam.slurm" in exam
    assert "|TAG=p-exp3|ARGS=--expand 3|" in exam
    assert exam.endswith(f"ITEMS={tmp_path}/work/eval/practical-dev.jsonl"
                         f"|OUT={tmp_path}/work/eval/retrieval-x")
    assert "-J eullm-judge-rx-p-exp3-m -d afterany:100 " in judge
    assert "JUDGE_GLOB=answers-m-q4-p-exp3.jsonl" in judge


def test_an_exam_queued_already_is_not_queued_again(tmp_path):
    env, log, tok = _setup(tmp_path, queued="eullm-rx-p-k3-m")
    r = _rx(env, tok, tmp_path, "p", "k3")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "77"          # its judge, for the summary to wait on
    assert not log.exists()


def test_answers_complete_get_a_judge_alone_and_graded_ones_nothing(tmp_path):
    env, log, tok = _setup(tmp_path)
    out = tmp_path / "work" / "eval" / "retrieval-x"
    out.mkdir()
    (out / "answers-m-q4-p-k6.jsonl").write_text("a\nb\nc\n", encoding="utf-8")
    r = _rx(env, tok, tmp_path, "p", "k6", "--k 6")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "100"
    (judge,) = log.read_text(encoding="utf-8").splitlines()
    assert "eullm-judge-rx-p-k6-m" in judge and "afterany" not in judge
    (out / "answers-m-q4-p-k6.graded.jsonl").write_text("a\nb\nc\n", encoding="utf-8")
    r = _rx(env, tok, tmp_path, "p", "k6", "--k 6")
    assert r.returncode == 0 and r.stdout.strip() == ""
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


def test_a_missing_model_or_exam_queues_nothing(tmp_path):
    env, log, tok = _setup(tmp_path)
    r = _rx(env, tok, tmp_path, "x", "k3")
    assert r.returncode == 1 and "exam p or d" in r.stderr
    (tmp_path / "m-q4_k_m.gguf").unlink()
    r = _rx(env, tok, tmp_path, "p", "k3")
    assert r.returncode == 1 and "no GGUF" in r.stderr
    assert not log.exists()
