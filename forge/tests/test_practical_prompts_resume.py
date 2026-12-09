"""make_practical_prompts.py resumes where a link stopped and loses nothing.

On 2026-12-09 the new questions of a seed took 54 minutes on three GPUs (two
teachers) and the file was written only at the end; on two GPUs (one teacher)
they would have taken about 110 of a link's 120 minutes. So each answered
group goes to a progress file, a run stops cleanly at --stop-after, and the
next run asks only the groups left, then writes the same file one run would.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_practical_prompts.py"


def _load():
    spec = importlib.util.spec_from_file_location("make_practical_prompts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Art:
    def __init__(self, code, number):
        self.code, self.number = code, number


class _Index:
    records = []


class _Clock:
    """Each call one second later, so --stop-after 1.5 stops after two groups."""

    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        self.t += 1.0
        return self.t


GROUPS = [[_Art("cc", str(n))] for n in range(1, 7)]


def _wire(monkeypatch, mod, asked):
    clock = _Clock()
    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod.NormIndex, "from_files", staticmethod(lambda paths: _Index()))
    monkeypatch.setattr(mod, "articles_from_records", lambda recs: {})
    monkeypatch.setattr(mod, "groups", lambda *a, **k: list(GROUPS))
    monkeypatch.setattr(mod, "to_item", lambda g, parsed, split, teacher: g)
    monkeypatch.setattr(mod, "prompt_row", lambda g, index, k: {
        "id": f"pr-pratica-{g[0].code}-{int(g[0].number):03d}", "tipo": "pratica"})

    def generate(todo, ask, workers):
        for g in todo:
            asked.append(g[0].number)
            yield (g, None, "nessuna_norma") if g[0].number == "4" else (g, {"ok": 1}, None)

    monkeypatch.setattr(mod, "generate", generate)


def _run(mod, tmp_path, *extra):
    mix = tmp_path / "mix.jsonl"
    mix.write_text(json.dumps({"id": "mix-1", "tipo": "termine"}) + "\n", encoding="utf-8")
    return mod.main(["--norms", str(tmp_path / "n.jsonl"), "--url", "http://x",
                     "--mix", str(mix), "--seed", "3",
                     "--out", str(tmp_path / "p.jsonl"), *extra])


def _ids(path):
    return sorted(json.loads(ln)["id"] for ln in path.read_text(encoding="utf-8").splitlines())


def test_a_stopped_link_is_resumed_and_writes_what_one_run_writes(monkeypatch, tmp_path):
    mod = _load()
    asked = []
    _wire(monkeypatch, mod, asked)
    out = tmp_path / "p.jsonl"
    progress = tmp_path / "p.jsonl.progress"

    assert _run(mod, tmp_path, "--stop-after", "1.5") == 0
    assert not out.exists()
    assert asked == ["1", "2"]
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 2

    assert _run(mod, tmp_path, "--stop-after", "1.5") == 0
    assert asked == ["1", "2", "3", "4"]          # only the groups left, the refusal kept

    assert _run(mod, tmp_path) == 0               # the last link, no limit
    assert asked == ["1", "2", "3", "4", "5", "6"]
    assert not progress.exists()
    resumed = _ids(out)

    # one run without stops writes the same rows, in the same shuffled order
    out.rename(tmp_path / "resumed.jsonl")
    asked.clear()
    assert _run(mod, tmp_path) == 0
    assert asked == ["1", "2", "3", "4", "5", "6"]
    assert _ids(out) == resumed
    assert out.read_text(encoding="utf-8") == \
        (tmp_path / "resumed.jsonl").read_text(encoding="utf-8")
    assert "pr-pratica-cc-004" not in resumed     # the refused group has no row
    assert "mix-1" in resumed


def test_progress_of_another_draw_is_refused(monkeypatch, tmp_path):
    mod = _load()
    _wire(monkeypatch, mod, [])
    (tmp_path / "p.jsonl.progress").write_text(
        json.dumps({"group": "cp:99", "refused": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="move it away"):
        _run(mod, tmp_path)


def test_a_torn_last_line_is_asked_again(tmp_path):
    mod = _load()
    p = tmp_path / "x.progress"
    p.write_text(json.dumps({"group": "cc:1", "row": {"id": "a"}}) + "\n" + '{"group": "cc:2", "ro',
                 encoding="utf-8")
    assert list(mod.read_progress(p)) == ["cc:1"]


def test_closing_generate_cancels_the_groups_not_asked():
    from eullm_forge.eval.practical import generate

    calls = []
    lock = threading.Lock()

    def ask(n, msgs):
        with lock:
            calls.append(n)
        time.sleep(0.02)
        return "{}"

    group = [_Art("codice_civile", "1")]
    group[0].text = "testo"
    it = generate([group] * 200, ask, workers=2)
    next(it)
    it.close()
    time.sleep(0.1)
    assert len(calls) < 10
