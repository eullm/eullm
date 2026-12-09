"""`stage3_sft.py` stops when its run already finished.

A training chain has spare links. Before this, a spare link resumed from the
final checkpoint, trained zero steps and wrote the adapter again — possibly
under the package job merging it — which status.sh rightly called a link
that did no work (2026-09-30).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stage3_sft.py"


def _load():
    spec = importlib.util.spec_from_file_location("stage3_sft", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_finished_run_is_not_trained_again(tmp_path, monkeypatch, capsys):
    mod = _load()
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    monkeypatch.setattr(mod, "fine_tune_identity",
                        lambda config: (_ for _ in ()).throw(AssertionError("trained again")))
    assert mod.main(["--model", "m", "--pairs", "p.jsonl", "--out", str(tmp_path)]) == 0
    assert "nothing left to do" in capsys.readouterr().out


def test_a_run_without_its_adapter_still_trains(tmp_path, monkeypatch):
    mod = _load()
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_config.json").touch()   # empty: not finished
    (tmp_path / "checkpoint-100").mkdir()
    seen = []
    monkeypatch.setattr(mod, "fine_tune_identity",
                        lambda config: seen.append(config.output_dir) or "x/adapter")
    assert mod.main(["--model", "m", "--pairs", "p.jsonl", "--out", str(tmp_path)]) == 0
    assert seen == [str(tmp_path)]


def test_the_pairs_of_several_files_are_fixed_by_the_first_link(tmp_path, monkeypatch, capsys):
    mod = _load()
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text('{"instruction": "1", "output": "x"}\n\n', encoding="utf-8")
    # the last line half-written by a producer still appending to the file
    b.write_text('{"instruction": "2", "output": "y"}\n{"instruction": "3", "out', encoding="utf-8")
    out = tmp_path / "run"
    seen = []
    monkeypatch.setattr(mod, "fine_tune_identity",
                        lambda config: seen.append(config.instruction_path) or "x/adapter")
    assert mod.main(["--model", "m", "--pairs", str(a), str(b), "--out", str(out)]) == 0
    combined = out / "pairs-combined.jsonl"
    assert seen == [str(combined)]
    assert combined.read_text(encoding="utf-8").count("\n") == 2
    assert "1 unreadable lines left out" in capsys.readouterr().out
    # a resumed link: the sources have grown, the run's data has not
    b.write_text('{"instruction": "2", "output": "y"}\n' * 5, encoding="utf-8")
    assert mod.main(["--model", "m", "--pairs", str(a), str(b), "--out", str(out)]) == 0
    assert combined.read_text(encoding="utf-8").count("\n") == 2
    assert "fixed by the first link" in capsys.readouterr().out
