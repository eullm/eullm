"""cpt_full.py: the replay share and the checkpoint to resume from."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "cpt_full.py"
_spec = importlib.util.spec_from_file_location("cpt_full", _PATH)
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)


def test_every_corpus_row_once_and_replay_at_its_share():
    order = cf.mixed_order(70, 5, 0.3, seed=0)
    main = [i for s, i in order if s == 0]
    rep = [i for s, i in order if s == 1]
    assert sorted(main) == list(range(70))
    assert len(rep) == 30 and set(rep) == set(range(5))      # 30% of 100, cycled
    assert order != sorted(order)                            # shuffled together
    assert cf.mixed_order(10, 0, 0.3, 0) == cf.mixed_order(10, 0, 0.3, 0)
    assert len(cf.mixed_order(10, 0, 0.3, 0)) == 10           # no replay given


def test_the_last_checkpoint_by_step_not_by_name(tmp_path):
    for s in (200, 1000, 800):
        (tmp_path / f"checkpoint-{s}").mkdir()
    assert cf.last_checkpoint(tmp_path).endswith("checkpoint-1000")
    assert cf.last_checkpoint(tmp_path / "none") is None


def test_warmup_is_a_number_of_steps():
    # transformers 5 has no warmup_ratio: the smoke test of 2026-12-07 died on it
    assert cf.warmup_steps(10) == 1 and cf.warmup_steps(5000) == 100
