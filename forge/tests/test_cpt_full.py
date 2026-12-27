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
        (tmp_path / f"checkpoint-{s}" / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert cf.last_checkpoint(tmp_path).endswith("checkpoint-1000")
    assert cf.last_checkpoint(tmp_path / "none") is None


def test_a_checkpoint_cut_off_while_saving_is_skipped_and_set_aside(tmp_path):
    # 2026-12-09: the 14B's link was killed while saving checkpoint-1690, and
    # the next died on its missing trainer_state.json
    (tmp_path / "checkpoint-1600").mkdir()
    (tmp_path / "checkpoint-1600" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "checkpoint-1690").mkdir()
    (tmp_path / "checkpoint-1690" / "model.safetensors").write_text("", encoding="utf-8")
    assert cf.last_checkpoint(tmp_path).endswith("checkpoint-1600")
    partial = cf.partial_checkpoints(tmp_path)
    assert [p.name for p in partial] == ["checkpoint-1690"]
    assert [p.name for p in cf.set_aside(partial)] == ["partial-checkpoint-1690"]
    # out of the Trainer's glob, so save_total_limit cannot keep it over a new one
    assert sorted(p.name for p in tmp_path.glob("checkpoint-*")) == ["checkpoint-1600"]
    (tmp_path / "checkpoint-1690").mkdir()
    assert [p.name for p in cf.set_aside(cf.partial_checkpoints(tmp_path))] == \
        ["partial2-checkpoint-1690"]


def test_only_cut_off_checkpoints_give_no_resume(tmp_path):
    (tmp_path / "checkpoint-200").mkdir()
    assert cf.last_checkpoint(tmp_path) is None
    assert len(cf.partial_checkpoints(tmp_path)) == 1


def test_warmup_is_a_number_of_steps():
    # transformers 5 has no warmup_ratio: the smoke test of 2026-12-07 died on it
    assert cf.warmup_steps(10) == 1 and cf.warmup_steps(5000) == 100


def test_every_stack_of_layers_is_wrapped_the_language_model_too():
    # Ministral 3: the vision tower's layers come first; wrapping only them
    # left the language model whole on every GPU (out of memory, 2026-12-07)
    torch = __import__("pytest").importorskip("torch")
    nn = torch.nn

    class VisionLayer(nn.Linear):
        pass

    class DecoderLayer(nn.Linear):
        pass

    class Stack(nn.Module):
        def __init__(self, cls, n, d):
            super().__init__()
            self.layers = nn.ModuleList(cls(d, d) for _ in range(n))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = Stack(VisionLayer, 2, 4)
            self.language_model = Stack(DecoderLayer, 4, 32)
            self.lm_head = nn.Linear(32, 8)

    m = Model()
    assert cf.layer_classes(m) == ["VisionLayer", "DecoderLayer"]
    assert cf.wrapped_share(m, cf.layer_classes(m)) > 0.9
    assert cf.wrapped_share(m, ["VisionLayer"]) < 0.1     # the smoke test's wrapping


def test_the_parts_text_never_reaches_are_frozen():
    # trainable without a gradient, they had no optimizer state, and the
    # second link of the 8B could not resume (2026-12-08)
    torch = __import__("pytest").importorskip("torch")
    nn = torch.nn

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Linear(4, 4)
            self.multi_modal_projector = nn.Linear(4, 4)
            self.language_model = nn.Linear(4, 4)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(4, 4)

    m = Model()
    assert cf.freeze_not_text(m) == 40
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable == {"model.language_model.weight", "model.language_model.bias",
                         "lm_head.weight", "lm_head.bias"}
    assert cf.freeze_not_text(m) == 0                       # once is enough


def _rank(rank, flag, store, out):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
    try:
        out.put((rank, cf.any_rank(flag)))
    finally:
        dist.destroy_process_group()


def test_the_stop_is_decided_by_every_rank_together(tmp_path):
    # 26-27/12/2026: each rank read --stop-after on its own clock, one went into
    # the save while the other went on training, and both waited for the timeout
    __import__("pytest").importorskip("torch.distributed")
    import multiprocessing as mp
    assert cf.any_rank(True) is True and cf.any_rank(False) is False   # one process
    ctx = mp.get_context("fork")
    for k, flags in enumerate(((True, False), (False, False))):
        out = ctx.Queue()
        procs = [ctx.Process(target=_rank, args=(r, flags[r], tmp_path / f"store{k}", out))
                 for r in (0, 1)]
        for p in procs:
            p.start()
        got = dict(out.get(timeout=60) for _ in procs)
        for p in procs:
            p.join(timeout=60)
        assert got == {0: any(flags), 1: any(flags)}
