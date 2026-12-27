#!/usr/bin/env python3
"""Continued pretraining of every weight on the statute corpus, with replay, over FSDP.

    torchrun --nnodes N --nproc-per-node 4 ... forge/scripts/cpt_full.py \\
        --model $WORK/models/Ministral-3-14B-Instruct-2512 \\
        --data $CL/v3s/program.jsonl $CL/gemma-ok/rewrites-*.jsonl ... \\
        --replay $WORK/eullm_runs/memory-replay/openbook-v06.text.jsonl --replay-share 0.3 \\
        --out $WORK/eullm_runs/cpt/m14-k8 --epochs 4 --lr 1e-5

The PI's aim of 2026-12-07 is a model that knows the statutes by heart. The
LoRA knowledge adapters, merged at half scale for three epochs, took the
closed book from about 215 to 304 of 716. Knowing by heart takes every
weight, more epochs, and the corpus in every form. The knowledge stage
also costs the way of answering (experiments log, sections 15-16 and 32),
so ``--replay`` mixes the open-book pairs rendered as text into every
epoch: ``--replay-share`` of the rows. A 70/30 mix kept instruction
following in the on-policy distillation report (docs/research/
context-faithfulness.md).

FSDP full sharding over every GPU of the job (the Trainer's ``fsdp``), each
decoder layer a unit, activation checkpointing, bf16. A 14B with AdamW is
about 220 GB of state: two whole nodes; an 8B fits three GPUs of one. The
corpus is tokenised and packed once (ngram_train.py's reader and packer, cached in
``--out``). Checkpoints every ``--save-steps``; a link stops cleanly at
``--stop-after`` seconds and the next resumes from the last checkpoint.
At the end the whole model is written to ``<out>/merged``, a model like any
other, and ``<out>/DONE``. Logs loss and tokens a second, never a text.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_NG = Path(__file__).resolve().parent / "ngram_train.py"


def _ngram():
    spec = importlib.util.spec_from_file_location("ngram_train", _NG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mixed_order(n_main: int, n_replay: int, share: float, seed: int) -> list[tuple[int, int]]:
    """Every main row once, and replay rows (cycled) so they are ``share`` of the
    whole, shuffled together: ``(source, index)`` pairs, 0 the corpus, 1 the replay."""
    import random
    order = [(0, i) for i in range(n_main)]
    if n_replay and share > 0:
        want = round(n_main * share / (1 - share))
        order += [(1, i % n_replay) for i in range(want)]
    random.Random(seed).shuffle(order)
    return order


def last_checkpoint(ckpt: Path) -> str | None:
    """The newest COMPLETE checkpoint, by step.

    The Trainer writes ``trainer_state.json`` after the weights and the
    optimizer, and removes older checkpoints only after it: a checkpoint
    without it was cut off while saving, and the one before it is still
    there. On 2026-12-09 the 14B's link was killed at its wall time while
    saving ``checkpoint-1690``, and the next link died resuming from it
    (``FileNotFoundError: .../checkpoint-1690/trainer_state.json``).
    """
    cps = sorted(ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    done = [p for p in cps if (p / "trainer_state.json").is_file()]
    return str(done[-1]) if done else None


def partial_checkpoints(ckpt: Path) -> list[Path]:
    """Checkpoints cut off while saving (no ``trainer_state.json``)."""
    return [p for p in ckpt.glob("checkpoint-*") if not (p / "trainer_state.json").is_file()]


def set_aside(partial: list[Path]) -> list[Path]:
    """Rename cut-off checkpoints out of the Trainer's sight; the new names.

    Left as ``checkpoint-N``, one numbered above the next save would count as
    the newest, and ``save_total_limit=1`` would delete the complete one.
    """
    moved = []
    for p in partial:
        dst = p.with_name(f"partial-{p.name}")
        k = 1
        while dst.exists():
            k += 1
            dst = p.with_name(f"partial{k}-{p.name}")
        p.rename(dst)
        moved.append(dst)
    return moved


def any_rank(flag: bool) -> bool:
    """Whether ``flag`` holds on any rank; every rank gets the same answer.

    ``--stop-after`` is read on each rank's own clock, which starts when that
    process has imported torch, seconds apart on two nodes. Read alone, one
    rank can cross it a step before the others: it goes into the save's
    collectives while they go into the next step's, and all of them wait for
    the 30-minute collective timeout. On the 14B's second seed
    (26-27/12/2026) six links of ten died at the wall time or of SIGABRT at
    122 minutes (90 to the stop, a step, 30 of timeout), each leaving a
    checkpoint cut off while saving. A one-number
    all-reduce on every step costs nothing beside a step of 20 seconds.
    """
    import torch
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return flag
    # NCCL takes CUDA tensors only ("nccl", or "cpu:gloo,cuda:nccl" in newer torch)
    dev = (torch.device("cuda", torch.cuda.current_device())
           if "nccl" in str(dist.get_backend()) else torch.device("cpu"))
    t = torch.tensor([int(flag)], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def warmup_steps(total: int, share: float = 0.02) -> int:
    """2% of the run's optimizer steps, at least one."""
    return max(1, round(total * share))


def layer_classes(model) -> list[str]:
    """The class names of every stack of layers in the model, FSDP's wrapping units.

    Every stack, not the first one found: Ministral 3 is an image-text model,
    its vision tower's layers come first in ``named_modules``, and wrapping
    only those left the whole language model one unit, gathered whole on
    every GPU (the smoke test of 2026-12-07 ran out of memory at 62 GB).
    """
    seen: list[str] = []
    for name, mod in model.named_modules():
        if name.endswith("layers.0") and type(mod).__name__ not in seen:
            seen.append(type(mod).__name__)
    if not seen:
        raise SystemExit("[cpt] no decoder layers found to wrap")
    return seen


#: parts of an image-text model that text alone never reaches
NOT_TEXT = ("vision_tower", "multi_modal_projector", "vision_model", "embed_vision",
            "audio_tower", "embed_audio")


def freeze_not_text(model) -> int:
    """Freeze the parameters text training never reaches; their number.

    Trainable, they get no gradient, so AdamW keeps no state for them; the
    checkpoint is saved without it, and resuming asks for it: the second link
    of the 8B's CPT died on ``optimizer.state.model.vision_tower.patch_conv.
    weight.step`` (2026-12-08). Frozen, they stay out of the optimizer and in
    bf16 (FSDP2 asks one dtype of the trainable parameters of a unit only).
    """
    n = 0
    for name, p in model.named_parameters():
        if any(f".{k}." in f".{name}." for k in NOT_TEXT) and p.requires_grad:
            p.requires_grad_(False)
            n += p.numel()
    return n


def wrapped_share(model, classes: list[str]) -> float:
    """The share of the model's parameters inside a module of ``classes``."""
    total = sum(p.numel() for p in model.parameters())
    inside = sum(p.numel() for m in model.modules() if type(m).__name__ in classes
                 for p in m.parameters())
    return inside / max(1, total)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", nargs="+", type=Path, required=True, help="JSONL with a text field")
    ap.add_argument("--replay", nargs="*", type=Path, default=[],
                    help="open-book pairs rendered as text (memory-replay/*.text.jsonl)")
    ap.add_argument("--replay-share", type=float, default=0.3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=1, help="rows per GPU per step")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=-1, help="for the smoke test")
    ap.add_argument("--stop-after", type=float, default=0, help="seconds, then save and exit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    from eullm_forge.identity import load_text_model, refuse_unmarked_fp8

    rank = int(os.environ.get("RANK", "0"))
    t0 = time.monotonic()
    if (a.out / "DONE").exists():
        if rank == 0:
            print("[cpt] finished already", flush=True)
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    ng = _ngram()
    tok = AutoTokenizer.from_pretrained(a.model)
    # rank 0 tokenises and caches; the others wait for the cache, then read it
    main_cache = a.out / f"rows-{a.seq_len}.npy"
    rep_cache = a.out / f"replay-{a.seq_len}.npy"
    if rank == 0:
        rows, _ = ng.tokenized_rows(tok, a.data, a.seq_len, main_cache)
        rep = ng.tokenized_rows(tok, a.replay, a.seq_len, rep_cache)[0] if a.replay else None
        (a.out / "rows.ready").write_text("ok", encoding="utf-8")
    else:
        while not (a.out / "rows.ready").exists():
            time.sleep(10)
        rows = np.load(main_cache)
        rep = np.load(rep_cache) if a.replay else None
    order = mixed_order(len(rows), 0 if rep is None else len(rep), a.replay_share, a.seed)
    if rank == 0:
        print(f"[cpt] {len(rows):,} corpus rows and {0 if rep is None else len(rep):,} replay rows "
              f"of {a.seq_len} tokens; {len(order):,} an epoch", flush=True)

    class Rows(torch.utils.data.Dataset):
        def __len__(self):
            return len(order)

        def __getitem__(self, i):
            src, j = order[i]
            ids = torch.from_numpy((rows if src == 0 else rep)[j].astype(np.int64))
            return {"input_ids": ids, "labels": ids.clone()}

    model = load_text_model(a.model, dtype=torch.bfloat16)
    frozen = freeze_not_text(model)
    if rank == 0 and frozen:
        print(f"[cpt] {frozen / 1e6:,.0f}M parameters outside the text model frozen", flush=True)
    layers = layer_classes(model)
    share = wrapped_share(model, layers)
    # the embeddings and the head are the rest; under 70% a stack is missing
    # and the run would gather it whole on every GPU
    if share < 0.7:
        raise SystemExit(f"[cpt] only {share:.0%} of the weights in {layers}: a stack is missing")

    class StopAfter(TrainerCallback):
        saving = 0.0

        def on_step_end(self, args, state, control, **kw):
            # decided by all the ranks together, so that they all stop on one step
            if a.stop_after and any_rank(time.monotonic() - t0 > a.stop_after):
                control.should_save = True
                control.should_training_stop = True
            if control.should_save:
                self.saving = time.monotonic()

        def on_save(self, args, state, control, **kw):
            # how long a save takes, so that --stop-after leaves room for it
            if self.saving and rank == 0:
                print(f"[cpt] checkpoint-{state.global_step} saved in "
                      f"{time.monotonic() - self.saving:.0f} s", flush=True)
            self.saving = 0.0
            if state.global_step == 1 and rank == 0:
                print(f"[cpt] peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
                      f"of {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f}",
                      flush=True)
            if state.global_step % 10 == 0 and rank == 0 and state.log_history:
                last = state.log_history[-1]
                print(f"[cpt] step {state.global_step}/{state.max_steps} "
                      f"loss {last.get('loss', float('nan')):.4f}", flush=True)

    # warmup as a number of steps: transformers 5 has no warmup_ratio (the
    # smoke test of 2026-12-07 died on it), and an integer reads the same in 4
    world = int(os.environ.get("WORLD_SIZE", "1"))
    per_epoch = -(-len(order) // (a.batch * a.grad_accum * world))
    total = a.max_steps if a.max_steps > 0 else int(per_epoch * a.epochs)
    targs = TrainingArguments(
        output_dir=str(a.out / "ckpt"), per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
        num_train_epochs=a.epochs, max_steps=a.max_steps, lr_scheduler_type="cosine",
        warmup_steps=warmup_steps(total), weight_decay=0.0, bf16=True,
        logging_steps=10, save_steps=a.save_steps, save_total_limit=1, report_to=[],
        seed=a.seed, dataloader_num_workers=2, remove_unused_columns=False,
        fsdp="full_shard auto_wrap",
        # FSDP2, transformers 5's default; activation checkpointing in the FSDP
        # config, not gradient_checkpointing (a redundant all-gather with FSDP)
        fsdp_config={"transformer_layer_cls_to_wrap": layers, "activation_checkpointing": True,
                     "state_dict_type": "SHARDED_STATE_DICT"},
    )
    trainer = Trainer(model=model, args=targs, train_dataset=Rows(), callbacks=[StopAfter()])
    resume = last_checkpoint(a.out / "ckpt")
    partial = partial_checkpoints(a.out / "ckpt")
    if partial and not resume:
        raise SystemExit(f"[cpt] only checkpoints cut off while saving in {a.out / 'ckpt'} "
                         f"({', '.join(p.name for p in partial)}): not starting again from step 0")
    if partial and rank == 0:
        moved = set_aside(partial)
        print(f"[cpt] cut off while saving, set aside: {', '.join(p.name for p in moved)}",
              flush=True)
    if rank == 0:
        print(f"[cpt] {', '.join(layers)} wrapped ({share:.0%} of the weights), "
              f"resume from {resume or 'the start'}; loaded in {time.monotonic() - t0:.0f} s",
              flush=True)
    t1 = time.monotonic()
    trainer.train(resume_from_checkpoint=resume)
    st = trainer.state
    if rank == 0 and st.global_step:
        toks = (st.global_step - int((resume or "-0").split("-")[-1])) * a.batch * a.grad_accum \
            * a.seq_len * int(os.environ.get("WORLD_SIZE", "1"))
        print(f"[cpt] {toks / max(1.0, time.monotonic() - t1):,.0f} tokens a second", flush=True)
    finished = st.global_step >= st.max_steps
    if finished:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.save_model(str(a.out / "merged"))
        if rank == 0:
            # a 14B loaded from FP8 must not be written back in FP8 (identity.py)
            refuse_unmarked_fp8(a.out / "merged")
            tok.save_pretrained(str(a.out / "merged"))
            (a.out / "DONE").write_text(json.dumps({"steps": st.global_step}), encoding="utf-8")
            print(f"[cpt] done: {a.out / 'merged'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
