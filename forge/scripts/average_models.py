#!/usr/bin/env python3
"""Average the weights of models trained from the same start (a model soup).

    python forge/scripts/average_models.py OUT MODEL_A MODEL_B [MODEL_C ...] \\
        [--weights 0.5 0.5] [--force]

Method M4 of docs/research/metodi-2026-12.md. Two seeds of one recipe differ
on the practical exam by as much as the recipes we compare (the CPT 8B after
its OPD: 80 and 69 of 145), so one seed is a noisy sample of what a recipe
gives. Models fine-tuned from the same weights stay close enough that the
mean of their weights is itself a working model, and often a steadier one
than either: the model soups of Wortsman et al. (ICML 2022). It is not true
of models trained from different starts, which this script cannot check: give
it seeds of one recipe, or rounds on one start.

Every model is a directory of Hugging Face safetensors weights, sharded with
``model.safetensors.index.json`` or in one ``model.safetensors``. The tensors
must be the same, by name and shape, in all of them. The mean is taken in
float32, one tensor at a time, and written in the first model's dtype and
shard layout, so the memory needed is one output shard and the tensors being
read, not the models. It is still more than a shard: the CPT 14B's seeds,
saved in float32 (56 GB), ran out of the serial partition's 30 GB on 23-12,
where the 8B's fitted; give a 14B a GPU node's memory.
Tensors that are not floating point (integer buffers) are copied from the
first model. Everything else in the first model's directory (config,
tokenizer, chat template) is copied as it is.

The output is written to ``OUT.partial`` and renamed when complete, so a job
stopped half way leaves no directory that looks like a model. An existing OUT
is refused unless ``--force``.

Prints, besides the counts, how far apart the first two models are (relative
L2 distance of all their floating-point weights): seeds that differ by a
fraction of a percent average to a model hardly different from either.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"


def weight_map(model: Path) -> dict[str, str]:
    """Each tensor's name and the file of ``model`` that holds it."""
    index = model / INDEX
    if index.is_file():
        return json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if (model / SINGLE).is_file():
        from safetensors import safe_open
        with safe_open(str(model / SINGLE), framework="pt") as f:
            return {name: SINGLE for name in f.keys()}
    raise SystemExit(f"[average] no {INDEX} or {SINGLE} in {model}")


class _Reader:
    """Tensors of one model by name, opening each shard once."""

    def __init__(self, model: Path):
        self.model = model
        self.where = weight_map(model)
        self._open: dict[str, object] = {}

    def get(self, name: str):
        from safetensors import safe_open
        shard = self.where[name]
        if shard not in self._open:
            self._open[shard] = safe_open(str(self.model / shard), framework="pt")
        return self._open[shard].get_tensor(name)


def average(out: Path, models: list[Path], weights: list[float]) -> dict:
    """Write the weighted mean of ``models`` to ``out``; the counts it made."""
    import torch
    from safetensors.torch import save_file

    readers = [_Reader(m) for m in models]
    names = set(readers[0].where)
    for r in readers[1:]:
        if set(r.where) != names:
            only_first = len(names - set(r.where))
            only_this = len(set(r.where) - names)
            raise SystemExit(f"[average] {r.model} has other tensors than {models[0]}: "
                             f"{only_first} only in the first, {only_this} only in it")
    shards: dict[str, list[str]] = {}
    for name, shard in readers[0].where.items():
        shards.setdefault(shard, []).append(name)

    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    params = 0
    diff2 = norm2 = 0.0
    for shard in sorted(shards):
        tensors = {}
        for name in sorted(shards[shard]):
            first = readers[0].get(name)
            if not first.is_floating_point():
                tensors[name] = first.clone()
                continue
            acc = first.to(torch.float32) * weights[0]
            for i, r in enumerate(readers[1:], start=1):
                t = r.get(name)
                if t.shape != first.shape:
                    raise SystemExit(f"[average] {name}: shape {tuple(t.shape)} in {r.model}, "
                                     f"{tuple(first.shape)} in {models[0]}")
                t32 = t.to(torch.float32)
                if i == 1:
                    diff2 += float((t32 - first.to(torch.float32)).pow(2).sum())
                    norm2 += float(first.to(torch.float32).pow(2).sum())
                acc += t32 * weights[i]
            tensors[name] = acc.to(first.dtype).contiguous()
            params += first.numel()
        save_file(tensors, str(tmp / shard), metadata={"format": "pt"})
    for f in models[0].iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, tmp / f.name)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return {"tensors": len(names), "shards": len(shards), "params": params,
            "distance": (diff2 / norm2) ** 0.5 if norm2 else 0.0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="directory to write the averaged model to")
    ap.add_argument("models", nargs="+", type=Path, help="two or more model directories")
    ap.add_argument("--weights", nargs="+", type=float,
                    help="one weight a model, normalised to sum to 1 (default: equal)")
    ap.add_argument("--force", action="store_true", help="replace an existing OUT")
    a = ap.parse_args(argv)

    if len(a.models) < 2:
        ap.error("give two or more models")
    weights = a.weights or [1.0] * len(a.models)
    if len(weights) != len(a.models) or any(w <= 0 for w in weights):
        ap.error("--weights: one positive weight for each model")
    weights = [w / sum(weights) for w in weights]
    if a.out.exists() and any(a.out.iterdir()) and not a.force:
        ap.error(f"{a.out} exists; --force to replace it")
    for m in a.models:
        if not (m / "config.json").is_file():
            ap.error(f"no config.json in {m}")

    c = average(a.out, a.models, weights)
    print(f"[average] {len(a.models)} models, weights "
          f"{', '.join(f'{w:.3f}' for w in weights)}: {c['tensors']} tensors in "
          f"{c['shards']} shard(s), {c['params']:,} averaged parameters -> {a.out}")
    print(f"[average] the first two differ by {100 * c['distance']:.3f}% "
          "(relative L2 of their weights)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
