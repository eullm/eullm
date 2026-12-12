#!/usr/bin/env python3
"""Probe what models know of the statutes by log-probability (`eullm_forge.eval.knowledge_probe`).

    python forge/scripts/knowledge_probe.py --items $WORK/eval/closed-book.jsonl \\
        --models r2l=$WORK/models-keep/r2l-steps-8b-quote cand=<merged dir> \\
        --out $WORK/eval/knowledge-probe.csv

One model at a time in bf16 on the GPU (or the CPU), each freed before the
next; a model whose directory has no config.json is skipped with a line, so
a list that includes weights not merged yet still probes the rest. Appends
one row per model and kind to ``--out`` (timestamp, label, kind, n, acc,
acc_norm, chance) and prints the same table. Prints counts only, never an
item: the suite is private like the outside test.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.eval.knowledge_probe import build_probes, summarize, verdicts  # noqa: E402

HEADER = ["timestamp", "label", "kind", "n", "acc", "acc_norm", "chance"]


def continuation_logprobs(model, tok, prompt: str, options: list[str]) -> list[float]:
    """Summed log-probability of each option's tokens after ``prompt``.

    The option's tokens are those of prompt + option past the longest prefix
    it shares with the prompt alone, so a word the tokenizer joins across the
    boundary is scored once, as lm-evaluation-harness does.
    """
    import torch

    ctx = tok(prompt, add_special_tokens=True).input_ids
    dev = next(model.parameters()).device
    out = []
    for o in options:
        whole = tok(prompt + o, add_special_tokens=True).input_ids
        k = 0
        while k < min(len(ctx), len(whole)) and ctx[k] == whole[k]:
            k += 1
        k = max(k, 1)
        ids = torch.tensor([whole], device=dev)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(1, ids[0, 1:, None])[:, 0]
        out.append(float(lp[k - 1:].sum()))
    return out


def probe_model(path: str, probes) -> dict[str, tuple[bool, bool]]:
    import torch
    from transformers import AutoTokenizer

    from eullm_forge.identity import load_text_model

    tok = AutoTokenizer.from_pretrained(path)
    model = load_text_model(path, dtype=torch.bfloat16)
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    results = {}
    try:
        for p in probes:
            sums = continuation_logprobs(model, tok, p.prompt, p.options)
            results[p.id] = verdicts(sums, [len(o.encode("utf-8")) for o in p.options])
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", type=Path, required=True, help="the closed-book suite (jsonl)")
    ap.add_argument("--models", nargs="+", required=True, metavar="LABEL=DIR")
    ap.add_argument("--out", type=Path, required=True, help="csv the rows are appended to")
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N probes only (a smoke test)")
    a = ap.parse_args(argv)

    with a.items.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    probes = build_probes(items, a.distractors, a.seed)
    if a.limit:
        probes = probes[:a.limit]
    print(f"[probe] {len(probes)} probes from {len(items)} items", flush=True)
    if not probes:
        return 1
    new = not a.out.exists()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    for spec in a.models:
        label, _, path = spec.partition("=")
        if not path or not (Path(path) / "config.json").is_file():
            print(f"[probe] {label}: no model at {path or '?'}, skipped", flush=True)
            continue
        rows = summarize(probes, probe_model(path, probes))
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with a.out.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(HEADER)
                new = False
            for r in rows:
                w.writerow([stamp, label, r["kind"], r["n"], f"{r['acc']:.3f}",
                            f"{r['acc_norm']:.3f}", f"{r['chance']:.3f}"])
        print(f"[probe] {label}: " + "  ".join(
            f"{r['kind']} {r['acc']:.0%}/{r['acc_norm']:.0%}" for r in rows), flush=True)
        done += 1
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
