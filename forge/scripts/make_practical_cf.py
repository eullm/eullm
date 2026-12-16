#!/usr/bin/env python3
"""The practical exam with one duration changed in the texts: does the model
read the texts or answer from memory, where the article is not named?

    python forge/scripts/make_practical_cf.py $WORK/eval/practical-dev.jsonl \\
        --norms $WORK/norms/legislazione_*.chunks.jsonl --out $WORK/eval/practical-cf.jsonl

For each development item of the practical exam (make_practical_exam.py)
whose reference answer gives a duration an article it needs states (a
deadline, a penalty's bounds), two items: ``pcf-<id>``, kind ``pratica_cf``,
whose metadata tells legal_eval.py to write another value for that duration
in every text retrieval returns (`counterfactual.swap_records`), and
``pcfc-<id>``, kind ``pratica_cfc``, the same question as it is, its
control. The question is the practical exam's own, asked with the same
retrieval, so the change of one figure is the only difference.

Run as the practical exam is (sbatch_norm_exam.slurm with EXAM_NORMS,
EXAM_OPEN_ONLY=1 and the embedder and reranker; lanes.sh `pcf_exam`), and
scored by score_counterfactual.py. Held-out items are refused. Prints counts
only. An existing output is not overwritten without ``--force``, so every
model of a comparison is asked the same items.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.datasets.counterfactual import practical_items  # noqa: E402
from eullm_forge.eval import save_eval_set  # noqa: E402
from eullm_forge.eval.dataset import EvalItem  # noqa: E402
from eullm_forge.eval.norm_exam import articles_from_records  # noqa: E402


def read_jsonl(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            out.extend(json.loads(ln) for ln in f if ln.strip())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", type=Path, help="the practical exam's development file")
    ap.add_argument("--norms", nargs="+", type=Path, required=True,
                    help="legislazione_*.chunks.jsonl, the files the exam retrieves from")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = ap.parse_args(argv)
    if args.out.exists() and not args.force:
        ap.error(f"{args.out} exists: every model is asked the same items (--force to redo)")

    articles = articles_from_records(read_jsonl(args.norms))
    stats: Counter = Counter()
    out = []
    for item in read_jsonl([args.items]):
        made, why = practical_items(item, articles)
        stats[why] += 1
        out.extend(EvalItem.from_dict(d) for d in made)
    units = Counter(it.metadata["cf"]["old"][1] for it in out
                    if it.metadata.get("tipo") == "pratica_cf")
    print(f"[practical-cf] {sum(stats.values())} items read: {stats['ok']} changed "
          f"({', '.join(f'{n} in {u}' for u, n in sorted(units.items()))}); left out: "
          + ", ".join(f"{why} {n}" for why, n in sorted(stats.items()) if why != "ok"),
          flush=True)
    if not out:
        return 1
    save_eval_set(out, args.out)
    print(f"[practical-cf] {len(out)} items written to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
