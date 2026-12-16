#!/usr/bin/env python3
"""GRPO prompts whose texts disagree with the statute, and the exam that measures it.

    python forge/scripts/make_counterfactual_prompts.py \\
        $WORK/eullm_runs/grpo/prompts-r2q-steps-8b-p7.jsonl \\
        --out $WORK/eullm_runs/grpo/prompts-cf-p7.jsonl \\
        --exam-out $WORK/eval/counterfactual.jsonl

The deadline questions of a GRPO prompts file are copied with the deadline
changed in their retrieved texts (`eullm_forge.datasets.counterfactual`), so
that the answer the texts give and the one a model may remember differ, and
the reward (`rewards.score_answer`, kind ``termine_cf``) pays the texts'.

``--out`` holds the prompts file's rows and the changed ones, these at most
``--cf-share`` of the whole, ``--variants`` changed values a question at
most; the other kinds stay, so the round keeps what it trained before.
A share of the articles (``--exam-share``, by a hash of code and article)
goes to the exam only: none of their rows, changed or not, is in ``--out``.
``--exam-out`` holds, for up to ``--exam-max`` of their questions, the
changed prompt (``cf-``) and the unchanged one (``cfc-``, its control), as
eval items whose question is the whole prompt, for sbatch_norm_exam.slurm
without legislation files; score_counterfactual.py scores the answers.

Runs in seconds on the login node: no model, no retrieval, no GPU. Counts
only in the output.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.datasets.counterfactual import (  # noqa: E402
    SOURCE_KINDS,
    counterfactual,
    exam_article,
    exam_items,
)


def read_rows(paths: list[Path]) -> list[dict]:
    """Every row of the files, once by id, in file order."""
    rows, seen = [], set()
    for path in paths:
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id") in seen:
                continue
            seen.add(row.get("id"))
            rows.append(row)
    return rows


def split(rows: list[dict], share: float) -> tuple[list[dict], list[dict]]:
    """(training rows, exam rows): a row is the exam's when its article is."""
    train, exam = [], []
    for r in rows:
        code, art = r.get("code"), r.get("articolo")
        on_exam = bool(code and art) and exam_article(str(code), str(art), share)
        (exam if on_exam else train).append(r)
    return train, exam


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build(rows: list[dict], *, cf_share: float, variants: int, exam_share: float,
          exam_max: int, seed: int) -> tuple[list[dict], list[dict], Counter]:
    """The training rows, the exam items and the counts of what was done."""
    if not 0 <= cf_share < 1:
        raise ValueError(f"--cf-share must be in [0, 1), got {cf_share}")
    rng = random.Random(seed)
    train, exam = split(rows, exam_share)
    counts = Counter(rows=len(rows), exam_rows=len(exam),
                     deadline_rows=sum(r.get("tipo") in SOURCE_KINDS for r in train))
    changed, contents = [], set()
    for r in train:
        for v in range(variants):
            cf = counterfactual(r, v)
            if cf and cf["prompt"][-1]["content"] not in contents:
                contents.add(cf["prompt"][-1]["content"])
                changed.append(cf)
    counts["changed_made"] = len(changed)
    keep = min(len(changed), int(cf_share * len(train) / (1 - cf_share)))
    changed = rng.sample(changed, keep)
    counts["changed_kept"] = keep
    out = train + changed
    rng.shuffle(out)

    pairs = [(r, cf) for r in sorted(exam, key=lambda r: str(r.get("id")))
             if (cf := counterfactual(r, 0))]
    pairs = sorted(rng.sample(pairs, min(exam_max, len(pairs))), key=lambda p: p[0]["id"])
    items = [it for r, cf in pairs for it in exam_items(r, cf)]
    counts["exam_pairs"] = len(pairs)
    counts["exam_articles"] = len({(cf["code"], cf["articolo"]) for _, cf in pairs})
    return out, items, counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", nargs="+", type=Path, help="GRPO prompts files")
    ap.add_argument("--out", type=Path, required=True, help="the round's prompts file")
    ap.add_argument("--exam-out", type=Path, required=True, help="the exam's items")
    ap.add_argument("--cf-share", type=float, default=0.3,
                    help="largest share of --out that is changed rows")
    ap.add_argument("--variants", type=int, default=2,
                    help="changed copies a question at most, each with another value")
    ap.add_argument("--exam-share", type=float, default=0.15,
                    help="share of the articles kept for the exam and out of training")
    ap.add_argument("--exam-max", type=int, default=300, help="exam questions at most")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out, items, c = build(read_rows(args.prompts), cf_share=args.cf_share,
                          variants=args.variants, exam_share=args.exam_share,
                          exam_max=args.exam_max, seed=args.seed)
    if not c["changed_kept"] or not c["exam_pairs"]:
        print(f"[cf] nothing to write: {dict(c)}", file=sys.stderr)
        return 1
    write_jsonl(args.out, out)
    write_jsonl(args.exam_out, items)
    kinds = Counter(r.get("tipo") for r in out)
    print(f"[cf] {c['rows']:,} rows read, {c['exam_rows']:,} on exam articles left out; "
          f"{c['deadline_rows']:,} deadline questions gave {c['changed_made']:,} changed "
          f"prompts, {c['changed_kept']:,} kept; {len(out):,} rows "
          f"({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}) -> {args.out}")
    print(f"[cf] exam: {c['exam_pairs']} questions on {c['exam_articles']} articles, "
          f"each changed and unchanged -> {args.exam_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
