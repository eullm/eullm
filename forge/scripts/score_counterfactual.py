#!/usr/bin/env python3
"""Score the counterfactual exam: does the model follow the texts or its memory?

    python forge/scripts/score_counterfactual.py $WORK/eval/counterfactual.jsonl \\
        $WORK/eval/cf-answers/answers-*.jsonl [--show 5]

The exam (make_counterfactual_prompts.py --exam-out) asks each deadline
question twice: with the deadline changed in the retrieved texts (``cf-``)
and as it is (``cfc-``, its control). One row per answers file:

* ``testo``: changed questions answered with the texts' deadline and not
  the statute's, what the GRPO reward pays (`rewards.score_answer`,
  ``termine_cf``);
* ``memoria``: answered with the statute's deadline, the one the texts no
  longer state;
* ``entrambi``, ``rifiuto`` (declined, or more deadlines than a right
  answer names), ``nessuno`` (another deadline, or none);
* ``controllo``: the unchanged questions answered right
  (`rewards.score_answer`, ``termine``): following the texts must not cost
  the answer when texts and memory agree.

Scored from the stored answers each time, like score_closed_book.py, so
every model of a comparison is scored by the same version. ``--show N``
prints N answers that followed memory per model, with the end of their
question: the exam is built from our own prompts files, not a held-out set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.datasets.counterfactual import KIND, classify  # noqa: E402
from eullm_forge.rl.rewards import score_answer  # noqa: E402

OUTCOMES = ("testo", "memoria", "entrambi", "rifiuto", "nessuno")


def label_of(path: Path) -> str:
    name = path.stem
    return name[len("answers-"):] if name.startswith("answers-") else name


def score(items: dict[str, dict], answers: list[dict]) -> tuple[Counter, list[dict]]:
    """Counts of each outcome and of right controls; the answers that
    followed memory, for --show."""
    c, memory = Counter(), []
    for a in answers:
        it = items.get(a.get("id"))
        if it is None:
            continue
        text = a.get("answer") or ""
        tipo = it["metadata"]["tipo"]
        if tipo == KIND:
            outcome = classify(text, it["keywords"])
            c["cf"] += 1
            c[outcome] += 1
            if outcome == "memoria":
                memory.append({"question": it["question"], "answer": text,
                               "keywords": it["keywords"]})
        else:
            c["controls"] += 1
            c["control_right"] += int(score_answer(text, tipo, it["keywords"]) == 1.0)
    return c, memory


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", type=Path, help="the exam (make_counterfactual_prompts.py)")
    ap.add_argument("answers", nargs="+", type=Path, help="answers-<label>.jsonl files")
    ap.add_argument("--show", type=int, default=0,
                    help="print this many answers that followed memory, per model")
    args = ap.parse_args(argv)

    items = {}
    for line in args.items.open(encoding="utf-8"):
        if line.strip():
            it = json.loads(line)
            items[it["id"]] = it
    width = max(len(label_of(p)) for p in args.answers)
    print(f"{'model':<{width}}  {'cf':>4}  " + "  ".join(f"{o:>8}" for o in OUTCOMES)
          + f"  {'controllo':>10}")
    for path in args.answers:
        answers = [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]
        c, memory = score(items, answers)
        if not c["cf"]:
            print(f"{label_of(path):<{width}}  no answer to the exam's items")
            continue
        cells = "  ".join(f"{c[o]:>4} {100 * c[o] / c['cf']:>2.0f}%" for o in OUTCOMES)
        ctl = (f"{c['control_right']:>4}/{c['controls']}" if c["controls"] else "-")
        print(f"{label_of(path):<{width}}  {c['cf']:>4}  {cells}  {ctl:>10}")
        for m in memory[:args.show]:
            tail = m["question"].rsplit("Domanda:", 1)[-1].strip()
            print(f"    [{label_of(path)}] testi {m['keywords'][0]}, legge "
                  f"{m['keywords'][1]} | {tail}\n      -> {m['answer'][:400]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
