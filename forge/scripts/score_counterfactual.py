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

The practical exam changed the same way (make_practical_cf.py, kinds
``pratica_cf`` and ``pratica_cfc``) is scored with the same columns
(`counterfactual.classify_practical`, which allows the several durations a
practical answer names). Its answers say what retrieval brought
(legal_eval.py writes ``cf``): an item whose governing article did not come
back with the duration, or whose texts state the other value too, tests
nothing and is counted under ``esclusi``, not in the outcomes; a control
counts when its article came back.

Scored from the stored answers each time, like score_closed_book.py, so
every model of a comparison is scored by the same version. ``--show N``
prints N answers that followed memory per model, with the end of their
question and the durations the answer gives: the exam is built from our own
prompts files, not a held-out set. ``--outcome`` shows another outcome's
answers instead: ``nessuno`` is where a remembered duration written in
another unit ("dodici mesi" for "un anno") would hide from the count.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.datasets.counterfactual import (  # noqa: E402
    KIND,
    PRACTICAL_CONTROL,
    PRACTICAL_KIND,
    classify,
    classify_practical,
)
from eullm_forge.rl.rewards import _keyword_deadline, asserted_deadlines, score_answer  # noqa: E402

OUTCOMES = ("testo", "memoria", "entrambi", "rifiuto", "nessuno")


def label_of(path: Path) -> str:
    name = path.stem
    return name[len("answers-"):] if name.startswith("answers-") else name


def _in_hand(answer: dict, control: bool) -> bool:
    """Whether a practical item's texts held what it tests (legal_eval.py's ``cf``)."""
    info = answer.get("cf") or {}
    return bool(info.get("target")) and (control or not info.get("clash"))


def score(items: dict[str, dict], answers: list[dict],
          outcome: str = "memoria") -> tuple[Counter, list[dict]]:
    """Counts of each outcome and of right controls; the answers of one
    outcome (those that followed memory, unless told otherwise), for --show."""
    c, shown = Counter(), []
    for a in answers:
        it = items.get(a.get("id"))
        if it is None:
            continue
        text = a.get("answer") or ""
        tipo = it["metadata"]["tipo"]
        if tipo in (KIND, PRACTICAL_KIND):
            if tipo == PRACTICAL_KIND and not _in_hand(a, control=False):
                c["esclusi"] += 1
                continue
            got = (classify if tipo == KIND else classify_practical)(text, it["keywords"])
            c["cf"] += 1
            c[got] += 1
            if got == outcome:
                shown.append({"question": it["question"], "answer": text,
                              "keywords": it["keywords"],
                              "given": sorted(asserted_deadlines(text))})
        elif tipo == PRACTICAL_CONTROL:
            if _in_hand(a, control=True):
                c["controls"] += 1
                c["control_right"] += int(
                    _keyword_deadline(it["keywords"][0]) in asserted_deadlines(text))
        else:
            c["controls"] += 1
            c["control_right"] += int(score_answer(text, tipo, it["keywords"]) == 1.0)
    return c, shown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", type=Path, help="the exam (make_counterfactual_prompts.py)")
    ap.add_argument("answers", nargs="+", type=Path, help="answers-<label>.jsonl files")
    ap.add_argument("--show", type=int, default=0,
                    help="print this many answers of --outcome, per model")
    ap.add_argument("--outcome", choices=OUTCOMES, default="memoria",
                    help="which answers --show prints (default memoria); nessuno, for one, "
                         "holds a remembered duration written in another unit (12 mesi for "
                         "un anno), which the count cannot call memory")
    args = ap.parse_args(argv)

    items = {}
    for line in args.items.open(encoding="utf-8"):
        if line.strip():
            it = json.loads(line)
            items[it["id"]] = it
    width = max(len(label_of(p)) for p in args.answers)
    print(f"{'model':<{width}}  {'cf':>4}  " + "  ".join(f"{o:>8}" for o in OUTCOMES)
          + f"  {'esclusi':>7}  {'controllo':>10}")
    for path in args.answers:
        answers = [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]
        c, shown = score(items, answers, args.outcome)
        if not c["cf"]:
            print(f"{label_of(path):<{width}}  no answer to the exam's items"
                  + (f" ({c['esclusi']} without their text in hand)" if c["esclusi"] else ""))
            continue
        cells = "  ".join(f"{c[o]:>4} {100 * c[o] / c['cf']:>2.0f}%" for o in OUTCOMES)
        ctl = (f"{c['control_right']:>4}/{c['controls']}" if c["controls"] else "-")
        print(f"{label_of(path):<{width}}  {c['cf']:>4}  {cells}  {c['esclusi']:>7}  "
              f"{ctl:>10}")
        for m in shown[:args.show]:
            tail = m["question"].rsplit("Domanda:", 1)[-1].strip()
            given = ", ".join(f"{n} {u}" for n, u in m["given"]) or "nessuna durata"
            print(f"    [{label_of(path)}] testi {m['keywords'][0]}, legge "
                  f"{m['keywords'][1]}, la risposta dà: {given} | {tail}\n"
                  f"      -> {m['answer'][:600]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
