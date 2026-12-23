#!/usr/bin/env python3
"""Score practical answers on the requirements a program can check.

    python forge/scripts/score_requirements.py $WORK/eval/practical-dev.jsonl \\
        $WORK/eval/practical-answers/answers-*-q4-hyb.jsonl \\
        [--baseline r2l-k850-g1-opd200-q4-hyb] [--show 5 --requirement cifre]

Method M1 of docs/research/metodi-2026-12.md: next to the judge's single
grade, three checks read from each item itself (`eullm_forge.eval.
requirements`): the needed articles cited (``articoli``), no article outside
the item's group (``nel_gruppo``), and the durations the reference gives
stated in the answer instead of left to a reference (``cifre``). One row per
answers file: how many answers meet each requirement, of those it applies
to, and ``tutti``, the answers that meet every requirement that applies.
Then two columns of the retrieval, not the answer: ``testi``, the answers
whose texts held every needed article, and ``art_testi``, ``articoli``
among those alone.

With ``--baseline``, per requirement, the items only the model meets and
those only the baseline meets, and the exact McNemar p-value (as
compare_graded.py does for the judge's grades).

``--show N`` prints, per answers file, N answers that miss ``--requirement``
(default ``articoli``), with what the item asked and what the answer cited:
the way to check the checks before a count is believed. It prints answer
text, so it refuses any file whose name says held-out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eullm_forge.eval.paired import label_of, mcnemar_p  # noqa: E402
from eullm_forge.eval.requirements import REQUIREMENTS, check, requirements  # noqa: E402
from eullm_forge.rl.citation import citations  # noqa: E402
from eullm_forge.rl.rewards import asserted_deadlines  # noqa: E402

COLUMNS = (*REQUIREMENTS, "tutti", "testi", "art_testi")


def _held_out(path: Path) -> bool:
    name = str(path).lower()
    return "heldout" in name or "held-out" in name or "norm-exam-answers" in name


def score(items: dict[str, dict], path: Path) -> dict[str, dict[str, bool]]:
    """Per item id the answer of ``path`` answered: each requirement that applies."""
    out = {}
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        it = items.get(row.get("id"))
        if it is None:
            continue
        got = check(row.get("answer") or "", it["req"], row.get("context"),
                    row.get("given_articles"))
        met = {k: v for k, v in got.items() if v is not None and k in REQUIREMENTS}
        met["tutti"] = all(met.values())
        if got["testi"] is not None:
            met["testi"] = got["testi"]
            if got["testi"] and got["articoli"] is not None:
                met["art_testi"] = got["articoli"]
        out[row["id"]] = met | {"_answer": row.get("answer") or ""}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", type=Path, help="the practical exam (practical-dev.jsonl)")
    ap.add_argument("answers", nargs="+", type=Path, help="answers-<label>.jsonl files")
    ap.add_argument("--baseline", help="label to compare every model against")
    ap.add_argument("--show", type=int, default=0, metavar="N",
                    help="print N answers per file that miss --requirement (not on held-out)")
    ap.add_argument("--requirement", choices=COLUMNS, default="articoli")
    a = ap.parse_args(argv)
    if a.show and any(_held_out(p) for p in [a.items, *a.answers]):
        ap.error("--show prints answers: not on the held-out exams")

    items = {}
    for line in a.items.open(encoding="utf-8"):
        if line.strip():
            it = json.loads(line)
            it["req"] = requirements(it)
            items[it["id"]] = it
    scored = {label_of(p): score(items, p) for p in a.answers}
    width = max(len(k) for k in scored)
    print(f"{'model':<{width}}  {'n':>4}  " + "  ".join(f"{c:>13}" for c in COLUMNS))
    for label, rows in scored.items():
        cells = []
        for c in COLUMNS:
            got = [r[c] for r in rows.values() if c in r]
            cells.append(f"{sum(got):>4}/{len(got):<4} {100 * sum(got) / len(got):>3.0f}%"
                         if got else f"{'-':>13}")
        print(f"{label:<{width}}  {len(rows):>4}  " + "  ".join(cells))

    if a.baseline:
        if a.baseline not in scored:
            print(f"[requirements] no answers for baseline {a.baseline!r}", file=sys.stderr)
            return 1
        base = scored[a.baseline]
        print(f"\nagainst {a.baseline} (only the model : only the baseline, p)")
        for label, rows in scored.items():
            if label == a.baseline:
                continue
            parts = []
            for c in COLUMNS:
                both = [i for i in rows if i in base and c in rows[i] and c in base[i]]
                b = sum(rows[i][c] and not base[i][c] for i in both)
                d = sum(base[i][c] and not rows[i][c] for i in both)
                parts.append(f"{c} {b}:{d} p={mcnemar_p(b, d):.3f}")
            print(f"{label:<{width}}  " + "  ".join(parts))

    if a.show:
        for label, rows in scored.items():
            shown = 0
            for iid, r in rows.items():
                if r.get(a.requirement, True) or shown >= a.show:
                    continue
                shown += 1
                req = items[iid]["req"]
                ask = {"articoli": sorted(req["needed"]), "art_testi": sorted(req["needed"]),
                       "testi": sorted(req["needed"]), "nel_gruppo": sorted(req["allowed"]),
                       "cifre": sorted(req["figures"])}.get(a.requirement, "")
                cited = sorted((c or "?", n) for c, n in citations(r["_answer"], req["code"]))
                print(f"\n    [{label}] {iid} missed {a.requirement}: asked {ask}; cited {cited}; "
                      f"durations given {sorted(asserted_deadlines(r['_answer']))}\n"
                      f"      -> {r['_answer'][:600]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
