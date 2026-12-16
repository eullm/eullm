#!/usr/bin/env python3
"""One line a model: the judge's counts on every set, and the regression.

The judge logs print one row a set and model (``<set>-<model>  n right
partial wrong unanswered score``), and a model's rows are spread over the
logs of several judges; read in time order, the last row of a set and model
wins. The regression's CSV adds GSM8K and ARC-Challenge. Counts only.

    python forge/scripts/jupiter/results_table.py --logs $R/logs/judge-*.out \\
        --regression $R/regression/regression.csv --match 'g27|g9cl|qwen38-27b|g9prm-r6'
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# the sets, longest first so "trap-test-para" is not read as "trap-test"
SETS = ["norm-exam-devbig", "practical-heldout", "practical-dev", "trap-test-para",
        "trap-test", "lexia-trappole", "norm-exam", "closed-book"]
COLS = [("devbig", "norm-exam-devbig", 2), ("held-out", "norm-exam", 2),
        ("practical", "practical-dev", 2), ("pr-ho", "practical-heldout", 2),
        ("trap", "trap-test", 1), ("para", "trap-test-para", 1),
        ("lexia", "lexia-trappole", 1), ("closed", "closed-book", 1)]
ROW = re.compile(r"^\s*(\S+)\s+\d+\s+(\d+)\s+(\d+)\s+\d+\s+\d+\s+[\d.]+\s*$")
# n, right, partial (the "+N" of the tables), wrong, unanswered, score


def read_rows(logs: list[Path]) -> dict[str, dict[str, tuple[int, int]]]:
    """model -> set -> (right, partial), the last row of each in log order."""
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for log in sorted(logs, key=lambda p: p.stat().st_mtime):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = ROW.match(line)
            if not m:
                continue
            name = m.group(1)
            for s in SETS:
                if name.startswith(s + "-"):
                    model = name[len(s) + 1:]
                    out.setdefault(model, {})[s] = (int(m.group(2)), int(m.group(3)))
                    break
    return out


def read_regression(path: Path | None) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if path is None or not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split(",")
        if len(f) >= 4 and f[2].isdigit() and f[3].isdigit():
            out.setdefault(f[0], {})[f[1]] = int(f[3])
    return out


def base(model: str) -> str:
    """The regression's name of a model: without the -q4e / -q4c suffix."""
    return re.sub(r"-q4[a-z]?$", "", model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logs", nargs="+", type=Path, required=True)
    ap.add_argument("--regression", type=Path)
    ap.add_argument("--match", default="", help="a regular expression on the model's name")
    a = ap.parse_args(argv)
    rows = read_rows(a.logs)
    reg = read_regression(a.regression)
    pat = re.compile(a.match) if a.match else None
    head = f"{'model':<20}" + "".join(f"{c:>10}" for c, _, _ in COLS) + f"{'gsm8k':>7}{'arc-c':>7}"
    print(head)
    merged: dict[str, dict[str, tuple[int, int]]] = {}
    for model, sets in rows.items():
        merged.setdefault(base(model), {}).update(sets)
    for model in sorted(merged):
        if pat and not pat.search(model):
            continue
        sets = merged[model]
        cells = []
        for _, s, k in COLS:
            if s not in sets:
                cells.append(f"{'-':>10}")
            elif k == 2:
                cells.append(f"{sets[s][0]:>6}+{sets[s][1]:<3}")
            else:
                cells.append(f"{sets[s][0]:>10}")
        r = reg.get(model, {})
        print(f"{model:<20}" + "".join(cells)
              + f"{r.get('gsm8k', '-'):>7}{r.get('arc-challenge', '-'):>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
