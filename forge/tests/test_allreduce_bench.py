"""allreduce_bench.py: the bus bandwidth is nccl-tests' busbw."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "allreduce_bench.py"
_spec = importlib.util.spec_from_file_location("allreduce_bench", _PATH)
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)


def test_bus_bandwidth():
    alg, bus = ab.bus_bandwidth(2 * 10**9, 1.0, 8)
    assert alg == 2.0 and bus == 2.0 * 2 * 7 / 8
    assert ab.bus_bandwidth(10**9, 1.0, 1) == (1.0, 1.0)
