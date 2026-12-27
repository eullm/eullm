"""Shard arguments for splitting one draw across parallel jobs."""

from __future__ import annotations


def parse_shard(shard: str) -> tuple[int, int] | None:
    """Parse ``"K/N"`` (``0 <= K < N``); None for an empty value.

    Raises ValueError for a malformed value or an index outside ``0..N-1``:
    a job told to run shard ``3/2`` or ``1/0`` used to select nothing or
    crash with ZeroDivisionError instead of failing before reading its input.
    """
    if not shard:
        return None
    k, sep, n = shard.partition("/")
    if (not sep or not k.isascii() or not n.isascii()
            or not k.isdigit() or not n.isdigit()):
        raise ValueError(f"shard must be K/N with integers, got {shard!r}")
    k, n = int(k), int(n)
    if n < 1 or not 0 <= k < n:
        raise ValueError(f"shard {shard!r}: K must be 0..N-1 and N at least 1")
    return k, n
