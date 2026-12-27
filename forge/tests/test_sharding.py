"""The shard argument shared by the scripts that split a draw across jobs."""

from __future__ import annotations

import pytest
from eullm_forge.sharding import parse_shard


def test_shard_parses_k_of_n_and_accepts_empty():
    assert parse_shard("") is None
    assert parse_shard("0/1") == (0, 1)
    assert parse_shard("2/5") == (2, 5)


@pytest.mark.parametrize("bad", ["1/0", "3/3", "4/3", "-1/2", "1", "1/2/3", "x/y", " 1/2"])
def test_malformed_or_out_of_range_shards_are_refused(bad):
    with pytest.raises(ValueError, match="shard"):
        parse_shard(bad)
