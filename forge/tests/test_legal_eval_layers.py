"""legal_eval --adapter-layers: valid ranges and refusal of malformed specs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "legal_eval.py"
spec = importlib.util.spec_from_file_location("legal_eval_layers", SCRIPT)
le = importlib.util.module_from_spec(spec)
sys.modules["legal_eval_layers"] = le
spec.loader.exec_module(le)


def test_parse_layers_accepts_single_layers_and_ranges():
    assert le.parse_layers("") == set()
    assert le.parse_layers("0-1,5") == {0, 1, 5}
    assert le.parse_layers("12-12") == {12}


@pytest.mark.parametrize("bad", ["12-10", "1-2-3", "abc", "-1", "1-", "1 - 2"])
def test_malformed_or_descending_layer_specs_are_refused(bad):
    with pytest.raises(ValueError, match="layer"):
        le.parse_layers(bad)


def test_main_refuses_a_descending_layers_spec_without_loading_a_model(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["legal_eval.py", "model", "--adapter-layers", "12-10"])
    with pytest.raises(SystemExit) as refused:
        le.main()
    assert refused.value.code == 2
    assert "12-10" in capsys.readouterr().err
