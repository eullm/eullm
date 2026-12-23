"""average_models.py: the mean of models trained from one start (M4)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "average_models.py"
spec = importlib.util.spec_from_file_location("average_models", SCRIPT)
avg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(avg)


def _model(d: Path, seed: int, *, sharded: bool = True, extra: bool = False) -> Path:
    g = torch.Generator().manual_seed(seed)
    w = {"model.embed.weight": torch.randn(8, 4, generator=g).to(torch.bfloat16),
         "model.layers.0.mlp.weight": torch.randn(4, 4, generator=g).to(torch.bfloat16),
         "model.layers.0.norm.weight": torch.randn(4, generator=g),
         "model.pos_ids": torch.arange(4)}
    if extra:
        w["model.layers.1.mlp.weight"] = torch.randn(4, 4, generator=g)
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    if not sharded:
        st.save_file(w, str(d / "model.safetensors"), metadata={"format": "pt"})
        return d
    names = sorted(w)
    parts = {"model-00001-of-00002.safetensors": names[:2],
             "model-00002-of-00002.safetensors": names[2:]}
    for shard, keys in parts.items():
        st.save_file({k: w[k] for k in keys}, str(d / shard), metadata={"format": "pt"})
    index = {"metadata": {"total_size": 0},
             "weight_map": {k: s for s, ks in parts.items() for k in ks}}
    (d / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return d


def _load(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        out.update(st.load_file(str(f)))
    return out


def test_the_mean_of_two_seeds_keeps_dtype_layout_and_files(tmp_path, capsys):
    a, b = _model(tmp_path / "a", 0), _model(tmp_path / "b", 1)
    out = tmp_path / "soup"
    assert avg.main([str(out), str(a), str(b)]) == 0
    got, wa, wb = _load(out), _load(a), _load(b)
    for name in ("model.embed.weight", "model.layers.0.mlp.weight", "model.layers.0.norm.weight"):
        want = (wa[name].float() + wb[name].float()) / 2
        assert got[name].dtype == wa[name].dtype
        assert torch.allclose(got[name].float(), want.to(wa[name].dtype).float())
    assert torch.equal(got["model.pos_ids"], wa["model.pos_ids"])       # an integer buffer
    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["weight_map"] == json.loads(
        (a / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    assert json.loads((out / "config.json").read_text(encoding="utf-8")) == {"seed": 0}
    assert (out / "tokenizer.json").is_file()
    assert not (tmp_path / "soup.partial").exists()
    printed = capsys.readouterr().out
    assert "2 models, weights 0.500, 0.500: 4 tensors in 2 shard(s)" in printed
    assert "the first two differ by" in printed


def test_weights_are_normalised_and_one_file_models_work(tmp_path):
    a = _model(tmp_path / "a", 0, sharded=False)
    b = _model(tmp_path / "b", 1, sharded=False)
    out = tmp_path / "soup"
    assert avg.main([str(out), str(a), str(b), "--weights", "1", "3"]) == 0
    got, wa, wb = _load(out), _load(a), _load(b)
    want = wa["model.layers.0.norm.weight"] * 0.25 + wb["model.layers.0.norm.weight"] * 0.75
    assert torch.allclose(got["model.layers.0.norm.weight"], want, atol=1e-6)
    assert (out / "model.safetensors").is_file()


def test_models_with_other_tensors_are_refused(tmp_path):
    a, c = _model(tmp_path / "a", 0), _model(tmp_path / "c", 2, extra=True)
    with pytest.raises(SystemExit, match="other tensors"):
        avg.main([str(tmp_path / "soup"), str(a), str(c)])
    assert not (tmp_path / "soup").exists()


def test_an_existing_output_is_kept_unless_forced(tmp_path):
    a, b = _model(tmp_path / "a", 0), _model(tmp_path / "b", 1)
    out = tmp_path / "soup"
    out.mkdir()
    (out / "keep").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        avg.main([str(out), str(a), str(b)])
    assert (out / "keep").is_file()
    assert avg.main([str(out), str(a), str(b), "--force"]) == 0
    assert not (out / "keep").exists() and (out / "config.json").is_file()
