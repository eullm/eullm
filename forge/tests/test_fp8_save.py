"""A model loaded from an FP8 checkpoint is saved in BF16, as it is held.

Ministral-3-14B-Instruct-2512 ships in FP8 (one scale a tensor). On an A100
transformers 5.22 dequantizes it at load and, on save, wrote every 2-D weight
back in FP8, ``lm_head`` and the embeddings too, under a config without
``quantization_config``: the packaging of rs-m14 (2026-12-13) stopped at
llama.cpp's "Can not map tensor 'lm_head.weight_scale_inv'", and the LoRA
delta was rounded away. A tiny model in the same format stands in for it.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")
st = pytest.importorskip("safetensors.torch")

from eullm_forge.identity import (  # noqa: E402
    load_text_model,
    lora_target_modules,
    merge_identity_adapter,
    refuse_unmarked_fp8,
)

QUANT = {"quant_method": "fp8", "activation_scheme": "static", "weight_block_size": None,
         "modules_to_not_convert": ["lm_head"], "dequantize": False}


@pytest.fixture
def fp8_dir(tmp_path):
    """A tiny Mistral written as Ministral's FP8 is: e4m3 projections, a scale each."""
    cfg = transformers.MistralConfig(vocab_size=97, hidden_size=64, intermediate_size=128,
                                     num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=2, head_dim=16,
                                     tie_word_embeddings=False)
    torch.manual_seed(0)
    transformers.MistralForCausalLM(cfg).to(torch.bfloat16).save_pretrained(tmp_path / "bf16")
    weights = {}
    for k, v in st.load_file(str(tmp_path / "bf16" / "model.safetensors")).items():
        if k.endswith("proj.weight"):
            s = v.float().abs().max() / 448.0
            weights[k] = (v.float() / s).to(torch.float8_e4m3fn)
            weights[k + "_scale_inv"] = s.reshape(())
            weights[k.replace(".weight", ".activation_scale")] = torch.tensor(1.0)
        else:
            weights[k] = v
    d = tmp_path / "fp8"
    d.mkdir()
    st.save_file(weights, str(d / "model.safetensors"), metadata={"format": "pt"})
    c = json.loads((tmp_path / "bf16" / "config.json").read_text(encoding="utf-8"))
    c["quantization_config"] = dict(QUANT)
    (d / "config.json").write_text(json.dumps(c), encoding="utf-8")
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0, "ciao": 1},
                                                           unk_token="[UNK]"))
    transformers.PreTrainedTokenizerFast(tokenizer_object=raw).save_pretrained(d)
    return d


def _saved(d):
    return st.load_file(str(d / "model.safetensors"))


def test_a_model_dequantized_at_load_is_saved_in_bf16(fp8_dir, tmp_path):
    model = load_text_model(str(fp8_dir), dtype=torch.bfloat16)
    q = model.model.layers[0].self_attn.q_proj.weight
    with torch.no_grad():
        q.add_(1e-3)  # far below FP8's step: lost if the save re-quantizes
    held = q.detach().clone()
    model.save_pretrained(tmp_path / "out")
    out = _saved(tmp_path / "out")
    assert not [k for k in out if k.endswith("_scale_inv")]
    assert {v.dtype for v in out.values()} == {torch.bfloat16}
    assert torch.equal(out["model.layers.0.self_attn.q_proj.weight"], held)
    refuse_unmarked_fp8(tmp_path / "out")


def test_the_merge_onto_an_fp8_base_keeps_the_lora(fp8_dir, tmp_path):
    from peft import LoraConfig, get_peft_model

    base = load_text_model(str(fp8_dir), dtype=torch.bfloat16)
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=lora_target_modules(base),
                      init_lora_weights=False)
    get_peft_model(base, lora).save_pretrained(tmp_path / "adapter")
    merge_identity_adapter(str(fp8_dir), str(tmp_path / "adapter"), str(tmp_path / "merged"))
    out = _saved(tmp_path / "merged")
    assert not [k for k in out if k.endswith("_scale_inv")]
    src = st.load_file(str(fp8_dir / "model.safetensors"))
    k = "model.layers.0.self_attn.q_proj.weight"
    plain = (src[k].float() * src[k + "_scale_inv"]).to(torch.bfloat16)
    assert out[k].dtype == torch.bfloat16
    assert not torch.equal(out[k], plain)  # the delta is there
    again = load_text_model(str(tmp_path / "merged"), dtype=torch.bfloat16)
    assert torch.equal(again.model.layers[0].self_attn.q_proj.weight, out[k])


def _write(d, tensors, config):
    d.mkdir()
    st.save_file(tensors, str(d / "model.safetensors"), metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_scales_without_their_config_are_refused(tmp_path):
    w = {"a.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
         "a.weight_scale_inv": torch.ones(1, 1)}
    _write(tmp_path / "bad", w, {"model_type": "mistral"})
    with pytest.raises(RuntimeError, match="weight_scale_inv"):
        refuse_unmarked_fp8(tmp_path / "bad")
    # declared FP8 is a real FP8 checkpoint, and plain BF16 has nothing to check
    _write(tmp_path / "fp8", w, {"model_type": "mistral", "quantization_config": QUANT})
    refuse_unmarked_fp8(tmp_path / "fp8")
    _write(tmp_path / "bf16", {"a.weight": torch.zeros(4, 4, dtype=torch.bfloat16)},
           {"model_type": "mistral"})
    refuse_unmarked_fp8(tmp_path / "bf16")
