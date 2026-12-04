# llama.cpp b13001: Qwen4

Branch `fix/decode-speed`, from `main` after release 0.10.20. The llama.cpp
submodule moves from `a8ad690` (`b12767`, 25 November) to `fb8774a`
(`b13001`, 4 December): 234 commits.

## 1. Why now

Qwen4-35B-A3B did not load: 0.10.20's llama.cpp knows the `qwen4exp`
architecture but not the `qwen4` pre-tokenizer of the published GGUFs
("unknown pre-tokenizer type: 'qwen4'", reported on the reference PC,
04-12-2026). `#33626` ("model: qwen4", first in `b12969`) adds it, changes
the model's graph (`src/models/qwen4exp.cpp`), adds the model's chat
template and its tool calls to the Qwen3-Coder parser. Also in the range:

- Three architectures: `clef-omni` (#33354), `ergo` (#33485),
  `minicpm5_moe`.
- `#33701`: a named `tool_choice` applied in the Qwen3-Coder parser.
- `#33133`: the MoE cache takes experts selected on another backend.
- Vulkan: Flash Attention tuned for RDNA3/4 at large micro-batches
  (#33683), K-quant dequantization hoisted in `mul_mat_vecq` (#31022),
  `kv_rows` in Flash Attention (#33172), split-K for GQA batches (#32097).
- CUDA: few-row MMQ for NVFP4 (#32610), K/V read through `kv_rows` in the
  vec Flash Attention kernel (#32520), BF16 `src1` in MUL_MAT (#32533).
- HIP: few-row MMQ with WMMA on RDNA3.5 (#32224), the MMA Flash Attention
  kernel for maskless attention on RDNA (#32930).

## 2. The C API and the wrapper

Nothing the crate uses changed: the engine builds without a change to
`wrapper_common.cpp` or the Rust bindings.

## 3. The patches

All 14 rebased with `git rebase` and regenerated against `fb8774a`. Three
conflicted with upstream changes and were merged by hand:

- `0006` (one warp per row for short bf16 products): upstream's BF16
  `src1` (#32533) made `y` a template type `T_y`; the short-row kernel
  reads `y` as float, so it is taken only when `T_y` is `float`.
- `0008` (ClassLRU among stale slots): upstream counts the quant scales'
  tensors in the cache (#28898); the patch's `lru.init` with the pass
  length is kept beside it.
- `0015` (few-row MMQ can be turned off): upstream extended few-row MMQ
  to NVFP4 and RDNA3.5 (#32610, #32224) and gave
  `ggml_cuda_should_use_mmq_few` the `dst` node; the switch
  (`GGML_CUDA_MMQ_FEW`, `ggml_backend_cuda_set_mmq_few`) now guards the
  new function, on every GPU it runs on but MUSA.

`cargo test --test llama_patches`: 11 of 11.

## 4. Checked, and not

In the cloud container (CPU build): the engine builds, `cargo test --lib`
(875), clippy as CI runs it, `tools/answer_check.py` on the build (all ten
KV cache settings). The two template tests
(`EULLM_TEST_TOOL_TEMPLATE_GGUF`) pass on Qwen3.5's template and on
Qwen4-35B-A3B's (`models/templates/Qwen4-35B-A3B.jinja` put in the
vocabulary GGUF): the text streams before the call, and the call is read.

Not checked here, to do before the release: CUDA, ROCm and Vulkan compile
(the release jobs, or `job: cuda`), Qwen4-35B-A3B loading and answering on
the reference PC, and the speed of Qwen3.8-Flash-Next and Qwen3.8-27B
against 0.10.20 (76 and 29.6 tokens/s).

The `eullm/llama.cpp` mirror must hold `fb8774a` before CI can check the
submodule out (its `master` was at `59b7165`, 3 December).
