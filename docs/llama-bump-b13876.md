# llama.cpp b13876: MoE prompts on CUDA, Vulkan fixes, GLM-5.4

Branch `fix/decode-speed`, beside the automatic MTP drafts and in a commit of
its own, so that a change of speed can be told apart. The submodule moves from
`5f85959` (`b13685`, 24 December) to `6ea86e8` (`b13876`, 31 December): 191
commits. The `eullm/llama.cpp` mirror holds it.

## 1. What it carries for us

- CUDA: the quantized products of a MoE prompt are pipelined (#34310), and
  its experts are grouped by a counting sort instead of a scan (#36189);
  kernels of their own for BF16, F16 and F32 weights of few rows at few
  columns (#36014, see section 3); less loop overhead in short quantized
  products (#36163); fixes for misaligned views (#36267) and for an F16
  overflow in the flash attention (#36325).
- Qwen4 and the other models with hyper-connections: faster kernels for
  prompts and for writing (#36036, #36190).
- Vulkan: a rare crash when two threads met while the matrix kernels were being set (#35902); Q8_0
  matrix-vector products on GCN (#34721), gated delta net (#35618), IQ2 and
  IQ3 types (#34121); the lookup and fill operations of the MoE cache
  (#34984). EuLLM still turns the cache on for CUDA and ROCm only.
- Sampling takes the top-k candidates straight from the logits (#32458).
- With experts in host memory, a mapped model file is no longer read ahead
  whole at the start (#35518). It matters with `--mmap`, or where the RAM does
  not hold the model; otherwise EuLLM reads the experts into memory as before.
- Models: GLM-5.4 text (`glm-loop`), DFly2, the drafter of Hy V4 Flash
  (`hy_v4_next_dfly`, not used by EuLLM), Microsoft's BitNet b1.58 2B4T.

`llama_context_params` has two new fields, both left at their defaults:
`type_act` (BF16 activations) and `moe_cache_host_size` (a tier of the MoE
cache in RAM, over experts read from the model file, #33248). The second may
serve models larger than the RAM; it is not wired to any flag here. Nothing
the crates use was removed or changed shape.

## 2. The patches

All 15 rebased with `git rebase`; nine are unchanged. Of the six regenerated,
`0003`, `0004` and `0016` differ in their context only. Merged by hand:

- `0002` (pin the host experts): upstream now issues every upload of a miss
  from one function, which asks `pinned_here()` too, or the experts pinned by
  EuLLM would be read again from the disk where direct I/O is on. A group with
  the new host tier is not pinned.
- `0008` (ClassLRU among the stale slots): upstream can empty all the slots at
  once, and the patch's own recency list is emptied with them.
- `0015` (few-row MMQ can be turned off): its context. AMD has that kernel
  now, CDNA included (#33411), and the switch covers it.

## 3. To watch: how many drafts are kept

`0015` exists because a kernel for a few columns checked MTP drafts with
numbers other than one token's, and fewer were kept. #36014 adds kernels for a
few columns too, and nothing turns them off: for weights that are not
quantized, of at most 256 rows. In a quantized Qwen3.5 or Qwen4 those are the
small gates of the delta net. They sum in F32, as the kernel they replace, so
a difference should stay within rounding. The share of drafts kept says it:
50% on the text and 72% on the code with Qwen4-35B-A3B and `--mtp 2`
(`docs/engine-guide.md`).

## 4. Checked, and not

In the cloud container (no GPU):

- `cargo test --test llama_patches` (11 of 11), `cargo test --lib` (949),
  clippy as CI runs it.
- `tools/answer_check.py` with qwen3-0.6b on the CPU build: all ten KV cache
  settings answer correctly.
- Qwen3.5-0.8B with `--mtp 2` and its projector, text and images in turn:
  the same answers and the same drafts proposed and kept as on b13685, and
  the real-model MTP test passes.
- The patched Vulkan backend builds with its Shaderc. `ggml-cuda.cu` and
  `mmq-few.cu` compile with nvcc for sm_80. Neither was run.

To do on the reference PC before merging:

- The build with `--features cuda,vulkan`, and one model of each family, a
  multimodal one among them.
- Qwen4-35B-A3B with `--mtp 2`: speed and share of drafts kept against
  156.0 and 167.9 tokens/s; then without options (`--mtp auto`).
- Qwen3.8-27B UD-Q4_K_M on the two cards, `--mtp 0`, against 36.9 tokens/s.

The Windows and macOS builds are compiled only by the release jobs.
