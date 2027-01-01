# EuLLM's patches to llama.cpp

Changes EuLLM needs in llama.cpp before upstream has them. The build script
applies every `*.patch` here, in name order, to a copy of the `llama.cpp`
submodule under `OUT_DIR` and builds from that copy (`../llama_patches.rs`);
the submodule itself is never modified.

Each file is a `git diff` against the commit the submodule is pinned to, with a
description of the change above the first `diff --git` line. To make one:

```bash
cd engine/vendor/llama-cpp-rs/llama-cpp-sys-2/llama.cpp
# edit, build and test the change in place, then:
{ printf 'what the change does, and why\n\n'; git diff -- <files>; } > ../patches/NNNN-short-name.patch
git checkout -- <files>        # the submodule goes back to the pinned commit
```

A later patch may change a file an earlier one changed; it is then a diff
against the tree with the earlier patches applied.

Keep new declarations out of the headers every backend's sources include
(`ggml.h`, `ggml-backend.h`, `ggml-impl.h`): a patch that changes one rebuilds
all of them, the CUDA kernels among them, on every machine that builds it and
in every release build, where sccache finds none of them cached. `0003`
declares its one function in `ggml-backend-prefetch.h`, a header of its own,
for that reason.

When the submodule moves, `cargo test --test llama_patches` in `engine/` says
which patches still apply. Regenerate the ones that do not against the new
commit, and delete the ones upstream has taken. `0013` (the top-k MoE group mask without a
ballot on HIP) was dropped at b12632+23: upstream enables HIP's warp-sync
builtins itself and masks with the physical warp size (`docs/llama-bump-b12632.md`).
`0006` (one warp per row for short BF16 matrix-vector products) was dropped at b13685: upstream's
#34392 does the same (`docs/llama-bump-b13685.md`).

| Patch | What it does |
|---|---|
| `0001-cuda-pin-host-memory-on-request.patch` | CUDA procs to pin and unpin host memory on request (read-only registration), reporting why pinning failed |
| `0002-moe-cache-pin-host-experts-and-step-statistics.patch` | The MoE expert cache pins the experts it uploads from (`LLAMA_MOE_CACHE_PIN=0` to compare), and `LLAMA_MOE_CACHE_STATS=N` reports where a decode step goes; regenerated on b12283 over upstream's ClassLRU and CPU share (#31233, #30966); on b13119 beside upstream's own pin (#33612, off on Linux unless `GGML_CUDA_REGISTER_HOST=1`) and direct I/O reads (#33698), which leave the experts pinned here alone (`pinned_here`); on b13685 the pages pinned here also serve upstream's lookup within the graph, which `LLAMA_MOE_CACHE_STATS` turns off |
| `0003-moe-prefetch-experts-on-a-second-stream.patch` | With `llama_context_params.moe_prefetch_slots` set (EuLLM's `--moe-prefetch`), the experts in host memory of a MUL_MAT_ID of 512 tokens or more are copied into that many VRAM slots, 2 to 8, on a second stream of the GPU while the splits before it compute (phase 6 of `docs/moe-offload-plan.md`); one GPU of the CUDA backend (CUDA, or ROCm since 14-10-2026), experts in pinned host memory (a model loaded without mmap), slots only where they leave VRAM free for the compute; off unless set. A staged copy skips the copy callback of `llama-context`; since b12283 the staged copies are looked up in upstream's second pass over a split's inputs, the host weights (#30966) |
| `0004-moe-prefetch-reads-cached-experts-from-vram.patch` | The prefetch copies the experts the MoE cache holds from its banks in VRAM, on the GPU's own stream, and only the others over the bus (`llama_moe_cache::sched_lookup`, which since b12283 turns upstream's "slot `n_slots` or later" for an uncached expert into -1; `LLAMA_MOE_PREFETCH_FROM_CACHE=0` to compare); a long prompt reads about 9% faster (phase 6b) |
| `0005-penalties-by-index-on-the-whole-vocabulary.patch` | The repeat, frequency and presence penalties change the logits of the recent tokens at their own index when the candidates are the whole vocabulary in order, as `llama_sampler_sample` builds them: `penalty_last_n` lookups instead of one per token of the vocabulary (1,196 to 2 µs per token on 248,320 tokens), the same logits; any other array is scanned whole, as before |
| `0008-moe-cache-classlru-among-stale-slots.patch` | Keeps upstream's ClassLRU eviction (#31233, b12283) and adds the pass to it: the victim is ClassLRU's among the slots whose expert went unused for a whole pass over the layers; when every slot was used within the pass (a step wants more experts than the slots), the lowest decayed count among the slots used earlier in this pass. ClassLRU alone evicts slots used within the pass there, the experts the next layers want. Replayed through `bench/moe_cache_sim`: ClassLRU's hits where a step fits; 73.2% of the experts in VRAM instead of 65.9% for Qwen3-235B at 32 sequences, 46.8% instead of 28.9% for Qwen3-Coder-480B at 8, 21.8% instead of 0% at 32. Since b13685 upstream's lookup within the graph (CUDA, up to 8 tokens a step) is used where a pass of the step fits in the slots, this rule on the host where it does not. `LLAMA_MOE_CACHE_EVICT=classlru` for ClassLRU alone; the trace is upstream's (`MCT1`) since b12283. Was the pass and decaying counts on the SLRU until b12032 (`0008`, before that `0008` and `0009`) |
| `0010-meta-split-weights-copied-as-gathered-rows.patch` | With `--split-mode tensor`, a weight split along axis 0 (`attn_output`, `ffn_down`, `ffn_down_exps`: part of every row on each device) is gathered row by row into a host buffer and copied to each device in pieces of 64 MiB, instead of one 2D copy from pageable memory; on LUMI-G's MI250X tensor loads ran at 100-230 MB/s, 10-50 times slower than layer (`GGML_META_GATHER_ROWS=0` restores the 2D copy) |
| `0011-cuda-pool-keeps-vram-free-and-graphs-follow-its-flushes.patch` | The legacy CUDA/HIP pool (the only one on HIP) frees its cached buffers before a new allocation would leave less than `GGML_CUDA_POOL_KEEP_FREE_MB` of VRAM free (512 by default, 0 for the old behaviour), unless a graph is being captured; that flush drops the context's CUDA graphs, which would otherwise replay into freed memory (upstream does the same since b11925 for the flush after a failed allocation). On LUMI-G's MI250X the pool grew 1.3-2.5 GiB an hour under continuous batching until the GCD was full, then NaN logits, `hipGraphInstantiate` out of memory or memory faults |
| `0012-meta-split-loads-copy-to-every-device-at-once-while-the-next-weight-is-read.patch` | With `--split-mode tensor`, a model read into memory (the meta buffer has no async uploads) has each weight read by 16 threads at once in positioned reads of 16 MiB, into the same two buffers reused from weight to weight, the next one read while the last is copied; the meta buffer copies a weight of 16 MiB or more to each device on a thread of its own, gathering rows into buffers kept from call to call; `load_all_data` logs how long reading, copying and waiting took. On LUMI-G the reading was most of a tensor load (Qwen3-235B: 209-272 s, copying 13-53 s, against 130 s for a whole layer-split load); with 16 threads Qwen3-235B, Qwen3-Coder-480B and gpt-oss-120b load in 140, 121 and 59 s (124, 162 and 69 by layer). `LLAMA_LOAD_READ_THREADS=1`, `LLAMA_LOAD_OVERLAP=0` and `GGML_META_SET_THREADS=0` turn each part off |
| `0014-model-loader-reads-tensors-in-file-order-without-mmap.patch` | Without mmap the tensors are read sorted by file and offset, one pass through the file, instead of in the order llama.cpp creates them (before b12032) or biggest-first (#31321, b12032), and the reused staging buffer only grows, to the largest tensor. On LUMI-G's Lustre, cold (`c16-load-order`): Qwen3.8-27B Q8 on one GCD 44 s instead of 95-130, Qwen3-32B split by tensor 31 instead of 101-107, Qwen3-235B Q8_0 261 instead of 650-690, Qwen3-Coder-480B 149 instead of 183-185; Qwen3-235B Q4_K_M level |
| `0015-cuda-few-row-mmq-can-be-turned-off.patch` | llama.cpp 1.0's few-row MMQ kernel (#31533, quantized products of 2 to 24 tokens) can be turned off: by `GGML_CUDA_MMQ_FEW=0`, or by the program through the CUDA backend's proc `ggml_backend_cuda_set_mmq_few`. On the reference PC it serves several requests faster (Qwen3-14B Q4_K_M: +6% with 4 at once, +10% with 8) and checks MTP drafts with numbers other than one token's (Qwen3.5-9B, `--mtp 2`: 61% of the drafts kept instead of 68%, 4-7% slower). EuLLM turns it off where MTP drafts, unless the variable is set |
| `0016-loop-slots-follow-their-weights-across-devices.patch` | A cache slot that computes with an earlier layer's weights (the later passes of `inkling2_loop`) goes to that layer's device with its KV cache, and the layer split is made over the layers that hold weights (`llama_model::layer_weights`). By slot index the later passes took the last device's share with no weights: Inkling 2 Mini on an RTX 5070 Ti and a Radeon RX 6700 XT put 14,891 MiB of weights on the first, 469 MiB on the second, and the first card's compute buffer did not fit (24-11-2026). Every model without shared slots is placed as before |
| `0018-cuda-fill-bf16-without-compiler-rt.patch` | The value of a BF16 fill (#33024) is converted by `ggml_fp32_to_bf16`, not by a cast on the host to HIP's `__bf16`, which calls `__truncsfbf2` of compiler-rt: neither `link.exe` nor the libgcc of Ubuntu 22.04 has it, and 0.10.70 came out without its two ROCm builds for consumer Radeon cards, Linux and Windows, for that one symbol. The same bits are written |
| `0019-mtp-drafts-stop-at-the-limit-of-each-call.patch` | The MTP drafter stops at the `n_max` of the call, as `draft-simple` does, instead of running the head for the length it was made with and cutting the surplus: `--mtp auto` changes the length of the drafts while it writes, and a shorter draft costs fewer passes of the head |
| `0020-moe-cache-counts-for-the-caller.patch` | `llama_get_moe_cache_counts` gives the experts that steps of up to 8 tokens read: held by the MoE cache, copied to it, and the bytes copied, without moving the lookup to the host as `LLAMA_MOE_CACHE_STATS` does. Read around each step that drafts with `--mtp auto`, which sets the time of the copies apart, and with `EULLM_MOE_CACHE_COUNTS=1` (`bench/draft_compare.py`) |
| `0021-dflash-blocks-for-the-drafts-of-each-call.patch` | The DFlash and DFlash2 drafters decode a block for the `n_max` of the call instead of the longest one: with `--mtp auto` a step that used three drafts paid for a block of five, 1.72 ms instead of 1.52 for Qwen4-35B-A3B's on an RTX 5070 Ti |
