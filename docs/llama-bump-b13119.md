# llama.cpp b13119: Qwen4's MTP and fused QKV, Vulkan decode

Branch `fix/decode-speed`, from `main` after release 0.10.40. The llama.cpp
submodule moves from `fb8774a` (`b13001`, 4 December) to `d264076`
(`b13119`, 8 December): 118 commits. The `eullm/llama.cpp` mirror holds it.

## 1. Why now

Five days after the last bump, so the diff stays small (the rule in
`engine/CLAUDE.md`), and it carries fixes to Qwen4, which 0.10.40 added:

- `qwen4exp`: fused QKV projections (#33853); the MTP draft's hidden input
  normalized over the whole `hc*n_embd` width as vLLM and SGLang do, which
  leaves the answer unchanged and keeps more drafts (#33778); the MTP
  `eh_proj` as one matmul over all streams and tokens (#33702); control
  vectors applied (#33786); at decode with a q8_0 KV cache, attention over
  the selected cells only, so decoding no longer slows with depth (#33682).
- Correctness: argmax returning -1 on rows that are all -inf on CUDA and
  Metal (#33974); the detokenized length overflowing int32 and reading out
  of bounds (#33802); a jinja comparison that ignored its operator (#33884).
- Vulkan: each block dequantized once per row in `mul_mat_vec` (#33704),
  Flash Attention split_k and MLA (#33267), IQ4_NL integer-dot matmul
  (#31764), misaligned tensors in rope (#33234).
- CUDA: MMQ stream-k walks column tiles outermost (#32921), few-row MMQ for
  F8_E4M3 (#33584), GDN conv state and prologue fused (#33868).
- MoE cache: upstream pins the mmap'd host experts (#33612) and reads the
  misses with direct I/O when they do not fit in the page cache (#33698,
  #34038, #33966). See section 3.

No new architecture: `tools/gen-llama-archs.sh` gives the same list.

## 2. The C API and the wrapper

Two comments changed in `llama.h` and `ggml.h` (`llama_detokenize` returns
`INT32_MIN` on overflow; argmax ties are implementation-dependent). Nothing
the crate uses changed.

## 3. The patches

All 14 rebased with `git rebase` and regenerated against `d264076`. Two
conflicted and were merged by hand; `0004` and `0008` rebased cleanly on
top of the merged `0002`.

- `0002` (pin the host experts, step statistics). Upstream now pins the
  experts itself, but through `ggml_backend_register_host_buffer`, which on
  Linux does nothing unless `GGML_CUDA_REGISTER_HOST=1` (#6149), and with a
  budget of half the RAM minus 4 GiB. EuLLM's pin, through `0001`'s proc,
  stays and runs first. Upstream's direct I/O reader would have treated the
  experts pinned here as pageable: counted them in the choice of direct I/O
  and read them from the disk on a miss instead of uploading them from RAM.
  `pinned_here()` answers for both pins, and replaces upstream's
  `pins.has()` in that choice and in the two places the reader is chosen.
  On Windows upstream's registration is on by default: it finds the pages
  already registered, its `cudaHostRegister` fails and it pins nothing,
  silently.
- `0015` (few-row MMQ can be turned off): upstream added a stride check at
  the top of `ggml_cuda_should_use_mmq_few`; the switch comes first, the
  check after it.

`cargo test --test llama_patches`: 11 of 11.

## 4. Checked, and not

In the cloud container (CPU build, the patched `llama-moe-cache.cpp`
compiled in): the engine builds, `cargo test --lib` (900), clippy as CI
runs it, `tools/answer_check.py` on the build with qwen3-0.6b (all ten KV
cache settings answer correctly).

To do on the reference PC before the release, which goes out as an rc:

- CUDA and Vulkan build (`--features cuda,vulkan`): the CUDA side of
  `0001`, `0006`, `0011` and `0015` is compiled only there and in the
  release jobs.
- One model of each family loads and answers, a multimodal one and the
  DeepSeek template among them.
- Qwen4-35B-A3B with and without `--mtp`: the share of drafts kept and the
  speed against 0.10.40.
- A MoE with its experts in RAM and the MoE cache (`--moe-cache auto`):
  stderr must say what `llama_moe_cache` pinned, the line on direct I/O,
  and the speed against 0.10.40.
- The RX 6700 XT on Vulkan: the speed of a dense model against 0.10.40.
