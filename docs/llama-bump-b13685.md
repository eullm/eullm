# llama.cpp b13685: Mistral 5 (NemoChonk), the MoE cache within the graph, Vulkan shaders at run time

Branch `fix/decode-speed`, from `main` after release 0.10.60. The llama.cpp
submodule moves from `d264076` (`b13119`, 8 December) to `5f85959`
(`b13685`, 24 December): 566 commits. The `eullm/llama.cpp` mirror holds it.

## 1. Why now

Mistral 5 does not load on 0.10.60: `unknown model architecture:
'nemochonk'`. Upstream added it after our pin: the Nano and Flash models
(#35028), their built-in MTP (#35052) and recurrent rollback (#35206).
`tools/gen-llama-archs.sh` adds six architectures: `aion`, `bienenelfe1`,
`clef2`, `cohere_asr_v2`, `nemochonk`, `quark`.

What else it carries for us:

- MoE cache: on CUDA, a step of up to 8 tokens looks its experts up and
  fills the cache within the graph, without waiting for the host at every
  layer (#34577); the CPU share within the graph (#34267); each device's
  experts bound apart (#34911); the compute buffer of a long prompt lent to
  the cache while decoding (#33473); the cache filled at load (#35301).
  See section 3.
- CUDA: BF16 matrix-vector products with one warp per short row (#34392,
  our `0006`), grouped MMVQ (#34307), few-row MMQ for MXFP4 (#34768),
  Q2_K, Q3_K, IQ2_S and IQ2_XS computed as Q8_0 by MMQ (#35103, #35144,
  #35243, #35307: converted as the kernel reads them, the VRAM a model takes
  does not change).
- Vulkan: command buffers captured and reused (#34011), fused MoE expert
  kernels (#33745), scalar Flash Attention tuned for RDNA (#34153). The
  shaders are compiled at run time (section 2).
- Correctness: the exact GELU (#35117), Unicode case splitting for the
  GPT-4o and Tekken tokenizers (#35163), a MUL_MAT_ID store past the expert
  rows on CUDA (#32159), jinja's `dictsort`, `in` and `sort` (#35099,
  #34995, #35691).

## 2. The C API, the wrapper and the build

Nothing the crates use was removed or changed shape. What changed around it:

- `common_chat` parsers are now `common_chat_dialect` classes (#35332); the
  wrapper goes through `common_chat_templates_apply` and is not touched.
- A request with tools and `tool_choice: "none"` now gets one line in the
  prompt telling the model not to call them (`prompt_hints`, on by default
  as in llama-server).
- mtmd decodes images with Wuffs instead of stb_image: jpg, png, gif, bmp,
  tga and pnm.
- `GGML_TYPE_COUNT` is 144 (`PTQ1_0` is 143): the ids are no longer
  contiguous.

**The Vulkan build.** The GLSL sources are embedded in the binary and
compiled the first time a card needs them, by Shaderc, linked in statically
(#33412, #35036, #34988). So:

- `glslc` and the SPIR-V headers are no longer needed; Vulkan's headers,
  CMake 3.22.1 and Python 3 are.
- The build downloads the sources of Shaderc v2026.4, glslang, SPIRV-Tools
  and SPIRV-Headers from codeload.github.com, pinned by SHA-256
  (`ggml/src/ggml-vulkan/cmake/shaderc/sources.json`). Licences: Apache-2.0,
  BSD, MIT. A build without network takes a checkout through
  `GGML_VULKAN_SHADERC_SOURCE_DIR`.
- The first answer on a Vulkan card waits for its shaders. They are kept in
  memory only, so it does so at every start.
- The release jobs still install glslc and the SDK. They do no harm and are
  left alone here; the Android branch of `build.rs`, which we do not build,
  still asks for glslc.

## 3. The patches

13 of the 14 rebased with `git rebase` and regenerated against `5f85959`.
`0006` is dropped: upstream's #34392 does the same, without the
`GGML_CUDA_MMVF_SHORT_ROWS` switch. `0001`, `0005`, `0010`, `0011`, `0012`
and `0014` are unchanged, `0016` in its context only. `0015` needs one more
`#include` in `ggml-cuda.cu`: it rebased without a conflict and did not
compile, which the CPU build could not show. Merged by hand:

- `0002` (pin the host experts, statistics). The lookup within the graph
  needs the experts in pinned memory, which upstream's own pin does not give
  on Linux: the pages pinned by EuLLM count for it (`pinned_here`), and are
  pinned before it is decided. `LLAMA_MOE_CACHE_STATS` takes its times in
  the copy callback, which that lookup does without, so it turns it off and
  says so on stderr: its figures are those of the lookup on the host.
- `0003` (prefetch on a second stream): the scheduler's split inputs carry
  their own copies now, and the slots are placed again from
  `ggml_backend_sched_on_realloc`.
- `0004` (prefetch from the cache's banks): the callback is told the backend
  that asks, since the banks are per device; it answers no for the banks
  lent to the compute buffer and while the latest state is on the device.
- `0008` (ClassLRU among the stale slots). Upstream's lookup within the
  graph evicts by ClassLRU alone. Where a pass over the layers fits in the
  slots that is what `0008` does too, so it is used there; where a step
  wants more experts than the slots, the lookup stays on the host with the
  pass rule, as in 0.10.60. `LLAMA_MOE_CACHE_EVICT=classlru` leaves both to
  upstream, to compare; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns the lookup within
  the graph off.
- `0017` (the Vulkan loader opened at run time): CMake links Vulkan's
  headers only, as before; the SPIR-V ones come with Shaderc.

The patched sources of `src/` also pass a syntax check with Linux's macros
undefined, after 0.10.50 came out without macOS binaries for a missing
header. It is not a build on macOS.

## 4. Checked, and not

In the cloud container (no GPU):

- `cargo test --test llama_patches` (11 of 11), `cargo test --lib` (906),
  clippy as CI runs it.
- `tools/answer_check.py` with qwen3-0.6b on the CPU build: all ten KV cache
  settings answer correctly.
- A Vulkan build with Shaderc linked in. The binary does not link libvulkan
  and starts without it. On Mesa's software driver (llvmpipe) it compiles
  its shaders at run time and answers correctly with the f16 and the q8_0 KV
  cache; the first answer took about 5 seconds longer than the second. That
  is not a measure of a real card.

- `ggml-cuda.cu`, `mmq-few.cu`, `mm.cu` and `fusion.cu` compile with nvcc
  12.0 (for sm_80, not linked and not run).

The link failed at first: mtmd needs the new `vendor-wuffs` archive, which
llama.cpp does not install; `build.rs` now links it as it does `vendor-hash`.

To do on the reference PC before merging:

- CUDA and Vulkan build (`--features cuda,vulkan`): the CUDA side of
  `0001`, `0011` and `0015`, and the lookup within the graph, are compiled
  only there and in the release jobs.
- Mistral 5 Nano (`foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF`):
  it loads and answers. Its GGUF header was compared with the loader, the
  file was not run.
- A MoE with its experts in RAM (`--moe-cache auto`): stderr says what
  `llama_moe_cache` pinned and whether the lookup is within the graph; the
  speed against 0.10.60, and against `LLAMA_MOE_CACHE_IN_GRAPH=0`.
- The RX 6700 XT on Vulkan: the wait for the first answer, and the speed of
  a dense model against 0.10.60.
- One model of each family, a multimodal one among them.

The Windows builds (Shaderc under MSVC, path lengths) and macOS are compiled
only by the release jobs.
