//! Inference engine powered by llama.cpp via llama-cpp-2 bindings.
//!
//! Supports two modes:
//!
//! - **Sequential** (`InferenceEngine`): one request at a time, simple mutex.
//!   Good for single-user CLI usage.
//! - **Continuous batching** (`BatchScheduler`): multiple concurrent requests
//!   decoded in parallel on a single context. Good for API server / RAG
//!   workloads with many parallel requests.

pub(crate) mod costs;
pub mod decision;
pub(crate) mod profile;
pub mod draft_pace;
mod draft_sure;
pub mod embedding;
pub mod measured_fit;
pub(crate) mod output;
pub(crate) mod sampling;
pub mod scheduler;
pub mod vulkan_check;

use std::num::NonZeroU32;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;

// Re-export KvCacheType for use in CLI and API.
pub use llama_cpp_2::context::params::KvCacheType;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use crate::model_tokens::{AddBos, ModelTokens};
use llama_cpp_2::model::LlamaModel;
use parking_lot::Mutex;
use tokio::sync::mpsc;

/// Whether this binary was compiled with any GPU backend at all.
pub const fn has_gpu_backend() -> bool {
    cfg!(feature = "cuda")
        || cfg!(feature = "rocm")
        || cfg!(feature = "vulkan")
        || cfg!(feature = "metal")
}

/// Initialize the one `LlamaBackend` this process will ever create, shared
/// by every model it loads — a generation model (sequential or scheduler),
/// an `EmbeddingModel`, and any later swap of either.
///
/// `LlamaBackend::init()` marks a process-wide `AtomicBool` and returns
/// `Err(BackendAlreadyInitialized)` on a second call while the first
/// instance is still alive (llama.cpp's own backend init is a one-time
/// global, not a per-model resource) — so a design where the generation
/// engine and the embedding model each created their own backend could
/// never actually have both loaded at once. That was the case until this
/// function existed: the very feature `--embedding-model` and `/api/embed`
/// exist for — a chat model and an embedder resident together — failed on
/// its first real request with exactly that error, because the chat
/// model's backend was still alive when the embedder tried to init a
/// second one. Call this once, at process startup, before loading anything,
/// and hand the same `Arc` to every loader instead.
///
/// Also hands llama.cpp's own log lines to tracing, once, here: the
/// bindings ask tracing's filter about each line before formatting it, so
/// [`log_filter`] decides which of them are written.
pub fn init_shared_backend()
-> Result<std::sync::Arc<LlamaBackend>, Box<dyn std::error::Error + Send + Sync>> {
    tracing::info!("Initializing llama.cpp backend...");
    let backend = LlamaBackend::init()?;
    if llama_log_wanted(crate::settings::var("RUST_LOG").as_deref()) {
        tracing::info!("llama.cpp's log goes to the log (RUST_LOG names llama-cpp-2)");
    }
    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
    Ok(std::sync::Arc::new(backend))
}

/// Whether `RUST_LOG` names llama.cpp's tracing target, `llama-cpp-2`
/// (`RUST_LOG=eullm=info,llama-cpp-2=info`), and so chooses itself which of
/// llama.cpp's lines are written. Its lines say why llama.cpp refuses a
/// load, which the engine reports only as "null result": on LUMI every
/// `--split-mode row` load failed that way (c03, 15-10-2026).
fn llama_log_wanted(rust_log: Option<&str>) -> bool {
    rust_log.is_some_and(|filter| filter.contains("llama-cpp-2"))
}

/// The log filter for `RUST_LOG`: `eullm=info` when it is unset, and
/// llama.cpp's errors in every case, unless `RUST_LOG` names llama.cpp's
/// target itself. llama.cpp says what went wrong in error lines before it
/// aborts (`ROCm error: <what>`, then the device and the function): those
/// lines were dropped with the rest of its log, and the soaks that crashed
/// on LUMI (c01, 16-18-10-2026) left only `ggml-cuda.cu:109: ROCm error`,
/// the line `abort` prints itself. Its other lines stay out: a load writes
/// hundreds of them.
pub fn log_filter(rust_log: Option<&str>) -> String {
    match rust_log.map(str::trim) {
        None | Some("") => "eullm=info,llama-cpp-2=error".to_string(),
        Some(filter) if llama_log_wanted(Some(filter)) => filter.to_string(),
        Some(filter) => format!("{filter},llama-cpp-2=error"),
    }
}

/// The one backend every test in this binary shares, for the reason
/// [`init_shared_backend`] gives: a second `init()` fails while the first
/// backend is alive, and a backend a test dropped can still be held by a
/// model thread that has not exited yet. One per module was not enough once
/// tests of several modules ran in one process (`--ignored real_model_`).
#[cfg(test)]
pub(crate) fn test_backend() -> std::sync::Arc<LlamaBackend> {
    static BACKEND: std::sync::OnceLock<std::sync::Arc<LlamaBackend>> = std::sync::OnceLock::new();
    BACKEND
        .get_or_init(|| init_shared_backend().expect("llama backend init"))
        .clone()
}

/// Report the binary's GPU capability and return the layer count that may
/// actually be handed to llama.cpp.
///
/// **This return value is not advisory.** A binary compiled without any GPU
/// backend must ask for zero offloaded layers, and until v0.6.39 it did not:
/// it printed "All inference will run on CPU" and then passed
/// `n_gpu_layers = 1000`. On Linux and Windows that was harmless, because
/// without a GPU feature there is no backend for llama.cpp to offload *to*.
/// On macOS it was not harmless — ggml compiles the Metal backend by default
/// on every Apple target, independent of our cargo features, so llama.cpp
/// dutifully offloaded all 29 layers onto whatever Metal device it found.
///
/// Confirmed in the field on two Intel Macs in issue #140, on a build we had
/// been describing as CPU-only since v0.6.30: a Mac mini offloading to an
/// Intel UHD 630 and a MacBook Pro offloading to an AMD Radeon Pro 560X.
/// Metal on non-Apple GPUs is a documented source of wrong results upstream
/// (ggml-org/llama.cpp#19563, #4004), and that machine produced NaN logits on
/// every single request. The build-side half of the fix is in
/// `llama-cpp-sys-2`'s build.rs, which now honours the `metal` feature
/// instead of always enabling the backend on Apple; this half makes the
/// runtime request match what the binary claims to support, on every platform
/// and regardless of how it was built.
#[must_use]
pub fn check_gpu_support(gpu_layers: i32) -> i32 {
    let has_gpu = has_gpu_backend();

    if gpu_layers != 0 && !has_gpu {
        // Offload-all (-1) is the default, not something the user asked
        // for: every run of a CPU build lands here. It used to print the
        // box below each time, telling people who downloaded a binary to
        // rebuild it with cargo — the first thing a Windows user saw on a
        // plain `eullm run`. A CPU build running on the CPU is the expected
        // case; say so in one line, and where the GPU builds are.
        if gpu_layers < 0 {
            tracing::info!(
                "CPU build: inference runs on the CPU. GPU builds (NVIDIA, AMD, Apple) are on \
                 https://github.com/eullm/eullm/releases; on Windows, `eullm-cuda` or \
                 `$env:EULLM_VARIANT='cuda'` with install.ps1."
            );
            return 0;
        }
        eprintln!();
        eprintln!("╔══════════════════════════════════════════════════════════════╗");
        eprintln!("║  WARNING: --gpu-layers asked for the GPU, but this is a      ║");
        eprintln!("║  CPU build. All inference will run on the CPU.               ║");
        eprintln!("║                                                              ║");
        eprintln!("║  Download a GPU build (NVIDIA, AMD, Apple) from              ║");
        eprintln!("║    https://github.com/eullm/eullm/releases                   ║");
        eprintln!("║  or, from source:                                            ║");
        eprintln!("║    cargo build --release --features cuda|rocm|vulkan|metal   ║");
        eprintln!("╚══════════════════════════════════════════════════════════════╝");
        eprintln!();
        tracing::warn!(
            "No GPU backend compiled: requested gpu_layers={gpu_layers}, forcing 0. \
             Use a GPU build from the releases page, or rebuild with --features cuda/rocm/vulkan/metal."
        );
        return 0;
    }

    if has_gpu {
        tracing::info!("GPU backend: {}", backend_label());
    }

    gpu_layers
}

/// Summary of the CPU SIMD features this binary was actually compiled
/// with (AVX, AVX2, FMA, NEON, etc.), via llama.cpp's own
/// `llama_print_system_info()`. A pure report of compile-time flags baked
/// into this binary — it does not probe the running CPU's own
/// capabilities, and does not require the backend or a model to be
/// loaded first.
///
/// Printed once at startup (unconditionally, not gated behind
/// `RUST_LOG=debug`) so a bug report never has to guess what instruction
/// set a binary actually contains. Before this existed, confirming
/// whether a release binary really had AVX2 compiled in required
/// downloading and disassembling it by hand — see
/// docs/x86-64-baseline.md for the investigation that hit exactly that
/// wall.
/// The GPU backend this binary was built with, as `eullm -V` names it.
pub const fn backend_label() -> &'static str {
    if cfg!(all(feature = "cuda", feature = "vulkan")) {
        "CUDA+Vulkan"
    } else if cfg!(all(feature = "rocm", feature = "vulkan")) {
        "ROCm+Vulkan"
    } else if cfg!(feature = "cuda") {
        "CUDA"
    } else if cfg!(feature = "rocm") {
        "ROCm"
    } else if cfg!(feature = "vulkan") {
        "Vulkan"
    } else if cfg!(feature = "metal") {
        "Metal"
    } else {
        "CPU"
    }
}

pub fn cpu_features_summary() -> String {
    let ptr = unsafe { llama_cpp_sys_2::llama_print_system_info() };
    if ptr.is_null() {
        return "unknown (llama_print_system_info returned null)".to_string();
    }
    unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Vision encoders use NON-causal attention, which requires the entire image
/// to land in a single micro-batch: `n_ubatch >= image_tokens`. Sized to the
/// image token budget (`EULLM_IMAGE_MAX_TOKENS`) so a higher budget genuinely
/// raises resolution instead of hard-aborting (GGML_ASSERT "non-causal
/// attention requires n_ubatch >= n_tokens"). Deliberately NOT derived from
/// `config.n_batch` (the text prefill batch, 2048 by default): that batch size
/// has nothing to do with how many tokens one image encodes to (Gemma 4's clip
/// output is ~256-300 tokens per slice — verified against a real load's
/// `n_tokens_batch` log line), and reserving a compute buffer sized for a
/// 2048-token micro-batch by default squeezed the KV cache — and so n_ctx —
/// far more than any single image actually required. 512 is the floor,
/// comfortably above a typical single-slice image. Shared between
/// `generate_multimodal`'s real context and `probe_and_shrink_context`'s
/// probe, which must agree — a probe built from a smaller batch than the
/// request that follows it proves nothing.
/// The largest single media chunk this build will allocate a batch for.
///
/// A vision encoder needs its whole image in one micro-batch, so this bounds
/// the compute buffer a single request can ask for. 8192 is far above any
/// image a current projector produces (a 1584x1584 photo through Gemma 4 is
/// 1089) and well below a figure that would fail to allocate on a small card.
pub(crate) const MAX_MEDIA_TOKENS_PER_CHUNK: u32 = 8192;

/// The batch a request needs, given the largest media chunk it carries.
///
/// `Err` when that chunk is past [`MAX_MEDIA_TOKENS_PER_CHUNK`] — the caller
/// turns it into a message rather than allocating a compute buffer that will
/// not fit anywhere.
///
/// Pure and separate from the request path on purpose: getting this wrong
/// aborts the process, which is not a failure mode a test can catch after the
/// fact.
fn required_media_batch(max_media_tokens: u32, floor: u32) -> Result<u32, u32> {
    if max_media_tokens > MAX_MEDIA_TOKENS_PER_CHUNK {
        return Err(max_media_tokens);
    }
    Ok(floor.max(max_media_tokens))
}

pub(crate) fn multimodal_batch_size() -> u32 {
    let img_budget = crate::settings::var("EULLM_IMAGE_MAX_TOKENS")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    img_budget.max(512)
}

/// What the model reads where an image used to be, once the image is no
/// longer in the prompt: dropped to make room in a long conversation (see
/// [`media_to_drop`]), or unreadable by the model now loaded.
///
/// Each of its three parts is load-bearing. Something was attached, so the
/// user's "what is this?" beside it still reads as a question about a
/// picture. It cannot be viewed now, so the model does not describe it
/// afresh from nothing — the failure this replaced was a follow-up turn sent
/// without the photo, and a model that answered about the photo anyway. What
/// was said about it remains, so an earlier description can still be used.
///
/// The web UI drops attachments of its own before sending a request that
/// would outgrow the body limit, and writes this same sentence when it does.
pub const DROPPED_IMAGE_NOTE: &str = "[An image was attached here. It is no longer part of \
     this conversation, so it cannot be viewed; only what was said about it remains.]";

/// [`DROPPED_IMAGE_NOTE`] for an audio clip.
pub const DROPPED_AUDIO_NOTE: &str = "[An audio clip was attached here. It is no longer part \
     of this conversation, so it cannot be heard; only what was said about it remains.]";

/// The note that stands in for an attachment no longer in the prompt.
pub fn dropped_media_note(is_audio: bool) -> &'static str {
    if is_audio {
        DROPPED_AUDIO_NOTE
    } else {
        DROPPED_IMAGE_NOTE
    }
}

/// Whether attachment bytes look like audio rather than an image, by the
/// magic numbers of the containers mtmd decodes audio from (miniaudio: RIFF
/// for wav, ID3 or a bare frame sync for mp3, fLaC). A heuristic: mtmd is the
/// authority once it has decoded the bytes, and this is for the decisions
/// made before that, or without a projector at all.
pub fn media_looks_like_audio(bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF")
        || bytes.starts_with(b"ID3")
        || bytes.starts_with(b"fLaC")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)
}

/// Room held back for the reply when deciding whether older attachments must
/// give way: what the client asked for, capped at a quarter of the context.
///
/// A target, not a limit — the limit is the context itself, checked once it
/// is built. Without a target, attachments would stay until the prompt alone
/// filled the context and the reply got whatever was left over: a thinking
/// model handed forty tokens stops inside its own reasoning.
#[cfg(feature = "multimodal")]
pub(crate) fn reply_reserve(max_tokens: u32, ctx: u32) -> u32 {
    max_tokens.min(ctx / 4)
}

/// How many of the oldest attachments must give way for a prompt of `total`
/// tokens to come within `budget`, when attachment `i` (oldest first) costs
/// `costs[i]` tokens and the note that replaces it costs `note`.
///
/// Oldest first and without gaps, the way a conversation forgets. The newest
/// `pinned` never go — the current turn is asking about them — so the result
/// can fall short of the budget, and the caller's check against the context
/// is what refuses a prompt that still does not fit.
#[cfg(feature = "multimodal")]
fn media_to_drop(
    total: usize,
    costs: &[usize],
    note: usize,
    budget: usize,
    pinned: usize,
) -> usize {
    let droppable = costs.len().saturating_sub(pinned);
    let mut total = total;
    let mut dropped = 0;
    while total > budget && dropped < droppable {
        total = (total + note).saturating_sub(costs[dropped]);
        dropped += 1;
    }
    dropped
}

/// What each attachment costs in `chunks`, for the attachments whose ids run
/// from `first` to `first + n - 1` (the id is the attachment's index, set when
/// its bitmap is decoded). mtmd copies a bitmap's id onto every chunk it makes
/// from it, so an image a projector tiles, or audio split into windows, is
/// counted whole. The few text tokens that frame each one (`<|vision_start|>`
/// and the like) are not attributed: the figure is an estimate, and the
/// caller re-tokenizes to check it.
#[cfg(feature = "multimodal")]
fn media_token_costs(
    chunks: &llama_cpp_2::mtmd::MtmdInputChunks,
    first: usize,
    n: usize,
) -> Vec<usize> {
    use llama_cpp_2::mtmd::MtmdInputChunkType;
    let mut costs = vec![0; n];
    for chunk in (0..chunks.len()).filter_map(|i| chunks.get(i)) {
        if matches!(chunk.chunk_type(), MtmdInputChunkType::Text) {
            continue;
        }
        let slot = chunk
            .id()
            .and_then(|id| id.parse::<usize>().ok())
            .and_then(|index| index.checked_sub(first))
            .and_then(|offset| costs.get_mut(offset));
        if let Some(cost) = slot {
            *cost += chunk.n_tokens();
        }
    }
    costs
}

/// GPU memory as `(free, total)` bytes, summed across every GPU-type backend
/// device (`ggml_backend_dev_memory`) — skips CPU and accelerator devices,
/// which aren't the resource a context's compute buffer and KV cache
/// actually compete for. Used by `probe_and_shrink_context` to require some
/// headroom left over, not just a successful allocation, and to say how far
/// short it fell when there is none.
///
/// Returns `None` when there is no GPU device at all (a CPU-only run has no
/// VRAM margin to check) rather than bogus figures.
fn gpu_memory(first_gpu_only: bool) -> Option<(u64, u64)> {
    // Each discrete card once, as llama.cpp loads on it (`fit::gpu_devices`);
    // the first alone where the load is on it alone.
    let mut gpus = crate::fit::device_vram();
    if first_gpu_only {
        gpus.truncate(1);
    }
    if !gpus.is_empty() {
        let (free, total) = gpus
            .iter()
            .fold((0u64, 0u64), |(f, t), (free, total)| (f + free, t + total));
        return (total > 0).then_some((free, total));
    }
    // Only integrated GPUs: llama.cpp uses those when there is nothing else.
    let (mut free_sum, mut total_sum) = (0u64, 0u64);
    let device_count = unsafe { llama_cpp_sys_2::ggml_backend_dev_count() };
    for i in 0..device_count {
        let device = unsafe { llama_cpp_sys_2::ggml_backend_dev_get(i) };
        if device.is_null() {
            continue;
        }
        let device_type = unsafe { llama_cpp_sys_2::ggml_backend_dev_type(device) };
        if device_type != llama_cpp_sys_2::GGML_BACKEND_DEVICE_TYPE_IGPU {
            continue;
        }
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { llama_cpp_sys_2::ggml_backend_dev_memory(device, &raw mut free, &raw mut total) };
        free_sum += free as u64;
        total_sum += total as u64;
    }
    (total_sum > 0).then_some((free_sum, total_sum))
}

/// Turns llama.cpp 1.0's few-row MMQ kernel off for the process, where MTP
/// drafts, unless `GGML_CUDA_MMQ_FEW` is set (patch 0015). The kernel serves
/// products of 2 to 24 tokens: several requests at once, where it is faster
/// (Qwen3-14B Q4_K_M on an RTX 5070 Ti: +6% with four, +10% with eight), and
/// the check of an MTP step's drafts, where its numbers are not one token's:
/// Qwen3.5-9B with `--mtp 2` kept 61% of its drafts instead of 68% and wrote
/// 4-7% slower. MTP drafts with one request at a time, so off there it costs
/// nothing. Returns whether the switch was found: a build without CUDA, or a
/// llama.cpp without the patch, has none, and nothing changes.
pub(crate) fn few_row_mmq_off_for_mtp() -> bool {
    if std::env::var_os("GGML_CUDA_MMQ_FEW").is_some() {
        return false;
    }
    let reg = unsafe { llama_cpp_sys_2::ggml_backend_reg_by_name(c"CUDA".as_ptr()) };
    if reg.is_null() {
        return false;
    }
    let proc = unsafe {
        llama_cpp_sys_2::ggml_backend_reg_get_proc_address(
            reg,
            c"ggml_backend_cuda_set_mmq_few".as_ptr(),
        )
    };
    if proc.is_null() {
        return false;
    }
    // SAFETY: patch 0015 registers this name for `void ggml_cuda_set_mmq_few(bool)`.
    let set: unsafe extern "C" fn(bool) = unsafe { std::mem::transmute(proc) };
    unsafe { set(false) };
    true
}

/// What `grow_moe_cache` leaves free beyond the cache, in bytes: the room the
/// prefetch's slots (`keep_bytes`) ask for with their compute need and a
/// margin, never less than the `--vram-reserve` the whole load keeps free,
/// which is all that is kept when there are no slots.
fn grow_kept_bytes(keep_bytes: u64, vram_reserve: u64) -> u64 {
    // What llama.cpp's prefetch asks to be free when it makes its slots at the
    // first long prompt, beside the slots: "4 slots of 256.2 MiB and 792 MiB
    // left for the compute need 1817 MiB of free VRAM" (patch 0003). With the
    // slots in place that much is all that is left, and it is enough.
    const PREFETCH_COMPUTE_HEADROOM: u64 = 800 << 20;
    // Left free beyond that for what the first request makes.
    const MARGIN: u64 = 256 << 20;
    if keep_bytes > 0 {
        (keep_bytes + PREFETCH_COMPUTE_HEADROOM + MARGIN).max(vram_reserve + MARGIN)
    } else {
        vram_reserve + MARGIN
    }
}

/// The largest size, a whole number of `step`s from `min` up to below
/// `failed`, for which `fits` holds, by bisection; `None` when not even the
/// smallest does. `fits` is taken to hold for every size below one it holds
/// for, as a context with a smaller cache does.
fn largest_fitting(min: u64, failed: u64, step: u64, fits: impl Fn(u64) -> bool) -> Option<u64> {
    if step == 0 {
        return None;
    }
    let (mut lo, mut hi) = (min.div_ceil(step), failed / step);
    if lo >= hi || !fits(lo * step) {
        return None;
    }
    // `lo` fits, `hi` does not.
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid * step) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo * step)
}

/// Grow the expert cache of `--moe-cache auto` into the VRAM the plan left
/// over, and return the size to load with (the planned one when there is
/// nothing to gain).
///
/// The other way too: when the context cannot be made with the planned
/// cache, the cache shrinks to the largest size with which it can, still
/// leaving what the prefetch and the first request need. The plan charges
/// the larger micro-batch's compute buffer at a rate measured on
/// Qwen3.8-Flash-Next (`fit::ubatch_reserve_bytes`, 0.75 MiB a token), and a
/// wider model asks more: GLM-5.3-Flash with 8 slots asked 2,701.75 MiB at
/// 2,048 tokens beside a 52 GiB cache on a 64 GB GCD of LUMI-G, and the load
/// failed (11-11-2026). The cache is a parameter of the context, not of the
/// model, so only the context is made again.
///
/// The plan charges the compute buffer of the larger micro-batch from a flat
/// figure measured at a long context (`fit::ubatch_reserve_bytes`), and at
/// 8,192 tokens of context the buffer takes about half of it. The context
/// this load makes shows what is really free: a probe context with the
/// planned cache gives the room, the cache takes it less what the prefetch's
/// slots and their compute need at the first long prompt (patch 0003 asks
/// for 1,817 MiB free beside 4 slots) and a margin, and a second probe
/// with the larger cache must still leave that margin. Whatever fails keeps
/// the planned size. Not tried with a size given in MiB, which is used as
/// given. `make` builds what the caller will really make with a
/// configuration, and returns it to be held while the free VRAM is read: the
/// context, and with `--mtp` the head's own beside it, which is made after
/// it and would otherwise find the VRAM gone. `None` when either fails.
pub(crate) fn grow_moe_cache<T>(
    model: &LlamaModel,
    config: &InferenceConfig,
    make: impl Fn(&InferenceConfig) -> Option<T>,
) -> u64 {
    let planned = config.moe_cache_bytes;
    let Some(grow) = config.moe_cache_grow else {
        return planned;
    };
    if planned == 0 {
        return planned;
    }
    let measure = |bytes: u64| -> Option<u64> {
        let mut probe = config.clone();
        probe.moe_cache_bytes = bytes;
        let made = make(&probe)?;
        let memory = gpu_memory(config.first_gpu_only);
        drop(made);
        memory.map(|(free, _)| free)
    };
    // Never less than the reserve the whole load is sized to leave. Without
    // prefetch slots nothing is made after this context, and that reserve
    // (plus the margin) is all that is kept.
    let kept = grow_kept_bytes(grow.keep_bytes, config.vram_reserve)
        + attention_scratch_bytes(
            config.flash_attn,
            model.n_head(),
            config.n_ubatch,
            config.context_size,
        );
    sized_moe_cache(planned, grow.max_bytes, kept, measure)
}

/// What attention without flash attention takes from llama.cpp's CUDA pool
/// as a prompt is read, outside the compute buffer the context reserves:
/// the scores of a micro-batch against the whole context, converted to f16
/// for cuBLAS (`ggml_cuda_mul_mat_batched_cublas`), `n_head` × `n_ubatch` ×
/// `n_ctx` × 2 bytes. Nothing with flash attention, which reads the scores
/// a tile at a time. With --no-flash-attn, Qwen3.8-Flash-Next at 65,536
/// tokens left 1,993 MiB free beside a 5.25 GiB expert cache, the prefetch
/// took 1 GiB of it, and a 47,714-token prompt ran CUDA out of memory
/// growing the pool (28-11-2026).
fn attention_scratch_bytes(flash_attn: bool, n_head: u32, n_ubatch: u32, n_ctx: u32) -> u64 {
    if flash_attn {
        0
    } else {
        u64::from(n_head) * u64::from(n_ubatch) * u64::from(n_ctx) * 2
    }
}

/// The size `grow_moe_cache` loads with, given `measure`, the VRAM free
/// beside a context made with a cache of so many bytes (`None`: the context
/// cannot be made). The cache grows into what is free beyond `kept`; it
/// shrinks to the largest size that leaves `kept` (less a margin) free when
/// the planned one does not, whether the context fails or is made with too
/// little left beside it.
///
/// Until 0.10.30 only a context that failed made it shrink. Without flash
/// attention a context of 65,536 tokens on Qwen3.8-Flash-Next was made with
/// the 7 GiB cache planned for flash attention and a compute buffer four
/// times the planned one (3,391 MiB), 203 MiB were left free, and the first
/// long prompt ran CUDA out of memory and aborted the server (28-11-2026).
fn sized_moe_cache(
    planned: u64,
    max_bytes: u64,
    kept: u64,
    measure: impl Fn(u64) -> Option<u64>,
) -> u64 {
    // Granularity of the cache, as in `fit::plan_moe_cache`.
    const STEP: u64 = 256 << 20;
    // Left free beyond that for what the first request makes.
    const MARGIN: u64 = 256 << 20;
    let floor = kept.saturating_sub(MARGIN);
    let gib = |bytes: u64| (bytes as f64) / f64::from(1u32 << 30);
    match measure(planned) {
        Some(free) if free >= floor => {
            let extra = free.saturating_sub(kept) / STEP * STEP;
            let target = (planned + extra).min(max_bytes / STEP * STEP);
            if target <= planned {
                return planned;
            }
            match measure(target) {
                Some(free_after) if free_after >= floor => {
                    tracing::info!(
                        "--moe-cache auto: {:.2} GiB of VRAM were left over after the plan, the \
                         cache goes from {:.2} to {:.2} GiB",
                        gib(free),
                        gib(planned),
                        gib(target),
                    );
                    target
                }
                _ => planned,
            }
        }
        measured => {
            let fits = |bytes: u64| measure(bytes).is_some_and(|free| free >= floor);
            match largest_fitting(crate::fit::MOE_CACHE_MIN_BYTES, planned, STEP, fits) {
                Some(smaller) => {
                    match measured {
                        Some(free) => tracing::warn!(
                            "--moe-cache auto: the planned {:.2} GiB cache leaves {:.2} GiB of \
                             VRAM beside the context, less than the {:.2} GiB kept free, the \
                             cache goes down to {:.2} GiB",
                            gib(planned),
                            gib(free),
                            gib(kept),
                            gib(smaller),
                        ),
                        None => tracing::warn!(
                            "--moe-cache auto: no context fits beside the planned {:.2} GiB \
                             cache, the cache goes down to {:.2} GiB",
                            gib(planned),
                            gib(smaller),
                        ),
                    }
                    smaller
                }
                // Not even the smallest: the load goes on as it would have,
                // and fails, when it does, with the context's own error.
                None => planned,
            }
        }
    }
}

/// `params` for the GPUs the text model of `config` goes to: the first alone
/// (`InferenceConfig::first_gpu_only`), or llama.cpp's choice. The MTP head's
/// own file (`--mtp-model`) loads with the same ones: left to llama.cpp it
/// went to the card with the most free memory, a Radeon RX 6700 XT on two
/// PCIe lanes beside the RTX 5070 Ti the model was on, and every draft crossed
/// between them (Qwen4-35B-A3B: 18 tokens/s, 144 with the head on the 5070 Ti).
pub(crate) fn on_the_models_gpus(
    config: &InferenceConfig,
    params: LlamaModelParams,
) -> Result<LlamaModelParams, String> {
    if !config.first_gpu_only {
        return Ok(params);
    }
    let first = crate::fit::first_gpu_registry_index()
        .ok_or_else(|| "no GPU to load on alone".to_string())?;
    params
        .with_devices(&[first])
        .map_err(|e| format!("loading on the first GPU alone: {e}"))
}

/// The parameters the scheduler loads the text model of `config` with, given
/// to `f`: `gpu_layers` (`check_gpu_support`'s) on the GPU, the MTP layers
/// where `--mtp` drafts, the file mapping, the split across GPUs and the
/// experts kept in RAM. `measured_fit` measures with the same ones, so the
/// measure and the load cannot place the model differently. `progress`
/// follows the load; a measure, which reads no weights, has none. Err: a
/// `--tensor-split` llama.cpp refuses.
pub(crate) fn with_text_model_params<R>(
    config: &InferenceConfig,
    gpu_layers: i32,
    progress: Option<&crate::load_progress::LoadProgress>,
    f: impl FnOnce(&LlamaModelParams) -> R,
) -> Result<R, String> {
    let model_params = if gpu_layers >= 0 {
        LlamaModelParams::default().with_n_gpu_layers(gpu_layers as u32)
    } else {
        LlamaModelParams::default().with_n_gpu_layers(1000)
    };
    // MTP layers are skipped at load unless asked for (`--mtp`).
    let model_params = model_params.with_load_mtp(config.mtp > 0);
    let model_params = match progress {
        Some(progress) => model_params.with_progress_callback(progress.callback()),
        None => model_params,
    };
    // `--no-mmap`: experts kept in RAM go to the backend's pinned host buffer.
    // Only when asked: llama.cpp's default load mode (auto) maps the file
    // unless a device cannot use mapped memory, and is left to decide.
    let model_params = if config.no_mmap {
        model_params.with_use_mmap(false)
    } else {
        model_params
    };
    let model_params = model_params.with_whole_tables(config.table_in_ram);
    let model_params = on_the_models_gpus(config, model_params)?;
    let mut model_params = pin!(config.gpu_split.apply(model_params)?);
    // Patterns passed to `add_cpu_buft_override` are stored as raw pointers
    // (not copied) inside `model_params`, so they must outlive `f`: kept
    // bound in this local.
    let n_cpu_moe_patterns: Vec<std::ffi::CString> = (0..config.n_cpu_moe)
        .map(|i| {
            std::ffi::CString::new(format!(r"blk\.{i}\.ffn_(up|down|gate|gate_up)_(ch|)exps"))
                .expect("pattern has no interior NUL")
        })
        .collect();
    if config.cpu_moe {
        model_params.as_mut().add_cpu_moe_override();
    } else {
        for pattern in &n_cpu_moe_patterns {
            model_params.as_mut().add_cpu_buft_override(pattern);
        }
    }
    Ok(f(&model_params))
}

/// Build context params with flash attention, n_batch, and KV cache types applied.
pub(crate) fn build_ctx_params(
    config: &InferenceConfig,
    ctx_size: NonZeroU32,
) -> LlamaContextParams {
    build_ctx_params_with_cache(config, ctx_size, config.cache_type_k, config.cache_type_v)
}

/// Build context params, allowing KV cache types to be overridden (used for
/// automatic fallback from quantized → F16 when the GPU doesn't support
/// Flash Attention with quantized V cache).
pub(crate) fn build_ctx_params_with_cache(
    config: &InferenceConfig,
    ctx_size: NonZeroU32,
    cache_type_k: KvCacheType,
    cache_type_v: KvCacheType,
) -> LlamaContextParams {
    // n_ubatch is the *physical* micro-batch the GPU actually processes in one
    // pass during prefill — distinct from n_batch, which is just the logical
    // ceiling on how many tokens can be queued. llama.cpp's own default is
    // 512, independent of n_batch (which defaults to 2048) — confirmed in
    // llama.cpp's own common_params (common/common.h). eullm used to derive
    // n_ubatch as min(n_batch, 1024), doubling llama.cpp's real default
    // compute-buffer footprint. Found on real hardware (docs/backlog-fix-e-
    // hardening.md H3-Y follow-up): on a card tight enough that a model
    // barely fits at all, that doubled n_ubatch was the difference between
    // eullm loading a context at all and OOMing at every size down to 512,
    // while stock llama-cli — same file, same layers, same card, n_ubatch at
    // its real default of 512 — loaded a context 16x larger. Matching
    // llama.cpp's literal default here, not a value we invented — and still
    // the default of `--n-ubatch`, which raises it for the one case that
    // pays: an MoE model whose experts stay in RAM. Those experts are copied
    // to the GPU once per micro-batch of a prompt, so a 32k-token prompt read
    // 512 tokens at a time copies them 64 times. Never more than n_batch
    // (llama.cpp requirement): see `text_ubatch`.
    let n_ubatch = config.text_ubatch();
    let mut params = LlamaContextParams::default()
        .with_n_ctx(Some(ctx_size))
        .with_n_batch(config.n_batch)
        .with_n_ubatch(n_ubatch)
        .with_n_threads(config.threads as i32)
        .with_n_threads_batch(config.threads as i32)
        .with_n_rs_seq(config.rs_seq)
        .with_kv_unified(config.kv_unified)
        // The sliding-window layers keep only their window, as llama-server
        // does (`swa_full = false` in common's defaults). llama.cpp's own C
        // default is the opposite, and it was ours by omission: Gemma 4 31B
        // at `-c 49152` with 8 slots asked for 38,400 MiB for its 50 window
        // layers alone, every one holding the whole context, and failed to
        // allocate on a 64 GB A100 where llama-server ran (Leonardo,
        // 19-11-2026). Kept to its window, each slot's is n_swa + n_ubatch
        // cells: about 9,600 MiB. A slot can then go back to an earlier token
        // only while its window still holds what precedes it: the scheduler
        // checks (`prefill_setup`) and keeps checkpoints of the window to go
        // back to (`StateCheckpoint`).
        .with_swa_full(false)
        .with_op_offload(config.op_offload);

    if config.moe_cache_bytes > 0 {
        params = params.with_moe_cache_size(config.moe_cache_bytes as usize);
    }
    if config.moe_prefetch_slots > 0 {
        params = params.with_moe_prefetch_slots(config.moe_prefetch_slots);
    }

    if cache_type_k != KvCacheType::F16 || cache_type_v != KvCacheType::F16 {
        params = params.with_type_k(cache_type_k).with_type_v(cache_type_v);
    }

    // The default flash_attn_type in llama.cpp is AUTO (-1), not DISABLED (0).
    // We must always set it explicitly — if we skip this when flash_attn=false,
    // the default AUTO mode stays active, which can enable FA unexpectedly.
    let fa_policy: i32 = if config.flash_attn {
        // AUTO (-1): llama.cpp tests whether the GPU supports FA for the
        // current KV cache types.  If not → disables FA and uses standard
        // attention.  ENABLED (1) would skip this check.
        -1
    } else {
        // DISABLED (0): explicitly turn off FA.
        // Note: llama.cpp requires flash_attn for quantized V cache; if V is
        // quantized and FA is disabled, context creation returns an error and
        // our fallback logic switches to F16/F16.
        0
    };
    params = params.with_flash_attention_policy(fa_policy);
    params
}

/// Sampling seed to use when the client doesn't specify one.
///
/// Ollama's real default is a fresh, effectively random seed per request
/// (-1), not a fixed value — confirmed against Ollama's own docs/source
/// (see ollama/ollama#7691). Wall-clock nanoseconds give enough variety for
/// sampling without pulling in a `rand` dependency for this. `fallback` is
/// only used in the practically-impossible case the system clock predates
/// the Unix epoch.
pub(crate) fn random_seed_fallback(fallback: u32) -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(fallback)
}

pub use scheduler::{BatchScheduler, SchedulerConfig, SchedulerHandle};

/// Configuration for the inference engine.
#[derive(Debug, Clone)]
pub struct InferenceConfig {
    /// Path to the GGUF model file.
    pub model_path: PathBuf,
    /// Number of GPU layers to offload (-1 = all).
    pub gpu_layers: i32,
    /// Total context window size (shared across batch slots in scheduler mode).
    pub context_size: u32,
    /// Number of threads for CPU inference.
    pub threads: u32,
    /// Enable flash attention (reduces memory bandwidth, faster decode).
    pub flash_attn: bool,
    /// Prompt processing batch size (how many tokens per eval during prefill).
    pub n_batch: u32,
    /// Physical micro-batch: how many of those tokens the GPU processes in
    /// one pass (`--n-ubatch`, llama.cpp's `n_ubatch`). Never more than
    /// `n_batch`; see [`InferenceConfig::text_ubatch`].
    pub n_ubatch: u32,
    /// KV cache data type for keys.  Lower precision = less VRAM.
    /// Default: F16 (maximum GPU compatibility).
    pub cache_type_k: KvCacheType,
    /// KV cache data type for values.  Lower precision = less VRAM.
    /// Default: F16 (maximum GPU compatibility).
    pub cache_type_v: KvCacheType,
    /// Optional path to a multimodal projector (mmproj) GGUF file. When
    /// present AND the `multimodal` cargo feature is enabled, the engine
    /// loads an `MtmdContext` alongside the text model so it can accept
    /// image / audio input. When `None` or the feature is off, the engine
    /// runs text-only exactly as before.
    pub mmproj_path: Option<PathBuf>,
    /// Where the projector runs, when something has decided: `Some(true)` on
    /// the GPU, `Some(false)` in system RAM. `None` keeps the rule that
    /// predates the choice — the GPU whenever the text model offloads any
    /// layer. Set by `fit::place_mmproj` when sizing is on, or by
    /// `--mmproj-offload` / `--no-mmproj-offload`, which win over it.
    pub mmproj_on_gpu: Option<bool>,
    /// Keep MoE expert tensors (`*.ffn_(up|down|gate)_exps`) on CPU RAM
    /// while everything else — attention, embeddings, shared/dense layers,
    /// and the KV cache — loads onto GPU as usual. Equivalent to llama.cpp's
    /// `--cpu-moe`. For MoE models the expert tensors are the bulk of the
    /// file but only a handful fire per token, so this trades a small
    /// compute-bandwidth cost (CPU matmul for the routed experts) for a much
    /// smaller VRAM footprint than offloading whole layers via `gpu_layers`.
    /// No effect on dense (non-MoE) models — the tensor pattern simply
    /// matches nothing.
    pub cpu_moe: bool,
    /// Keep MoE expert tensors on CPU RAM for only the first `n_cpu_moe`
    /// transformer layers (0 = disabled), leaving the rest on GPU. Finer
    /// grained than `cpu_moe`: lets a model that doesn't fully fit in VRAM
    /// offload just enough expert weight to close the gap instead of moving
    /// every expert tensor to CPU. Equivalent to llama.cpp's `--n-cpu-moe`.
    /// Mutually exclusive with `cpu_moe` (blanket override wins if both are
    /// set — checked at the CLI layer).
    pub n_cpu_moe: u32,
    /// Recurrent-state rollback window (llama.cpp's `n_rs_seq`) for hybrid/
    /// recurrent architectures (Mamba/Gated-DeltaNet-style SSM layers, e.g.
    /// Qwen3.5/3.6's hybrid attention+SSM design). `0` (default, matching
    /// `llama_context_default_params()`, strongly recommended) means
    /// KV-cache prefix reuse can never roll back that architecture's
    /// recurrent state at all — every reused-prefill attempt with
    /// `reuse_len > 0` is rejected and the scheduler falls back to a full
    /// re-prefill (see `prefill_sequence` in `inference/scheduler.rs`).
    ///
    /// This is NOT a general conversation/KV-reuse knob, despite the
    /// naming suggesting otherwise. Confirmed against upstream llama.cpp
    /// source (`tools/server/server-context.cpp`, `common/common.cpp`):
    /// the official server only ever derives `n_rs_seq` from
    /// speculative-decoding draft length (`need_n_rs_seq()`, single-digit
    /// to low-teens) and hard-zeroes it on non-speculative paths
    /// (`cparams_dft.n_rs_seq = 0`). The server's own mechanism for
    /// cross-turn prompt reuse on hybrid/recurrent architectures is a
    /// different, bounded feature — periodic full-state
    /// `server_prompt_checkpoint` snapshots (`--ctx-checkpoints`, default
    /// 32, `--checkpoint-min-step`, default 8192 tokens) with a graceful
    /// full-reprocessing fallback when no checkpoint covers the request.
    /// The scheduler does the same by itself: on these architectures it
    /// keeps each slot's recurrent state 4 tokens before the end of the
    /// prompt it reads, and a micro-batch before that, and the next turn
    /// restores it (`scheduler::StateCheckpoint`). Not by raising `rs_seq`.
    ///
    /// Setting this nonzero allows rollback up to that many positions
    /// back, but recurrent-state tensors scale by a factor of
    /// `(1 + n_rs_seq)` (confirmed in `llama-memory-recurrent.cpp`:
    /// `n_rows = mem_size * (1 + n_rs_seq)`), so even moderate values (64)
    /// have been observed to multiply resident memory by 2x+ on a 35B
    /// hybrid MoE model. The gated delta net of Qwen3.5 is spared that since
    /// llama.cpp replays the last tokens instead (`rs_replay`): on the 0.8B,
    /// 19.3 MiB at 0 and 22.1 at 3, which sizing leaves to its reserve. No effect on architectures that don't support
    /// recurrent-state rollback (`llm_arch_supports_rs_rollback` in
    /// llama.cpp) or on non-hybrid models. Kept as an experimental,
    /// off-by-default escape hatch — not a recommended path to KV reuse
    /// on hybrid/recurrent architectures today.
    pub rs_seq: u32,
    /// `--mtp`: how many tokens the model's MTP head drafts per step (0 =
    /// off). Applied only to a model loaded with MTP layers and served one
    /// request at a time; the scheduler decides, and logs why when not.
    pub mtp: u32,
    /// `--mtp auto`: `mtp` is the most a step drafts, and how many each does
    /// is measured while writing, down to none ([`draft_pace::DraftPace`]).
    pub mtp_auto: bool,
    /// `--mtp-p-min`: the MTP head stops drafting below this probability
    /// of its own (0 = always the full `mtp`).
    pub mtp_p_min: f32,
    /// `--mtp-model`: a GGUF holding the MTP head alone, for a model whose own
    /// GGUF has none (the head is then loaded from here, onto the GPU).
    pub mtp_model: Option<std::path::PathBuf>,
    /// Bytes of VRAM for a cache of the MoE experts kept in RAM (0 = none):
    /// the size `--moe-cache` comes to once the load is sized, never the
    /// flag itself (see `fit::plan_moe_cache`). Every context of this
    /// model gets it except the MTP draft context, which reads no experts
    /// of the model's.
    pub moe_cache_bytes: u64,
    /// Set when `--moe-cache auto` sized the cache: the load measures the VRAM
    /// left once the context exists and grows the cache into it
    /// (`grow_moe_cache`). `None` keeps the size as planned.
    pub moe_cache_grow: Option<crate::fit::MoeCacheGrow>,
    /// `--vram-reserve` in bytes: what the context probe requires to be
    /// free once its context exists, the same amount the load was sized to
    /// leave (`fit::DEFAULT_VRAM_RESERVE_MIB`).
    pub vram_reserve: u64,
    /// `--no-mmap`: read the model into memory instead of mapping its file.
    /// Expert tensors kept in RAM then land in the GPU backend's pinned host
    /// buffer, which llama.cpp gives weights overridden to the CPU only when
    /// the file is not mapped ("avoid using a host buffer when using mmap",
    /// `llama-model-loader.cpp`).
    pub no_mmap: bool,
    /// The model's lookup table is loaded whole rather than left in its file,
    /// where llama.cpp leaves one above 4 GiB (`fit::plan_table_in_ram`, which
    /// sets `no_mmap` with it).
    pub table_in_ram: bool,
    /// Slots of VRAM the experts in RAM of a long prompt are copied into
    /// ahead of their layer (0 = none): `--moe-prefetch` where the load keeps
    /// experts in RAM and pinned, never the flag itself (see
    /// `fit::prefetch_slots`). Like the expert cache, every context of this
    /// model gets it except the MTP draft context.
    pub moe_prefetch_slots: u32,
    /// `--load-threads`: readers that bring the model file into the page
    /// cache ahead of the load (see `crate::readahead`).
    pub load_threads: crate::readahead::LoadThreads,
    /// `--kv-unified`: one KV cache for every sequence instead of one each.
    pub kv_unified: bool,
    /// `--split-mode`, `--tensor-split`: how the model goes
    /// across several GPUs (see `crate::gpu_split`).
    pub gpu_split: crate::gpu_split::GpuSplit,
    /// Set where `--fit` kept the experts of some layers in RAM: the
    /// scheduler measures the load with llama.cpp before it loads and
    /// settles the split on what it measures (see `measured_fit`).
    pub measured_fit: Option<measured_fit::MeasuredFit>,
    /// llama.cpp's `op_offload`: a large batch's operations on weights in
    /// RAM run on the GPU, on copies of those weights in its compute buffer.
    /// On by default; off only where `measured_fit` finds that those copies
    /// are what keeps the model from fitting (see `measured_fit::run`).
    pub op_offload: bool,
    /// Load on the first GPU alone, the others left idle: a MoE model with an
    /// expert cache where another GPU is not of the CUDA backend
    /// (`fit::moe_cache_on_first_gpu_alone`).
    pub first_gpu_only: bool,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            gpu_layers: -1,
            context_size: 4096,
            threads: num_cpus(),
            flash_attn: true,
            n_batch: 2048,
            n_ubatch: DEFAULT_N_UBATCH,
            // F16 is the safest default — works on all GPU architectures.
            // Quantized types (Q8_0, Q4_0) save VRAM but may cause GPU
            // fallback to CPU on some architectures.  Users can opt in
            // with --cache-type-k / --cache-type-v after verifying with nvtop.
            cache_type_k: KvCacheType::F16,
            cache_type_v: KvCacheType::F16,
            mmproj_path: None,
            mmproj_on_gpu: None,
            cpu_moe: false,
            n_cpu_moe: 0,
            rs_seq: 0,
            mtp: 0,
            mtp_auto: false,
            mtp_p_min: 0.0,
            mtp_model: None,
            moe_cache_bytes: 0,
            moe_cache_grow: None,
            vram_reserve: crate::fit::DEFAULT_VRAM_RESERVE_BYTES,
            no_mmap: false,
            table_in_ram: false,
            moe_prefetch_slots: 0,
            load_threads: crate::readahead::LoadThreads::default(),
            kv_unified: false,
            gpu_split: crate::gpu_split::GpuSplit::default(),
            measured_fit: None,
            op_offload: true,
            first_gpu_only: false,
        }
    }
}

impl InferenceConfig {
    /// The physical micro-batch a text context is built with: `n_ubatch`,
    /// never more than `n_batch` (llama.cpp requires `n_ubatch <= n_batch`).
    /// The command line raises `--n-batch` to `--n-ubatch` already (see
    /// [`batch_for_ubatch`]); the cap is for a config built any other way.
    pub(crate) fn text_ubatch(&self) -> u32 {
        self.n_ubatch.min(self.n_batch).max(1)
    }
}

/// llama.cpp's own default physical micro-batch, and `--n-ubatch`'s.
pub const DEFAULT_N_UBATCH: u32 = 512;

/// The `--n-batch` a run uses with `--n-ubatch`: the logical batch must hold
/// the physical one, so a micro-batch larger than the batch raises the batch
/// to it. Asking for 4096-token micro-batches with the default 2048-token
/// batch would otherwise be capped at 2048 without a word — llama.cpp's own
/// `-ub` behaves that way, and it is the first thing anyone tuning it trips on.
pub fn batch_for_ubatch(n_batch: u32, n_ubatch: u32) -> u32 {
    n_batch.max(n_ubatch)
}

/// Parse a KV cache type string (e.g. "q8_0", "q4_0", "f16") into a `KvCacheType`.
pub fn parse_cache_type(s: &str) -> Result<KvCacheType, String> {
    match s.to_lowercase().as_str() {
        "f16" => Ok(KvCacheType::F16),
        "f32" => Ok(KvCacheType::F32),
        "q8_0" => Ok(KvCacheType::Q8_0),
        "q4_0" => Ok(KvCacheType::Q4_0),
        "q4_1" => Ok(KvCacheType::Q4_1),
        "q5_0" => Ok(KvCacheType::Q5_0),
        "q5_1" => Ok(KvCacheType::Q5_1),
        _ => Err(format!(
            "Unknown cache type '{s}'. Options: f16, f32, q8_0, q4_0, q4_1, q5_0, q5_1"
        )),
    }
}

/// How many threads to run inference on when the user did not say.
///
/// # Why not simply every logical CPU
///
/// That is what this used to do, via `available_parallelism()`, and it is
/// measurably wrong on two very common machines:
///
/// * **Hyperthreaded x86.** ggml's decode is SIMD- and memory-bandwidth-bound,
///   so two threads sharing one core's execution units do not do twice the
///   work — they contend. On a 6-core/12-thread i9 we were asking for 12.
/// * **Apple Silicon.** `available_parallelism()` counts efficiency cores, and
///   ggml splits a graph evenly across its threads, so every step ends up
///   waiting on the slowest one. Four performance cores plus four efficiency
///   cores run *slower* than four performance cores alone.
///
/// Measured on a 4-core machine with no SMT at all, where over-subscription is
/// the only variable: 41.9 tok/s at 4 threads, 16.9 at 8, 14.6 at 12. Asking
/// for more threads than there are cores to run them costs about 60% of
/// throughput. That is not a rounding error, and on a thermally limited laptop
/// it compounds — more AVX-heavy threads means more power, means a lower
/// sustained clock.
///
/// So this mirrors what `llama-cli` does (`common_cpu_get_num_math` →
/// `common_cpu_get_num_physical_cores`): performance physical cores, falling
/// back to all physical cores, falling back to the logical count when the
/// platform will not tell us. Matching the reference implementation is also
/// what makes a like-for-like benchmark against it meaningful.
///
/// Never more than the CPUs this process may run on, though. `/proc/cpuinfo`
/// lists the whole machine; `available_parallelism()` follows the affinity
/// mask and the cgroup quota. Under Slurm's `-c 7` on a 64-core LUMI-G node,
/// or `taskset`, or `docker --cpuset-cpus`, the physical count asked for 64
/// threads on 7 CPUs (`threads: 64` in an `eullm finetune` report,
/// 05-10-2026) — the over-subscription measured above, nine times over.
pub fn default_thread_count() -> u32 {
    thread_default(physical_core_count(), logical_core_count())
}

/// The physical cores, or `allowed` when they are unknown, and never more
/// than the `allowed` CPUs.
fn thread_default(physical: Option<u32>, allowed: u32) -> u32 {
    physical.unwrap_or(allowed).min(allowed).max(1)
}

/// Logical CPUs — the last-resort answer, and the previous default.
fn logical_core_count() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4)
}

/// Performance physical cores, or `None` when the platform cannot say.
#[cfg(target_os = "macos")]
fn physical_core_count() -> Option<u32> {
    // `hw.perflevel0.physicalcpu` is the performance-core count on Apple
    // Silicon and equals `hw.physicalcpu` on Intel Macs, so one query covers
    // both and the second is only a fallback for older kernels.
    sysctl_u32("hw.perflevel0.physicalcpu")
        .or_else(|| sysctl_u32("hw.physicalcpu"))
        .filter(|&n| n > 0)
}

#[cfg(target_os = "macos")]
fn sysctl_u32(name: &str) -> Option<u32> {
    use std::ffi::CString;
    let cname = CString::new(name).ok()?;
    let mut value: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: `cname` is a valid NUL-terminated string for the duration of the
    // call, and `value`/`len` are a correctly sized out-parameter pair.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&raw mut value).cast::<libc::c_void>(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && value > 0 {
        Some(value as u32)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn physical_core_count() -> Option<u32> {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    parse_physical_cores(&cpuinfo)
}

/// Count distinct `(physical id, core id)` pairs in `/proc/cpuinfo`.
///
/// Split out from the file read so the parsing is testable against real
/// `/proc/cpuinfo` shapes without needing the matching hardware.
#[cfg(target_os = "linux")]
fn parse_physical_cores(cpuinfo: &str) -> Option<u32> {
    use std::collections::HashSet;
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let (mut pkg, mut core) = (None, None);
    for line in cpuinfo.lines() {
        let Some((key, value)) = line.split_once(':') else {
            // A blank line ends one processor block. Record whatever it had.
            if line.trim().is_empty()
                && let (Some(p), Some(c)) = (pkg.take(), core.take())
            {
                seen.insert((p, c));
            }
            continue;
        };
        match key.trim() {
            "physical id" => pkg = Some(value.trim().to_string()),
            "core id" => core = Some(value.trim().to_string()),
            _ => {}
        }
    }
    // The last block may not be followed by a blank line.
    if let (Some(p), Some(c)) = (pkg, core) {
        seen.insert((p, c));
    }
    // Kernels on some architectures omit these fields entirely (notably ARM),
    // in which case we learned nothing and should say so rather than answer 0.
    (!seen.is_empty()).then_some(seen.len() as u32)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn physical_core_count() -> Option<u32> {
    None
}

/// Whether the token just sampled came out of a numerically broken
/// distribution — the always-on O(1) guard.
///
/// The sequential engine needs the same protection as the scheduler: without
/// it, `--batch-size 0` still streams garbage. See
/// `scheduler::sampled_token_is_corrupt` for the full reasoning and the case
/// that motivated it.
pub(crate) fn sampled_token_is_corrupt(
    ctx: &llama_cpp_2::context::LlamaContext,
    token: llama_cpp_2::token::LlamaToken,
) -> bool {
    // These call sites all sample with the `-1` sentinel, which is not a member
    // of the initialized-logits set, so `get_logits()` is the right accessor.
    ctx.get_logits()
        .get(token.0 as usize)
        .is_some_and(|v| v.is_nan() || v.is_infinite())
}

/// The message handed to the caller when the guard fires. Identical wording in
/// both engines so an operator searching for it finds one thing.
pub(crate) fn corrupt_logits_message() -> String {
    "the model produced a numerically invalid result (NaN/Inf logits) and \
     generation was stopped — this is a compute failure, not a bad prompt. \
     Try --no-flash-attn, and --rust-debug for the full diagnostic."
        .to_string()
}

/// Whether a KV cache type is a four-bit quantization.
///
/// Split out because keys and values are not equally tolerant of it. A 4-bit
/// *value* cache is a reasonable trade at long context; a 4-bit *key* cache is
/// not, and llama.cpp's own guidance tops out at q8_0 for keys. Confirmed the
/// hard way in issue #140: `--cache-type-k q4_0 --cache-type-v q4_0` produced
/// word salad on Metal, on x86 CPU and on ARM CPU alike, while the same builds
/// on the same machines were coherent with q8_0 keys.
pub fn is_four_bit(t: KvCacheType) -> bool {
    matches!(t, KvCacheType::Q4_0 | KvCacheType::Q4_1)
}

/// A key cache that produces garbage output is raised to q8_0, and the log
/// says so: four-bit keys, q4_0 and q4_1, with flash attention or without.
///
/// # What was actually measured
///
/// Bisected on x86 CPU with qwen3-0.6b at temperature 0, one variable at a
/// time. `--cache-type-k q4_0` with flash attention on turns "The capital of
/// France is Paris" into word salad, occasionally in the wrong script. It
/// reproduces identically with the batching scheduler and with the sequential
/// engine, so it is not a scheduler problem, and `--cache-type-v q4_0` with
/// f16 keys is fine, so it is the *key* cache specifically. External testing on
/// issue #140 saw the same thing on Metal and on ARM CPU, which rules out one
/// backend's kernels.
///
/// Without flash attention q4_0 keys are just as broken. This function used
/// to leave them alone there, on a measurement that had not tested them: with
/// `--cache-type-v q4_0` as well, llama.cpp refused the context and the
/// engine retried at f16/f16, so "q4_0 keys without flash attention" ran f16
/// keys. Once 0.9.50 set the value cache to f16 before loading
/// ([`correct_kv_cache_v_for_no_flash_attn`]), the q4_0 keys were really
/// used, and every machine of the tester on issue #140 answered gibberish
/// that ran to the token limit, several times slower (reported on
/// github.com, 24-11-2026). Measured again on 25-11-2026 with the 0.10.0 CPU
/// binary, qwen3-0.6b, temperature 0, no flash attention: q4_0 keys garbage;
/// q4_1, q5_0, q5_1 and q8_0 keys coherent (q4_1 visibly worse than f16).
/// With flash attention, q4_1 keys stay raised as before.
///
/// q4_1 keys without flash attention were kept on that measurement, one
/// answer each. The same tester then asked qwen3-0.6b the capital of France
/// 5,390 times with 0.10.10, every key and value type, flash attention on and
/// off, temperature 0.0 to 1.0, five times each: the 22 answers that never
/// ended and ran to the token limit all had q4_1 keys without flash
/// attention, 22 of those 385 runs, one in 18 (reported on github.com,
/// 28-11-2026). Since 0.10.30 they are raised as well: q5_0 is the smallest
/// key cache that has held.
///
/// So this is not the gradual quality loss that quantizing a cache normally
/// buys you: those paths produce nonsense rather than refusing.
///
/// # Why correct rather than warn
///
/// A warning still leaves the process generating garbage, and the person who
/// most needs the warning is the one running headless with the output going
/// into a pipeline. Raising K to q8_0 keeps flash attention, and its
/// throughput, while still saving most of the memory the operator was after.
///
/// Returns `(effective_k, corrected)`.
pub fn correct_kv_cache_k(cache_type_k: KvCacheType) -> (KvCacheType, bool) {
    if is_four_bit(cache_type_k) {
        (KvCacheType::Q8_0, true)
    } else {
        (cache_type_k, false)
    }
}

/// A quantized value cache needs flash attention: llama.cpp refuses to build
/// the context without it ("quantized V cache requires flash_attn to be
/// enabled"). The scheduler then retried at F16/F16, so the key cache lost
/// the quantization it could have kept, an ERROR line came first in the
/// log, and the startup summary still showed the types asked for (a Jetson
/// run with `--cache-type-k q4_0 --cache-type-v q4_0 --no-flash-attn`,
/// reported on github.com, 22-11-2026). With flash attention off, the value
/// cache is set to f16 before loading, and the key cache stays as asked:
/// llama.cpp takes a quantized key without flash attention (except the
/// four-bit ones, which [`correct_kv_cache_k`] raises to q8_0).
///
/// Returns `(effective_v, corrected)`.
pub fn correct_kv_cache_v_for_no_flash_attn(
    cache_type_v: KvCacheType,
    flash_attn: bool,
) -> (KvCacheType, bool) {
    let unquantized = matches!(
        cache_type_v,
        KvCacheType::F16 | KvCacheType::F32 | KvCacheType::BF16 | KvCacheType::Unknown(_)
    );
    if !flash_attn && !unquantized {
        (KvCacheType::F16, true)
    } else {
        (cache_type_v, false)
    }
}

/// Print the explanation for a correction made by
/// [`correct_kv_cache_v_for_no_flash_attn`].
pub fn report_no_flash_attn_kv_correction(requested_v: KvCacheType) {
    eprintln!(
        "[EULLM] --cache-type-v {} needs flash attention, which --no-flash-attn turns off: \
         the value cache is f16.",
        cache_type_name(requested_v)
    );
}

/// Print the explanation for a correction made by [`correct_kv_cache_k`].
pub fn report_kv_cache_k_correction(requested_k: KvCacheType, flash_attn: bool) {
    let name = cache_type_name(requested_k);
    if flash_attn {
        eprintln!(
            "[EULLM] --cache-type-k {name} with flash attention produces incoherent output \
             (measured on CPU and Metal): the key cache is raised to q8_0."
        );
    } else {
        eprintln!(
            "[EULLM] --cache-type-k {name} produces incoherent output, with or without flash \
             attention: the key cache is raised to q8_0. For keys smaller than q8_0, q5_0 and \
             q5_1 work."
        );
    }
}

/// The CLI spelling of a cache type — the inverse of [`parse_cache_type`].
///
/// Used instead of `{:?}` wherever the value appears in a message a user might
/// copy back onto a command line: `Q4_0` is not something the parser accepts
/// without lowercasing, and suggesting text that does not work as typed is a
/// small, avoidable insult.
pub fn cache_type_name(t: KvCacheType) -> &'static str {
    match t {
        KvCacheType::F16 => "f16",
        KvCacheType::F32 => "f32",
        KvCacheType::Q8_0 => "q8_0",
        KvCacheType::Q4_0 => "q4_0",
        KvCacheType::Q4_1 => "q4_1",
        KvCacheType::Q5_0 => "q5_0",
        KvCacheType::Q5_1 => "q5_1",
        other => {
            debug_assert!(false, "unhandled KV cache type {other:?}");
            "f16"
        }
    }
}

/// Approximate bytes per element for a KV cache type. Quantized types use the
/// GGUF block byte ratio (e.g. Q4_0 packs 32 elements into 18 bytes, so 0.5625
/// B/elem). Used by both the runtime KV-memory estimate and the `--fit` sizer.
pub fn cache_type_bytes_per_elem(ct: &KvCacheType) -> f64 {
    match ct {
        KvCacheType::F16 => 2.0,
        KvCacheType::F32 => 4.0,
        KvCacheType::Q8_0 => 34.0 / 32.0,
        KvCacheType::Q4_0 => 18.0 / 32.0,
        KvCacheType::Q4_1 => 20.0 / 32.0,
        KvCacheType::Q5_0 => 22.0 / 32.0,
        KvCacheType::Q5_1 => 24.0 / 32.0,
        _ => 2.0, // default to F16
    }
}

/// Human-readable name for a KV cache type.
pub fn cache_type_display(ct: &KvCacheType) -> String {
    match ct {
        KvCacheType::F16 => "F16".to_string(),
        KvCacheType::F32 => "F32".to_string(),
        KvCacheType::Q8_0 => "Q8_0".to_string(),
        KvCacheType::Q4_0 => "Q4_0".to_string(),
        KvCacheType::Q4_1 => "Q4_1".to_string(),
        KvCacheType::Q5_0 => "Q5_0".to_string(),
        KvCacheType::Q5_1 => "Q5_1".to_string(),
        KvCacheType::Unknown(id) => format!("Unknown({id})"),
        _ => format!("{ct:?}"),
    }
}

/// Format-template artifacts that some models hallucinate as plain text
/// (Gemma 4 12B has been observed to emit GPT-OSS-style harmony markers like
/// `<|channel>thought<channel|>` at the start of replies and stray
/// `<image|>`/`<audio|>` mid-sentence). These are NOT tokens in the model
/// vocabulary — they're generated as literal characters — so the safest fix is
/// to drop them from the streamed output without ending the generation.
///
/// Filter sequences differ from stop sequences: a stop terminates the response,
/// a filter is silently elided. Both share the same hold-back buffer in
/// `process_piece` so a marker split across token boundaries still gets caught.
///
/// Order matters: longer "combined" patterns (`<|channel>thought<channel|>`)
/// are listed BEFORE the single delimiters so they match as one unit, leaving
/// no orphan word ("thought") in the output. If the model spits a Harmony
/// variant not in the combined list (e.g. `<|channel>foo<channel|>`), the
/// single delimiters still strip the visible noise; only the word in between
/// is left dangling. Add new combined patterns when new variants surface.
pub const DEFAULT_HARMONY_FILTERS: &[&str] = &[
    // Combined patterns — match the whole Harmony channel block as one piece,
    // including the role word in the middle. Observed values in the wild:
    // `thought` (Gemma 4 12B reasoning preamble), `analysis` and `final` are
    // the canonical GPT-OSS Harmony channels. These match only EMPTY blocks
    // (no content between the role and the closing tag); blocks with content
    // pass through to the client so the UI can render them as a Reasoning
    // section — see `app.js` for the matching Gemma `<|channel>thought…` pass.
    "<|channel>thought<channel|>",
    "<|channel>analysis<channel|>",
    "<|channel>final<channel|>",
    // Same blocks with a newline after the role word. Gemma 4 12B emits
    // exactly this, observed on a real request: `<|channel>thought\n<channel|>`
    // immediately followed by the answer. Because filtering is literal
    // substring matching, the no-newline forms above do not cover it, and the
    // scaffolding reached the user. Found by running the multimodal path for
    // the first time rather than by reading the code.
    "<|channel>thought\n<channel|>",
    "<|channel>analysis\n<channel|>",
    "<|channel>final\n<channel|>",
    "<|message|>",
    // Stray non-channel markers — for mid-sentence leakage we have no UX for.
    // Note: we deliberately do NOT scrub bare `<|channel>` / `<channel|>` as
    // substrings any more. Doing so used to leave `thought\n[reasoning]` as
    // naked text whenever Gemma 4 emitted a non-empty thought block.
    "<|image>",
    "<image|>",
    "<|audio>",
    "<audio|>",
];

/// The filter list for one request, given whether the client asked for
/// thinking.
///
/// With `think: false` the prompt already carries a closed, empty think block
/// (see [`crate::chat_template::ChatTemplate::think_suppression_prefix`]), so
/// any think tag appearing in the *output* is spurious by construction and is
/// stripped here.
///
/// That case is not hypothetical: until v0.6.39 the injected prefix was one
/// newline short of what Qwen3's own template emits, which put the prompt off
/// distribution and made the model reason in the visible channel and close
/// with the tag. The prefix is fixed, so this is the second line of defence
/// rather than the fix, and it costs nothing when the model behaves.
///
/// With `think: true` the tags are legitimate output the UI renders as a
/// reasoning section, and must not be touched.
///
/// This is a guard, not a parser: the filter mechanism matches literal
/// substrings, so it removes stray tags but cannot elide a whole
/// `<think>…</think>` block with content in it. Removing the markers of
/// reasoning the client did not ask for is an improvement on showing both;
/// suppressing the reasoning itself is the prefix's job.
pub fn default_filters(think: bool) -> Vec<String> {
    let mut out: Vec<String> = DEFAULT_HARMONY_FILTERS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    if !think {
        out.push("</think>".to_string());
        out.push("<think>".to_string());
    }
    out
}

/// Markers of [`DEFAULT_HARMONY_FILTERS`] that an [`AnswerFormat`] reads an
/// answer by. GPT-OSS, Muse Glimmer and Muse Spark open every message with
/// `<|message|>` (`<|start|>assistant to=self<|message|>…<|eom|>`), and
/// llama.cpp's parsers for them match it: with it filtered out of the
/// stream, Muse-Glimmer-1.5-30B's answers reached the browser chat empty
/// and the terminal chat as one block, reasoning and markers included
/// (21-12-2026).
const FORMAT_MARKERS: &[&str] = &["<|message|>"];

/// `filters` less the markers its answer is read by, when an
/// [`AnswerFormat`] reads it (`read_in_format`): the parser has to see them,
/// and leaves them out of what the client gets. Without a format they stay
/// filtered, as stray markers no reader would take out.
pub fn keep_format_markers(mut filters: Vec<String>, read_in_format: bool) -> Vec<String> {
    if read_in_format {
        filters.retain(|f| !FORMAT_MARKERS.contains(&f.as_str()));
    }
    filters
}

/// Request for text generation.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub seed: Option<u32>,
    pub stop_sequences: Vec<String>,
    /// Substrings to silently drop from the streamed output without ending
    /// generation. Use for format-template artifacts hallucinated by the
    /// model (e.g. Gemma 4 emitting GPT-OSS harmony markers as plain text).
    /// `DEFAULT_HARMONY_FILTERS` is applied by default via `Default`.
    pub filter_sequences: Vec<String>,
    /// Per-request context budget (Ollama `num_ctx`).  When `Some`, the
    /// validation uses this instead of the server-level `context_size`.
    /// Must be ≤ server `context_size` (clamped at prefill time).
    pub num_ctx: Option<u32>,
    /// Optional GBNF grammar string for constrained decoding.
    /// When set, the sampler enforces that output conforms to this grammar.
    /// Used by `format: "json"` to guarantee valid JSON output.
    pub grammar: Option<String>,
    /// When true, the prompt is used as-is without adding BOS token.
    /// Required for raw ChatML prompts that already contain special tokens.
    pub raw: bool,
    /// Whether the prompt may start from what a slot's KV cache holds from
    /// an earlier request (llama.cpp server's `cache_prompt`). On a GPU the
    /// numbers a prompt produces depend on how many of its tokens are
    /// decoded together, so the same request can get different last digits,
    /// and at temperature 0 eventually different words, depending on what
    /// the slot held before. `false` decodes the whole prompt every time:
    /// slower, but an answer that reproduces. Engines that build a context
    /// per request (multimodal, `--batch-size 0`) reuse nothing anyway.
    pub cache_prompt: bool,
    /// Text the answer is sent starting with, ahead of what the model
    /// generates: the reasoning block a chat template opened at the end of
    /// the prompt ([`DynamicChatTemplate::preopened`]), which the model
    /// writes on from but never writes itself. It goes through the stop
    /// sequences and filters as if the model had written it, and counts as
    /// no generated token. Empty: the answer is the generated text alone.
    pub response_prefix: String,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            max_tokens: 512,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: None,
            stop_sequences: Vec::new(),
            filter_sequences: DEFAULT_HARMONY_FILTERS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            num_ctx: None,
            grammar: None,
            raw: false,
            cache_prompt: true,
            response_prefix: String::new(),
        }
    }
}

/// Standard GBNF grammar that accepts any valid JSON value.
///
/// This is the same grammar that llama.cpp and Ollama use for `format: "json"`.
pub const JSON_GBNF: &str = r#"
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
    string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
    value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^\\"\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws

ws ::= ([ \t\n] ws)?
"#;

/// Result of text generation (non-streaming).
#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub text: String,
    pub tokens_generated: u32,
    pub tokens_prompt: u32,
    pub duration_ms: u64,
    /// Why generation ended — see [`StopReason`]. Carried here for the same
    /// reason it is carried on the streaming event: without it the API cannot
    /// tell a finished answer from a truncated one.
    pub stop_reason: StopReason,
    /// Where the time went — see [`AnswerStats`].
    pub stats: AnswerStats,
}

/// How a finished answer spent its time, and what the MTP head did for it.
///
/// `prompt_time` and `eval_time` are Ollama's `prompt_eval_duration` and
/// `eval_duration`: reading the prompt (the decode calls that prefill it,
/// images included), then writing the answer. They were reported as 0 and as
/// the whole request, so a client dividing tokens by them got a prompt read
/// at infinite speed and an answer written slower than it was. What else the
/// request took (building a context, tokenizing) is in `duration_ms` only.
///
/// `draft_n` and `draft_n_accepted` are the MTP drafts proposed for this
/// answer and the ones the model kept (`--mtp`; both 0 without it), under
/// llama-server's names for them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnswerStats {
    pub prompt_time: std::time::Duration,
    pub eval_time: std::time::Duration,
    pub draft_n: u32,
    pub draft_n_accepted: u32,
    /// Measured only with `EULLM_MOE_CACHE_COUNTS=1`.
    pub moe_cache: Option<MoeCacheUse>,
}

/// What the steps of an answer written with `--mtp` read from the expert
/// cache, each expert counted once per layer and step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeCacheUse {
    pub steps: u32,
    /// Experts the cache held, and the ones copied from RAM.
    pub hits: u64,
    pub misses: u64,
    /// Bytes copied from RAM to VRAM.
    pub bytes: u64,
}

impl MoeCacheUse {
    /// Add a step, from the cache's counts before and after it.
    pub fn add_step(&mut self, before: (u64, u64, u64), after: (u64, u64, u64)) {
        self.steps += 1;
        self.hits += after.0.saturating_sub(before.0);
        self.misses += after.1.saturating_sub(before.1);
        self.bytes += after.2.saturating_sub(before.2);
    }
}

/// Why generation stopped.
///
/// This exists because the API used to report `"stop"` unconditionally, in
/// eleven separate hardcoded places, and the scheduler never told it anything
/// else. An answer cut off because the sequence ran out of context was
/// therefore indistinguishable from one the model chose to end — which is
/// exactly how a truncated answer gets read as the model being broken. Ollama
/// reports `"length"` for this and OpenAI reports `finish_reason: "length"`;
/// we now do too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model emitted an end-of-generation token, or a configured stop
    /// sequence matched. The answer is complete.
    Stop,
    /// The token budget ran out: either the caller's `num_predict`/`max_tokens`
    /// or, more often, the context left for this sequence. The answer is
    /// **truncated**.
    Length,
}

impl StopReason {
    /// The string Ollama and OpenAI clients expect.
    pub fn as_api_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// A single token event emitted during streaming generation.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// A text fragment (one or more decoded token characters).
    Token(String),
    /// Generation is complete.
    Done {
        tokens_generated: u32,
        tokens_prompt: u32,
        duration_ms: u64,
        /// Why generation ended — see [`StopReason`].
        stop_reason: StopReason,
        /// Where the time went — see [`AnswerStats`].
        stats: AnswerStats,
    },
    /// An error occurred during generation.
    Error(String),
}

/// A chat prompt rendered through a model's own GGUF-embedded Jinja template,
/// returned by [`InferenceEngine::apply_jinja_chat_template`].
///
/// llama.cpp's own rendering also reports `thinking_start_tag`/
/// `thinking_end_tag` (the template's reasoning-block delimiters, when it
/// declares any) via `llama_cpp_2::model::JinjaChatTemplateResult`. The
/// start tag is what [`preopened_thinking`] below looks for; stripping a
/// reasoning block from the *response* on this path is separate,
/// not-yet-done work.
pub struct DynamicChatTemplate {
    /// The rendered prompt, ready to generate from as-is (`raw: true`).
    pub prompt: String,
    /// The reasoning block the template opened at the end of `prompt` — its
    /// start tag and the whitespace after it — or empty when it opened none.
    /// The model writes on from inside that block, so its answer starts
    /// mid-think: pass this as [`GenerateRequest::response_prefix`] and the
    /// client gets the block whole. See [`preopened_thinking`].
    pub preopened: String,
}

/// A chat prompt rendered from OpenAI-format request JSON (messages plus
/// optional tools), carrying the parser of the output format, needed to
/// parse the model's raw output back into structured content, reasoning and
/// tool calls. Unlike [`DynamicChatTemplate`], a pre-opened thinking tag is
/// not handed back as a response prefix here: the parser was built from the
/// prompt exactly as rendered (its generation prompt), knows the output
/// starts inside the block, and expects it that way.
pub struct DynamicOaiTemplate {
    /// The rendered prompt, ready to generate from as-is.
    pub prompt: String,
    parser: Option<llama_cpp_2::model::ChatParser>,
}

/// How a model writes its answers, as llama.cpp knows it for the model's
/// family: where the reasoning is, where the answer, which markers are
/// neither. The parser llama-server reads every answer with, from the same
/// render of the model's own template ([`DynamicOaiTemplate::answer_format`]).
/// It makes a new family's answers readable with nothing to change here but
/// the llama.cpp pin: Inkling 2 (23-11-2026) needed a hand-written case
/// before it, as Gemma 4 and the `<think>` families did.
#[derive(Clone)]
pub struct AnswerFormat {
    parser: llama_cpp_2::model::ChatParser,
}

impl AnswerFormat {
    /// `text` (the answer so far, or whole when `partial` is false) as its
    /// reasoning and its answer. `None` when the format does not read it.
    pub fn read(&self, text: &str, partial: bool) -> Option<(String, String)> {
        let raw = llama_cpp_2::model::chat_parse(text, partial, Some(&self.parser)).ok()?;
        let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
        let field = |k: &str| v.get(k).and_then(|c| c.as_str()).unwrap_or("").to_string();
        Some((field("reasoning_content"), field("content")))
    }
}

/// One tool call extracted from a model's output.
pub struct ParsedToolCall {
    /// Call id, when the output format carries one (most don't).
    pub id: Option<String>,
    /// The function name.
    pub name: String,
    /// The function arguments, as a JSON string (OpenAI convention).
    pub arguments: String,
}

/// A model's raw output parsed through its template's output format.
pub struct ParsedChatMessage {
    /// The visible assistant text (may be empty when the turn is all tool
    /// calls).
    pub content: String,
    /// Extracted reasoning, when the model produced a thinking block.
    pub reasoning_content: Option<String>,
    /// Structured tool calls, in output order.
    pub tool_calls: Vec<ParsedToolCall>,
}

impl DynamicOaiTemplate {
    /// The format the answer to this prompt is written in, when the
    /// template has one.
    pub fn answer_format(&self) -> Option<AnswerFormat> {
        self.parser.clone().map(|parser| AnswerFormat { parser })
    }

    /// Parse `text` (the model's complete raw output for one turn) with
    /// llama.cpp's format-aware parser — the same `common_chat_parse`
    /// llama-server uses, so a model that tool-calls correctly there
    /// produces the same structured result here. When both the strict parse
    /// and its salvage retry fail, a last-resort extractor recognizes
    /// well-formed native-syntax `<tool_call>` blocks before giving up —
    /// found necessary in the wild (#334): a model's second-round output
    /// carried a perfectly readable call that the PEG grammar rejected, in
    /// both modes, and the raw markup leaked to the client. Returns `None`
    /// only when nothing at all can be extracted; the caller then treats
    /// the text as plain content.
    pub fn parse_output(&self, text: &str) -> Option<ParsedChatMessage> {
        let raw = match llama_cpp_2::model::chat_parse(
            text,
            /* is_partial */ false,
            self.parser.as_ref(),
        ) {
            Ok(raw) => raw,
            Err(e) => {
                let (content, tool_calls) = extract_native_tool_calls(text);
                if tool_calls.is_empty() {
                    tracing::warn!("chat output parse failed, treating as plain text: {e}");
                    return None;
                }
                tracing::warn!(
                    "chat output parse failed ({e}); recovered {} tool call(s) with the native-syntax extractor",
                    tool_calls.len()
                );
                return Some(ParsedChatMessage {
                    content,
                    reasoning_content: None,
                    tool_calls,
                });
            }
        };
        let v: serde_json::Value = serde_json::from_str(&raw)
            .inspect_err(|e| tracing::warn!("chat output parse returned invalid JSON: {e}"))
            .ok()?;

        let content = v
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        let reasoning_content = v
            .get("reasoning_content")
            .and_then(|r| r.as_str())
            .filter(|r| !r.is_empty())
            .map(str::to_string);
        let tool_calls = v
            .get("tool_calls")
            .and_then(|t| t.as_array())
            .map(|calls| {
                calls
                    .iter()
                    .filter_map(|call| {
                        let f = call.get("function")?;
                        let name = f.get("name")?.as_str()?.to_string();
                        // OpenAI convention is a JSON *string*; tolerate an
                        // object by re-serializing it.
                        let arguments = match f.get("arguments") {
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".to_string(),
                        };
                        let id = call
                            .get("id")
                            .and_then(|i| i.as_str())
                            .filter(|i| !i.is_empty())
                            .map(str::to_string);
                        Some(ParsedToolCall { id, name, arguments })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let message = calls_out_of_the_reasoning(ParsedChatMessage {
            content,
            reasoning_content,
            tool_calls,
        });
        Some(calls_from_the_whole_output(message, text))
    }
}

/// An answer the parser read with no call although the output holds a whole
/// `<tool_call>` block: the strict parse refused something in it, and its
/// salvage kept what it read before (the reasoning) and dropped the rest.
/// The calls are taken from the whole output with
/// [`extract_native_tool_calls`]; the text and the reasoning stay as the
/// parser read them. Seen on Qwen3.8-Flash-Next IQ2_XS in OpenCode
/// (28-11-2026): 80 tokens written, 43 bytes of them read ("Let me continue
/// reading the file in chunks."), and no call. An output still read short of
/// what it holds is logged with its sizes; at `debug` the output itself, to
/// see what the parser did not read.
fn calls_from_the_whole_output(mut message: ParsedChatMessage, text: &str) -> ParsedChatMessage {
    if !message.tool_calls.is_empty() {
        return message;
    }
    if text.contains("<tool_call>") {
        let (_, calls) = extract_native_tool_calls(text);
        if !calls.is_empty() {
            tracing::warn!(
                "{} tool call(s) the template's parser did not read: taken from the whole output",
                calls.len()
            );
            message.tool_calls = calls;
            return message;
        }
    }
    let read = message.content.len() + message.reasoning_content.as_ref().map_or(0, String::len);
    if text.len() > read + 64 {
        tracing::warn!(
            "the template's parser read {read} of the {} bytes of an answer, and no tool call",
            text.len()
        );
        tracing::debug!("the answer as written: {text:?}");
    }
    message
}

/// An answer with no text and no call whose reasoning holds a whole native
/// `<tool_call>` block: the model wrote the call without closing its
/// reasoning first, and the parser, which reads calls after the reasoning
/// only, took it for thought. The call is taken out of the reasoning with
/// [`extract_native_tool_calls`] and becomes the answer's. Seen on
/// Qwen3.8-Flash-Next IQ2_XS in OpenCode (28-11-2026): three turns in a row
/// whose reasoning ended "Let me read the file" and then nothing, each 50 to
/// 90 tokens longer than the reasoning shown, about the length of a read
/// call, and OpenCode stopped there for want of one.
fn calls_out_of_the_reasoning(mut message: ParsedChatMessage) -> ParsedChatMessage {
    if !message.tool_calls.is_empty() || !message.content.trim().is_empty() {
        return message;
    }
    let Some(reasoning) = message.reasoning_content.as_deref() else {
        return message;
    };
    let (rest, calls) = extract_native_tool_calls(reasoning);
    if calls.is_empty() {
        return message;
    }
    tracing::warn!(
        "{} tool call(s) written inside the reasoning, which the template's parser does not \
         read there: taken out of it",
        calls.len()
    );
    message.reasoning_content = Some(rest.trim_end().to_string()).filter(|r| !r.is_empty());
    message.tool_calls = calls;
    message
}

/// Last-resort extractor for native-syntax tool calls:
/// `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>…</function></tool_call>`.
///
/// Exists because the format-aware PEG parse can reject a complete reply
/// whose call block is perfectly readable — observed live in #334, where
/// both the strict parse and the salvage retry threw on a well-formed
/// second-round call and the raw markup leaked to the client as content.
/// This is deliberately dumb string scanning: no grammar, no schema —
/// parameter values become JSON strings, which every OpenAI client accepts.
/// Returns the text with the recognized blocks removed, plus the calls in
/// output order; an ill-formed block is left in place as text.
pub(crate) fn extract_native_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut rest = text;

    while let Some(start) = rest.find("<tool_call>") {
        let Some(end_rel) = rest[start..].find("</tool_call>") else {
            break;
        };
        let block = &rest[start + "<tool_call>".len()..start + end_rel];

        let parsed = (|| {
            // The JSON body other Qwen templates write in the same tags:
            // `{"name": ..., "arguments": {...}}`.
            if let Ok(serde_json::Value::Object(call)) =
                serde_json::from_str::<serde_json::Value>(block.trim())
            {
                let name = call.get("name")?.as_str()?.trim().to_string();
                if name.is_empty() {
                    return None;
                }
                let arguments = match call.get("arguments") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                return Some(ParsedToolCall {
                    id: None,
                    name,
                    arguments,
                });
            }
            let fn_open = block.find("<function=")?;
            let name_start = fn_open + "<function=".len();
            let name_end = name_start + block[name_start..].find('>')?;
            let name = block[name_start..name_end].trim().to_string();
            if name.is_empty() {
                return None;
            }
            let body = &block[name_end + 1..block.find("</function>").unwrap_or(block.len())];

            let mut args = serde_json::Map::new();
            let mut params = body;
            while let Some(p_open) = params.find("<parameter=") {
                let key_start = p_open + "<parameter=".len();
                let key_end = key_start + params[key_start..].find('>')?;
                let key = params[key_start..key_end].trim().to_string();
                let value_start = key_end + 1;
                let value_end = value_start + params[value_start..].find("</parameter>")?;
                let value = params[value_start..value_end].trim().to_string();
                args.insert(key, serde_json::Value::String(value));
                params = &params[value_end + "</parameter>".len()..];
            }
            Some(ParsedToolCall {
                id: None,
                name,
                arguments: serde_json::Value::Object(args).to_string(),
            })
        })();

        match parsed {
            Some(call) => {
                content.push_str(&rest[..start]);
                calls.push(call);
                rest = &rest[start + end_rel + "</tool_call>".len()..];
            }
            None => {
                // Ill-formed block: keep it as text and stop scanning past it,
                // so nothing readable is silently swallowed.
                break;
            }
        }
    }
    content.push_str(rest);
    (content.trim().to_string(), calls)
}

/// Render an OpenAI-format request (messages JSON, optional tools JSON and
/// tool_choice) through the model's own chat template. `None` means the
/// caller should fall back to the plain path: no embedded template in the
/// GGUF, or rendering failed.
pub(crate) fn render_oai_chat_template(
    model: &LlamaModel,
    messages_json: &str,
    tools_json: Option<&str>,
    tool_choice: Option<&str>,
    think: bool,
) -> Option<DynamicOaiTemplate> {
    let result = model
        .apply_chat_template_oaicompat(
            messages_json,
            tools_json,
            tool_choice,
            /* add_generation_prompt */ true,
            think,
        )
        .inspect_err(|e| {
            tracing::warn!("OAI chat template rendering failed, falling back: {e}");
        })
        .ok()?;
    if !result.was_explicit {
        return None;
    }
    Some(DynamicOaiTemplate {
        prompt: result.prompt,
        parser: result.parser,
    })
}

/// The reasoning block `prompt` ends by opening: the template's thinking
/// start tag, when the prompt ends with it, together with the whitespace
/// after it — or `""` when the prompt leaves no block open.
///
/// Some reasoning templates pre-open the thinking block in the prompt so
/// the model cannot skip reasoning (Qwen3.6 does; so do DeepSeek-R1's
/// official template and Spark-X2.5's). The model was trained to write on
/// from there, so the prompt keeps the tag, and the answer starts mid-think
/// with only the *closing* tag in it. Handed to a client as it is, every
/// client that renders reasoning sections — the bundled web UI included —
/// shows the reasoning as plain leaked text with a dangling `</think>`
/// (found on real hardware the day the dynamic template reached the
/// batching path: both Qwen3.6 models answered that way). So the caller
/// puts what this returns in front of the answer
/// ([`GenerateRequest::response_prefix`]), and the client gets the block
/// whole, as if the model had written the tag itself.
///
/// Up to 0.7.40 the tag was cut from the prompt instead, so that the model
/// would write it — what Ollama's own templates do, and what the hardcoded
/// DeepSeek template still does (see `build_deepseek_r1`). Qwen3.6 wrote
/// it; Spark-X2.5 does not, and without the tag it skips its reasoning or
/// loses its way: at temperature 0, "What is 2 + 3?" got `2 + 3 = 5` with
/// no reasoning, and "ciao come ti chiami?" an answer in Chinese about a
/// name nobody had asked for.
fn preopened_thinking<'a>(prompt: &'a str, start_tag: &str) -> &'a str {
    if start_tag.is_empty() {
        return "";
    }
    let content = prompt.trim_end();
    if !content.ends_with(start_tag) {
        return "";
    }
    &prompt[content.len() - start_tag.len()..]
}

/// Shared implementation behind [`InferenceEngine::apply_jinja_chat_template`]
/// and [`scheduler::SchedulerHandle::apply_jinja_chat_template`]: render
/// `messages` through the model's own GGUF-embedded Jinja template, or
/// `None` when the caller should fall back to its hardcoded per-family
/// template (no embedded template in the GGUF, or the FFI call failed).
///
/// `think` is passed through to the template's own reasoning toggle
/// (`enable_thinking`): templates that support it — the Qwen3 family —
/// render their own suppression form when `false` (Qwen3.6 emits a
/// pre-closed empty `<think>` block, the exact bytes the hardcoded ChatML
/// fallback injects by hand); templates without a toggle ignore it, which
/// is also correct — always-reasoning models like the DeepSeek-R1 family
/// never learned a suppressed form (see `think_suppression_prefix`).
pub(crate) fn render_jinja_chat_template(
    model: &LlamaModel,
    messages: &[(&str, &str)],
    think: bool,
) -> Option<DynamicChatTemplate> {
    let messages: Vec<llama_cpp_2::model::LlamaChatMessage> = messages
        .iter()
        .map(|(role, content)| {
            llama_cpp_2::model::LlamaChatMessage::new((*role).to_string(), (*content).to_string())
        })
        .collect::<Result<_, _>>()
        .inspect_err(|e| {
            tracing::warn!("chat message contained a null byte, cannot render via Jinja: {e}");
        })
        .ok()?;

    let result = model
        .apply_jinja_chat_template(&messages, /* add_generation_prompt */ true, think)
        .inspect_err(|e| {
            tracing::warn!("Jinja chat template rendering failed, falling back: {e}");
        })
        .ok()?;

    if !result.was_explicit {
        return None;
    }

    let preopened = result
        .thinking_start_tag
        .as_deref()
        .map(|start_tag| preopened_thinking(&result.prompt, start_tag).to_string())
        .unwrap_or_default();
    if !preopened.is_empty() {
        tracing::debug!(
            "template pre-opened a {} reasoning block; the answer is sent starting with it",
            preopened.trim_end()
        );
    }

    Some(DynamicChatTemplate {
        prompt: result.prompt,
        preopened,
    })
}

/// The loaded inference engine, holding the model and backend.
///
/// This is the **sequential** engine — one request at a time. For concurrent
/// workloads use [`BatchScheduler`] instead.
///
/// Thread-safe: generation acquires a mutex on the context.
pub struct InferenceEngine {
    backend: Arc<LlamaBackend>,
    model: LlamaModel,
    config: InferenceConfig,
    /// Mutex around context because llama.cpp context is not thread-safe.
    ctx_mutex: Mutex<()>,
    /// Multimodal context (image / audio input). Present only when the
    /// `multimodal` cargo feature is enabled and a valid mmproj path was
    /// supplied in the config. Wrapped in `Option` so the same struct
    /// definition works in text-only mode; the field exists but stays None.
    #[cfg(feature = "multimodal")]
    // Behind a mutex since llama-cpp-rs 0.1.158: `eval_chunks` takes the
    // context mutably. Every user already holds `ctx_mutex`, so it is never
    // waited for.
    mtmd_ctx: Option<std::sync::Mutex<llama_cpp_2::mtmd::MtmdContext>>,
}

// SAFETY: LlamaBackend and LlamaModel are safe to share across threads.
// We guard mutable context access with a Mutex.
unsafe impl Send for InferenceEngine {}
unsafe impl Sync for InferenceEngine {}

/// Whether the projector goes on the GPU: where sizing or the user put it,
/// and otherwise beside the text model. `has_gpu_backend` applies either way —
/// a decision to use a GPU the binary cannot reach is not one to honour. One
/// place, because the loader and the error that blames the projector must
/// never disagree about where it is.
fn projector_uses_gpu(config: &InferenceConfig) -> bool {
    cfg!(feature = "multimodal")
        && config.mmproj_on_gpu.unwrap_or(config.gpu_layers != 0)
        && has_gpu_backend()
}

/// Explain the context probe giving up at its floor.
///
/// [`context_alloc_error`] is right for a context the user configured, where
/// a smaller `--ctx-size` is the lever. Here it was wrong three ways, and the
/// report this was written for hit all three: it told a user to lower
/// `--ctx-size` when the probe had already gone to its floor; it said the KV
/// cache "did not fit" when the allocation had succeeded and only the margin
/// after it was short; and it offered KV quantization, which at 512 tokens
/// gave back 64 MiB against a gap of several hundred.
///
/// So this names only levers that can close the gap. The text layers always
/// can. The projector, when it is on the GPU. KV quantization only when what
/// it frees reaches the shortfall — which is known exactly for a margin
/// rejection and not at all when llama.cpp refused the allocation outright,
/// so in that case it is not offered.
fn context_floor_error(
    floor: u32,
    rejection: &str,
    shortfall_bytes: Option<u64>,
    kv_saving_bytes: u64,
    gpu_layers: i32,
    n_layers: u32,
    projector_on_gpu: bool,
) -> String {
    const MIB: u64 = 1024 * 1024;
    let short = shortfall_bytes
        .map(|b| format!(", {} MiB short", b.div_ceil(MIB)))
        .unwrap_or_default();
    let offloaded = if gpu_layers < 0 || gpu_layers as u64 >= u64::from(n_layers) {
        format!("all {n_layers}")
    } else {
        format!("{gpu_layers} of {n_layers}")
    };
    let mut levers = vec![format!(
        "offload fewer of its layers with --gpu-layers (it offloads {offloaded})"
    )];
    if projector_on_gpu {
        levers.push("move its projector to system RAM with --no-mmproj-offload".to_string());
    }
    if let Some(gap) = shortfall_bytes
        && kv_saving_bytes > 0
        && kv_saving_bytes >= gap
    {
        levers.push(format!(
            "quantize the KV cache with --cache-type-k q8_0 --cache-type-v q8_0, which gives \
             back about {} MiB here",
            kv_saving_bytes / MIB
        ));
    }
    let levers = match levers.as_slice() {
        [only] => only.clone(),
        [init @ .., last] => format!("{}, or {last}", init.join(", ")),
        [] => unreachable!("the text layers are always a lever"),
    };
    format!(
        "not even the smallest context this engine tries ({floor} tokens) fits beside what is \
         already on the GPU: {rejection}{short}. A smaller --ctx-size cannot help — {floor} is \
         the floor. What holds the VRAM is the model: {levers}."
    )
}

/// Explain a failed context allocation in terms of what the user chose.
///
/// llama.cpp answers a KV cache that does not fit with a null pointer, which
/// reaches the client as "Failed to create context: null reference from
/// llama.cpp" — true, and useless. The window and the memory it costs are
/// both known here, and the flag that changes them is the one the user just
/// set. Seen with `--ctx-size 131072` on a 4B model: 17 GB of KV cache, an
/// allocation that could not be served, and nothing on screen connecting the
/// three.
fn context_alloc_error(err: &impl std::fmt::Display, ctx_size: u32, kv_mib: f64) -> String {
    format!(
        "could not allocate a context of {ctx_size} tokens: {err}. Its KV cache alone needs about \
         {kv_mib:.0} MiB, which did not fit. Lower it with --ctx-size, or halve the cache with \
         --cache-type-k q8_0 --cache-type-v q8_0."
    )
}

impl InferenceEngine {
    /// The same load-time facts the scheduler reports, for the sequential
    /// path. Without this the startup banner silently prints less depending
    /// on which loader ran: multimodal models always loaded sequentially until
    /// 0.9.1, so neither the KV cache size nor the model's trained context
    /// length was ever shown for them.
    pub fn ready_info(&self) -> scheduler::ModelReadyInfo {
        scheduler::estimate_kv_memory(
            &self.model,
            u64::from(self.config.context_size),
            &self.config.cache_type_k,
            &self.config.cache_type_v,
        )
    }

    /// The context size this engine actually loaded with.
    ///
    /// May be smaller than what was requested: `load()` shrinks it when the
    /// requested size does not fit (see `probe_and_shrink_context`). Callers
    /// that report the context size to a user — the startup banner, in
    /// particular — must read it from here rather than from the flag that was
    /// passed in, or they state a KV cost that belongs to a different size
    /// than the one printed next to it.
    pub fn context_size(&self) -> u32 {
        self.config.context_size
    }

    /// The micro-batch this engine was loaded with: `--n-ubatch`, or what
    /// an expert cache chose for it.
    pub fn n_ubatch(&self) -> u32 {
        self.config.n_ubatch
    }

    /// Whether a multimodal projector is loaded, i.e. whether
    /// [`Self::generate_multimodal`] can read attachments.
    #[cfg(feature = "multimodal")]
    pub fn has_projector(&self) -> bool {
        self.mtmd_ctx.is_some()
    }

    /// Always false: this build has no multimodal support.
    #[cfg(not(feature = "multimodal"))]
    pub fn has_projector(&self) -> bool {
        false
    }

    /// Render `messages` (role, content pairs) through this model's own chat
    /// template — the Jinja template embedded in its GGUF, applied with
    /// llama.cpp's own engine, the same way llama-server does by default —
    /// instead of guessing a hardcoded format from the model's name.
    ///
    /// Returns `None`, rather than an error, whenever the caller should fall
    /// back to its own known-good hardcoded template: either the GGUF has no
    /// embedded template at all (`was_explicit` came back false — llama.cpp
    /// silently rendered a built-in ChatML fallback that has nothing to do
    /// with this model), or the FFI call itself failed (logged at `warn`).
    /// A model with a real template that fails to render is the rare case;
    /// treating it the same as "no template" keeps the caller simple and
    /// never worse off than before this existed.
    ///
    /// Message content is a single string per message. The multimodal path
    /// renders through here too: its media markers travel inside a message's
    /// content as plain text, which a template passes through untouched, and
    /// mtmd finds them in the rendered prompt.
    pub fn apply_jinja_chat_template(
        &self,
        messages: &[(&str, &str)],
        think: bool,
    ) -> Option<DynamicChatTemplate> {
        render_jinja_chat_template(&self.model, messages, think)
    }

    /// Tool-aware twin of [`Self::apply_jinja_chat_template`], fed the
    /// request's own OpenAI-format JSON. See [`render_oai_chat_template`].
    pub fn apply_oai_chat_template(
        &self,
        messages_json: &str,
        tools_json: Option<&str>,
        tool_choice: Option<&str>,
        think: bool,
    ) -> Option<DynamicOaiTemplate> {
        render_oai_chat_template(&self.model, messages_json, tools_json, tool_choice, think)
    }

    /// Load a GGUF model and prepare the inference engine.
    ///
    /// `backend` is shared with every other model this process loads (a
    /// scheduler-loaded generation model, an `EmbeddingModel`) rather than
    /// created fresh here: `LlamaBackend::init()` marks a process-wide
    /// `AtomicBool` and fails with `BackendAlreadyInitialized` on a second
    /// call while the first instance is still alive, so two independently
    /// initialized backends can never coexist in one process. See
    /// `main.rs`, which creates the one instance the whole process shares.
    pub fn load(
        mut config: InferenceConfig,
        backend: Arc<LlamaBackend>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        if !config.model_path.exists() {
            return Err(format!("Model file not found: {}", config.model_path.display()).into());
        }

        // Use the RETURNED value, never `config.gpu_layers` — on a binary with
        // no GPU backend this is 0, and asking for more offloads onto a
        // backend we do not support. See `check_gpu_support`.
        let gpu_layers = check_gpu_support(config.gpu_layers);

        let model_params = if gpu_layers >= 0 {
            LlamaModelParams::default().with_n_gpu_layers(gpu_layers as u32)
        } else {
            // -1 = offload all layers
            LlamaModelParams::default().with_n_gpu_layers(1000)
        };
        // Only when asked: llama.cpp's default load mode (auto) maps the file
        // unless a device cannot use mapped memory, and is left to decide.
        let model_params = if config.no_mmap {
            model_params.with_use_mmap(false)
        } else {
            model_params
        };
        let model_params = model_params.with_whole_tables(config.table_in_ram);
        // `--split-mode`, `--tensor-split`: llama.cpp's defaults unless given.
        if !config.gpu_split.is_default() {
            tracing::info!("Split across the GPUs: {}", config.gpu_split.describe());
        }
        let model_params = config.gpu_split.apply(model_params)?;
        let progress = crate::load_progress::LoadProgress::start(&config.model_path);
        let model_params = model_params.with_progress_callback(progress.callback());
        let mut model_params = pin!(model_params);
        // Patterns passed to `add_cpu_buft_override` are stored as raw pointers
        // (not copied) inside `model_params`, so they must outlive the
        // `load_from_file` call below — keep them bound in this local.
        let n_cpu_moe_patterns: Vec<std::ffi::CString> = (0..config.n_cpu_moe)
            .map(|i| {
                std::ffi::CString::new(format!(r"blk\.{i}\.ffn_(up|down|gate|gate_up)_(ch|)exps"))
                    .expect("pattern has no interior NUL")
            })
            .collect();
        if config.cpu_moe {
            tracing::info!("--cpu-moe: keeping MoE expert tensors on CPU RAM");
            model_params.as_mut().add_cpu_moe_override();
        } else if config.n_cpu_moe > 0 {
            tracing::info!(
                "--n-cpu-moe {}: keeping MoE expert tensors on CPU RAM for the first {} layers",
                config.n_cpu_moe,
                config.n_cpu_moe
            );
            for pattern in &n_cpu_moe_patterns {
                model_params.as_mut().add_cpu_buft_override(pattern);
            }
        }

        tracing::info!("Loading model: {}", config.model_path.display());
        let ahead = crate::readahead::start(&config.model_path, config.load_threads);
        let model = LlamaModel::load_from_file(&backend, &config.model_path, &model_params);
        if let Some(ahead) = ahead {
            ahead.finish();
        }
        let model = model.map_err(|e| format!("Failed to load model: {e}"))?;
        progress.finish();

        tracing::info!("Model loaded successfully.");

        #[cfg(feature = "multimodal")]
        let mtmd_ctx = Self::init_mtmd_optional(&config, &model)?.map(std::sync::Mutex::new);

        // Prove the configured context actually allocates before declaring the
        // load successful, and shrink it automatically if it does not.
        //
        // Every generate call below builds its own context from scratch (see
        // `generate`/`generate_streaming`/`generate_multimodal`), which used to
        // mean an oversized `--ctx-size` loaded the weights fine and only
        // failed on the *first request* — with an error naming the KV cost,
        // which is correct but arrives after the model already announced
        // "Model loaded successfully" and, over the API, after a client has
        // been told the same thing. Run after `init_mtmd_optional` so the
        // probe sees VRAM the way it will really be spent: a projector already
        // resident, exactly as in the report this was written against (a 12B
        // Q8 model plus its vision/audio projector on a 16 GB card, where the
        // text context was the thing that did not fit).
        config.context_size = Self::probe_and_shrink_context(&backend, &model, &config)?;
        if let Some(ctx_size) = NonZeroU32::new(config.context_size) {
            config.moe_cache_bytes = grow_moe_cache(&model, &config, |c| {
                model
                    .new_context(&backend, build_ctx_params(c, ctx_size))
                    .ok()
            });
        }

        Ok(Self {
            backend,
            model,
            config,
            ctx_mutex: Mutex::new(()),
            #[cfg(feature = "multimodal")]
            mtmd_ctx,
        })
    }

    /// Find a context size at or below `config.context_size` that this model
    /// can actually allocate on this GPU right now, with some VRAM left over
    /// afterward — not just the largest that scrapes by.
    ///
    /// Two phases, both built on real `new_context` calls, immediately
    /// dropped — the only reliable test. The KV cost is not one formula
    /// across every architecture (Gemma 4's mixed sliding-window layers use
    /// two different window sizes internally), so estimating instead of
    /// trying would just move the discovery to a different wrong place,
    /// which is exactly what happened testing this by hand: `--ctx-size
    /// 4096` failed, `2048` worked, found by guessing rather than being
    /// told.
    ///
    /// 1. **Coarse halving** brackets a working value quickly from whatever
    ///    was requested, however large.
    /// 2. **Fine refinement**, in `REFINE_STEP`-token steps upward from that
    ///    bracket, recovers the middle ground halving alone skips over —
    ///    found on real hardware requesting 65536 on a 7 GB model: halving
    ///    alone lands on 16384, but plenty of values between there and the
    ///    32768 that failed were never even tried.
    ///
    /// Both phases require `config.vram_reserve` (`--vram-reserve`) of the
    /// GPU's memory to remain free after the probe context is allocated, not just a
    /// successful allocation — found necessary on the same real hardware: a
    /// context that barely fit at probe time, with nothing left over,
    /// crashed hard (a llama.cpp `GGML_ASSERT`, not the clean error this
    /// function exists to produce instead) on the very next real request,
    /// because generating actually needs a little more scratch memory than
    /// a bare context allocation does. A rerun of the identical command
    /// landed on a smaller, comfortably-margined size and worked — pointing
    /// at VRAM headroom varying slightly between runs, not a deterministic
    /// bug, which a margin is the right defense against.
    ///
    /// Returns the size actually loaded with, so every later call — which
    /// builds its own context from `config.context_size` — uses a size
    /// already proven to fit (with margin) rather than repeating the same
    /// failing or knife-edge allocation. Errors only when even the floor
    /// does not leave that margin: that is a real "this model cannot run
    /// here", not a size to silently accept.
    fn probe_and_shrink_context(
        backend: &LlamaBackend,
        model: &LlamaModel,
        config: &InferenceConfig,
    ) -> Result<u32, Box<dyn std::error::Error + Send + Sync>> {
        const FLOOR: u32 = 512;
        // Recovers the middle ground plain halving jumps over. 1024 tokens
        // is a small enough step to be worth the extra probe attempts
        // without turning the search into hundreds of them from a large
        // starting request.
        const REFINE_STEP: u32 = 1024;
        // What must stay free after the probe context is allocated, on a GPU
        // run (skipped entirely on a CPU-only one: no GPU device to have a
        // margin on): the same `--vram-reserve` the load was sized to leave,
        // so the sizer and this probe cannot disagree (`fit::DEFAULT_VRAM_RESERVE_MIB`
        // has the history). It was 12% of the card's total memory until 0.7.80.
        let min_free = config.vram_reserve;

        // 0 means "use the default", matching the fallback every generate
        // call already applies — not a signal to clamp upward. An explicit
        // request below FLOOR is respected as the starting point and simply
        // fails outright if it does not fit, rather than being silently
        // raised.
        let requested = if config.context_size == 0 {
            4096
        } else {
            config.context_size
        };

        // A model loaded with an mmproj can still receive a plain text-only
        // message — `generate`/`generate_streaming` build their context from
        // the micro-batch `--n-ubatch` sets (see `build_ctx_params_with_cache`;
        // llama.cpp's own n_ubatch default, 512, unless raised), same as any other model
        // — as well as one with an image, which `generate_multimodal` sizes to
        // `multimodal_batch_size` instead. The probe must cover whichever of
        // the two is larger, since either is a real request this same loaded
        // model will serve: taking only the (usually smaller) multimodal
        // figure proved a compute-buffer requirement too small for an ordinary
        // text message, which is exactly the gap a 12B Q8 vision model on real
        // hardware exposed: load-time probe passed, first *text* message with
        // no image attached failed with the same OOM the probe was built to
        // catch. Taking only the plain text figure, symmetrically, undersells
        // what a real image needs. `text_ubatch` is the figure
        // `build_ctx_params_with_cache` uses, exactly — probing a larger
        // micro-batch than the real request uses only shrinks the context
        // more than necessary.
        let worst_case_batch = config
            .mmproj_path
            .is_some()
            .then(|| multimodal_batch_size().max(config.text_ubatch()));

        // Why a candidate was rejected — kept so the final error message (if
        // even the floor is rejected) can still name the real cause instead
        // of a placeholder, whether that cause was llama.cpp refusing the
        // allocation outright or the allocation succeeding with too little
        // left over.
        enum ProbeRejection {
            Alloc(String),
            Margin { free: u64, min_free: u64 },
        }
        impl std::fmt::Display for ProbeRejection {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    Self::Alloc(e) => write!(f, "{e}"),
                    Self::Margin { free, min_free } => write!(
                        f,
                        "allocation succeeded but left only {} MiB of GPU memory free \
                         (below the {} MiB --vram-reserve this probe requires)",
                        free >> 20,
                        min_free >> 20
                    ),
                }
            }
        }

        // `Ok(None)` fits (with margin); `Ok(Some(_))` names why it didn't.
        let try_fits = |candidate: u32| -> Result<Option<ProbeRejection>, Box<dyn std::error::Error + Send + Sync>> {
            let ctx_size = NonZeroU32::new(candidate)
                .expect("candidate is never 0: floored at FLOOR, which is nonzero, everywhere it is produced");
            let mut probe_params = build_ctx_params(config, ctx_size);
            if let Some(batch) = worst_case_batch {
                probe_params = probe_params.with_n_batch(batch).with_n_ubatch(batch);
            }
            match model.new_context(backend, probe_params) {
                // Query free/total memory *before* dropping the context —
                // its memory is still held at this point, so this is asking
                // "what would be left over if this candidate were kept."
                Ok(ctx) => {
                    let memory = gpu_memory(config.first_gpu_only);
                    drop(ctx);
                    match memory {
                        Some((free, _)) if free < min_free => {
                            Ok(Some(ProbeRejection::Margin { free, min_free }))
                        }
                        _ => Ok(None),
                    }
                }
                Err(e) => Ok(Some(ProbeRejection::Alloc(e.to_string()))),
            }
        };

        // Phase 1: coarse halving, exactly as before margin/refinement
        // existed, to bracket a working value quickly.
        let mut candidate = requested;
        let mut last_failure = None;
        loop {
            let Some(rejection) = try_fits(candidate)? else {
                break;
            };
            if candidate <= FLOOR {
                let info = scheduler::estimate_kv_memory(
                    model,
                    u64::from(candidate),
                    &config.cache_type_k,
                    &config.cache_type_v,
                );
                let shortfall = match rejection {
                    ProbeRejection::Margin { free, min_free } => Some(min_free.saturating_sub(free)),
                    ProbeRejection::Alloc(_) => None,
                };
                // What moving the KV cache to q8_0 would give back, per side:
                // nothing where a side is already that small or smaller.
                let q8 = cache_type_bytes_per_elem(&KvCacheType::Q8_0);
                let freed = |mib: f64, ct: &KvCacheType| {
                    (mib * (1.0 - q8 / cache_type_bytes_per_elem(ct))).max(0.0)
                };
                let kv_saving_mib = freed(info.kv_k_mib, &config.cache_type_k)
                    + freed(info.kv_v_mib, &config.cache_type_v);
                return Err(context_floor_error(
                    candidate,
                    &rejection.to_string(),
                    shortfall,
                    (kv_saving_mib * 1024.0 * 1024.0) as u64,
                    config.gpu_layers,
                    model.n_layer(),
                    config.mmproj_path.is_some() && projector_uses_gpu(config),
                )
                .into());
            }
            last_failure = Some(candidate);
            candidate = (candidate / 2).max(FLOOR);
        }

        // Phase 2: fine refinement upward from the coarse bracket, in
        // REFINE_STEP steps, stopping at (not reaching) the nearest value
        // phase 1 already knows fails.
        if let Some(known_bad) = last_failure {
            let mut probe = candidate.saturating_add(REFINE_STEP);
            while probe < known_bad {
                if try_fits(probe)?.is_some() {
                    break;
                }
                candidate = probe;
                probe = probe.saturating_add(REFINE_STEP);
            }
        }

        if candidate < requested {
            let info = scheduler::estimate_kv_memory(
                model,
                u64::from(requested),
                &config.cache_type_k,
                &config.cache_type_v,
            );
            let kv_mib = info.kv_k_mib + info.kv_v_mib;
            let msg = format!(
                "--ctx-size {requested} does not fit here (its KV cache alone \
                 needs about {kv_mib:.0} MiB); reduced automatically to \
                 {candidate}, which does. Pass --ctx-size {candidate} yourself \
                 to silence this, or free up VRAM to keep {requested}."
            );
            tracing::warn!("{msg}");
            eprintln!("[EULLM] {msg}");
        }
        Ok(candidate)
    }

    /// Attempt to load the multimodal projector if the config has one and the
    /// `multimodal` cargo feature is enabled. Returns:
    /// - `Ok(None)` if no mmproj was configured (text-only run is intended);
    /// - `Ok(Some(ctx))` if the projector loaded; logs capability flags;
    /// - `Err(...)` if a path was supplied but loading failed (treated as
    ///   a hard configuration error — the user clearly wants multimodal
    ///   and we should not silently degrade).
    #[cfg(feature = "multimodal")]
    fn init_mtmd_optional(
        config: &InferenceConfig,
        model: &LlamaModel,
    ) -> Result<Option<llama_cpp_2::mtmd::MtmdContext>, Box<dyn std::error::Error + Send + Sync>>
    {
        Self::init_mtmd(config, model, None)
    }

    /// [`Self::init_mtmd_optional`], with the tokens an image may take capped
    /// at `max_image_tokens` when given: what the scheduler asks of a
    /// projector whose images must fit one micro-batch
    /// (`scheduler::cap_image_tokens`).
    #[cfg(feature = "multimodal")]
    pub(crate) fn init_mtmd(
        config: &InferenceConfig,
        model: &LlamaModel,
        max_image_tokens: Option<i32>,
    ) -> Result<Option<llama_cpp_2::mtmd::MtmdContext>, Box<dyn std::error::Error + Send + Sync>>
    {
        use llama_cpp_2::mtmd::{MtmdContext, MtmdContextParams};

        let Some(mmproj_path) = config.mmproj_path.as_ref() else {
            return Ok(None);
        };
        if !mmproj_path.exists() {
            return Err(format!(
                "mmproj file not found: {} — multimodal load aborted",
                mmproj_path.display()
            )
            .into());
        }

        // Mirror the text-side GPU policy: offload mmproj to GPU when the
        // text model itself is being offloaded. Threads count carries over
        // for the CPU-side image preprocessing inside mtmd.
        let mut params = MtmdContextParams {
            // Same rule as the text side: a binary with no GPU backend must
            // not ask for one, whatever the config says (`check_gpu_support`).
            // Where sizing or the user put it; otherwise, beside the text
            // model. `has_gpu_backend` applies either way: a decision to use
            // a GPU the binary cannot reach is not one to honour.
            use_gpu: projector_uses_gpu(config),
            print_timings: false,
            n_threads: config.threads as i32,
            ..MtmdContextParams::default()
        };

        // Dynamic-resolution vision models (e.g. Gemma 4) cap image tokens
        // (Gemma4UV defaults to max 280). That low cap aggressively downscales
        // images, hurting hard cases (dark / low-contrast / small subject).
        // EULLM_IMAGE_MAX_TOKENS / EULLM_IMAGE_MIN_TOKENS (environment or
        // .env) let us raise the budget to give the encoder more resolution.
        // `-1` keeps the default. NOTE: very high values can OOM or crash some
        // projectors — raise in moderate steps (e.g. 512, then 1024).
        let env_i32 = |k: &str| crate::settings::var(k).and_then(|v| v.parse::<i32>().ok());
        if let Some(maxt) = env_i32("EULLM_IMAGE_MAX_TOKENS") {
            params.image_max_tokens = maxt;
            tracing::info!("Override image_max_tokens = {maxt} (EULLM_IMAGE_MAX_TOKENS)");
        }
        if let Some(mint) = env_i32("EULLM_IMAGE_MIN_TOKENS") {
            params.image_min_tokens = mint;
            tracing::info!("Override image_min_tokens = {mint} (EULLM_IMAGE_MIN_TOKENS)");
        }
        if let Some(cap) = max_image_tokens {
            params.image_max_tokens = cap;
            if params.image_min_tokens > cap {
                params.image_min_tokens = cap;
            }
        }

        tracing::info!("Loading mmproj projector: {}", mmproj_path.display());
        let path_str = mmproj_path
            .to_str()
            .ok_or("mmproj path is not valid UTF-8")?;
        let ctx = MtmdContext::init_from_file(path_str, model, &params)
            .map_err(|e| format!("Failed to load mmproj: {e}"))?;

        // Log capability flags up front so the user (and our own logs) can
        // see at a glance what this projector enables. `m_rope` was a
        // load-time refusal until 0.7.5-rc6 and is now only a fact worth
        // recording — see `generate_multimodal` for why the guard was wrong.
        let support_vision = ctx.support_vision();
        let support_audio = ctx.support_audio();
        let use_mrope = ctx.decode_use_mrope();
        let use_non_causal = ctx.decode_use_non_causal();
        tracing::info!(
            "mmproj loaded — vision={support_vision} audio={support_audio} \
             m_rope={use_mrope} non_causal={use_non_causal}"
        );

        Ok(Some(ctx))
    }

    /// Generate text from a prompt (blocking, returns all at once).
    pub fn generate(
        &self,
        request: &GenerateRequest,
    ) -> Result<GenerateResult, Box<dyn std::error::Error + Send + Sync>> {
        let _lock = self.ctx_mutex.lock();
        let start = std::time::Instant::now();

        let ctx_size =
            NonZeroU32::new(self.config.context_size).unwrap_or(NonZeroU32::new(4096).unwrap());

        let has_quantized_cache = self.config.cache_type_k != KvCacheType::F16
            || self.config.cache_type_v != KvCacheType::F16;
        let ctx_params = build_ctx_params(&self.config, ctx_size);

        let mut ctx = match self.model.new_context(&self.backend, ctx_params) {
            Ok(c) => c,
            Err(e) if has_quantized_cache => {
                tracing::warn!(
                    "Context creation failed with quantized KV cache, falling back to F16"
                );
                let fallback = build_ctx_params_with_cache(
                    &self.config,
                    ctx_size,
                    KvCacheType::F16,
                    KvCacheType::F16,
                );
                self.model.new_context(&self.backend, fallback)
                    .map_err(|e2| format!("Failed to create context (F16 fallback failed too): {e2}\nOriginal error: {e}"))?
            }
            Err(e) => return Err(format!("Failed to create context: {e}").into()),
        };

        // Tokenize the prompt
        let tokens = self
            .model
            .str_to_token(
                &request.prompt,
                if request.raw {
                    AddBos::Never
                } else {
                    AddBos::Always
                },
            )
            .map_err(|e| format!("Tokenization failed: {e}"))?;

        let tokens_prompt = tokens.len() as u32;

        // Determine effective context budget: per-request num_ctx (clamped
        // to server context_size) or the server default.
        let server_ctx = ctx.n_ctx();
        let effective_ctx = request
            .num_ctx
            .map(|n| n.min(server_ctx))
            .unwrap_or(server_ctx);

        // Validate: prompt must fit in the budget and leave room for at
        // least one output token.
        if tokens_prompt >= effective_ctx {
            return Err(format!(
                "Prompt ({tokens_prompt} tokens) does not fit in context window ({effective_ctx})"
            )
            .into());
        }

        // Cap max_tokens so prompt + output stays within the budget.
        let max_output = effective_ctx - tokens_prompt;
        let max_tokens = request.max_tokens.min(max_output);
        let n_len = (tokens_prompt + max_tokens) as i32;

        // `u32::MAX` is "no limit": the context is the limit, nothing was cut.
        if max_tokens < request.max_tokens && request.max_tokens != u32::MAX {
            tracing::warn!(
                "num_predict capped: requested={}, effective={} (context={}, prompt_tokens={})",
                request.max_tokens,
                max_tokens,
                effective_ctx,
                tokens_prompt,
            );
        }
        tracing::info!(
            "Generate: prompt={} tokens, max_output={}, effective_ctx={}",
            tokens_prompt,
            max_tokens,
            effective_ctx,
        );

        // Prefill in chunks of n_batch tokens. llama.cpp asserts (SIGABRT)
        // if a single decode call processes more tokens than n_batch.
        let prefill_start = std::time::Instant::now();
        {
            let chunk_size = self.config.n_batch as usize;
            let last_idx = tokens.len() - 1;

            for chunk_start in (0..tokens.len()).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(tokens.len());
                let chunk = &tokens[chunk_start..chunk_end];
                let mut prefill_batch = LlamaBatch::new(chunk.len().max(1), 1);

                for (j, token) in chunk.iter().enumerate() {
                    let abs_pos = chunk_start + j;
                    let is_last = abs_pos == last_idx;
                    prefill_batch.add(*token, abs_pos as i32, &[0], is_last)?;
                }

                ctx.decode(&mut prefill_batch)
                    .map_err(|e| format!("Prompt decode failed: {e}"))?;
            }
        }
        let prompt_time = prefill_start.elapsed();
        let eval_start = std::time::Instant::now();

        // Sample tokens — use a small batch (capacity 1) for the decode loop.
        // When a grammar is requested (e.g. format:"json"), we prepend a
        // grammar sampler that constrains the output to valid syntax.
        let mut sampler = sampling::build_sampler(&self.model, request, 1234);

        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut output = String::new();
        // Trailing text that could still grow into a stop or filter sequence.
        // Dropped on EOG (it is a partial turn delimiter), flushed into
        // `output` when the token budget ends the loop (it is real text).
        // It starts as the response prefix, which then goes out with the
        // first piece, through the same stops and filters.
        let mut pending = request.response_prefix.clone();
        let mut n_cur = tokens_prompt as i32;
        let mut tokens_generated: u32 = 0;
        let mut batch = LlamaBatch::new(1, 1);
        // Assume truncation and prove otherwise: the loop can end by exhausting
        // its token budget, and that is the case the API used to misreport as a
        // clean stop.
        let mut stop_reason = StopReason::Length;

        while n_cur <= n_len && tokens_generated < max_tokens {
            // Sample from the last output (-1). After prompt decode there is
            // exactly one output (the final prompt token with logits=true);
            // after single-token decode steps there is also exactly one output.
            let token = sampler.sample(&ctx, -1);

            // Always-on O(1) guard — see `sampled_token_is_corrupt`. A NaN on
            // the chosen token means the forward pass produced nothing usable,
            // and continuing would return garbage that reads as an answer.
            if sampled_token_is_corrupt(&ctx, token) {
                tracing::error!(
                    "sampled token {} has a NaN/Inf logit after {} tokens — aborting \
                     generation. Run with --rust-debug for the full logit scan.",
                    token.0,
                    tokens_generated,
                );
                return Err(corrupt_logits_message().into());
            }

            // End of generation?
            if self.model.is_eog_token(token) {
                stop_reason = StopReason::Stop;
                break;
            }

            // Decode token to text. Stop sequences and filters go through the
            // shared hold-back logic in `output`, the same code the scheduler
            // runs — see that module for the three ways the old per-loop
            // `output.ends_with(stop)` check was wrong.
            match self.model.token_to_piece(token, &mut decoder, true, None) {
                Ok(piece) => match output::process_piece(
                    &mut pending,
                    &request.stop_sequences,
                    &request.filter_sequences,
                    &piece,
                ) {
                    output::PieceOutcome::Emit(text) => output.push_str(&text),
                    output::PieceOutcome::Stop(text) => {
                        output.push_str(&text);
                        stop_reason = StopReason::Stop;
                        break;
                    }
                },
                Err(_) => break,
            }

            // Prepare next batch — reuse the pre-allocated small batch.
            batch.clear();
            batch.add(token, n_cur, &[0], true)?;

            ctx.decode(&mut batch)
                .map_err(|e| format!("Decode failed at token {tokens_generated}: {e}"))?;

            n_cur += 1;
            tokens_generated += 1;
        }

        // The loop ran out of budget rather than hitting a marker: whatever is
        // held back is ordinary text, and dropping it would truncate the answer.
        if matches!(stop_reason, StopReason::Length) {
            output.push_str(&output::flush(&mut pending));
        }

        let duration_ms = start.elapsed().as_millis() as u64;

        Ok(GenerateResult {
            text: output,
            tokens_generated,
            tokens_prompt,
            duration_ms,
            stop_reason,
            stats: AnswerStats {
                prompt_time,
                eval_time: eval_start.elapsed(),
                ..AnswerStats::default()
            },
        })
    }

    /// Generate text with streaming — sends each token through the channel as it's produced.
    ///
    /// The caller receives `StreamEvent::Token(piece)` for each generated piece,
    /// then `StreamEvent::Done { ... }` when generation is complete.
    pub fn generate_streaming(&self, request: &GenerateRequest, tx: mpsc::Sender<StreamEvent>) {
        let _lock = self.ctx_mutex.lock();
        let start = std::time::Instant::now();

        let ctx_size =
            NonZeroU32::new(self.config.context_size).unwrap_or(NonZeroU32::new(4096).unwrap());

        let has_quantized_cache = self.config.cache_type_k != KvCacheType::F16
            || self.config.cache_type_v != KvCacheType::F16;
        let ctx_params = build_ctx_params(&self.config, ctx_size);

        let mut ctx = match self.model.new_context(&self.backend, ctx_params) {
            Ok(c) => c,
            Err(e) if has_quantized_cache => {
                tracing::warn!(
                    "Context creation failed with quantized KV cache, falling back to F16"
                );
                let fallback = build_ctx_params_with_cache(
                    &self.config,
                    ctx_size,
                    KvCacheType::F16,
                    KvCacheType::F16,
                );
                match self.model.new_context(&self.backend, fallback) {
                    Ok(c) => c,
                    Err(e2) => {
                        let _ = tx.blocking_send(StreamEvent::Error(format!(
                            "F16 fallback failed: {e2} (original: {e})"
                        )));
                        return;
                    }
                }
            }
            Err(e) => {
                let info = crate::inference::scheduler::estimate_kv_memory(
                    &self.model,
                    u64::from(self.config.context_size),
                    &self.config.cache_type_k,
                    &self.config.cache_type_v,
                );
                let _ = tx.blocking_send(StreamEvent::Error(context_alloc_error(
                    &e,
                    self.config.context_size,
                    info.kv_k_mib + info.kv_v_mib,
                )));
                return;
            }
        };

        let tokens = match self.model.str_to_token(
            &request.prompt,
            if request.raw {
                AddBos::Never
            } else {
                AddBos::Always
            },
        ) {
            Ok(t) => t,
            Err(e) => {
                let _ = tx.blocking_send(StreamEvent::Error(format!("Tokenization failed: {e}")));
                return;
            }
        };

        let tokens_prompt = tokens.len() as u32;

        // Determine effective context budget (same logic as generate()).
        let server_ctx = ctx.n_ctx();
        let effective_ctx = request
            .num_ctx
            .map(|n| n.min(server_ctx))
            .unwrap_or(server_ctx);

        if tokens_prompt >= effective_ctx {
            let _ = tx.blocking_send(StreamEvent::Error(format!(
                "Prompt ({tokens_prompt} tokens) does not fit in context window ({effective_ctx})"
            )));
            return;
        }

        let max_output = effective_ctx - tokens_prompt;
        let max_tokens = request.max_tokens.min(max_output);
        let n_len = (tokens_prompt + max_tokens) as i32;

        // `u32::MAX` is "no limit": the context is the limit, nothing was cut.
        if max_tokens < request.max_tokens && request.max_tokens != u32::MAX {
            tracing::warn!(
                "num_predict capped: requested={}, effective={} (context={}, prompt_tokens={})",
                request.max_tokens,
                max_tokens,
                effective_ctx,
                tokens_prompt,
            );
        }
        tracing::info!(
            "Stream: prompt={} tokens, max_output={}, effective_ctx={}",
            tokens_prompt,
            max_tokens,
            effective_ctx,
        );

        // Prefill in chunks of n_batch tokens (same fix as generate()).
        let prefill_start = std::time::Instant::now();
        {
            let chunk_size = self.config.n_batch as usize;
            let last_idx = tokens.len() - 1;

            for chunk_start in (0..tokens.len()).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(tokens.len());
                let chunk = &tokens[chunk_start..chunk_end];
                let mut prefill_batch = LlamaBatch::new(chunk.len().max(1), 1);

                for (j, token) in chunk.iter().enumerate() {
                    let abs_pos = chunk_start + j;
                    let is_last = abs_pos == last_idx;
                    if prefill_batch
                        .add(*token, abs_pos as i32, &[0], is_last)
                        .is_err()
                    {
                        let _ =
                            tx.blocking_send(StreamEvent::Error("Failed to build batch".into()));
                        return;
                    }
                }

                if ctx.decode(&mut prefill_batch).is_err() {
                    let _ = tx.blocking_send(StreamEvent::Error("Prompt decode failed".into()));
                    return;
                }
            }
        }
        let prompt_time = prefill_start.elapsed();
        let eval_start = std::time::Instant::now();

        let mut sampler = sampling::build_sampler(&self.model, request, 1234);

        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut full_output = String::new();
        // See the non-streaming path: held-back tail, dropped on EOG, flushed
        // to the client when the token budget is what ended the loop; it
        // starts as the response prefix.
        let mut pending = request.response_prefix.clone();
        let mut n_cur = tokens_prompt as i32;
        let mut tokens_generated: u32 = 0;
        let mut batch = LlamaBatch::new(1, 1);
        // Assume truncation and prove otherwise: the loop can end by exhausting
        // its token budget, and that is the case the API used to misreport as a
        // clean stop.
        let mut stop_reason = StopReason::Length;

        while n_cur <= n_len && tokens_generated < max_tokens {
            let token = sampler.sample(&ctx, -1);

            // Always-on O(1) guard — see `sampled_token_is_corrupt`.
            if sampled_token_is_corrupt(&ctx, token) {
                tracing::error!(
                    "sampled token {} has a NaN/Inf logit after {} tokens — aborting \
                     generation. Run with --rust-debug for the full logit scan.",
                    token.0,
                    tokens_generated,
                );
                let _ = tx.blocking_send(StreamEvent::Error(corrupt_logits_message()));
                return;
            }

            if self.model.is_eog_token(token) {
                stop_reason = StopReason::Stop;
                break;
            }

            // Streaming cannot retract what it has already sent, so stop and
            // filter sequences run through the shared hold-back buffer rather
            // than being cut out of the current piece after the fact. The old
            // code sliced `&piece[..piece.len() - s.len()]`, which sent the
            // first half of a marker split across two tokens and panicked
            // outright when the byte index landed inside a character.
            match self.model.token_to_piece(token, &mut decoder, true, None) {
                Ok(piece) => {
                    full_output.push_str(&piece);
                    match output::process_piece(
                        &mut pending,
                        &request.stop_sequences,
                        &request.filter_sequences,
                        &piece,
                    ) {
                        output::PieceOutcome::Stop(text) => {
                            if !text.is_empty()
                                && tx.blocking_send(StreamEvent::Token(text)).is_err()
                            {
                                return;
                            }
                            stop_reason = StopReason::Stop;
                            break;
                        }
                        output::PieceOutcome::Emit(text) => {
                            if !text.is_empty()
                                && tx.blocking_send(StreamEvent::Token(text)).is_err()
                            {
                                return; // receiver dropped
                            }
                        }
                    }
                }
                Err(_) => break,
            }

            batch.clear();
            if batch.add(token, n_cur, &[0], true).is_err() {
                break;
            }

            if ctx.decode(&mut batch).is_err() {
                let _ = tx.blocking_send(StreamEvent::Error(format!(
                    "Decode failed at token {tokens_generated}"
                )));
                return;
            }

            n_cur += 1;
            tokens_generated += 1;
        }

        // Budget-exhausted end: the held-back tail is real text the client is
        // still owed. On EOG or a stop it is a partial marker and is dropped.
        if matches!(stop_reason, StopReason::Length) {
            let tail = output::flush(&mut pending);
            if !tail.is_empty() && tx.blocking_send(StreamEvent::Token(tail)).is_err() {
                return;
            }
        }

        let duration_ms = start.elapsed().as_millis() as u64;
        let _ = tx.blocking_send(StreamEvent::Done {
            tokens_generated,
            tokens_prompt,
            duration_ms,
            stop_reason,
            stats: AnswerStats {
                prompt_time,
                eval_time: eval_start.elapsed(),
                ..AnswerStats::default()
            },
        });
    }

    /// Multimodal streaming generation: accepts image / audio media alongside
    /// a text prompt, runs the mtmd-aware prefill via `eval_chunks`, then
    /// hands off to the same single-token decode loop as `generate_streaming`.
    ///
    /// The text prompt MUST contain exactly one media marker (`<__media__>`,
    /// see [`llama_cpp_2::mtmd::mtmd_default_marker`]) for each entry in
    /// `media`, in the same order. `media[i]` is the raw bytes of an image
    /// (jpg/png/bmp/gif) or audio file (wav/mp3/flac) —
    /// `MtmdBitmap::from_buffer` auto-detects.
    ///
    /// `media` is oldest first, and a conversation that outgrows the context
    /// loses its oldest attachments first: each is replaced in the prompt by
    /// [`DROPPED_IMAGE_NOTE`] (or the audio one). The newest `pinned` are
    /// never dropped — the current turn's own attachments — and neither is
    /// the most recent one, whatever `pinned` says.
    ///
    /// Returns immediately via `StreamEvent::Error` if multimodal is not
    /// configured for this engine, or the requested modality is not supported
    /// by the loaded projector.
    #[cfg(feature = "multimodal")]
    pub fn generate_multimodal(
        &self,
        request: &GenerateRequest,
        media: &[Vec<u8>],
        pinned: usize,
        tx: mpsc::Sender<StreamEvent>,
    ) {
        let _lock = self.ctx_mutex.lock();
        let start = std::time::Instant::now();

        // ── 1. Guards ───────────────────────────────────────────────────
        // (0.6.1 experiment reverted: rebuilding MtmdContext per request did
        // not change the per-image-type failure — dark/low-contrast/portrait
        // images still degrade identically — so the cause is upstream in the
        // Gemma 4 projector/encoder, not shared mtmd state. Back to the
        // long-lived, load-once projector.)
        let Some(mtmd_cell) = self.mtmd_ctx.as_ref() else {
            let _ = tx.blocking_send(StreamEvent::Error(
                "Multimodal not configured: load the model with a valid mmproj_path".into(),
            ));
            return;
        };
        let mut mtmd_guard = match mtmd_cell.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mtmd_ctx = &mut *mtmd_guard;
        // ── 2-3. Decode the media, tokenize text and media together ──────
        // Within a budget that leaves room for the reply: see
        // `prepare_media_prompt`. `ctx_size`, not the context's `n_ctx`: the
        // context is built after this, sized to the images that stay, and
        // llama.cpp only ever rounds `n_ctx` up — so this target errs toward
        // keeping less, never more. Whether the prompt fits at all is checked
        // against the real context in step 5.
        let ctx_size =
            NonZeroU32::new(self.config.context_size).unwrap_or(NonZeroU32::new(4096).unwrap());
        let target_ctx = request
            .num_ctx
            .map_or(ctx_size.get(), |n| n.min(ctx_size.get()));
        let budget = target_ctx.saturating_sub(reply_reserve(request.max_tokens, target_ctx));
        let MediaPrompt {
            chunks,
            dropped,
            has_image,
            has_audio,
            max_media_tokens,
        } = match prepare_media_prompt(
            mtmd_ctx,
            &self.model,
            &request.prompt,
            media,
            pinned,
            budget,
        ) {
            Ok(prepared) => prepared,
            Err(e) => {
                let _ = tx.blocking_send(StreamEvent::Error(e));
                return;
            }
        };
        let tokens_prompt = chunks.total_tokens() as u32;

        // ── 4. Size the batch to the image that actually arrived ────────
        //
        // A vision encoder uses NON-causal attention, so llama.cpp requires
        // the whole image in one micro-batch (`n_ubatch >= n_tokens`) and the
        // whole call within one batch (`n_tokens_all <= n_batch`). Both are
        // GGML_ASSERTs, which call `abort()` — they do not return an error, so
        // getting this wrong takes the process down and every request with it.
        //
        // It was wrong. The context was built from a fixed 512, documented as
        // "comfortably above a typical single-slice image" from a measurement
        // of Gemma 4 at ~256-300 tokens per slice, while `eval_chunks` was
        // handed `config.n_batch` (2048) — so mtmd packed an image into ONE
        // batch of up to 2048 tokens and passed it to a context that accepted
        // 512. A 1584x1584 photo encodes to 1089 tokens and killed the server:
        // `llama-context.cpp:1722: GGML_ASSERT(n_tokens_all <= cparams.n_batch)
        // failed`. Reported from the field on a Gemma 4 e4b.
        //
        // Neither number could have been right, because neither was derived
        // from the image. The chunks are tokenized above and know exactly how
        // many tokens each media chunk became, so the batch is sized to the
        // largest of them and that same figure is what `eval_chunks` splits
        // by. The two cannot disagree any more.
        // A ceiling so a pathological image cannot ask for a compute buffer
        // that will not fit anywhere. `EULLM_IMAGE_MAX_TOKENS` bounds the
        // encoder itself and is the setting to reach for.
        let mm_batch = match required_media_batch(max_media_tokens, multimodal_batch_size()) {
            Ok(b) => b,
            Err(n) => {
                let _ = tx.blocking_send(StreamEvent::Error(format!(
                    "this image encodes to {n} tokens, past the \
                     {MAX_MEDIA_TOKENS_PER_CHUNK} this build will allocate a \
                     batch for. Send a smaller image, or lower the encoder's \
                     resolution with EULLM_IMAGE_MAX_TOKENS."
                )));
                return;
            }
        };
        if max_media_tokens > multimodal_batch_size() {
            tracing::info!(
                "Media chunk is {max_media_tokens} tokens: raising the batch \
                 from {} to match, since a vision encoder needs the whole \
                 image in one micro-batch",
                multimodal_batch_size(),
            );
        }

        // ── 5. Build context (same code path as generate_streaming) ─────
        let has_quantized_cache = self.config.cache_type_k != KvCacheType::F16
            || self.config.cache_type_v != KvCacheType::F16;

        let mk_params = |ctk, ctv| {
            build_ctx_params_with_cache(&self.config, ctx_size, ctk, ctv)
                .with_n_batch(mm_batch)
                .with_n_ubatch(mm_batch)
        };
        let ctx_params = mk_params(self.config.cache_type_k, self.config.cache_type_v);
        let mut ctx = match self.model.new_context(&self.backend, ctx_params) {
            Ok(c) => c,
            Err(e) if has_quantized_cache => {
                let fallback = mk_params(KvCacheType::F16, KvCacheType::F16);
                match self.model.new_context(&self.backend, fallback) {
                    Ok(c) => c,
                    Err(e2) => {
                        let _ = tx.blocking_send(StreamEvent::Error(format!(
                            "F16 fallback failed: {e2} (original: {e})"
                        )));
                        return;
                    }
                }
            }
            Err(e) => {
                let info = crate::inference::scheduler::estimate_kv_memory(
                    &self.model,
                    u64::from(self.config.context_size),
                    &self.config.cache_type_k,
                    &self.config.cache_type_v,
                );
                let _ = tx.blocking_send(StreamEvent::Error(context_alloc_error(
                    &e,
                    self.config.context_size,
                    info.kv_k_mib + info.kv_v_mib,
                )));
                return;
            }
        };

        // Checked here rather than beside the tokenizer: `n_ctx` is a
        // property of the context, and the context is now built after
        // tokenizing so its batch can be sized to the real image.
        let server_ctx = ctx.n_ctx();
        let effective_ctx = request
            .num_ctx
            .map(|n| n.min(server_ctx))
            .unwrap_or(server_ctx);
        if tokens_prompt >= effective_ctx {
            let _ = tx.blocking_send(StreamEvent::Error(format!(
                "Multimodal prompt ({tokens_prompt} tokens) does not fit in context window ({effective_ctx})"
            )));
            return;
        }

        // ── 6. mtmd-aware prefill: text chunks via llama_decode, media
        //      chunks via mtmd_encode + llama_decode, all handled internally.
        let prefill_start = std::time::Instant::now();
        let new_n_past = match chunks.eval_chunks(
            mtmd_ctx,
            &mut ctx,
            0,
            0,
            // `mm_batch`, NOT `config.n_batch`: this is the size mtmd splits
            // media chunks by, and handing it anything larger than the context
            // accepts is what aborted the process. See step 4.
            mm_batch as i32,
            true, // we want logits on the last token to start sampling
        ) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.blocking_send(StreamEvent::Error(format!(
                    "mtmd eval_chunks failed: {e:?}"
                )));
                return;
            }
        };
        let prompt_time = prefill_start.elapsed();
        let eval_start = std::time::Instant::now();

        let max_output = effective_ctx.saturating_sub(tokens_prompt);
        let max_tokens = request.max_tokens.min(max_output);
        let n_len = (tokens_prompt + max_tokens) as i32;

        tracing::info!(
            "Multimodal stream: media={} ({}), dropped={}, prompt_tokens={}, max_output={}, ctx={}",
            media.len() - dropped,
            match (has_image, has_audio) {
                (true, true) => "image+audio",
                (false, true) => "audio",
                _ => "image",
            },
            dropped,
            tokens_prompt,
            max_tokens,
            effective_ctx,
        );

        // ── 7. Sampler (identical to generate_streaming) ────────────────
        let mut sampler = sampling::build_sampler(&self.model, request, 1234);

        // ── 8. Decode loop (identical pattern to generate_streaming) ────
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut full_output = String::new();
        // See the non-streaming path: held-back tail, dropped on EOG, flushed
        // to the client when the token budget is what ended the loop; it
        // starts as the response prefix.
        let mut pending = request.response_prefix.clone();
        let mut n_cur = new_n_past;
        let mut tokens_generated: u32 = 0;
        let mut batch = LlamaBatch::new(1, 1);
        // Assume truncation and prove otherwise: the loop can end by exhausting
        // its token budget, and that is the case the API used to misreport as a
        // clean stop.
        let mut stop_reason = StopReason::Length;

        while n_cur <= n_len && tokens_generated < max_tokens {
            let token = sampler.sample(&ctx, -1);

            // Always-on O(1) guard — see `sampled_token_is_corrupt`.
            if sampled_token_is_corrupt(&ctx, token) {
                tracing::error!(
                    "sampled token {} has a NaN/Inf logit after {} tokens — aborting \
                     generation. Run with --rust-debug for the full logit scan.",
                    token.0,
                    tokens_generated,
                );
                let _ = tx.blocking_send(StreamEvent::Error(corrupt_logits_message()));
                return;
            }
            if self.model.is_eog_token(token) {
                stop_reason = StopReason::Stop;
                break;
            }

            match self.model.token_to_piece(token, &mut decoder, true, None) {
                Ok(piece) => {
                    full_output.push_str(&piece);
                    // Same shared path as the two text loops. This one also
                    // gains `filter_sequences`, which it never applied at all:
                    // DEFAULT_HARMONY_FILTERS exists to strip `<|channel|>`
                    // scaffolding, and on the multimodal path that scaffolding
                    // was going straight to the user.
                    match output::process_piece(
                        &mut pending,
                        &request.stop_sequences,
                        &request.filter_sequences,
                        &piece,
                    ) {
                        output::PieceOutcome::Stop(text) => {
                            if !text.is_empty()
                                && tx.blocking_send(StreamEvent::Token(text)).is_err()
                            {
                                return;
                            }
                            stop_reason = StopReason::Stop;
                            break;
                        }
                        output::PieceOutcome::Emit(text) => {
                            if !text.is_empty()
                                && tx.blocking_send(StreamEvent::Token(text)).is_err()
                            {
                                return;
                            }
                        }
                    }
                }
                Err(_) => break,
            }

            batch.clear();
            if batch.add(token, n_cur, &[0], true).is_err() {
                break;
            }
            if ctx.decode(&mut batch).is_err() {
                let _ = tx.blocking_send(StreamEvent::Error(format!(
                    "Decode failed at token {tokens_generated}"
                )));
                return;
            }
            n_cur += 1;
            tokens_generated += 1;
        }

        // Budget-exhausted end: hand over the held-back tail (see the text
        // streaming path for why EOG and stop cases drop it instead).
        if matches!(stop_reason, StopReason::Length) {
            let tail = output::flush(&mut pending);
            if !tail.is_empty() && tx.blocking_send(StreamEvent::Token(tail)).is_err() {
                return;
            }
        }

        let duration_ms = start.elapsed().as_millis() as u64;
        let _ = tx.blocking_send(StreamEvent::Done {
            tokens_generated,
            tokens_prompt,
            duration_ms,
            stop_reason,
            stats: AnswerStats {
                prompt_time,
                eval_time: eval_start.elapsed(),
                ..AnswerStats::default()
            },
        });
    }
}

/// The most tokens one image takes with this projector: what it makes of a
/// very large one, preprocessed and tokenized but not encoded. `None` for a
/// projector that reads no images, or one that would not tokenize it.
///
/// llama-server reads the figure from `mtmd_get_memory_usage`, a C++-only
/// call its header marks as unstable; what the projector does with an image
/// past its largest size is the same figure, through the C API.
#[cfg(feature = "multimodal")]
pub(crate) fn image_token_ceiling(mtmd: &mut llama_cpp_2::mtmd::MtmdContext) -> Option<u32> {
    use llama_cpp_2::mtmd::{MtmdBitmap, MtmdInputChunkType, MtmdInputText};
    if !mtmd.support_vision() {
        return None;
    }
    // Past the largest image any projector EuLLM runs scales down from
    // (Gemma 4's is about 1,600 pixels a side).
    let side = 3072u32;
    let bitmap = MtmdBitmap::from_image_data(side, side, &vec![128u8; (side * side * 3) as usize])
        .ok()?;
    let text = MtmdInputText {
        text: llama_cpp_2::mtmd::mtmd_default_marker().to_string(),
        add_special: false,
        parse_special: true,
    };
    let chunks = mtmd.tokenize(text, &[&bitmap]).ok()?;
    (0..chunks.len())
        .filter_map(|i| chunks.get(i))
        .filter(|c| !matches!(c.chunk_type(), MtmdInputChunkType::Text))
        .map(|c| c.n_tokens() as u32)
        .max()
}

/// A multimodal prompt tokenized for mtmd, as [`prepare_media_prompt`] made it.
#[cfg(feature = "multimodal")]
pub(crate) struct MediaPrompt {
    pub chunks: llama_cpp_2::mtmd::MtmdInputChunks,
    /// How many of the oldest attachments gave way to a note.
    pub dropped: usize,
    pub has_image: bool,
    pub has_audio: bool,
    /// The largest image or audio chunk, in tokens: what one micro-batch
    /// must hold, since a media chunk is decoded whole.
    pub max_media_tokens: u32,
}

/// The prompt of a multimodal request, tokenized with its attachments into
/// mtmd's chunks: what the sequential engine (`generate_multimodal`) and the
/// scheduler both read. `Err` is the message for the client.
///
/// The text prompt MUST carry exactly one media marker (`<__media__>`, see
/// [`llama_cpp_2::mtmd::mtmd_default_marker`]) for each entry in `media`, in
/// the same order; `media[i]` is the raw bytes of an image (jpg/png/bmp/gif)
/// or audio file (wav/mp3/flac), which `MtmdBitmap::from_buffer` tells apart.
///
/// `media` is oldest first, and a conversation that outgrows `budget` tokens
/// loses its oldest attachments first: each is replaced in the prompt by
/// [`DROPPED_IMAGE_NOTE`] (or the audio one). The newest `pinned` are never
/// dropped — the current turn's own attachments — and neither is the most
/// recent one, whatever `pinned` says. Whether what is left fits the context
/// is the caller's to check.
#[cfg(feature = "multimodal")]
pub(crate) fn prepare_media_prompt(
    mtmd_ctx: &mut llama_cpp_2::mtmd::MtmdContext,
    model: &LlamaModel,
    prompt: &str,
    media: &[Vec<u8>],
    pinned: usize,
    budget: u32,
) -> Result<MediaPrompt, String> {
    use llama_cpp_2::mtmd::{MtmdBitmap, MtmdInputChunkType, MtmdInputText};

    // No M-RoPE guard here, and the reason is in upstream's own code. The
    // guard assumed a model with multi-dimensional positions needed four
    // positions per token in the decode batch, and that a scalar
    // `batch.add(token, n_cur, ..)` would therefore be wrong. It isn't:
    // `llama_batch_allocr` broadcasts a text batch's single position across
    // all RoPE sections — `src_off = batch.token ? 0 : ..` in
    // `llama-batch.cpp`, with the comment spelling it out — and llama.cpp's
    // reference `mtmd-cli` generates with exactly the same scalar
    // `common_batch_add(batch, token_id, n_past++, {0}, true)`. The image's
    // real 2D positions are set inside `eval_chunks`, which returns an
    // `n_past` already advanced past the whole grid, so decoding resumes at
    // a position the M-RoPE consistency check accepts. Refusing these models
    // cost us every Qwen VL for nothing.
    //
    // Refuse a modality the projector does not support, to fail loudly
    // rather than silently mis-decode. Both checks can apply at once: a
    // conversation can hold a photo from one turn and a voice note from
    // another.
    let has_audio = media.iter().any(|b| media_looks_like_audio(b));
    let has_image = media.iter().any(|b| !media_looks_like_audio(b));
    if has_audio && !mtmd_ctx.support_audio() {
        return Err("This mmproj does not support audio input (vision-only projector)".into());
    }
    if has_image && !mtmd_ctx.support_vision() {
        return Err("This mmproj does not support image input".into());
    }
    // Markers pair with attachments by position, and dropping relies on it to
    // swap an attachment for its note. A mismatch is a caller bug, and mtmd
    // would refuse it anyway with a count and no context.
    let marker = llama_cpp_2::mtmd::mtmd_default_marker();
    let markers = prompt.matches(marker).count();
    if markers != media.len() {
        return Err(format!(
            "The prompt carries {markers} media markers for {} attachments; \
             each attachment needs exactly one",
            media.len()
        ));
    }

    // Decode media bytes into mtmd bitmaps.
    let mut bitmaps: Vec<MtmdBitmap> = Vec::with_capacity(media.len());
    for (i, bytes) in media.iter().enumerate() {
        // llama-cpp-2 0.1.151 added a `placeholder` flag to from_buffer:
        // false = decode and load the actual media (what we need for inference).
        match MtmdBitmap::from_buffer(mtmd_ctx, bytes, false) {
            Ok(mut b) => {
                // The index as id: mtmd copies it onto every chunk made from
                // this bitmap, which is how dropping learns what each
                // attachment costs. Digits never hold the NUL that is the
                // only way this can fail.
                let _ = b.set_id(&i.to_string());
                bitmaps.push(b);
            }
            Err(e) => {
                // `NullResult` on its own tells the caller nothing, and the
                // most common cause is simply an unsupported container: a
                // .webp fails exactly like a corrupt file does. Name the
                // formats so the answer is in the error rather than in the
                // source.
                return Err(format!(
                    "Media #{i} failed to decode ({e:?}). Supported images \
                     are jpg, png, bmp and gif, and audio is wav, mp3 or \
                     flac. Other containers, webp among them, are not \
                     decoded by the multimodal backend."
                ));
            }
        }
    }

    // Tokenize text + media → MtmdInputChunks. The prompt is templated by the
    // caller (turn markers + one <__media__> marker per bitmap) but does NOT
    // include <bos>. `add_special = true` makes mtmd prepend the model's BOS,
    // matching llama.cpp's reference `mtmd-cli` (`add_special = add_bos` on
    // the first turn). Omitting BOS was the bug: Gemma needs it, and without
    // it the model degrades into "wall of text / line art" confabulation on
    // all but the easiest images (the missing-BOS prompt is malformed; strong
    // landscapes survived it, weaker subjects did not). `parse_special =
    // true` so the turn tokens (Gemma <start_of_turn>) are recognised rather
    // than tokenised literally.
    //
    // Every attachment in the conversation rides along on every turn — that
    // is what lets a follow-up question still see the photo — so a long
    // enough conversation outgrows the context. Rather than refuse it, the
    // oldest attachments give way: each is swapped for a note saying one was
    // there, and the prompt is tokenized again. How many must go is estimated
    // in one step from what each one cost, so this is two tokenizations in
    // practice rather than one per attachment, which matters because each
    // preprocesses every image it is handed.
    let budget = budget as usize;
    let pinned = pinned.max(1);
    let mut prompt = prompt.to_string();
    let mut dropped = 0;
    let chunks = loop {
        let bitmap_refs: Vec<&MtmdBitmap> = bitmaps[dropped..].iter().collect();
        let input_text = MtmdInputText {
            text: prompt.clone(),
            add_special: true,
            parse_special: true,
        };
        let chunks = mtmd_ctx
            .tokenize(input_text, &bitmap_refs)
            .map_err(|e| format!("mtmd tokenize failed: {e:?}"))?;
        let total = chunks.total_tokens();
        let kept = bitmaps.len() - dropped;
        if total <= budget || kept <= pinned {
            break chunks;
        }
        let note_tokens = model
            .str_to_token(DROPPED_IMAGE_NOTE, AddBos::Never)
            .map_or(0, |tokens| tokens.len());
        let costs = media_token_costs(&chunks, dropped, kept);
        // At least one: `kept > pinned` here, so one can always go, and an
        // estimate that said none would otherwise loop forever.
        let n = media_to_drop(total, &costs, note_tokens, budget, pinned).max(1);
        tracing::info!(
            "Dropping the {n} oldest of {kept} attachments from the prompt: with \
             them it is {total} tokens, past the {budget} left for it beside the reply"
        );
        for bitmap in &bitmaps[dropped..dropped + n] {
            prompt = prompt.replacen(marker, dropped_media_note(bitmap.is_audio()), 1);
        }
        dropped += n;
    };

    let max_media_tokens = (0..chunks.len())
        .filter_map(|i| chunks.get(i))
        .filter(|c| !matches!(c.chunk_type(), MtmdInputChunkType::Text))
        .map(|c| c.n_tokens() as u32)
        .max()
        .unwrap_or(0);
    Ok(MediaPrompt {
        chunks,
        dropped,
        has_image,
        has_audio,
        max_media_tokens,
    })
}

fn num_cpus() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn llama_cpps_log_is_shown_only_when_rust_log_names_it() {
        assert!(!llama_log_wanted(None));
        assert!(!llama_log_wanted(Some("eullm=info")));
        assert!(!llama_log_wanted(Some("debug")));
        assert!(llama_log_wanted(Some("eullm=info,llama-cpp-2=info")));
    }

    #[test]
    fn llama_cpps_errors_are_logged_unless_rust_log_says_otherwise() {
        assert_eq!(log_filter(None), "eullm=info,llama-cpp-2=error");
        assert_eq!(log_filter(Some(" ")), "eullm=info,llama-cpp-2=error");
        assert_eq!(
            log_filter(Some("eullm=debug")),
            "eullm=debug,llama-cpp-2=error"
        );
        assert_eq!(log_filter(Some("debug")), "debug,llama-cpp-2=error");
        assert_eq!(
            log_filter(Some("eullm=info,llama-cpp-2=info")),
            "eullm=info,llama-cpp-2=info"
        );
    }

    /// The filter keeps llama.cpp's errors and nothing else of it, which
    /// is what the bindings ask it about each line (their target is
    /// `llama-cpp-2`).
    #[test]
    fn the_filter_lets_through_llama_cpps_errors_only() {
        use tracing::Level;
        use tracing_subscriber::layer::SubscriberExt;
        let filter = tracing_subscriber::EnvFilter::new(log_filter(Some("eullm=info")));
        let subscriber = tracing_subscriber::registry().with(filter);
        tracing::subscriber::with_default(subscriber, || {
            assert!(tracing::event_enabled!(target: "llama-cpp-2", Level::ERROR));
            assert!(!tracing::event_enabled!(target: "llama-cpp-2", Level::WARN));
            assert!(!tracing::event_enabled!(target: "llama-cpp-2", Level::INFO));
            assert!(tracing::event_enabled!(target: "eullm::api", Level::INFO));
        });
    }

    /// What `--moe-cache auto` keeps free after growing: the prefetch's slots,
    /// their compute need and a margin, and never less than the reserve.
    #[test]
    fn the_cache_grows_only_to_where_the_reserve_stays_free() {
        // Slots of 1 GiB: 1 GiB + 800 MiB + 256 MiB, above the 1 GiB reserve.
        assert_eq!(grow_kept_bytes(GIB, GIB), GIB + 800 * MIB + 256 * MIB);
        // A small reserve is not what decides.
        assert_eq!(grow_kept_bytes(GIB, 256 * MIB), GIB + 800 * MIB + 256 * MIB);
        // Slots so small that the reserve is the larger: the reserve wins.
        assert_eq!(grow_kept_bytes(64 * MIB, 2 * GIB), 2 * GIB + 256 * MIB);
        // Without slots the reserve and the margin are all that is kept
        // (8% of the card and the margin before 0.7.80).
        assert_eq!(grow_kept_bytes(0, GIB), GIB + 256 * MIB);
        assert_eq!(grow_kept_bytes(0, 4 * GIB), 4 * GIB + 256 * MIB);
    }

    /// A cache the context cannot be made beside comes down to the largest
    /// size it can, in the planner's steps, and never below the smallest.
    #[test]
    fn a_cache_too_large_for_its_context_comes_down_to_the_largest_that_fits() {
        const STEP: u64 = 256 * MIB;
        let min = crate::fit::MOE_CACHE_MIN_BYTES;
        let probes = std::cell::Cell::new(0);
        // GLM-5.3-Flash on one GCD: 52 GiB planned, 2.75 GiB too much.
        let fits = |bytes: u64| {
            probes.set(probes.get() + 1);
            bytes <= 49 * GIB + 256 * MIB
        };
        assert_eq!(
            largest_fitting(min, 52 * GIB, STEP, fits),
            Some(49 * GIB + 256 * MIB)
        );
        // Bisection: a handful of contexts made, not one per step.
        assert!(probes.get() <= 9, "{} probes", probes.get());
        // Only the smallest fits.
        assert_eq!(
            largest_fitting(min, 52 * GIB, STEP, |b| b <= min),
            Some(min)
        );
        // Not even the smallest: the planned size stays and the load fails.
        assert_eq!(largest_fitting(min, 52 * GIB, STEP, |_| false), None);
        // Nothing between the smallest and the planned size.
        assert_eq!(largest_fitting(min, min, STEP, |_| true), None);
        // The step below the planned size, when everything below fits.
        assert_eq!(
            largest_fitting(min, 52 * GIB, STEP, |b| b < 52 * GIB),
            Some(52 * GIB - STEP)
        );
    }

    /// Without flash attention the scores of a micro-batch against the whole
    /// context are kept free beside the cache; with it, nothing.
    #[test]
    fn attention_without_flash_attention_keeps_its_scores_free() {
        assert_eq!(attention_scratch_bytes(true, 32, 512, 65_536), 0);
        assert_eq!(attention_scratch_bytes(false, 32, 512, 65_536), 2 * GIB);
    }

    /// The cache grows into what is free beyond what is kept, and shrinks
    /// when the planned one leaves less, whether the context fails or is made
    /// with too little beside it.
    #[test]
    fn the_cache_grows_into_free_vram_and_shrinks_when_too_little_is_left() {
        let kept = 2 * GIB;
        // Each GiB of cache takes a GiB of what is free.
        let card =
            |free_without_cache: u64| move |bytes: u64| free_without_cache.checked_sub(bytes);
        // Room to spare: 4.5 GiB free beside the planned 7 GiB, 2.5 beyond
        // the 2 kept, and the cache takes them.
        assert_eq!(
            sized_moe_cache(7 * GIB, 20 * GIB, kept, card(11 * GIB + GIB / 2)),
            9 * GIB + GIB / 2
        );
        // No more than the most the cache can take.
        assert_eq!(
            sized_moe_cache(7 * GIB, 7 * GIB, kept, card(20 * GIB)),
            7 * GIB
        );
        // Flash attention off: the context is made with 203 MiB left. The
        // cache comes down to where 2 GiB less the margin stay free.
        let after = sized_moe_cache(7 * GIB, 20 * GIB, kept, card(7 * GIB + 203 * MIB));
        assert!(after < 7 * GIB, "{after}");
        assert!(7 * GIB + 203 * MIB - after >= kept - 256 * MIB);
        // The context cannot be made with the planned cache at all.
        let fails_above = |bytes: u64| (bytes <= 5 * GIB).then_some(kept);
        assert_eq!(
            sized_moe_cache(7 * GIB, 20 * GIB, kept, fails_above),
            5 * GIB
        );
        // Not even the smallest leaves enough: the planned size stays.
        assert_eq!(
            sized_moe_cache(7 * GIB, 20 * GIB, kept, |_| Some(0)),
            7 * GIB
        );
    }

    /// Sizing, the context probe and the companion check read one number.
    #[test]
    fn a_default_config_keeps_the_default_reserve() {
        assert_eq!(
            InferenceConfig::default().vram_reserve,
            crate::fit::DEFAULT_VRAM_RESERVE_BYTES
        );
    }

    /// The margin rejection exactly as the probe prints it.
    fn margin_text(free: u64, min_free: u64) -> String {
        format!(
            "allocation succeeded but left only {} MiB of GPU memory free \
             (below the {} MiB --vram-reserve this probe requires)",
            free >> 20,
            min_free >> 20
        )
    }

    /// The report this was written for, number for number: 10% free on a
    /// 16 GiB card after a 512-token context, whose f16 KV cache is 128 MiB,
    /// every layer of the model on the GPU and its projector there too. The
    /// old message sent that user to `--ctx-size` and to KV quantization; the
    /// first was already at its floor and the second gives back 60 MiB of the
    /// 328 missing. Neither may appear as advice, and both real levers must.
    /// `--n-ubatch` reaches the context as asked, and never past `n_batch`,
    /// which llama.cpp requires to hold it: the command line raises the batch
    /// instead of letting the micro-batch be cut down without a word.
    #[test]
    fn the_micro_batch_never_exceeds_the_batch() {
        assert_eq!(InferenceConfig::default().text_ubatch(), DEFAULT_N_UBATCH);
        let raised = InferenceConfig {
            n_batch: batch_for_ubatch(2048, 4096),
            n_ubatch: 4096,
            ..Default::default()
        };
        assert_eq!(raised.text_ubatch(), 4096);
        let built_by_hand = InferenceConfig {
            n_batch: 2048,
            n_ubatch: 4096,
            ..Default::default()
        };
        assert_eq!(built_by_hand.text_ubatch(), 2048);
        assert_eq!(
            batch_for_ubatch(2048, 512),
            2048,
            "a smaller micro-batch leaves the batch alone"
        );
    }

    #[test]
    fn at_the_floor_only_the_levers_that_can_close_the_gap_are_named() {
        // 1.6 GiB free where 328 MiB more were required (a 12% floor of a
        // 16 GiB card, as the report had it; the reserve is 1 GiB now, so the
        // card here is one with a larger `--vram-reserve`).
        let free = 16 * GIB / 10;
        let min_free = free + 328 * MIB;
        let shortfall = min_free - free;
        let kv_saving = (128.0 * (1.0 - (34.0 / 32.0) / 2.0) * MIB as f64) as u64;
        let msg = context_floor_error(
            512,
            &margin_text(free, min_free),
            Some(shortfall),
            kv_saving,
            -1,
            64,
            true,
        );

        assert!(
            msg.contains(&margin_text(free, min_free)),
            "the cause, verbatim: {msg}"
        );
        assert!(msg.contains("328 MiB short"), "{msg}");
        assert!(msg.contains("A smaller --ctx-size cannot help"), "{msg}");
        assert!(!msg.contains("Lower it with --ctx-size"), "{msg}");
        assert!(msg.contains("--gpu-layers (it offloads all 64)"), "{msg}");
        assert!(msg.contains("--no-mmproj-offload"), "{msg}");
        assert!(
            !msg.contains("--cache-type-k"),
            "60 MiB cannot close a 328 MiB gap: {msg}"
        );
    }

    /// When the gap is small enough, quantizing the KV cache does close it,
    /// and then it is a lever like the others.
    #[test]
    fn kv_quantization_is_offered_only_when_it_reaches_the_shortfall() {
        let msg = context_floor_error(512, "r", Some(40 * MIB), 60 * MIB, -1, 64, false);
        assert!(
            msg.contains("--cache-type-k q8_0 --cache-type-v q8_0"),
            "{msg}"
        );
        assert!(msg.contains("about 60 MiB"), "{msg}");

        // Already quantized: nothing to give back, nothing to offer.
        let msg = context_floor_error(512, "r", Some(MIB), 0, -1, 64, false);
        assert!(!msg.contains("--cache-type-k"), "{msg}");
    }

    /// llama.cpp refusing the allocation outright says nothing about how far
    /// short it was, so no figure is invented and KV quantization, which can
    /// only be judged against a figure, is not offered.
    #[test]
    fn an_outright_refusal_invents_no_shortfall() {
        let msg = context_floor_error(512, "failed to allocate", None, 999 * MIB, 20, 64, false);
        assert!(msg.contains(": failed to allocate."), "{msg}");
        assert!(!msg.contains("MiB short"), "{msg}");
        assert!(!msg.contains("--cache-type-k"), "{msg}");
        assert!(msg.contains("(it offloads 20 of 64)"), "{msg}");
        assert!(
            !msg.contains("--no-mmproj-offload"),
            "no projector on the GPU: {msg}"
        );
    }

    /// The runtime error, for a context the user configured, keeps its
    /// advice: there a smaller `--ctx-size` is exactly the lever.
    #[test]
    fn the_runtime_error_still_points_at_ctx_size() {
        let msg = context_alloc_error(&"null", 131072, 17_000.0);
        assert!(msg.contains("Lower it with --ctx-size"), "{msg}");
    }

    // A binary with no GPU backend used to print "All inference will run on
    // CPU" and then hand llama.cpp n_gpu_layers=1000 anyway. Harmless where
    // there is no backend to offload to; on macOS ggml compiles Metal by
    // default regardless of our features, so it offloaded the whole model
    // onto Intel and AMD GPUs that produce wrong results (issue #140).
    // The warning and the request must agree.
    #[test]
    fn gpu_layers_are_forced_to_zero_when_no_backend_is_compiled() {
        if has_gpu_backend() {
            assert_eq!(check_gpu_support(-1), -1, "offload-all must survive");
            assert_eq!(check_gpu_support(35), 35, "explicit count must survive");
        } else {
            assert_eq!(check_gpu_support(-1), 0, "offload-all must be refused");
            assert_eq!(check_gpu_support(35), 0, "explicit count must be refused");
        }
        // Asking for nothing is honoured either way.
        assert_eq!(check_gpu_support(0), 0);
    }

    // The old default (a fixed seq_id, or a hardcoded 1234 on the
    // sequential-fallback path) made every unseeded request through a given
    // slot fully deterministic, unlike Ollama's real -1-seed (random)
    // behavior. Two calls in the same nanosecond are astronomically
    // unlikely, so this is a meaningful check, not a flaky one.
    #[test]
    fn random_seed_fallback_is_not_a_fixed_value() {
        let a = random_seed_fallback(1234);
        let b = random_seed_fallback(1234);
        assert_ne!(
            a, b,
            "seed fallback must not collapse to the `fallback` argument"
        );
    }

    // Real smoke test, not just "does it compile": llama_print_system_info()
    // is a pure FFI call into ggml (no backend/model init needed), so this
    // actually exercises the CStr conversion against the real linked
    // llama.cpp and prints what it returns — verifying the mechanism this
    // session's CI-verified-but-runtime-unconfirmed AVX2 build gap needed.
    #[test]
    fn cpu_features_summary_returns_real_content() {
        let summary = cpu_features_summary();
        println!("cpu_features_summary(): {summary}");
        assert!(
            !summary.is_empty() && summary != "unknown (llama_print_system_info returned null)",
            "expected real content from llama_print_system_info, got: {summary:?}"
        );
    }
}

#[cfg(test)]
mod kv_cache_naming_tests {
    use super::*;

    #[test]
    fn cache_type_name_round_trips_through_the_parser() {
        // The names are printed in messages users copy back onto a command
        // line, so every one of them has to parse.
        for t in [
            KvCacheType::F16,
            KvCacheType::F32,
            KvCacheType::Q8_0,
            KvCacheType::Q4_0,
            KvCacheType::Q4_1,
            KvCacheType::Q5_0,
            KvCacheType::Q5_1,
        ] {
            let name = cache_type_name(t);
            assert_eq!(
                parse_cache_type(name).unwrap(),
                t,
                "'{name}' must parse back to the type it names"
            );
        }
    }

    #[test]
    fn only_four_bit_key_caches_are_flagged() {
        // q8_0 keys with a q4_0 value cache is the aggressive-but-usable
        // combination; it must not be warned about, or the warning becomes
        // noise and stops being read.
        assert!(is_four_bit(KvCacheType::Q4_0));
        assert!(is_four_bit(KvCacheType::Q4_1));
        for t in [
            KvCacheType::F16,
            KvCacheType::F32,
            KvCacheType::Q8_0,
            KvCacheType::Q5_0,
            KvCacheType::Q5_1,
        ] {
            assert!(!is_four_bit(t), "{t:?} is not a 4-bit type");
        }
    }
}

#[cfg(test)]
mod no_flash_attn_v_correction_tests {
    use super::*;

    #[test]
    fn a_quantized_value_cache_becomes_f16_without_flash_attention() {
        for v in [KvCacheType::Q4_0, KvCacheType::Q4_1, KvCacheType::Q5_0, KvCacheType::Q5_1, KvCacheType::Q8_0] {
            assert_eq!(correct_kv_cache_v_for_no_flash_attn(v, false), (KvCacheType::F16, true), "{v:?}");
            assert_eq!(correct_kv_cache_v_for_no_flash_attn(v, true), (v, false), "{v:?} with flash attention");
        }
        for v in [KvCacheType::F16, KvCacheType::F32] {
            assert_eq!(correct_kv_cache_v_for_no_flash_attn(v, false), (v, false), "{v:?}");
        }
    }
}

#[cfg(test)]
mod kv_cache_k_correction_tests {
    use super::*;

    #[test]
    fn four_bit_keys_are_raised() {
        for k in [KvCacheType::Q4_0, KvCacheType::Q4_1] {
            let (out, corrected) = correct_kv_cache_k(k);
            assert!(corrected, "{k:?} must be corrected");
            assert_eq!(out, KvCacheType::Q8_0);
        }
    }

    #[test]
    fn q4_0_keys_are_raised_without_flash_attention_too() {
        // Gibberish on every machine of issue #140 once 0.9.50 stopped
        // turning them into f16 keys by accident (see correct_kv_cache_k).
        assert_eq!(
            correct_kv_cache_k(KvCacheType::Q4_0),
            (KvCacheType::Q8_0, true)
        );
    }

    #[test]
    fn q4_1_keys_are_raised_without_flash_attention_too() {
        // One answer in 18 ran to the token limit on issue #140's 5,390 runs
        // (see correct_kv_cache_k).
        assert_eq!(
            correct_kv_cache_k(KvCacheType::Q4_1),
            (KvCacheType::Q8_0, true)
        );
    }

    #[test]
    fn everything_else_passes_through_untouched() {
        for k in [
            KvCacheType::F16,
            KvCacheType::F32,
            KvCacheType::Q8_0,
            KvCacheType::Q5_0,
            KvCacheType::Q5_1,
        ] {
            let (out, corrected) = correct_kv_cache_k(k);
            assert!(!corrected, "{k:?} must not be corrected");
            assert_eq!(out, k);
        }
    }

    #[test]
    fn the_correction_is_idempotent() {
        // Applying it to its own output must not keep changing things.
        let (once, _) = correct_kv_cache_k(KvCacheType::Q4_0);
        let (twice, corrected) = correct_kv_cache_k(once);
        assert!(!corrected);
        assert_eq!(once, twice);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod physical_core_tests {
    use super::*;

    #[test]
    fn counts_cores_not_hyperthreads() {
        // A 2-core/4-thread part: two logical CPUs share each core id.
        let cpuinfo = "\
processor\t: 0
physical id\t: 0
core id\t\t: 0

processor\t: 1
physical id\t: 0
core id\t\t: 1

processor\t: 2
physical id\t: 0
core id\t\t: 0

processor\t: 3
physical id\t: 0
core id\t\t: 1
";
        assert_eq!(parse_physical_cores(cpuinfo), Some(2));
    }

    #[test]
    fn counts_across_sockets() {
        // Same core ids on two packages must not collapse into one.
        let cpuinfo = "\
processor\t: 0
physical id\t: 0
core id\t\t: 0

processor\t: 1
physical id\t: 1
core id\t\t: 0
";
        assert_eq!(parse_physical_cores(cpuinfo), Some(2));
    }

    #[test]
    fn the_last_block_counts_even_without_a_trailing_blank_line() {
        let cpuinfo = "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0";
        assert_eq!(parse_physical_cores(cpuinfo), Some(1));
    }

    #[test]
    fn absent_topology_yields_none_rather_than_zero() {
        // Many ARM kernels omit `core id` entirely. Answering 0 there would be
        // worse than admitting we don't know and using the logical count.
        let cpuinfo = "processor\t: 0\nBogoMIPS\t: 108.00\n\nprocessor\t: 1\n";
        assert_eq!(parse_physical_cores(cpuinfo), None);
        assert_eq!(parse_physical_cores(""), None);
    }

    #[test]
    fn the_default_never_exceeds_the_cpus_the_process_may_use() {
        // A 64-core node with the job bound to 7 CPUs.
        assert_eq!(thread_default(Some(64), 7), 7);
        // A 6-core/12-thread machine, unrestricted: the physical cores.
        assert_eq!(thread_default(Some(6), 12), 6);
        assert_eq!(thread_default(None, 8), 8);
        assert_eq!(thread_default(Some(0), 0), 1);
    }

    #[test]
    fn the_default_is_sane_on_whatever_machine_runs_the_tests() {
        let t = default_thread_count();
        assert!(t >= 1, "must never be zero");
        assert!(
            t <= logical_core_count(),
            "physical cores ({t}) cannot exceed logical ({})",
            logical_core_count()
        );
    }
}

#[cfg(test)]
mod think_filter_tests {
    use super::*;

    // The exact bytes Gemma 4 12B produced on a real multimodal request. The
    // no-newline form was in the list, this one was not, and the scaffolding
    // reached the user because filtering is literal substring matching.
    #[test]
    fn the_gemma_channel_preamble_with_a_newline_is_filtered() {
        let filters: Vec<String> = default_filters(true);
        let mut pending = String::new();
        let piece = "<|channel>thought\n<channel|>A small metallic device.";
        match output::process_piece(&mut pending, &[], &filters, piece) {
            output::PieceOutcome::Emit(out) => {
                assert!(!out.contains("<|channel>"), "leaked opener: {out:?}");
                assert!(!out.contains("<channel|>"), "leaked closer: {out:?}");
                assert!(
                    out.contains("A small metallic device."),
                    "ate the answer: {out:?}"
                );
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    // A block WITH content between the tags must still pass through: the UI
    // renders it as a reasoning section, and scrubbing the bare delimiters used
    // to leave the reasoning as naked text with no marker.
    #[test]
    fn a_channel_block_carrying_content_is_left_alone() {
        let filters: Vec<String> = default_filters(true);
        let mut pending = String::new();
        let piece = "<|channel>thought\nreasoning here<channel|>answer";
        match output::process_piece(&mut pending, &[], &filters, piece) {
            output::PieceOutcome::Emit(out) => {
                assert!(out.contains("reasoning here"), "{out:?}");
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    #[test]
    fn think_true_leaves_the_tags_alone() {
        let f = default_filters(true);
        assert!(!f.iter().any(|s| s.contains("think")), "{f:?}");
        assert_eq!(f.len(), DEFAULT_HARMONY_FILTERS.len());
    }

    #[test]
    fn think_false_strips_stray_think_tags() {
        let f = default_filters(false);
        assert!(f.iter().any(|s| s == "</think>"));
        assert!(f.iter().any(|s| s == "<think>"));
    }

    #[test]
    fn an_answer_read_in_its_format_keeps_the_markers_the_format_reads() {
        for think in [true, false] {
            let kept = keep_format_markers(default_filters(think), true);
            assert!(!kept.iter().any(|s| s == "<|message|>"), "{kept:?}");
            assert_eq!(kept.len(), default_filters(think).len() - 1);
            assert!(kept.iter().any(|s| s == "<|image>"));
            assert_eq!(think, !kept.iter().any(|s| s == "<think>"));
        }
    }

    #[test]
    fn without_a_format_every_marker_is_still_filtered() {
        let filters = default_filters(true);
        assert_eq!(keep_format_markers(filters.clone(), false), filters);
        // Every marker kept for a format is one the filters would remove.
        for marker in FORMAT_MARKERS {
            assert!(DEFAULT_HARMONY_FILTERS.contains(marker), "{marker}");
        }
    }

    // The Harmony filters exist independently of thinking and must survive
    // either way; this is the regression that a naive rewrite would cause.
    #[test]
    fn the_harmony_filters_are_present_in_both_modes() {
        for think in [true, false] {
            let f = default_filters(think);
            for expected in DEFAULT_HARMONY_FILTERS {
                assert!(
                    f.iter().any(|s| s == expected),
                    "{expected} missing with think={think}"
                );
            }
        }
    }
}

#[cfg(test)]
mod stop_reason_tests {
    use super::*;

    #[test]
    fn the_api_strings_are_what_ollama_and_openai_expect() {
        // These land verbatim in `done_reason` and `finish_reason`, and clients
        // branch on them — "length" is how a caller learns to ask for more.
        assert_eq!(StopReason::Stop.as_api_str(), "stop");
        assert_eq!(StopReason::Length.as_api_str(), "length");
    }

    #[test]
    fn a_generate_result_carries_its_reason() {
        // Guards the field being dropped in a refactor: the whole point is that
        // the non-streaming path can distinguish the two, which it could not
        // before because the API hardcoded "stop" in eleven places.
        let r = GenerateResult {
            text: "x".into(),
            tokens_generated: 1,
            tokens_prompt: 1,
            duration_ms: 1,
            stop_reason: StopReason::Length,
            stats: AnswerStats::default(),
        };
        assert_eq!(r.stop_reason.as_api_str(), "length");
    }

    // ── preopened_thinking ──────────────────────────────────────────────────

    #[test]
    fn a_preopened_think_tag_is_returned_with_the_whitespace_after_it() {
        // Qwen3.6's template shape: generation prompt then a forced-open block.
        let p = "<|im_start|>assistant\n<think>\n";
        assert_eq!(super::preopened_thinking(p, "<think>"), "<think>\n");
        // Spark-X2.5's: the tag with nothing after it.
        let p = "<｜start▁of▁sentence｜><|Bot|><think>";
        assert_eq!(super::preopened_thinking(p, "<think>"), "<think>");
    }

    #[test]
    fn a_prompt_without_an_open_block_has_nothing_to_send() {
        // Plain ChatML generation prompt.
        let p = "<|im_start|>assistant\n";
        assert_eq!(super::preopened_thinking(p, "<think>"), "");

        // The suppressed forms: Qwen3's pre-closed empty block, and
        // Spark-X2.5's bare closing tag.
        let p = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(super::preopened_thinking(p, "<think>"), "");
        let p = "<｜start▁of▁sentence｜><|Bot|></think>";
        assert_eq!(super::preopened_thinking(p, "<think>"), "");

        // A think tag somewhere in history is not a pre-opened block.
        let p = "<|im_start|>user\nsay <think> back<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(super::preopened_thinking(p, "<think>"), "");
    }

    #[test]
    fn a_template_that_declares_no_tag_opens_nothing() {
        let p = "<|im_start|>assistant\n";
        assert_eq!(super::preopened_thinking(p, ""), "");
    }

    // ── DynamicOaiTemplate::parse_output ────────────────────────────────────
    //
    // The parse side is model-free, so the full FFI round trip runs in CI.
    // With no parser llama.cpp substitutes a pure content parser: everything — thinking tags included — passes through
    // as content, verbatim. Reasoning and tool-call extraction live in the
    // PEG parser the template render derives, which needs a real GGUF, so
    // that half is validated on hardware; what CI pins down here is the FFI
    // round trip and the fallback semantics.

    fn content_only_template() -> super::DynamicOaiTemplate {
        super::DynamicOaiTemplate {
            prompt: String::new(),
            parser: None,
        }
    }

    #[test]
    fn parse_output_without_a_parser_keeps_think_tags_inline() {
        let parsed = content_only_template()
            .parse_output("<think>weigh the options</think>The answer is 4.")
            .expect("parse must succeed");
        assert_eq!(parsed.content, "<think>weigh the options</think>The answer is 4.");
        assert_eq!(parsed.reasoning_content, None);
        assert!(parsed.tool_calls.is_empty());
    }

    // ── calls_out_of_the_reasoning ──────────────────────────────────────────

    #[test]
    fn a_call_written_inside_the_reasoning_becomes_the_answer_s() {
        let message = ParsedChatMessage {
            content: String::new(),
            reasoning_content: Some(
                "Let me read the file.\n<tool_call>\n<function=read>\n<parameter=filePath>\n\
                 /w/sky1942.py\n</parameter>\n</function>\n</tool_call>"
                    .into(),
            ),
            tool_calls: Vec::new(),
        };
        let out = super::calls_out_of_the_reasoning(message);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "read");
        assert!(out.tool_calls[0].arguments.contains("sky1942.py"));
        assert_eq!(
            out.reasoning_content.as_deref(),
            Some("Let me read the file.")
        );
    }

    #[test]
    fn an_answer_with_text_or_calls_keeps_its_reasoning_as_it_is() {
        let reasoning = "<tool_call>\n<function=read>\n<parameter=p>\nx\n</parameter>\n\
                         </function>\n</tool_call>";
        let with_text = ParsedChatMessage {
            content: "Here it is.".into(),
            reasoning_content: Some(reasoning.into()),
            tool_calls: Vec::new(),
        };
        let out = super::calls_out_of_the_reasoning(with_text);
        assert!(out.tool_calls.is_empty());
        assert_eq!(out.reasoning_content.as_deref(), Some(reasoning));

        let thought_only = ParsedChatMessage {
            content: String::new(),
            reasoning_content: Some("Nothing to call.".into()),
            tool_calls: Vec::new(),
        };
        let out = super::calls_out_of_the_reasoning(thought_only);
        assert!(out.tool_calls.is_empty());
        assert_eq!(out.reasoning_content.as_deref(), Some("Nothing to call."));
    }

    #[test]
    fn calls_the_parser_dropped_are_taken_from_the_whole_output() {
        let text = "Let me continue reading the file in chunks.\n</think>\n\n<tool_call>\n\
                    {\"name\": \"read\", \"arguments\": {\"filePath\": \"/w/sky1942.py\", \"offset\": 120}}\n\
                    </tool_call>";
        let read = ParsedChatMessage {
            content: String::new(),
            reasoning_content: Some("Let me continue reading the file in chunks.".into()),
            tool_calls: Vec::new(),
        };
        let out = super::calls_from_the_whole_output(read, text);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "read");
        let arguments: serde_json::Value =
            serde_json::from_str(&out.tool_calls[0].arguments).unwrap();
        assert_eq!(arguments["offset"], 120);
        assert_eq!(
            out.reasoning_content.as_deref(),
            Some("Let me continue reading the file in chunks.")
        );
        assert!(out.content.is_empty());
    }

    #[test]
    fn an_output_without_a_call_block_is_left_as_read() {
        let read = ParsedChatMessage {
            content: "Done.".into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        };
        let out = super::calls_from_the_whole_output(read, "Done.");
        assert!(out.tool_calls.is_empty());
        assert_eq!(out.content, "Done.");
    }

    // ── extract_native_tool_calls ───────────────────────────────────────────

    /// The exact output from #334's failing second round, byte for byte from
    /// the reporter's server log: both PEG parse modes rejected it, and this
    /// extractor is the reason the call still reaches the client structured.
    #[test]
    fn extracts_the_exact_block_the_peg_parser_rejected_in_334() {
        let text = "<tool_call>\n<function=search_files>\n<parameter=file_pattern>\n*.java\n</parameter>\n<parameter=pattern>\ngetAccountType\\(\\)\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = super::extract_native_tool_calls(text);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search_files");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["file_pattern"], "*.java");
        assert_eq!(args["pattern"], "getAccountType\\(\\)");
    }

    #[test]
    fn extractor_keeps_surrounding_text_as_content() {
        let text = "Let me search for that.\n<tool_call>\n<function=grep>\n<parameter=q>\nfoo\n</parameter>\n</function>\n</tool_call>\nDone.";
        let (content, calls) = super::extract_native_tool_calls(text);
        assert_eq!(content, "Let me search for that.\n\nDone.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "grep");
    }

    #[test]
    fn extractor_leaves_ill_formed_blocks_alone() {
        // No closing tag: nothing extracted, nothing swallowed.
        let text = "before <tool_call><function=x><parameter=a>1</parameter>";
        let (content, calls) = super::extract_native_tool_calls(text);
        assert_eq!(content, text);
        assert!(calls.is_empty());

        // No function name: block kept as text.
        let text2 = "<tool_call>just prose</tool_call>";
        let (content2, calls2) = super::extract_native_tool_calls(text2);
        assert_eq!(content2, text2);
        assert!(calls2.is_empty());
    }

    #[test]
    fn extractor_handles_multiple_calls_in_order() {
        let text = "<tool_call><function=a><parameter=k>1</parameter></function></tool_call>\n<tool_call><function=b></function></tool_call>";
        let (content, calls) = super::extract_native_tool_calls(text);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
        assert_eq!(calls[1].arguments, "{}");
    }

    #[test]
    fn parse_output_plain_text_passes_through() {
        let parsed = content_only_template()
            .parse_output("Just an answer, no thinking block.")
            .expect("parse must succeed");
        assert_eq!(parsed.content, "Just an answer, no thinking block.");
        assert_eq!(parsed.reasoning_content, None);
        assert!(parsed.tool_calls.is_empty());
    }
}

#[cfg(test)]
mod media_batch_tests {
    use super::*;

    // The case that took the server down: a 1584x1584 photo through Gemma 4's
    // projector is 1089 tokens, and the batch was a fixed 512. A vision
    // encoder needs its whole image in one micro-batch, so the batch has to
    // follow the image, never the other way round.
    #[test]
    fn the_batch_grows_to_hold_the_image() {
        assert_eq!(required_media_batch(1089, 512), Ok(1089));
    }

    // A small image does not shrink the batch below the floor: the floor also
    // has to cover the text prefill this same context will serve.
    #[test]
    fn a_small_image_leaves_the_floor_alone() {
        assert_eq!(required_media_batch(300, 512), Ok(512));
        assert_eq!(required_media_batch(0, 512), Ok(512));
    }

    // Refusing with a message beats allocating a compute buffer that cannot
    // fit, and beats an abort() either way.
    #[test]
    fn an_absurd_image_is_refused_not_allocated_for() {
        assert_eq!(
            required_media_batch(MAX_MEDIA_TOKENS_PER_CHUNK + 1, 512),
            Err(MAX_MEDIA_TOKENS_PER_CHUNK + 1)
        );
        // Exactly at the ceiling is still served.
        assert_eq!(
            required_media_batch(MAX_MEDIA_TOKENS_PER_CHUNK, 512),
            Ok(MAX_MEDIA_TOKENS_PER_CHUNK)
        );
    }

    // Raising EULLM_IMAGE_MAX_TOKENS raises the floor, and the result must
    // still be at least as large as the image.
    #[test]
    fn a_raised_floor_still_never_undercuts_the_image() {
        for floor in [512, 1024, 2048, 4096] {
            for image in [0, 300, 1089, 4000] {
                let got = required_media_batch(image, floor).unwrap();
                assert!(got >= image, "batch {got} must hold an image of {image}");
                assert!(got >= floor, "batch {got} must not fall below {floor}");
            }
        }
    }

    // ── Attachments across turns ─────────────────────────────────────────

    // The Ollama default is "unbounded", and a quarter of the context is
    // what that turns into; an explicit, smaller cap is taken as given.
    #[cfg(feature = "multimodal")]
    #[test]
    fn the_reply_reserve_is_the_cap_asked_for_up_to_a_quarter_of_the_context() {
        assert_eq!(reply_reserve(u32::MAX, 4096), 1024);
        assert_eq!(reply_reserve(256, 4096), 256);
        assert_eq!(reply_reserve(0, 4096), 0);
    }

    #[cfg(feature = "multimodal")]
    #[test]
    fn nothing_is_dropped_while_the_prompt_is_within_budget() {
        assert_eq!(media_to_drop(3000, &[1000, 1000], 30, 3072, 1), 0);
        assert_eq!(media_to_drop(3072, &[1000, 1000], 30, 3072, 1), 0);
    }

    // The case this exists for: a third photo arrives in a 4096-token
    // conversation and only the oldest has to make room for it.
    #[cfg(feature = "multimodal")]
    #[test]
    fn the_oldest_attachment_goes_first_and_only_as_many_as_needed() {
        // 3500 tokens, target 3072: dropping the first (1000 → a 30-token
        // note) leaves 2530, enough.
        assert_eq!(media_to_drop(3500, &[1000, 1000, 1000], 30, 3072, 1), 1);
        // Needing more than one takes them in order.
        assert_eq!(media_to_drop(4000, &[500, 500, 500, 500], 30, 3072, 1), 2);
    }

    // The note is not free: dropping an attachment saves its cost minus the
    // note's, which for a short clip is little, and the count must follow
    // that rather than assume each drop frees its whole cost.
    #[cfg(feature = "multimodal")]
    #[test]
    fn the_note_replacing_an_attachment_is_counted() {
        // 3100 tokens, target 3072. Dropping a 40-token clip for a 30-token
        // note saves 10: 3090, still over, so the next one goes too.
        assert_eq!(media_to_drop(3100, &[40, 40, 1000], 30, 3072, 1), 2);
    }

    // The current turn's attachments are what the question is about: they
    // stay even when the prompt is still over its target without them, and
    // the context check that follows is what refuses it.
    #[cfg(feature = "multimodal")]
    #[test]
    fn pinned_attachments_are_never_dropped() {
        assert_eq!(media_to_drop(9000, &[1000, 1000, 1000], 30, 3072, 2), 1);
        assert_eq!(media_to_drop(9000, &[1000, 1000], 30, 3072, 2), 0);
        assert_eq!(media_to_drop(9000, &[1000], 30, 3072, 5), 0);
        assert_eq!(media_to_drop(9000, &[], 30, 3072, 1), 0);
    }

    #[test]
    fn audio_is_told_apart_from_images_by_its_container() {
        assert!(media_looks_like_audio(b"RIFF\x24\x00\x00\x00WAVEfmt "));
        assert!(media_looks_like_audio(b"ID3\x04\x00"));
        assert!(media_looks_like_audio(b"fLaC\x00\x00"));
        assert!(media_looks_like_audio(&[0xFF, 0xFB, 0x90, 0x00])); // bare MP3 frame
        assert!(!media_looks_like_audio(&[0xFF, 0xD8, 0xFF, 0xE0])); // JPEG
        assert!(!media_looks_like_audio(b"\x89PNG\r\n\x1a\n"));
        assert!(!media_looks_like_audio(b"GIF89a"));
        assert!(!media_looks_like_audio(b"BM"));
        assert!(!media_looks_like_audio(&[]));
    }

    #[test]
    fn a_dropped_attachment_is_named_for_what_it_was() {
        assert_eq!(dropped_media_note(false), DROPPED_IMAGE_NOTE);
        assert_eq!(dropped_media_note(true), DROPPED_AUDIO_NOTE);
        // One line each: the note sits at the head of a message, in place of
        // the marker, and a line break inside it would split that message's
        // text around it.
        assert!(!DROPPED_IMAGE_NOTE.contains('\n'));
        assert!(!DROPPED_AUDIO_NOTE.contains('\n'));
    }
}
