//! The EuLLM engine: the `eullm` binary's whole program, and a library for
//! programs that build their own binary around it (see [`extensions`]).
//!
//! This file is the library's root, not the binary's: `src/bin/eullm.rs`
//! calls [`main`]. It kept its name so that the history of the command line,
//! which lives here, did not move.

mod api;
mod audit;
mod banner;
mod chat_template;
mod finetune;
mod model_tokens;
mod fit;
mod gguf_patch;
mod inference;
mod lineedit;
mod llama_archs;
mod load_progress;
mod models;
mod monitor;
mod mtp;
mod picker;
mod gpu_split;
mod readahead;
mod registry;
mod settings;
mod tools;
mod ui;
mod update;
mod vram_claims;

pub mod extensions;

/// Run the engine with what `registry` adds, the command line and all else
/// as `eullm` itself: what an embedding program's `main` calls instead of
/// [`main`]. See [`extensions`].
pub fn run_with_extensions(registry: extensions::ExtensionRegistry) {
    if !extensions::install(registry) {
        eprintln!("eullm: extensions were installed twice; keeping the first");
    }
    main();
}

use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use models::{ModelStore, catalog};
use crate::models::pull::hf_ref_to_model_id;

use crate::inference::{BatchScheduler, InferenceConfig, InferenceEngine, SchedulerConfig};
use crate::lineedit::{Line, LineReader};

// Cross-platform default pidfile location. On Unix `/tmp` always exists and
// is the canonical place; on Windows there is no `/tmp`, so we fall back to
// the current working directory (the daemon writer will create the file
// there). The path is materialised at clap-parse time, so it must be a
// compile-time `&'static str`.
#[cfg(unix)]
const DEFAULT_PIDFILE: &str = "/tmp/eullm.pid";
#[cfg(not(unix))]
const DEFAULT_PIDFILE: &str = "eullm.pid";

// `eullm -V` output reflects the build variant so users immediately know
// which backend they are running, e.g.
//   eullm 0.5.8 (CUDA)
//   eullm 0.5.8 (Metal)
//   eullm 0.5.8 (CPU)
// Only one branch matches per build: the release matrix builds one backend
// each, and a local build may add Vulkan to CUDA or ROCm for a second card
// of another vendor.
// The git commit this binary was built from (see build.rs) — the crate
// version alone doesn't say which commit on an unreleased branch a build
// came from, and "did you actually rebuild with the fix" was costing real
// back-and-forth during hands-on debugging on real hardware.
#[cfg(all(feature = "cuda", not(feature = "vulkan")))]
const VERSION_STRING: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (CUDA) [",
    env!("EULLM_GIT_HASH"),
    "]"
);
#[cfg(feature = "metal")]
const VERSION_STRING: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (Metal) [",
    env!("EULLM_GIT_HASH"),
    "]"
);
#[cfg(all(feature = "rocm", not(feature = "vulkan")))]
const VERSION_STRING: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (ROCm) [",
    env!("EULLM_GIT_HASH"),
    "]"
);
#[cfg(all(feature = "vulkan", not(feature = "cuda"), not(feature = "rocm")))]
const VERSION_STRING: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (Vulkan) [",
    env!("EULLM_GIT_HASH"),
    "]"
);
// Two backends in one build: an NVIDIA or AMD card on its own backend and
// another vendor's on Vulkan, each card used once (`fit::gpu_devices`).
#[cfg(all(feature = "cuda", feature = "vulkan"))]
const VERSION_STRING: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (CUDA+Vulkan) [",
    env!("EULLM_GIT_HASH"),
    "]"
);
#[cfg(all(feature = "rocm", feature = "vulkan"))]
const VERSION_STRING: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (ROCm+Vulkan) [",
    env!("EULLM_GIT_HASH"),
    "]"
);
#[cfg(not(any(
    feature = "cuda",
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
)))]
const VERSION_STRING: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (CPU) [",
    env!("EULLM_GIT_HASH"),
    "]"
);

/// Build the `run` command implied by a choice made in the interactive picker.
///
/// This was three hand-written `Commands::Run { .. }` literals, one per picker
/// outcome, each restating all twenty-seven defaults. They were a fourth copy
/// of the same list: a default changed in the `#[arg]` attribute stayed wrong
/// here, silently, because nothing compares the two. Asking clap to parse
/// `eullm run <model>` returns the same value with the defaults clap actually
/// documents, so there is one source for them again.
///
/// `--fit` is the single deliberate difference, and since 0.6.80 it means
/// less than it used to: sizing is on by default everywhere, so what the
/// picker adds is only the *explicit* form — the one that asks for
/// confirmation before a partial split. The picker only opens on an
/// interactive terminal, where there is someone to answer.
fn picker_run(model: &str) -> Commands {
    // `--` first: a model name or path beginning with a dash would otherwise
    // be read as a flag.
    let mut cmd = Cli::parse_from(["eullm", "run", "--", model])
        .command
        .expect("`eullm run <model>` always parses to a subcommand");
    if let Commands::Run { opts, .. } = &mut cmd {
        opts.fit = true;
    }
    cmd
}

// ── Help ────────────────────────────────────────────────────────────────────
//
// `eullm --help` ends with how to start, the options most launches use and the
// settings that are not flags; `run` and `serve` end with examples and the same
// settings. `help_tests` checks every option and setting they name against the
// parser and the code, so the help cannot advertise what does not exist.

/// The settings read from the environment or `.env`, at the end of
/// `eullm --help`, `eullm run --help` and `eullm serve --help`. A macro rather
/// than a const so that `concat!` can join it to each command's examples.
macro_rules! settings_help {
    () => {
        "Settings that are not options, read from the environment, else from a .env
file in the folder eullm starts from (the startup log says which was used):
  EULLM_MODELS_DIR               where models are downloaded [~/.eullm/models]
  EULLM_MODEL_LIBRARIES          other programs' model folders, ;-separated,
                                 read where they are and never changed
  EULLM_ALLOWED_IPS              who may connect besides this machine: IPs and
                                 subnets, comma-separated [this machine only]
  EULLM_API_KEYS                 require a key: id:secret[:rpm=N],...
  EULLM_API_KEYS_FILE            the same, one key per line of a file
  EULLM_ALLOWED_ORIGINS          web pages on other hosts that may call the API
  EULLM_AUDIT_DIR                where the audit trail goes [~/.eullm/audit]
  EULLM_METRICS_DIR              where the Monitor's history goes, a file a
                                 day; off keeps it in memory [~/.eullm/metrics]
  EULLM_METRICS_RETENTION_DAYS   days of history kept, 1 to 366 [30]
  EULLM_PROFILE_DIR              where what was learned of this machine is kept
                                 (eullm tuning); off learns it again at every
                                 start [~/.eullm/profiles]
  EULLM_ADMIN_KEY                only whoever has it (X-Admin-Key) downloads,
                                 deletes and unloads models and administers
                                 the Monitor's history
  EULLM_ALLOWED_MODELS           the only models a request may name,
                                 comma-separated [any in the folder]
  EULLM_METRICS_TOKEN            serves /metrics (Prometheus) to whoever sends
                                 it as a bearer token
  EULLM_WEB_ALLOWED_DOMAINS      --web fetches from these domains only
  EULLM_WEB_ALLOW_HTTP=1         --web fetches http pages too, not only https
  EULLM_WEB_ALLOW_PRIVATE_HOSTS=1  --web fetches from private addresses too
  EULLM_ALLOW_MODEL_PATHS=1      a request may name a GGUF file by its path
  EULLM_DECISION_POLICY          a JSON file of rules for /v1/systemone
  EULLM_DECISION_TRACES          a folder where /v1/systemone keeps decisions
  EULLM_DOWNLOAD_CONNECTIONS     connections per download, 1 to 16 [8]
  EULLM_DRAFT_BY_SURE            lengths such as 2,5: how many DFlash2 drafts to check
                                 at each step, by how sure the draft is of them; off
                                 for never [2,5 with --mtp auto on an NVIDIA card]
  EULLM_IMAGE_MAX_TOKENS         most tokens an image is read as (finer detail)
  EULLM_IMAGE_MIN_TOKENS         fewest tokens an image is read as
  EULLM_MOE_CACHE_COUNTS         1 reports what drafting reads from the expert cache
  EULLM_NO_PRO_HINTS=1           the chat's admin menu does not point to
                                 EuLLM Pro; 0 shows it [shown in released
                                 binaries and Docker images, not in a build
                                 from source]
  HF_TOKEN                       a Hugging Face token, for gated models
  RUST_LOG                       what the log shows [eullm=info]"
    };
}

/// What `eullm --help` shows after the commands.
const TOP_AFTER_HELP: &str = concat!(
    "Start:
  eullm                                      choose a model from a menu
  eullm run qwen3-8b                         a model of the EuLLM catalog
  eullm run hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M  a GGUF repo on Hugging Face
  eullm run ./model.gguf                     a GGUF file
  eullm serve                                no model: each request names one
A model is downloaded the first time it runs. While eullm runs, the chat is at
http://localhost:11435, the API at http://localhost:11434 (Ollama's) and
http://localhost:11434/v1 (OpenAI's).

The options of run and serve used most (all of them: eullm run --help):
  -c, --ctx-size <N|auto>        tokens of context, split among --batch-size
                                 [4096]
      --batch-size <N>           requests answered at the same time [1]
  -t, --threads <N>              CPU threads [one per physical core]
      --keep-alive <DURATION>    unload a model idle this long: 10m, 1h [never]
      --web                      fetch the pages linked in a message
  -p, --port <PORT>              port of the API [11434]
      --ui-port <PORT>           port of the chat [11435]
      --no-ui                    no chat in the browser: the API only
      --cli                      run: chat in the terminal, no browser
      --gpu-layers <N>           at most N layers on the GPU, 0: none [what fits]
      --cache-type-k <TYPE>      KV cache for keys: f16, q8_0 (half) ... [f16]
      --cache-type-v <TYPE>      KV cache for values, the same types [f16]
      --cpu-moe                  a MoE model's experts in RAM, the rest on the GPU
      --moe-cache <auto|MIB|off> experts in RAM, the most used ones in VRAM
      --mtp <auto|off|N>         faster writing with a model's MTP head [auto]
      --max-loaded-models <N>    models loaded at the same time [1]
      --default-model <NAME>     the model of a request that names none
      --embedding-model <NAME>   load an embedding model too, for RAG
      --daemon                   run in the background, log in ~/.eullm/logs

",
    settings_help!(),
    "

More: eullm help <command>, and docs/quickstart.md and docs/engine.md in
github.com/eullm/eullm."
);

/// What `eullm run --help` shows after the options.
const RUN_AFTER_HELP: &str = concat!(
    "Examples:
  eullm run qwen3-8b
  eullm run hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M -c 32768 --batch-size 2
  eullm run ./model.gguf --cli --no-ui
  eullm run qwen3.6-35b-a3b -c 16384 --cache-type-k q8_0 --cache-type-v q8_0
  eullm run ./model.gguf --daemon

",
    settings_help!()
);

/// What `eullm serve --help` shows after the options.
const SERVE_AFTER_HELP: &str = concat!(
    "Examples:
  eullm serve
  eullm serve --default-model qwen3-8b --keep-alive 10m
  eullm serve -c 16384 --batch-size 4 --max-loaded-models 2
  eullm serve --no-ui --daemon
A request names its model (\"model\": \"qwen3-8b\"), loaded the first time it is
asked for: a model `eullm list` shows, or NAME for /models/NAME.gguf or
/data/models/NAME.gguf; a path to a GGUF only with EULLM_ALLOW_MODEL_PATHS=1.

",
    settings_help!()
);

/// What `eullm pull --help` shows after the options.
const PULL_AFTER_HELP: &str = "Examples:
  eullm pull qwen3-8b
  eullm pull hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M
  eullm pull https://example.eu/models/model-Q4_K_M.gguf
Downloads go to EULLM_MODELS_DIR [~/.eullm/models]; HF_TOKEN in the environment
or .env opens gated Hugging Face repos. The catalog's models: eullm pull with no
model, in a terminal, or the chat's Model hub.";

#[derive(Parser)]
#[command(name = "eullm")]
#[command(about = "eullm — sovereign LLM runtime for Europe")]
#[command(long_about = "eullm — sovereign LLM runtime for Europe

Runs GGUF models on this machine's GPU or CPU: a chat in the browser and in the
terminal, an API that Ollama and OpenAI clients use as they are, and an audit
trail of every answer. No telemetry.")]
#[command(version = VERSION_STRING)]
#[command(after_help = TOP_AFTER_HELP)]
struct Cli {
    /// Subcommand to run. When omitted in an interactive terminal, an
    /// interactive picker opens so the user can choose a local model, a
    /// catalog model, or paste a custom path/URL.
    #[command(subcommand)]
    command: Option<Commands>,
}

/// The headings of `eullm run --help` and `eullm serve --help`, in the order
/// they appear. The options most launches use have none: they come first,
/// under "Options". Within a heading the options keep the order of the fields
/// of [`RuntimeOpts`], and a heading's place is that of its first field.
const HELP_GPU: &str = "GPU and memory";
const HELP_MOE: &str = "MoE models whose experts do not all fit in VRAM";
const HELP_GPUS: &str = "Several GPUs";
const HELP_MTP: &str = "Faster writing: multi-token prediction (MTP)";
const HELP_HYBRID: &str = "Hybrid models (Qwen3.5, Qwen3.6): reusing a conversation";
const HELP_MEDIA: &str = "Images and audio";
const HELP_MODELS: &str = "More than one model";
const HELP_BACKGROUND: &str = "In the background";
const HELP_DEBUG: &str = "Diagnostics";

/// Flags shared by `run` and `serve`.
///
/// `CLAUDE.md` makes it mandatory that a flag added to `Run` is added to
/// `Serve` in the same change, because the two field lists were maintained by
/// hand and had already drifted in production: `cache_type_k`, `cache_type_v`
/// and `gpu_layers` existed only on `Run`, so every model `serve` loaded was
/// forced into fixed defaults with no way to override them. That rule is a
/// human guard over a structural problem — it holds exactly as long as the
/// next person remembers it.
///
/// Flattening one struct into both subcommands makes the divergence impossible
/// rather than forbidden: a flag added here exists on both, with the same
/// default and the same help text, and there is no second place to forget.
///
/// Nothing stays out any more. The two flags that once did are both here:
/// `batch_size`, whose two defaults (1 for `run`, 8 for `serve`) became one
/// when eight slots were found to give each request an eighth of
/// `--ctx-size`; and `--fit`/`--fit-strict`, since every load `serve` makes
/// is sized too (`api::AppState::load_generation_model`). A flag that
/// reaches a model `serve` loads must still be carried there through
/// `api::ServeConfig` by hand — see `engine/CLAUDE.md`.
///
/// Each doc comment opens with one short line, which is what `-h` shows; the
/// paragraphs after it are for `--help`. The order of the fields is the order
/// of the help (see [`HELP_GPU`]).
#[derive(clap::Args, Debug, PartialEq)]
struct RuntimeOpts {
    /// Context in tokens, split among --batch-size
    ///
    /// The context window, in tokens, or `auto` (also `0`): the largest window,
    /// up to what the model was trained for and 131072, that still keeps every
    /// layer on the GPU, never below 4096. For a dense model; a MoE model, a
    /// launch with `--mtp` or with `--no-fit` takes 4096 and says so. `auto`
    /// sizes the model `eullm run` loads; with `serve` it is 4096 for the
    /// models it loads, unless a request sets num_ctx.
    #[arg(
        short,
        long,
        value_name = "N|auto",
        default_value_t = 4096,
        value_parser = fit::parse_ctx_size
    )]
    ctx_size: u32,

    /// Requests answered at once, each with ctx-size / N
    ///
    /// Maximum concurrent requests served by the continuous-batching
    /// scheduler, up to 64; 0 answers them one after another without it.
    ///
    /// `--ctx-size` is the *total* KV budget and is split evenly across these
    /// slots, so per-sequence context is `ctx_size / batch_size`. One slot is
    /// therefore the only default that cannot surprise anyone: the request
    /// gets the whole window that was asked for.
    ///
    /// `serve` used to default to 8. With the 4096 default context that is 512
    /// tokens per request — which a reasoning model spends before it finishes
    /// thinking, so the answer stops mid-sentence and is reported as
    /// `done_reason="length"`. Nothing about that points back at a flag nobody
    /// set. Concurrency is worth having and worth asking for: raise this to
    /// 4–16 when using the engine as a backend for simultaneous users, and
    /// raise `--ctx-size` with it.
    #[arg(long, value_name = "N", default_value_t = 1)]
    batch_size: usize,

    /// CPU threads [default: one per physical core]
    ///
    /// The default is one thread per physical core (per performance core on
    /// Apple Silicon), never more than the CPUs this process may run on (the
    /// ones a Slurm job, a container or `taskset` gives it): threads past the
    /// cores that can run them made writing about 60% slower.
    #[arg(short, long, value_name = "N")]
    threads: Option<u32>,

    /// Unload a model idle this long: 30s, 10m, 2h [default: never]
    ///
    /// How long to keep a model resident after its last use, before
    /// unloading it to free VRAM/RAM. Accepts a duration ("5m", "30s",
    /// "2h") or a bare number of seconds. Applies to the generation models,
    /// the embedding model and the decision model (each loaded on demand by a
    /// request that names it), independently, and is a *default*: a request's
    /// own `keep_alive` field overrides it for that load.
    ///
    /// Unset by default — matches every release before this flag existed,
    /// where nothing unloaded a model on its own. Set it to make an
    /// idle GPU actually go idle: without it, a model loaded once and left
    /// untouched keeps the card's memory clocks up indefinitely (see
    /// `docs/arm-cix-p1-cpu-profile.md`'s note on why VRAM occupancy itself
    /// isn't the cost — an active CUDA context is).
    #[arg(long, value_name = "DURATION")]
    keep_alive: Option<String>,

    /// Fetch the pages linked in a message, for the model to read
    ///
    /// URLs in user messages are fetched and their content is injected into
    /// the prompt before inference, within the context left: ctx_size minus
    /// the prompt minus 512 tokens kept for the answer. https only, from
    /// public addresses, unless the EULLM_WEB_* settings say otherwise (see
    /// below).
    #[arg(long)]
    web: bool,

    /// Port of the API (Ollama and OpenAI)
    #[arg(short, long, default_value_t = 11434)]
    port: u16,

    /// Not implemented yet: a port in use stops the launch with an error, and
    /// the help says how to free it. Hidden until it does what it says.
    #[arg(long, hide = true)]
    replace: bool,

    /// Port of the chat in the browser
    ///
    /// Separate from the API port so the API surface on --port stays pure.
    #[arg(long, value_name = "PORT", default_value_t = 11435)]
    ui_port: u16,

    /// At most N layers on the GPU, 0 none [default: as many as fit]
    ///
    /// -1 is every layer, 0 none (the CPU only). This is an upper bound, not a
    /// fixed count: automatic sizing still runs and may offload fewer if that
    /// is all that fits, so a number chosen for one model cannot run the next
    /// one out of VRAM. Use --no-fit to force a count past the estimate.
    #[arg(long, value_name = "N", allow_hyphen_values = true, help_heading = HELP_GPU)]
    gpu_layers: Option<i32>,

    /// Don't size the offload to the free VRAM: --gpu-layers as given
    ///
    /// Never size the GPU offload automatically (the pre-0.6.80 behaviour).
    /// Wins over --fit.
    #[arg(long, conflicts_with = "fit", help_heading = HELP_GPU)]
    no_fit: bool,

    /// Ask before a partial GPU load (sizing is on anyway)
    ///
    /// Auto-fit GPU layers to available VRAM. Probes free VRAM and the
    /// model's layer count, then offloads as many layers as fit.
    ///
    /// **On by default** since 0.6.80: without sizing, a model larger than
    /// the free VRAM dies with an out-of-memory error at load, while with
    /// it the worst case is a slower partial split — a default that picks
    /// the crash is the wrong default. Passing --fit explicitly changes
    /// one thing: on an interactive terminal a partial split asks for
    /// confirmation, because you asked to be involved in the decision.
    /// Automatic sizing never asks; it applies the split and logs it.
    ///
    /// Turned off by --no-fit. A --gpu-layers of your own is a ceiling it
    /// keeps to, not an off switch. When VRAM cannot be read (no GPU)
    /// automatic sizing stays silent and --gpu-layers is used as-is.
    #[arg(long, help_heading = HELP_GPU)]
    fit: bool,

    /// Refuse to load a model that does not fit whole on the GPU
    ///
    /// Refuse to load (instead of offloading a partial split or falling back)
    /// when the model does not fully fit on the GPU. On `serve`, a refused
    /// load surfaces as an error to the API caller. A MoE model is not
    /// refused: one whose experts do not fit loads with them in RAM (the
    /// expert cache by default where it gains, see --moe-cache, or the usual
    /// split), as its own sizing decides first.
    #[arg(long, help_heading = HELP_GPU)]
    fit_strict: bool,

    /// MiB of VRAM kept free beside the model
    ///
    /// The scratch the card needs while generating, and what other processes
    /// take (a desktop on the same card). Sizing (`--fit`, the expert cache)
    /// leaves it, and the load refuses a context that would leave less. The
    /// same amount on a 16 GB card and on a 96 GB one, because what it covers
    /// does not grow with the card. Lower it on a card nothing else uses (the
    /// least is 256), raise it on one that drives a display or is shared with
    /// other programs. `--fit-target` is the same setting under
    /// llama-server's name.
    #[arg(
        long,
        visible_alias = "fit-target",
        value_name = "MIB",
        default_value_t = fit::DEFAULT_VRAM_RESERVE_MIB,
        value_parser = fit::parse_vram_reserve,
        help_heading = HELP_GPU
    )]
    vram_reserve: u32,

    /// Keys' KV cache: f16, q8_0, q4_0, q4_1, q5_0, q5_1, f32
    ///
    /// q8_0 takes half the memory of f16 for a very small quality cost: room
    /// for a longer --ctx-size. Key caches that produce nonsense are raised to
    /// q8_0 and the log says so: four-bit keys, q4_0 and q4_1.
    #[arg(long, value_name = "TYPE", default_value = "f16", help_heading = HELP_GPU)]
    cache_type_k: String,

    /// Values' KV cache, the same types as for keys
    ///
    /// Values tolerate quantization better than keys: q4_0 values with q8_0
    /// keys is a reasonable trade at long context. A quantized value cache
    /// needs flash attention: with --no-flash-attn it is f16.
    #[arg(long, value_name = "TYPE", default_value = "f16", help_heading = HELP_GPU)]
    cache_type_v: String,

    /// Turn flash attention off (it is on by default)
    #[arg(long, help_heading = HELP_GPU)]
    no_flash_attn: bool,

    /// Prompt tokens per decode call
    ///
    /// llama.cpp's `n_batch`: how many tokens of a prompt one decode call
    /// takes while the prompt is read. --n-ubatch is how many of them the GPU
    /// reads in one pass.
    #[arg(long, value_name = "N", default_value_t = 2048, help_heading = HELP_GPU)]
    n_batch: u32,

    /// Prompt tokens the GPU reads in one pass [default: 512]
    ///
    /// Physical micro-batch: how many prompt tokens the GPU processes in
    /// one pass (llama.cpp's `n_ubatch`; default 512, llama.cpp's own, and
    /// 2048 for a model loaded with an expert cache, see --moe-cache).
    /// Raise it, to 2048-8192, for an MoE model whose experts do not all
    /// fit in VRAM: the experts kept in RAM are copied to the GPU once per
    /// micro-batch of a prompt, so a 32k-token prompt read 512 tokens at a
    /// time copies them 64 times, and 4096 at a time, 8. The compute buffer
    /// grows with it, and --fit makes room for it by keeping fewer layers'
    /// experts on the GPU: answers are written a little slower. Raises
    /// --n-batch to the same value when that is smaller.
    #[arg(
        long,
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(32..=16_384),
        help_heading = HELP_GPU
    )]
    n_ubatch: Option<u32>,

    /// One KV cache for all the --batch-size slots (experimental)
    ///
    /// One KV cache for every sequence (llama.cpp's `--kv-unified`) instead of
    /// one per sequence, with several slots (`--batch-size` above 1).
    /// Experimental, off by default. With one cache per sequence llama.cpp
    /// splits a decode step into one pass of the model for every run of
    /// consecutive slot numbers among the answering sequences, so a slot left
    /// out of a step (waiting for its prompt, or idle) splits it in two; one
    /// cache takes any slots in one pass, and its attention reads every
    /// sequence's cells, masked. Measured on an MI250X: 1-4% faster with
    /// short requests that come and go, 2-7% slower with sixteen at once,
    /// 38-45% slower with 32k-token contexts.
    #[arg(long, help_heading = HELP_GPU)]
    kv_unified: bool,

    /// Read the model into memory instead of mapping its file
    ///
    /// Expert tensors kept in RAM (by --moe-cache, --cpu-moe, --n-cpu-moe or
    /// the --fit split) then go to memory the GPU driver has pinned, which the
    /// card copies from directly; from a mapped file each copy goes through
    /// a staging buffer of the driver's, which the expert cache's copies
    /// measured at 9 GB/s on an RTX 5070 Ti over PCIe 4.0 x16. Loading reads
    /// the whole file up front, and memory pinned for the experts cannot be
    /// swapped out: the RAM has to hold them. --moe-cache does this by itself
    /// when the RAM can spare the experts.
    #[arg(long, help_heading = HELP_GPU)]
    no_mmap: bool,

    /// Keep the model file mapped where eullm would read it into memory
    ///
    /// Where --moe-cache would read the model into memory to pin its experts,
    /// or where a model that goes to the GPUs whole is more than half the
    /// memory this process may use (the RAM, or a Slurm job's --mem) or is on
    /// a network file system (Lustre, NFS, GPFS...), which is otherwise read
    /// in: mapped, such a model did not load in an hour on LUMI-G, read in it
    /// loaded in 3 to 4 minutes; servers mapping one smaller model from
    /// Lustre at once took up to half an hour. Also leaves in the file a
    /// lookup table above 4 GiB (Qwen4) that the free RAM could hold.
    #[arg(long, conflicts_with = "no_mmap", help_heading = HELP_GPU)]
    mmap: bool,

    /// Threads that read the model file ahead of the load
    ///
    /// They read it into the page cache, so the load finds it in memory. Off
    /// by default (0): on Lustre it made loads slower, not faster (LUMI-G,
    /// cold: a 132 GiB model 110 s without readers, 128 s with 16): llama.cpp
    /// alone read the file at 0.7-1.3 GB/s there. Kept for file systems where
    /// it has not been measured. `auto` uses 16 on Lustre, NFS, SMB, GPFS,
    /// BeeGFS, CephFS and 9p and none on a local disk. Never for a model
    /// larger than the memory free for the page cache (the RAM, or a Slurm
    /// job's --mem).
    #[arg(
        long,
        value_name = "N|auto",
        default_value = "0",
        value_parser = readahead::parse_load_threads,
        help_heading = HELP_GPU
    )]
    load_threads: readahead::LoadThreads,

    /// Experts in RAM, the rest of the model on the GPU
    ///
    /// For MoE models (e.g. Qwen3-30B-A3B): keep expert tensors
    /// (`*.ffn_(up|down|gate)_exps`) on CPU RAM while attention,
    /// embeddings, and the KV cache stay on GPU. Only a few experts fire
    /// per token, so this trades a small compute cost for VRAM headroom
    /// far beyond what --gpu-layers' whole-layer offload can reach — a
    /// 20+ GB MoE model can run mostly-GPU-speed on a 12 GB card. No
    /// effect on dense (non-MoE) models. Combines with --gpu-layers/--fit
    /// (which still control the non-expert tensors) and --ctx-size.
    #[arg(long, help_heading = HELP_MOE)]
    cpu_moe: bool,

    /// The experts of the first N layers in RAM
    ///
    /// Finer grained than --cpu-moe — use this when the blanket flag leaves
    /// VRAM idle (all experts to CPU) but the model doesn't fully fit with
    /// --gpu-layers alone. Mutually exclusive with --cpu-moe.
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = HELP_MOE)]
    n_cpu_moe: u32,

    /// All experts in RAM, the ones used most cached in VRAM
    ///
    /// For MoE models whose experts do not all fit in VRAM: keep every
    /// expert in RAM and give the VRAM they would have taken to a cache of
    /// the ones the model uses most. `auto` sizes it from the VRAM left once
    /// the rest of the model is placed (with --fit); a number asks for that
    /// many MiB. On by default on one GPU, CUDA or ROCm, when 25% to 85% of
    /// the experts do not fit (outside that, a model that nearly fits or one
    /// whose cache would hold a tenth of them is faster with the usual
    /// split; the log says which), unless you pass --no-fit or place the
    /// experts with --cpu-moe or --n-cpu-moe; `auto` or a size asks for it
    /// whatever the share, `off` turns it off. With --mtp the experts of a
    /// head in the model's own GGUF stay on the GPU beside it. It always speeds
    /// up writing; reading a long prompt depends on the model: on an RTX 5070
    /// Ti, Qwen3.6-35B-A3B read 25% faster (3,200-3,800 to 4,100-4,900
    /// tokens/s) while Qwen3.8-Flash-Next (IQ2_XS) wrote 49.4 tokens/s with an
    /// 8,000 MiB cache against 22.4 without and read a prompt 17% slower. One
    /// GPU only, CUDA or ROCm; elsewhere an asked-for cache says why and runs
    /// without it. Experimental: the cache is llama.cpp PR #29887, which this
    /// build carries ahead of a llama.cpp release. Unless told otherwise, a
    /// load with a cache reads prompts 2048 tokens at a time (--n-ubatch) and
    /// reads the model into memory when the RAM can spare the experts
    /// (--no-mmap, --mmap): on that model, 55 tokens/s writing and 960
    /// reading a prompt.
    #[arg(
        long,
        value_name = "auto|MIB|off",
        value_parser = fit::parse_moe_cache,
        help_heading = HELP_MOE
    )]
    moe_cache: Option<fit::MoeCache>,

    /// VRAM slots for experts copied ahead of use
    ///
    /// For MoE models with experts in RAM: while a prompt is read, copy the
    /// experts of the layers ahead into N slots of VRAM on a second stream
    /// of the GPU, while the layers before them compute, instead of halting
    /// the computing for every copy. 2 to 8 slots, 4 by default; 0 turns it
    /// off. It works on one GPU, CUDA or ROCm, with the experts in pinned
    /// memory (a model read into memory: --no-mmap, which --moe-cache chooses
    /// when the RAM can spare the experts), on micro-batches of 512 tokens or
    /// more. Each slot holds the largest expert tensor, and --moe-cache keeps
    /// that VRAM out of the cache where there is room: on an RTX 5070 Ti,
    /// Qwen3.8-Flash-Next (IQ2_XS) took four slots of 256 MiB out of its
    /// cache, read a 33,200-token prompt 42% faster, to the same answer, and
    /// wrote as fast.
    #[arg(
        long,
        value_name = "N",
        default_value_t = fit::MOE_PREFETCH_SLOTS,
        value_parser = fit::parse_moe_prefetch,
        help_heading = HELP_MOE
    )]
    moe_prefetch: u32,

    /// Layers per GPU, or tensors cut across GPUs
    ///
    /// `layer` (the default) puts whole layers on each GPU, run one after
    /// another; `tensor` cuts weights and KV cache across them and runs every
    /// layer on all at once (llama.cpp's experimental tensor parallelism; the
    /// load says which architectures lack it). Tensor can make one request
    /// faster, where layer only adds memory: on an MI250X a model on four GCDs
    /// as layers wrote no faster than on one. No effect with one GPU visible;
    /// to use one GPU of several, make only it visible (CUDA_VISIBLE_DEVICES,
    /// ROCR_VISIBLE_DEVICES). llama.cpp's `row` is not offered: its CUDA and
    /// ROCm backends no longer support it.
    #[arg(
        long,
        value_name = "layer|tensor",
        default_value = "layer",
        value_parser = gpu_split::parse_split_mode,
        help_heading = HELP_GPUS
    )]
    split_mode: gpu_split::SplitMode,

    /// The share of the model each GPU takes, e.g. 3,1
    ///
    /// Proportions in the order the GPUs are listed. Without it the split
    /// follows each GPU's free memory.
    #[arg(
        long,
        value_name = "N0,N1,...",
        value_parser = gpu_split::parse_tensor_split,
        help_heading = HELP_GPUS
    )]
    tensor_split: Option<gpu_split::TensorSplit>,

    /// Draft with the model's MTP head: auto, off, or N tokens ahead
    ///
    /// Speculative decoding with the model's own multi-token prediction
    /// (MTP) head: after each token the model writes, the head drafts a few
    /// more, and one decode checks them all. Every draft the model agrees
    /// with is kept, so the answer is the one it would have written anyway,
    /// in fewer steps. One request at a time only (`--batch-size 1`, the
    /// default).
    ///
    /// auto (default) drafts for the models whose head was measured to pay
    /// (Qwen3.5, 3.6, 3.8 and Qwen4), on a GPU, when the head fits beside
    /// the model without taking layers from it, and measures while writing
    /// how many tokens ahead are fastest, none if none are. The head is the
    /// one in the model's GGUF or a file published beside it, which `eullm
    /// pull` and `eullm run` download once if it is missing; `eullm serve`
    /// uses the ones already here.
    ///
    /// N, up to 8, always drafts N, for any model with a head. 0 or off
    /// turns it off. On a hybrid model (Qwen3.5/3.6) it raises the
    /// recurrent-state rollback window to the drafts it may have to take
    /// back.
    #[arg(
        long,
        value_name = "auto|off|N",
        default_value_t = mtp::MtpAsk::Auto,
        help_heading = HELP_MTP
    )]
    mtp: mtp::MtpAsk,

    /// Stop drafting below this head probability, 0 to 1
    ///
    /// With `--mtp`: stop drafting once the MTP head's own probability for
    /// its next draft falls below P. Drafts it is unsure of are mostly
    /// rejected, and each one costs a pass of the head and a position in the
    /// check, so a threshold lets the draft length follow the text: long
    /// where the text is predictable, none where it is not. 0 (default,
    /// llama.cpp's own) always drafts the full N.
    #[arg(
        long,
        value_name = "P",
        default_value_t = 0.0,
        value_parser = parse_probability,
        help_heading = HELP_MTP
    )]
    mtp_p_min: f32,

    /// A GGUF holding the MTP head alone, for a model whose GGUF has none
    ///
    /// For a model whose own GGUF has no head (Qwen3.8-Flash-Next's, for
    /// instance: the head is a separate file, such as unsloth's
    /// `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`). `--mtp auto` finds or downloads
    /// one by itself; this names another. It is loaded onto the GPU whole, so
    /// it costs that much VRAM (3.85 GB for that one), which `--fit` keeps
    /// out of the layers and the expert cache. With `--mtp 0` it is ignored.
    #[arg(long, value_name = "FILE", help_heading = HELP_MTP)]
    mtp_model: Option<PathBuf>,

    /// Snapshots kept to resume a conversation
    ///
    /// Max full-sequence-state checkpoints kept for prompt-prefix restore
    /// (bounded alternative to --rs-seq for hybrid/recurrent architectures —
    /// see docs/engine-guide.md, "--ctx-checkpoints"). 0 (default) disables
    /// checkpointing: no snapshot is ever taken, matching pre-checkpoint
    /// behavior exactly. Mirrors llama.cpp server's flag of the same name
    /// (default there: 32); kept off here since each checkpoint costs one
    /// sequence's full state size.
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = HELP_HYBRID)]
    ctx_checkpoints: usize,

    /// New tokens between two snapshots of a conversation
    ///
    /// Minimum new tokens since the closest existing checkpoint of the same
    /// conversation before taking another one. Mirrors llama.cpp server's
    /// `--checkpoint-min-step` (default there: 8192). Only consulted when
    /// --ctx-checkpoints > 0.
    #[arg(long, value_name = "N", default_value_t = 8192, help_heading = HELP_HYBRID)]
    checkpoint_min_step: u32,

    /// Recurrent-state rollback window; leave it at 0
    ///
    /// For hybrid/recurrent architectures (Mamba/Gated-DeltaNet-style SSM
    /// layers, e.g. Qwen3.5/3.6's hybrid attention+SSM design). 0 (default,
    /// strongly recommended) leaves it off. NOT a conversation/KV-cache-reuse
    /// knob: upstream llama.cpp reserves n_rs_seq for bounded
    /// speculative-decoding draft-token rollback and hard-zeroes it outside
    /// that path (`cparams_dft.n_rs_seq = 0`); it is not what the official
    /// server uses for cross-turn prompt caching on these architectures
    /// (that's the separate, bounded `--ctx-checkpoints` snapshot mechanism).
    /// Every recurrent-state tensor scales by `(1 + N)`, so nonzero values can
    /// multiply resident memory by tens of GB and are not yet validated
    /// upstream past a small synthetic test model. Not needed for a
    /// conversation's next turn: on these architectures the engine keeps each
    /// slot's recurrent state 4 tokens before the end of every prompt it
    /// reads (where a chat template writes the answer's header again) and
    /// restores it, as llama.cpp's server does with its --ctx-checkpoints.
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = HELP_HYBRID)]
    rs_seq: u32,

    /// The model's projector (mmproj GGUF), if not found by itself
    ///
    /// Normally unnecessary: a model pulled from the catalog gets its
    /// projector alongside the weights, and one sitting next to the GGUF
    /// as `mmproj*.gguf` is picked up on its own. Needed when the two
    /// live apart, which is common for a model assembled by hand from a
    /// HuggingFace repo. A projector belongs to the model it was trained
    /// with: pairing it with different weights produces confident
    /// nonsense rather than an error.
    #[arg(long, value_name = "PATH", help_heading = HELP_MEDIA)]
    mmproj: Option<PathBuf>,

    /// Keep the projector on the GPU, whatever sizing would decide
    ///
    /// By default, with sizing on, the projector goes on the GPU only when
    /// the whole text model still fits beside it, and to system RAM
    /// otherwise — before any text layer is moved off the card. A projector
    /// runs once per image and sits idle for every token after it; a text
    /// layer in RAM slows every token of every request. Worth forcing when
    /// nearly every request carries an image, at the price of text layers.
    /// The name is llama.cpp's.
    #[arg(long, conflicts_with = "no_mmproj_offload", help_heading = HELP_MEDIA)]
    mmproj_offload: bool,

    /// Keep the projector in system RAM, whatever sizing would decide
    ///
    /// The most VRAM for the text model, and images encoded on the CPU. The
    /// name is llama.cpp's.
    #[arg(long, help_heading = HELP_MEDIA)]
    no_mmproj_offload: bool,

    /// Load every model without its projector: text only
    ///
    /// A model with a projector (one beside the weights as `mmproj*.gguf`, or
    /// one the store recorded at pull) reads images and audio, and keeps the
    /// projector's memory and the micro-batch an image needs. For a
    /// multimodal model used for text alone (RAG, rewriting, grading), this
    /// leaves the projector on disk and its memory to the context, and
    /// refuses a request carrying images or audio. Until 0.9.1 a model with a
    /// projector was also served one request at a time: on an A100, Gemma 4
    /// 31B answered 20 of 200 text requests in 25 minutes where llama-server
    /// answered 198 in 6.5.
    #[arg(long, conflicts_with = "mmproj", help_heading = HELP_MEDIA)]
    no_mmproj: bool,

    /// Generation models loaded at the same time, 1 to 16
    ///
    /// The embedding and decision models have slots of their own and are not
    /// counted.
    ///
    /// A model a request names that is not loaded is loaded beside the
    /// others while fewer than this many are; past that, the least recently
    /// used idle one is unloaded first. A model answering requests is never
    /// unloaded to make room: the load waits up to 120 s for one to finish,
    /// then answers 503 with Retry-After.
    ///
    /// A model loads beside others only if it fits whole on the GPU in what
    /// they leave free — every layer, and its projector — and otherwise
    /// models are unloaded until it does, or until it is alone, when it is
    /// sized like any model loaded by itself. Without automatic sizing
    /// (--no-fit, or a build that cannot read free VRAM) only the count is
    /// kept.
    ///
    /// Default 1: one model at a time, as before — a request for another
    /// model replaces it, even mid-answer. A default above 1 would not be a
    /// default but a decision to divide the card, because a second model
    /// only ever gets what the first one left. Ollama's
    /// OLLAMA_MAX_LOADED_MODELS counts every model and is read from the
    /// environment; this is a flag, and counts generation models only.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=16),
        help_heading = HELP_MODELS
    )]
    max_loaded_models: usize,

    /// The model of a request that names none
    ///
    /// A store name or a GGUF path, like --decision-model.
    ///
    /// A request with no `model` field, or an empty one, goes to this model,
    /// which is loaded for it when it is not loaded, as if the request had
    /// named it. Without the flag such a request is answered by the most
    /// recently used generation model — with one model at a time, the one
    /// there is — and refused when none is loaded.
    ///
    /// `auto`, with --auto-model, routes such a request as one naming
    /// `"model": "auto"` is.
    ///
    /// Checked at startup: a name that is no model stops the server there,
    /// rather than letting every request that names none fail.
    #[arg(long, value_name = "NAME", help_heading = HELP_MODELS)]
    default_model: Option<String>,

    /// Load an embedding model too (BGE, E5...), with VRAM kept for it
    ///
    /// A store name or a GGUF path. The model is loaded at startup and VRAM is
    /// reserved for it before sizing the generation model, so both stay
    /// resident together instead of leaving it to chance whether `--fit`'s own
    /// safety margin happens to be enough.
    ///
    /// Without this flag, an embedding model named in a `/v1/embeddings` or
    /// `/api/embed` request still loads on demand — see `docs/engine.md`'s
    /// "Text Embeddings and the Embedding Slot" — but nothing is reserved
    /// for it ahead of time: on a card where the generation model's own
    /// `--fit` sizing consumes past what a small embedder needs, the first
    /// embedding request evicts the generation model to make room, and it
    /// reloads on the next generation request. Fine for a card too small
    /// for both anyway; wasteful churn for one that has room for both but
    /// where `--fit`'s margin, sized for the generation model alone, was
    /// never told to leave any extra behind.
    ///
    /// With this flag, the embedding model is treated as a **reserved
    /// companion**: it loads first, with the context its inputs are embedded
    /// in (built for its longest input and kept for every request), so both
    /// already show up as used VRAM by the time `--fit` reads free VRAM to
    /// size the generation model — no separate bookkeeping needed there —
    /// and `--fit` also keeps a small margin free on top of that, for what a
    /// decode allocates beside them. A later chat-model swap (a different
    /// model named in a request) protects the same margin again rather than
    /// evicting the companion — it keeps its place across the process's
    /// lifetime, not just at launch.
    ///
    /// Accepts a GGUF path or a name already in the model store, the same
    /// two forms `--mmproj` accepts — trusted like any other CLI argument,
    /// unlike a request's `model` field, which is gated by
    /// `EULLM_ALLOW_MODEL_PATHS` (see `docs/engine.md`). If reserving its
    /// space would leave the generation model no room at all, the launch
    /// proceeds anyway with a warning: the embedder falls back to loading
    /// on demand, exactly as if this flag had not been given, rather than
    /// refusing to start over a sizing decision automatic sizing already
    /// makes gracefully everywhere else.
    #[arg(long, value_name = "NAME", help_heading = HELP_MODELS)]
    embedding_model: Option<String>,

    /// Load a decision model for POST /v1/systemone at startup
    ///
    /// A store name or a GGUF path. `/v1/systemone` answers typed questions
    /// about a state — yes/no, one-of-N, a level on a scale — from the model's
    /// next-token probabilities instead of generated text (see
    /// `docs/engine.md`). It
    /// runs on its own model slot, like embeddings, and this flag gives that
    /// slot the same reserved-companion treatment as `--embedding-model`:
    /// the model loads first, `--fit` keeps free the VRAM a request's
    /// context needs (its KV cache at `--decision-ctx` plus a compute
    /// buffer), and a later chat-model swap does not evict it. Without the
    /// flag, the first request that names a model loads it on demand.
    ///
    /// A small instruction-tuned model is the intended shape — Qwen3 0.6B
    /// to 4B from the catalog. Accepts a GGUF path or a store name, like
    /// `--embedding-model`.
    #[arg(long, value_name = "NAME", help_heading = HELP_MODELS)]
    decision_model: Option<String>,

    /// Most tokens of context of a /v1/systemone request
    ///
    /// The state plus its longest question (plus every other question too in
    /// `batched` mode).
    ///
    /// The decision model keeps one context between requests, sized by the
    /// largest request so far, so this is a ceiling, not memory held from
    /// the start — but it is what the decision slot keeps free in VRAM
    /// (for Qwen3-0.6B, 112 KiB per token: 896 MiB at the default). 8192
    /// fits a state of nearly 8k tokens, or in `batched` mode a 4k-token
    /// state with about fifty short questions.
    #[arg(
        long,
        value_name = "N",
        default_value_t = inference::decision::DEFAULT_DECISION_CTX,
        value_parser = clap::value_parser!(u32).range(512..=131_072),
        help_heading = HELP_MODELS
    )]
    decision_ctx: u32,

    /// A model "model": "auto" may choose, and what it is for
    ///
    /// NAME or NAME=TEXT, given two to eight times, smallest model first; TEXT
    /// describes it.
    ///
    /// A request naming the model `auto` is answered by one of these: those
    /// that cannot take it — it carries an image and the model has no
    /// projector, or it is longer than the model's context — are left out,
    /// and the decision model (--decision-model) chooses among the rest from
    /// a digest of the request. The description is what it reads about each
    /// option: say which requests the model should get ("Short everyday
    /// requests", "Multi-step reasoning, maths and code"), in at most 400
    /// characters. Without one, the store's or the catalog's description is
    /// used, and the startup log warns.
    ///
    /// Whenever the decision model does not decide — none is loaded, it did
    /// not answer within --auto-timeout-ms, it failed — the fallback
    /// answers: --default-model when it is one of these, the last otherwise.
    /// `POST /api/route` shows the choice for a request without generating.
    #[arg(
        long,
        value_name = "NAME[=TEXT]",
        action = clap::ArgAction::Append,
        help_heading = HELP_MODELS
    )]
    auto_model: Vec<String>,

    /// Time limit of a "model": "auto" choice, in ms
    ///
    /// 10 to 60000: a decision not made by then is abandoned, and the
    /// fallback answers.
    #[arg(
        long,
        value_name = "MS",
        default_value_t = api::DEFAULT_AUTO_TIMEOUT_MS,
        value_parser = clap::value_parser!(u64).range(10..=60_000),
        help_heading = HELP_MODELS
    )]
    auto_timeout_ms: u64,

    /// Run in the background, writing the PID to --pidfile
    #[arg(long, help_heading = HELP_BACKGROUND)]
    daemon: bool,

    /// Where --daemon writes its PID
    #[arg(
        long,
        value_name = "PATH",
        default_value = DEFAULT_PIDFILE,
        help_heading = HELP_BACKGROUND
    )]
    pidfile: String,

    /// Where --daemon writes its log [default: ~/.eullm/logs/eullm.log]
    ///
    /// It used to be derived from `--pidfile`, which put it in `/tmp` by
    /// default: a directory that is small on many systems and gets cleared
    /// exactly when something is filling it up or the machine is rebooted
    /// after a crash — the two moments the log is the only record of what
    /// happened (#354). The PID file stays in `/tmp`, where a file that is
    /// meaningless across reboots belongs.
    ///
    /// Setting `--pidfile` without `--logfile` still puts the log next to
    /// the PID file, so an existing deployment that redirects one keeps
    /// both together.
    #[arg(long, value_name = "PATH", help_heading = HELP_BACKGROUND)]
    logfile: Option<String>,

    /// Check each token's logits for NaN/Inf, for garbage output
    ///
    /// Enable extra internal diagnostics for the Rust engine layer. Off by
    /// default (zero added per-token cost, matches upstream llama.cpp). Today
    /// this enables a NaN/Inf scan of every generated token's logits before
    /// sampling — added to help diagnose garbage output (issue #140) — at the
    /// cost of one extra linear scan over the vocab per token. Not a general
    /// log-level flag; use RUST_LOG for that.
    #[arg(long, help_heading = HELP_DEBUG)]
    rust_debug: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Download a model: from the EuLLM catalog, Hugging Face or a URL
    ///
    /// With no model in an interactive terminal, opens a menu of the
    /// catalog's models.
    #[command(after_help = PULL_AFTER_HELP)]
    Pull {
        /// A catalog id (qwen3-8b), a Hugging Face repo
        /// (hf.co/OWNER/REPO[:QUANT]) or the https URL of a GGUF file
        model: Option<String>,
    },
    /// Load a model and chat with it: in the browser, the terminal and the API
    ///
    /// A model not on this machine is downloaded first. The chat opens in
    /// the browser (on --ui-port) and in the terminal, and the API (on
    /// --port) answers Ollama and OpenAI clients. With no model in an
    /// interactive terminal, a menu opens to pick one.
    #[command(after_help = RUN_AFTER_HELP)]
    Run {
        /// A catalog id (qwen3-8b), a Hugging Face repo
        /// (hf.co/OWNER/REPO[:QUANT]), the https URL of a GGUF, a model
        /// `eullm list` shows, or a .gguf file
        model: Option<String>,

        #[command(flatten)]
        opts: RuntimeOpts,

        /// No chat in the browser: the API only
        ///
        /// For headless / backend / RAG deployments where you only want the
        /// OpenAI/Ollama API surface exposed.
        #[arg(long)]
        no_ui: bool,

        /// Chat in the terminal; don't open the browser
        ///
        /// The chat UI is still served on --ui-port unless --no-ui is also
        /// given. Alias: --no-chat.
        #[arg(long, visible_alias = "no-chat")]
        cli: bool,

        /// Send this image or audio file with the first prompt
        ///
        /// (Multimodal MVP, --features multimodal builds only.) Triggers the
        /// multimodal inference path (mtmd), which requires the model's mmproj
        /// projector to be available; for catalog models it is auto-downloaded
        /// during `pull`. The HTTP API also routes media (web chat /
        /// `/api/chat` `images`); this flag is the CLI one-shot.
        #[arg(long, value_name = "PATH", help_heading = HELP_MEDIA)]
        image: Option<PathBuf>,
    },
    /// List the models on this machine
    ///
    /// The models in the models folder (EULLM_MODELS_DIR, where `eullm pull`
    /// downloads) and in the model libraries (EULLM_MODEL_LIBRARIES): each
    /// runs by the name shown. With none, the catalog's models.
    List,
    /// Show the models found in the model folders, and what was left out
    ///
    /// The folders of EULLM_MODEL_LIBRARIES (environment or .env, separated
    /// by ;) and the store's own folder are read through every subfolder, in
    /// place: nothing is moved, renamed or written, so LM Studio or any other
    /// program keeps using the same folder. Every model found is listed by
    /// `eullm list` and `/api/tags` and runs by its name, with no command
    /// needed; this one only shows the scan, with the files it skipped
    /// (projectors without a model, incomplete split models) and why.
    Import {
        /// Accepted for compatibility with 0.7.95 and ignored: every folder
        /// is always read whole
        #[arg(hide = true)]
        target: Option<String>,
    },
    /// Show a model's details: base, languages, VRAM, size, license, status
    Show {
        /// The model's name, as `eullm list` shows it, or a catalog id
        model: String,
    },
    /// Remove a downloaded model, freeing its disk space
    #[command(
        visible_alias = "remove",
        after_help = "Examples:
  eullm rm qwen3-14b
  eullm rm qwen3-14b --force    (no confirmation prompt)"
    )]
    Rm {
        /// The model's name, as `eullm list` shows it
        model: String,

        /// Skip the confirmation prompt
        #[arg(short, long)]
        force: bool,
    },
    /// Start the API and the chat with no model: each request names one
    ///
    /// A request names its model, which is loaded the first time it is asked
    /// for and swapped when another one is (see --max-loaded-models and
    /// --default-model). The same options as `run`.
    #[command(after_help = SERVE_AFTER_HELP)]
    Serve {
        #[command(flatten)]
        opts: RuntimeOpts,

        /// No chat in the browser: the API only
        ///
        /// The UI listener enforces the same API keys, IP allowlist and
        /// origins as the API; a UI port already taken is logged and the API
        /// is served anyway.
        #[arg(long)]
        no_ui: bool,

        /// Accepted and ignored: the chat UI is on by default since 0.8.5.
        /// Kept so that existing scripts and compose files still start.
        #[arg(long, hide = true, conflicts_with = "no_ui")]
        ui: bool,
    },
    /// Unload models from a running eullm, freeing their VRAM
    ///
    /// Every loaded generation model, or with --model only that one, the
    /// others staying loaded, without restarting the server. Requests still
    /// running on an unloaded model are cut off. A later request with a
    /// `model` field (or another `eullm run <model>`) loads a model back in.
    /// Useful for temporarily handing GPU memory to another process — e.g.
    /// an embedding model needed during RAG document ingestion — then
    /// reloading the LLM once it's done.
    #[command(after_help = "Examples:
  eullm unload
  eullm unload --model qwen3-8b
  eullm unload --port 11500")]
    Unload {
        /// Port of the running eullm API server
        #[arg(short, long, default_value_t = 11434)]
        port: u16,

        /// Unload only this model (as `/api/tags` names it), and keep the
        /// others loaded
        #[arg(long, value_name = "NAME")]
        model: Option<String>,
    },
    /// Update eullm to the latest release
    ///
    /// Asks github.com which release is the latest: the only time EuLLM
    /// looks, since it never checks on its own. When there is a newer one,
    /// downloads the same build as this one (CPU, CUDA, Vulkan, ROCm),
    /// checks it against the release's checksums, makes sure it starts, and
    /// puts it in place of this one. A build from source is not replaced.
    #[command(after_help = "Examples:
  eullm update --check    (only say whether a newer release exists)
  eullm update")]
    Update {
        /// Only say whether a newer release exists; change nothing
        #[arg(long)]
        check: bool,
    },
    /// Show what was learned of this machine, what was chosen and why
    ///
    /// While it writes with --mtp, eullm times its steps and chooses how to
    /// draft; what it learns is kept between one start and the next, apart
    /// for the hardware, the model and the way it is loaded. Technical data
    /// only, in ~/.eullm/profiles (EULLM_PROFILE_DIR): times, counts, names of
    /// devices and models. No prompts, no answers.
    #[command(after_help = "Examples:
  eullm tuning
  eullm tuning --json     (the same, whole, for a program or a bug report)
  eullm tuning --forget   (learn again from nothing)")]
    Tuning {
        /// Print the profiles as JSON
        #[arg(long, conflicts_with = "forget")]
        json: bool,
        /// Delete the profiles: everything is learned again
        #[arg(long)]
        forget: bool,
    },
    /// Train a model's weights on a text, on this machine's CPU or GPU
    ///
    /// llama.cpp's own trainer, so its limits: an F32 GGUF, flash attention
    /// off, the whole window in one micro-batch. Validation loss is measured
    /// before and after each epoch; the result is a new F32 GGUF.
    #[command(after_help = "Examples:
  eullm finetune ./model-f32.gguf --data corpus.txt --epochs 2
  eullm finetune ./model-f32.gguf --data train.jsonl --optimizer sgd --dry-run")]
    Finetune {
        #[command(flatten)]
        opts: finetune::FinetuneOpts,
    },
    /// Verticalize a model with the Forge pipeline: compress, specialize, brand
    ///
    /// Runs `eullm-forge`, the Python pipeline from github.com/eullm/forge,
    /// which is installed apart from eullm.
    #[command(after_help = "Examples:
  eullm forge Qwen/Qwen3-14B --profile legal-it
  eullm forge Qwen/Qwen3-30B --profile medical-de --identity \"MedAI\"")]
    Forge {
        /// Source model (HuggingFace ID or local path)
        source: String,

        /// Verticalizzazione profile (legal-it, medical-de, finance-fr)
        #[arg(short, long)]
        profile: Option<String>,

        /// Model identity name (e.g., "LegalAI di Studio Rossi")
        #[arg(long)]
        identity: Option<String>,

        /// Comma-separated language codes (e.g., it,en)
        #[arg(long)]
        lang: Option<String>,

        /// Output directory or model name
        #[arg(short, long)]
        output: Option<String>,

        /// Target VRAM in GB
        #[arg(long)]
        target_vram: Option<u16>,

        /// Only estimate costs, don't run pipeline
        #[arg(long)]
        estimate_only: bool,

        /// Skip structural pruning
        #[arg(long)]
        skip_pruning: bool,

        /// Skip knowledge distillation
        #[arg(long)]
        skip_distillation: bool,

        /// Skip quantization
        #[arg(long)]
        skip_quantization: bool,

        /// Skip identity fine-tuning
        #[arg(long)]
        skip_identity: bool,
    },
}

/// The `eullm` command line: what `src/bin/eullm.rs` runs.
#[tokio::main]
pub async fn main() {
    // Check --daemon BEFORE initializing tracing/tokio internals.
    // The daemon spawns a child process, so must happen early.
    {
        let args: Vec<String> = std::env::args().collect();
        if args.contains(&"--daemon".to_string()) {
            // Read straight from argv: clap has not run yet, and it cannot,
            // because the whole point is to re-exec before the runtime and
            // the model are touched.
            let pidfile = arg_value(&args, "--pidfile");
            let logfile = arg_value(&args, "--logfile");
            let home = std::env::var("HOME")
                .or_else(|_| std::env::var("USERPROFILE"))
                .ok();
            let log_path = resolve_daemon_log_path(logfile, pidfile, home.as_deref());
            daemonize(pidfile.unwrap_or(DEFAULT_PIDFILE), &log_path);
            // daemonize exits the parent — child continues below without --daemon.
        }
    }

    // The Windows console shows ANSI colour codes as literal text (`←[32m`)
    // unless virtual terminal processing is switched on for it, which the
    // classic Windows PowerShell / cmd console does not do by default:
    // every log line, the model picker and the terminal chat came out
    // littered with escape codes there, while Windows Terminal hid the
    // problem. Switch it on once, before anything is logged; where it
    // cannot be (output redirected to a file, no console at all) keep the
    // log lines plain instead of writing escape codes into them. On every
    // other platform this is `None` and the subscriber keeps its own default
    // (which honours NO_COLOR).
    let logs = tracing_subscriber::fmt();
    let logs = if anstyle_query::windows::enable_ansi_colors() == Some(false) {
        logs.with_ansi(false)
    } else {
        logs
    };

    let logs = logs
        .with_env_filter(
            // Module paths are rooted at the [[bin]] name ("eullm" in
            // Cargo.toml), not the package name ("eullm-engine") - there's
            // no separate lib.rs, so every tracing::info!/warn! call site
            // resolves its target under "eullm::...". "eullm_engine=info"
            // never matched anything, silently disabling all engine
            // logging (KV-reuse diagnostics, context/scheduler startup
            // info, etc.) unless RUST_LOG was set explicitly.
            tracing_subscriber::EnvFilter::try_new(inference::log_filter(
                crate::settings::var("RUST_LOG").as_deref(),
            ))
            .unwrap_or_else(|_| inference::log_filter(None).into()),
        )
        .with_filter_reloading();
    let reload = logs.reload_handle();
    let _ = LOG_FILTER.set(Box::new(move |filter: &str| {
        if let Ok(filter) = tracing_subscriber::EnvFilter::try_new(filter) {
            let _ = reload.reload(filter);
        }
    }));
    logs.init();

    // Install signal handler for SIGABRT — llama.cpp calls abort() on
    // GGML_ASSERT failures, which kills the process with no diagnostic info.
    // This handler prints a helpful message before the default action runs.
    install_abort_handler();

    let cli = Cli::parse();

    let store = match ModelStore::default_store() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error: could not initialize model store: {e}");
            std::process::exit(1);
        }
    };

    // No subcommand at all → open the interactive picker (if TTY) and
    // dispatch what the user chose into the regular Run flow with default
    // settings. Non-interactive (pipe/redirect) prints a usage hint instead.
    let cli_command = match cli.command {
        Some(c) => c,
        // The picker only opens on an interactive terminal, so `--fit` is the
        // default here (unlike the scriptable `eullm run`, where it stays
        // opt-in): a user choosing a model from the menu gets GPU layers
        // auto-sized to free VRAM instead of an out-of-memory abort.
        None => match picker::pick(&store).await {
            Some(picker::Picked::Local(path)) => picker_run(&path.to_string_lossy()),
            Some(picker::Picked::Catalog(entry)) => picker_run(&entry.id),
            Some(picker::Picked::Url(_url)) => {
                eprintln!(
                    "URL launch from picker not yet supported. \
                     Workaround: `eullm pull <id>` from the catalog, or \
                     download the .gguf manually and pass its path."
                );
                std::process::exit(2);
            }
            Some(picker::Picked::Quit) => return,
            None => {
                eprintln!("eullm — sovereign LLM runtime for Europe");
                eprintln!();
                eprintln!("Usage:");
                eprintln!("  eullm run <MODEL>    Load a model and chat with it: a catalog id,");
                eprintln!("                       hf.co/OWNER/REPO[:QUANT], a GGUF URL or file");
                eprintln!("  eullm serve          The API and the chat; a request names its model");
                eprintln!("  eullm pull <MODEL>   Download a model");
                eprintln!("  eullm list           List the models on this machine");
                eprintln!("  eullm --help         Every command, the options and the settings");
                eprintln!();
                eprintln!(
                    "Tip: launch `eullm` from an interactive terminal to pick a model from a menu."
                );
                std::process::exit(1);
            }
        },
    };

    match cli_command {
        Commands::Pull { model } => cmd_pull_maybe(&store, model.as_deref()).await,
        Commands::Run {
            model,
            no_ui,
            cli,
            image,
            opts,
        } => {
            // One `let` re-binds every shared flag under the name the body
            // already uses, so extracting `RuntimeOpts` cost nothing below
            // this line.
            let RuntimeOpts {
                port,
                batch_size,
                replace,
                gpu_layers,
                fit,
                no_fit,
                fit_strict,
                cpu_moe,
                n_cpu_moe,
                rs_seq,
                mtp,
                mtp_p_min,
                mtp_model,
                moe_cache,
                vram_reserve,
                no_mmap,
                mmap,
                moe_prefetch,
                load_threads,
                kv_unified,
                split_mode,
                tensor_split,
                ctx_checkpoints,
                checkpoint_min_step,
                ctx_size,
                threads,
                no_flash_attn,
                n_batch,
                n_ubatch,
                cache_type_k,
                cache_type_v,
                web,
                ui_port,
                daemon,
                pidfile,
                logfile,
                rust_debug,
                mmproj,
                mmproj_offload,
                no_mmproj_offload,
                no_mmproj,
                keep_alive,
                embedding_model,
                decision_model,
                decision_ctx,
                max_loaded_models,
                default_model,
                auto_model,
                auto_timeout_ms,
            } = opts;
            let gpu_split = gpu_split::GpuSplit::from_flags(split_mode, tensor_split);
            let n_batch = launch_n_batch(n_batch, n_ubatch.unwrap_or(inference::DEFAULT_N_UBATCH));
            let residency = residency_config(
                &store,
                mmproj.as_deref(),
                no_mmproj,
                api::ResidencyFlags {
                    max_loaded_models,
                    default_model,
                    auto_models: auto_model,
                    auto_timeout_ms,
                },
            );
            // `None` lets sizing decide; either flag decides instead.
            let mmproj_offload = match (mmproj_offload, no_mmproj_offload) {
                (true, _) => Some(true),
                (_, true) => Some(false),
                _ => None,
            };
            let keep_alive = keep_alive.as_deref().map(|s| {
                api::parse_keep_alive_flag(s).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                })
            });
            // Automatic sizing resolves here, once, for both subcommands.
            // `--no-fit` is the only thing that turns it off: an explicit
            // `--gpu-layers` becomes a CEILING instead (see
            // `fit::apply_gpu_layers_ceiling`), because a layer count picked
            // for one model is not a fact about the next one and would take
            // the guardrail away exactly when the user is steering.
            // `fit_explicit` (only when the user typed --fit) is what allows
            // the interactive confirmation; automatic sizing never prompts.
            let fit_explicit = fit;
            let fit = !no_fit;
            let gpu_layers = gpu_layers.unwrap_or(-1);
            // `eullm run` with no model → picker, dispatch back through the same Run.
            let model = match model {
                Some(m) => m,
                None => match picker::pick(&store).await {
                    Some(picker::Picked::Local(p)) => p.to_string_lossy().into_owned(),
                    Some(picker::Picked::Catalog(entry)) => entry.id.clone(),
                    Some(picker::Picked::Url(_)) => {
                        eprintln!("URL launch from picker not yet supported.");
                        std::process::exit(2);
                    }
                    Some(picker::Picked::Quit) => return,
                    None => {
                        eprintln!("Error: missing <MODEL> argument.");
                        eprintln!(
                            "Usage: eullm run <MODEL>  (a catalog id, hf.co/OWNER/REPO[:QUANT], \
                             a GGUF URL or file; eullm run --help)"
                        );
                        std::process::exit(1);
                    }
                },
            };
            // --daemon is handled at the top of main() before tokio starts.
            let _ = (daemon, pidfile, logfile);
            let mut ctk = inference::parse_cache_type(&cache_type_k).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            let mut ctv = inference::parse_cache_type(&cache_type_v).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            // So that this sees what will actually be used rather than what
            // was typed.
            let (fa_k, fa_corrected) = inference::correct_kv_cache_k(ctk);
            if fa_corrected {
                inference::report_kv_cache_k_correction(ctk, !no_flash_attn);
                ctk = fa_k;
            }
            let (no_fa_v, no_fa_corrected) =
                inference::correct_kv_cache_v_for_no_flash_attn(ctv, !no_flash_attn);
            if no_fa_corrected {
                inference::report_no_flash_attn_kv_correction(ctv);
                ctv = no_fa_v;
            }
            if cpu_moe && n_cpu_moe > 0 {
                eprintln!("Error: --cpu-moe and --n-cpu-moe are mutually exclusive.");
                eprintln!(
                    "Use --cpu-moe to offload all experts, or --n-cpu-moe N to offload only the first N layers."
                );
                std::process::exit(1);
            }
            let ui_port_opt = if no_ui { None } else { Some(ui_port) };
            // Auto-open the browser chat unless the user asked for terminal-only
            // (--cli / --no-chat) or disabled the UI entirely (--no-ui).
            let open_chat = !cli && ui_port_opt.is_some();
            cmd_run(
                &store,
                &model,
                port,
                replace,
                gpu_layers,
                fit,
                fit_explicit,
                fit_strict,
                cpu_moe,
                n_cpu_moe,
                rs_seq,
                mtp,
                mtp_p_min,
                mtp_model,
                moe_cache,
                vram_reserve,
                no_mmap,
                mmap,
                moe_prefetch,
                load_threads,
                kv_unified,
                gpu_split.clone(),
                ctx_checkpoints,
                checkpoint_min_step,
                ctx_size,
                threads,
                batch_size,
                !no_flash_attn,
                n_batch,
                n_ubatch,
                ctk,
                ctv,
                web,
                ui_port_opt,
                open_chat,
                image,
                rust_debug,
                mmproj,
                mmproj_offload,
                no_mmproj,
                keep_alive,
                embedding_model,
                decision_model,
                decision_ctx,
                residency,
            )
            .await;
        }
        Commands::List => cmd_list(&store),
        Commands::Import { target: _ } => cmd_import(&store),
        Commands::Show { model } => cmd_show(&store, &model),
        Commands::Rm { model, force } => cmd_rm(&store, &model, force),
        Commands::Serve { no_ui, ui: _, opts } => {
            // One `let` re-binds every shared flag under the name the body
            // already uses, so extracting `RuntimeOpts` cost nothing below
            // this line.
            let RuntimeOpts {
                port,
                batch_size,
                replace,
                gpu_layers,
                // `--fit` alone changes nothing on serve (no prompt to allow).
                fit: _,
                no_fit,
                fit_strict,
                cpu_moe,
                n_cpu_moe,
                rs_seq,
                mtp,
                mtp_p_min,
                mtp_model,
                moe_cache,
                vram_reserve,
                no_mmap,
                mmap,
                moe_prefetch,
                load_threads,
                kv_unified,
                split_mode,
                tensor_split,
                ctx_checkpoints,
                checkpoint_min_step,
                ctx_size,
                threads,
                no_flash_attn,
                n_batch,
                n_ubatch,
                cache_type_k,
                cache_type_v,
                web,
                ui_port,
                daemon,
                pidfile,
                logfile,
                rust_debug,
                mmproj,
                mmproj_offload,
                no_mmproj_offload,
                no_mmproj,
                keep_alive,
                embedding_model,
                decision_model,
                decision_ctx,
                max_loaded_models,
                default_model,
                auto_model,
                auto_timeout_ms,
            } = opts;
            let gpu_split = gpu_split::GpuSplit::from_flags(split_mode, tensor_split);
            let n_batch = launch_n_batch(n_batch, n_ubatch.unwrap_or(inference::DEFAULT_N_UBATCH));
            let residency = residency_config(
                &store,
                mmproj.as_deref(),
                no_mmproj,
                api::ResidencyFlags {
                    max_loaded_models,
                    default_model,
                    auto_models: auto_model,
                    auto_timeout_ms,
                },
            );
            // `None` lets sizing decide; either flag decides instead.
            let mmproj_offload = match (mmproj_offload, no_mmproj_offload) {
                (true, _) => Some(true),
                (_, true) => Some(false),
                _ => None,
            };
            let keep_alive = keep_alive.as_deref().map(|s| {
                api::parse_keep_alive_flag(s).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                })
            });
            // Automatic sizing resolves here, once, for both subcommands:
            // an explicit --gpu-layers is an explicit choice and turns it
            // off, --no-fit turns it off outright, and `fit` stays true for
            // the default path so the engine sizes the offload itself.
            // No `fit_explicit` here: `serve` never prompts either way
            // (see `api::load_generation_model`), so the distinction has no meaning.
            // An explicit `--gpu-layers` is a ceiling, not an off switch.
            let fit = !no_fit;
            let gpu_layers = gpu_layers.unwrap_or(-1);
            let _ = (daemon, pidfile, logfile);
            if cpu_moe && n_cpu_moe > 0 {
                eprintln!("Error: --cpu-moe and --n-cpu-moe are mutually exclusive.");
                eprintln!(
                    "Use --cpu-moe to offload all experts, or --n-cpu-moe N to offload only the first N layers."
                );
                std::process::exit(1);
            }
            let ctk = inference::parse_cache_type(&cache_type_k).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            let ctv = inference::parse_cache_type(&cache_type_v).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            let (ctk, _) = {
                let (k, corrected) = inference::correct_kv_cache_k(ctk);
                if corrected {
                    inference::report_kv_cache_k_correction(ctk, !no_flash_attn);
                }
                (k, corrected)
            };
            let ctv = {
                let (v, corrected) =
                    inference::correct_kv_cache_v_for_no_flash_attn(ctv, !no_flash_attn);
                if corrected {
                    inference::report_no_flash_attn_kv_correction(ctv);
                }
                v
            };
            let ui_port_opt = if no_ui { None } else { Some(ui_port) };
            cmd_serve(
                port,
                replace,
                ui_port_opt,
                batch_size,
                gpu_layers,
                fit,
                fit_strict,
                ctx_size,
                threads,
                !no_flash_attn,
                n_batch,
                n_ubatch,
                ctk,
                ctv,
                web,
                cpu_moe,
                n_cpu_moe,
                rs_seq,
                mtp,
                mtp_p_min,
                mtp_model,
                moe_cache,
                vram_reserve,
                no_mmap,
                mmap,
                moe_prefetch,
                load_threads,
                kv_unified,
                gpu_split.clone(),
                ctx_checkpoints,
                checkpoint_min_step,
                rust_debug,
                mmproj,
                mmproj_offload,
                no_mmproj,
                keep_alive,
                embedding_model,
                decision_model,
                decision_ctx,
                residency,
            )
            .await;
        }
        Commands::Unload { port, model } => cmd_unload(port, model.as_deref()).await,
        Commands::Tuning { json, forget } => {
            if let Err(e) = cmd_tuning(json, forget) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        Commands::Update { check } => {
            if let Err(e) = update::run(check).await {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        Commands::Finetune { opts } => {
            let Some(path) = resolve_model_path(&opts.model, &store) else {
                eprintln!(
                    "Error: {} is neither a .gguf file nor a model in the store",
                    opts.model
                );
                std::process::exit(1);
            };
            if let Err(e) = finetune::cmd(&opts, &path) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        Commands::Forge {
            source,
            profile,
            identity,
            lang,
            output,
            target_vram,
            estimate_only,
            skip_pruning,
            skip_distillation,
            skip_quantization,
            skip_identity,
        } => cmd_forge(
            &source,
            profile.as_deref(),
            identity.as_deref(),
            lang.as_deref(),
            output.as_deref(),
            target_vram,
            estimate_only,
            skip_pruning,
            skip_distillation,
            skip_quantization,
            skip_identity,
        ),
    }

    // Exit deterministically instead of returning and letting the runtime
    // drop do it. `#[tokio::main]`'s drop waits for every in-flight
    // `spawn_blocking` task, and inference runs in exactly those: after
    // Ctrl+C the shutdown message printed, `main` returned, and the process
    // then sat there — invisibly — until a prefill that had minutes left
    // finished. Nothing here needs the wait: the audit trail is written per
    // request, models are read-only, and the scheduler holds no state worth
    // draining. Returning from `main` exits with 0 anyway, so this changes
    // only the hang.
}

/// `eullm pull` entry point: if `model` is `None`, open the picker filtered
/// to catalog selections; otherwise just call `cmd_pull` synchronously.
async fn cmd_pull_maybe(store: &ModelStore, model: Option<&str>) {
    if let Some(name) = model {
        let id = cmd_pull(store, name).await;
        pull_missing_mtp_head(store, &id).await;
        return;
    }
    match picker::pick(store).await {
        Some(picker::Picked::Catalog(entry)) => {
            let id = cmd_pull(store, &entry.id).await;
            pull_missing_mtp_head(store, &id).await;
        }
        Some(picker::Picked::Local(p)) => {
            println!("That model is already local: {}", p.display());
        }
        Some(picker::Picked::Url(url)) => {
            let id = cmd_pull_url(store, &url).await;
            pull_missing_mtp_head(store, &id).await;
        }
        Some(picker::Picked::Quit) => {}
        None => {
            eprintln!("Error: missing <MODEL> argument.");
            eprintln!(
                "Usage: eullm pull <MODEL>  (a catalog id, hf.co/OWNER/REPO[:QUANT] or a GGUF URL)"
            );
            std::process::exit(1);
        }
    }
}

/// True if `s` looks like an HTTP(S) URL we should download directly rather
/// than resolve against the catalog.
fn is_url(s: &str) -> bool {
    s.starts_with("http://") || s.starts_with("https://")
}

/// Already-downloaded quants of a HuggingFace repo, as store ids.
///
/// A ref without `:quant` resolves to the bare repo id, which is not what is
/// on disk once any quant has been pulled — the ids carry the quant suffix.
/// Without this lookup, `eullm run hf.co/owner/repo` after pulling
/// `repo:UD-Q4_K_M` re-downloaded the same file under the bare id (#345).
fn local_quants_of_repo(store: &ModelStore, hf: &registry::HfRef) -> Vec<String> {
    let repo_name = hf.repo.rsplit('/').next().unwrap_or(&hf.repo);
    let bare = hf_ref_to_model_id(&registry::HfRef {
        repo: repo_name.to_string(),
        quant: None,
        original: hf.original.clone(),
    });
    let prefix = format!("{bare}-");
    let mut ids: Vec<String> = store
        .list()
        .unwrap_or_default()
        .into_iter()
        .map(|m| m.id)
        .filter(|id| id.starts_with(&prefix) || *id == bare)
        .collect();
    ids.sort();
    ids
}


/// `eullm pull hf.co/owner/repo[:quant]`.
///
/// The sequence itself lives in `models::pull`, shared with `POST /api/pull`,
/// so a repo layout the download path learns to handle is learned by both at
/// once. All this adds is printing.
///
/// Returns the id the model can be run as: the ref's own, or — when the same
/// file was already stored under another id and could not be linked — that
/// other id.
async fn cmd_pull_hf(store: &ModelStore, hf: &registry::HfRef) -> String {
    use crate::models::pull::{PullEvent, pull_from_huggingface};

    let id = hf_ref_to_model_id(hf);

    if let Some(gguf) = store.gguf_path(&id) {
        println!("Model '{id}' is already downloaded.");
        println!("  GGUF: {}", gguf.display());
        println!("\nRun with: eullm run {id}");
        return id;
    }

    println!("  Storing as: {id}");
    println!("  (off-catalog model — no license/VRAM metadata available)");
    println!();

    // Bounded, and the sender drops ticks rather than blocking: a download
    // must not be paced by how fast a terminal repaints.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<PullEvent>(256);
    let printer = tokio::spawn(async move {
        let mut last_line_was_progress = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                PullEvent::Status(s) => {
                    if last_line_was_progress {
                        eprintln!();
                        last_line_was_progress = false;
                    }
                    println!("  {s}");
                }
                PullEvent::Progress {
                    completed, total, ..
                } => {
                    eprint!("\r  {}", registry::format_progress(completed, total));
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    last_line_was_progress = true;
                }
                PullEvent::Done { .. } | PullEvent::Failed(_) => {}
            }
        }
        if last_line_was_progress {
            eprintln!();
        }
    });

    let outcome = pull_from_huggingface(store, hf, &id, false, tx).await;
    let _ = printer.await;

    match outcome {
        Ok(stored) => {
            if stored == id {
                println!("  Done. Model ready.");
            }
            println!("\nRun with: eullm run {stored}");
            stored
        }
        Err(e) => {
            eprintln!("Pull failed: {e}");
            std::process::exit(1);
        }
    }
}

/// Derive a filesystem-safe model id and the GGUF filename from a download
/// URL. `https://example.com/models/Gemma4.gguf?token=x` →
/// id `gemma4`, filename `Gemma4.gguf`.
///
/// The id is the lowercased filename stem with anything outside
/// `[a-z0-9._-]` collapsed to `-`, so it nests cleanly under the store root
/// and can be typed back as `eullm run <id>`.
fn url_to_model_id(url: &str) -> (String, String) {
    // Strip query/fragment, take the last path segment.
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let filename = path
        .rsplit('/')
        .find(|s| !s.is_empty())
        .unwrap_or("model.gguf")
        .to_string();

    let stem = filename.strip_suffix(".gguf").unwrap_or(&filename);
    let id = models::store::model_id_for(stem);

    // Ensure the stored filename ends in .gguf so gguf_path() finds it.
    let filename = if filename.to_lowercase().ends_with(".gguf") {
        filename
    } else {
        format!("{id}.gguf")
    };
    (id, filename)
}

/// Pull a GGUF directly from an arbitrary URL, outside the catalog.
///
/// `eullm pull https://host/path/model.gguf` — downloads into the store
/// under an id derived from the filename, writes an external manifest, and
/// the model then behaves like any catalog model (`run`, `list`, `rm`).
async fn cmd_pull_url(store: &ModelStore, url: &str) -> String {
    let (id, filename) = url_to_model_id(url);

    if let Some(gguf) = store.gguf_path(&id) {
        println!("Model '{id}' is already downloaded.");
        println!("  GGUF: {}", gguf.display());
        println!("\nRun with: eullm run {id}");
        return id;
    }

    println!("Pulling from URL: {url}");
    println!("  Storing as: {id}");
    println!("  (off-catalog model — no license/VRAM metadata available)");
    println!();

    let model_dir = store.model_path(&id);
    let gguf_dest = model_dir.join(&filename);

    let result = {
        use crate::registry::{download_file, format_progress};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        let last_printed = Arc::new(AtomicU64::new(0));
        let progress: registry::ProgressCallback = Box::new(move |downloaded, total| {
            let last = last_printed.load(Ordering::Relaxed);
            if downloaded - last > 10_000_000 || (total > 0 && downloaded >= total) {
                last_printed.store(downloaded, Ordering::Relaxed);
                eprint!("\r  {}", format_progress(downloaded, total));
                let _ = std::io::Write::flush(&mut std::io::stderr());
            }
        });
        download_file(url, &gguf_dest, None, Some(progress)).await
    };
    eprintln!();

    match result {
        Ok(()) => {
            let size = std::fs::metadata(&gguf_dest).map(|m| m.len()).unwrap_or(0);
            match store.write_external_manifest(&id, &filename, url, size, None, None) {
                Ok(_) => {
                    println!("  Done. Model ready.");
                    println!("\nRun with: eullm run {id}");
                }
                Err(e) => eprintln!("Warning: download succeeded but manifest write failed: {e}"),
            }
            id
        }
        Err(e) => {
            eprintln!("Download failed: {e}");
            // The .gguf.part is removed by the downloader; drop the dir too so
            // a failed pull leaves no trace (mirrors catalog-pull cleanup).
            let _ = store.delete(&id);
            std::process::exit(1);
        }
    }
}

/// `eullm pull <catalog-id | hf.co/… | https://…>`.
///
/// Returns the id the model can be run as. That is the one asked for, except
/// when the same file was already stored under another id and could not be
/// linked (see `models::pull::reuse_stored_weights`): nothing is downloaded
/// then, and the id returned is the one that has it — which is what lets
/// `eullm run` go on to load it instead of failing on an id with no weights.
async fn cmd_pull(store: &ModelStore, model: &str) -> String {
    if is_url(model) {
        return cmd_pull_url(store, model).await;
    }

    if let Some(hf) = registry::parse_hf_ref(model) {
        return cmd_pull_hf(store, &hf).await;
    }

    let entry = match catalog::find_model(model) {
        Some(e) => e,
        None => {
            eprintln!("Error: model '{model}' not found in EU catalog.");
            eprintln!(
                "The catalog's models: `eullm pull` with no model, in a terminal, or the chat's \
                 Model hub."
            );
            eprintln!();
            eprintln!("You can also pull a Hugging Face repo, or any GGUF by URL:");
            eprintln!("  eullm pull hf.co/owner/repo[:quant]");
            eprintln!("  eullm pull https://host/path/model.gguf");
            std::process::exit(1);
        }
    };

    // Check if already downloaded with GGUF
    if let Some(gguf) = store.gguf_path(&entry.id) {
        println!("Model '{}' is already downloaded.", entry.name);
        println!("  GGUF: {}", gguf.display());

        // If the catalog declares a multimodal projector (mmproj) and it's not
        // present on disk, fetch it now. Happens when the user pulled before
        // the catalog gained mmproj fields — without this branch the only fix
        // would be to delete the model and re-download the full ~7 GB.
        if entry.mmproj_repo.is_some()
            && entry.mmproj_filename.is_some()
            && store.mmproj_path(&entry.id).is_none()
        {
            let model_dir = store.model_path(&entry.id);
            if let Some(mmproj_filename) = download_mmproj(entry, &model_dir).await {
                // Refresh the manifest so its mmproj_file matches disk reality.
                // Which file the weights are is carried over as it was, not
                // taken from today's catalog entry: they may predate it.
                let gguf_name = gguf.file_name().and_then(|s| s.to_str());
                let existing = store.get(&entry.id).ok().flatten();
                let hf_file = existing.as_ref().and_then(|m| {
                    m.hf_repo
                        .as_deref()
                        .zip(m.hf_filename.as_deref())
                        .map(|(repo, path)| models::store::HfFile::new(repo, path))
                });
                if let Err(e) = store.write_manifest(
                    entry,
                    "ready",
                    gguf_name,
                    Some(&mmproj_filename),
                    hf_file.as_ref(),
                ) {
                    eprintln!("  Warning: mmproj downloaded but manifest update failed: {e}");
                }
            }
        }

        println!("\nRun with: eullm run {model}");
        return entry.id.clone();
    }

    println!("Pulling {} ...", entry.name);
    println!(
        "  {} | {} | ~{}GB VRAM | {}",
        entry.description,
        entry.base(),
        entry.vram_gb,
        entry.license
    );

    if entry.hf_repo.is_empty() {
        println!("  Warning: no download source configured for this model.");
        println!("  Writing manifest only (no GGUF file).");

        match store.write_manifest(entry, "metadata_only", None, None, None) {
            Ok(path) => println!("  Manifest saved to {}", path.display()),
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        return entry.id.clone();
    }

    // The same file may already be here under another id: pulled as
    // `hf.co/<its repo>:<its quant>`, which is stored under a name of its own.
    let weights = models::store::HfFile::new(&entry.hf_repo, &entry.hf_filename);
    match models::pull::reuse_stored_weights(
        store,
        &weights,
        &entry.id,
        std::slice::from_ref(&entry.hf_filename),
    ) {
        Some(models::pull::AlreadyStored::Linked { from }) => {
            println!(
                "  {} is already downloaded as '{from}': linked it as '{}' instead of \
                 downloading it again (no extra disk space).",
                entry.hf_filename, entry.id
            );
            // The projector comes along when `from` has the same one; when it
            // does not, `download_mmproj` fetches it as on a fresh pull (and
            // finds it already there otherwise).
            if let (Some(repo), Some(file)) = (&entry.mmproj_repo, &entry.mmproj_filename) {
                models::pull::link_stored_projector(
                    store,
                    &from,
                    &entry.id,
                    &models::store::HfFile::new(repo, file),
                );
            }
            let mmproj = download_mmproj(entry, &store.model_path(&entry.id)).await;
            if let Err(e) = store.write_manifest(
                entry,
                "ready",
                Some(&entry.hf_filename),
                mmproj.as_deref(),
                Some(&weights),
            ) {
                // Only links were made, so undoing them loses nothing.
                let _ = store.delete(&entry.id);
                eprintln!(
                    "Error: could not write the manifest for '{}': {e}",
                    entry.id
                );
                eprintln!("The model is still available as '{from}'.");
                std::process::exit(1);
            }
            println!("  Done. Model ready.");
            println!("\nRun with: eullm run {}", entry.id);
            return entry.id.clone();
        }
        Some(models::pull::AlreadyStored::Unlinked { from, reason }) => {
            println!(
                "  {} is already downloaded as '{from}', but could not be linked as '{}' \
                 ({reason}).",
                entry.hf_filename, entry.id
            );
            println!("  Nothing was downloaded: it is the same file, use '{from}'.");
            println!("\nRun with: eullm run {from}");
            return from;
        }
        None => {}
    }

    // Download GGUF from HuggingFace
    let short_name = entry.id.as_str();
    // Before anything is fetched: the directory has to be creatable. Doing
    // this here rather than letting the downloader hit it means a local
    // problem is reported as one, instead of surfacing mid-download under a
    // message about the model not being published.
    let model_dir = match store.ensure_model_dir(&entry.id) {
        Ok(dir) => dir,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };
    let gguf_dest = model_dir.join(&entry.hf_filename);

    println!(
        "  Downloading {} from HuggingFace ({})...",
        entry.hf_filename, entry.hf_repo
    );
    println!("  Destination: {}", gguf_dest.display());
    println!("  Size: ~{}", format_bytes(entry.size_bytes));
    println!();

    let hf_repo = entry.hf_repo.clone();
    let hf_filename = entry.hf_filename.clone();
    let entry_clone = entry.clone();

    // Download directly on the current async runtime — we're already inside
    // `#[tokio::main]`, so spawning a nested `Runtime::new().block_on()` here
    // panics with "Cannot start a runtime from within a runtime".
    let result = {
        use crate::registry::{download_from_huggingface, format_progress};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        let last_printed = Arc::new(AtomicU64::new(0));

        let progress: registry::ProgressCallback = Box::new(move |downloaded, total| {
            let last = last_printed.load(Ordering::Relaxed);
            // Print every 10MB or at completion
            if downloaded - last > 10_000_000 || (total > 0 && downloaded >= total) {
                last_printed.store(downloaded, Ordering::Relaxed);
                eprint!("\r  {}", format_progress(downloaded, total));
                let _ = std::io::Write::flush(&mut std::io::stderr());
            }
        });

        let expected_sha256 = if entry_clone.digest.is_empty() {
            None
        } else {
            Some(entry_clone.digest.as_str())
        };
        download_from_huggingface(
            &hf_repo,
            &hf_filename,
            &gguf_dest,
            expected_sha256,
            Some(progress),
        )
        .await
    };

    eprintln!(); // newline after progress

    // Optional: download the multimodal projector (mmproj) alongside the
    // GGUF. Multimodal models in the catalog declare `mmproj_repo` and
    // `mmproj_filename`; for everyone else this is a no-op.
    let mmproj_filename_stored: Option<String> = if result.is_ok() {
        download_mmproj(&entry_clone, &model_dir).await
    } else {
        None
    };

    match result {
        Ok(()) => {
            // Write manifest with GGUF file reference (and mmproj if pulled)
            match store.write_manifest(
                &entry_clone,
                "ready",
                Some(&entry_clone.hf_filename),
                mmproj_filename_stored.as_deref(),
                Some(&weights),
            ) {
                Ok(_) => {
                    println!("  Done. Model ready.");
                    println!("\nRun with: eullm run {}", short_name);
                }
                Err(e) => {
                    eprintln!("Warning: download succeeded but manifest write failed: {e}");
                }
            }
            entry_clone.id.clone()
        }
        Err(e) => {
            eprintln!("Download failed: {e}");
            eprintln!();
            eprintln!("This may be because the model hasn't been published yet.");
            eprintln!("You can also use a local GGUF file: eullm run ./path/to/model.gguf");

            // Clean up: the partial .gguf.part file is already removed by the
            // downloader. Any empty model directory the pull created stays
            // out of `eullm list` — we explicitly remove it so a failed pull
            // leaves no trace on disk. A subsequent `eullm pull <model>` will
            // re-attempt cleanly.
            let _ = store.delete(&entry_clone.id);
            std::process::exit(1);
        }
    }
}

/// Download the multimodal projector for `entry` into `model_dir`, if the
/// catalog declares one. Returns the on-disk filename when the file ended up
/// present (either freshly downloaded or already there), `None` otherwise.
/// Non-fatal: on failure we print a warning and let the caller proceed.
async fn download_mmproj(
    entry: &models::CatalogEntry,
    model_dir: &std::path::Path,
) -> Option<String> {
    let (Some(mmproj_repo), Some(mmproj_filename)) =
        (entry.mmproj_repo.as_ref(), entry.mmproj_filename.as_ref())
    else {
        return None;
    };
    let mmproj_dest = model_dir.join(mmproj_filename);

    // Idempotency: if the file is already on disk and non-empty, just record
    // it. Lets this helper be called from both the first pull and the
    // mmproj-recovery branch without re-downloading 800+ MB.
    if mmproj_dest.is_file()
        && let Ok(meta) = std::fs::metadata(&mmproj_dest)
        && meta.len() > 0
    {
        return Some(mmproj_filename.clone());
    }

    println!();
    println!(
        "  Downloading multimodal projector {} from {}...",
        mmproj_filename, mmproj_repo
    );
    println!("  Destination: {}", mmproj_dest.display());

    use crate::registry::{download_from_huggingface, format_progress};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let last_printed = Arc::new(AtomicU64::new(0));
    let progress: registry::ProgressCallback = Box::new(move |downloaded, total| {
        let last = last_printed.load(Ordering::Relaxed);
        if downloaded - last > 10_000_000 || (total > 0 && downloaded >= total) {
            last_printed.store(downloaded, Ordering::Relaxed);
            eprint!("\r  {}", format_progress(downloaded, total));
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
    });

    match download_from_huggingface(
        mmproj_repo,
        mmproj_filename,
        &mmproj_dest,
        None,
        Some(progress),
    )
    .await
    {
        Ok(()) => {
            eprintln!();
            println!("  mmproj ready ({}).", mmproj_filename);
            Some(mmproj_filename.clone())
        }
        Err(e) => {
            eprintln!();
            // Non-fatal: the GGUF is on disk, the model is usable in text-only
            // mode. Multimodal builds will refuse image input until the user
            // re-runs `pull` (which will retry this download) or drops the
            // file in manually.
            eprintln!("  Warning: mmproj download failed ({e}). Model will run text-only.");
            None
        }
    }
}

/// The folders models are read from, for the head of `eullm list` and
/// `eullm import`.
fn print_folders(store: &ModelStore) {
    let (root, source) = store.root_with_source();
    println!("Models in {} [{source}]", root.display());
    let (libraries, source) = store.libraries_with_source();
    for l in libraries {
        let missing = if l.is_dir() { "" } else { "  (not found)" };
        println!("Library   {} [{source}]{missing}", l.display());
    }
}

/// The `.gguf` files a scan of the libraries left out, and why.
fn print_skipped(store: &ModelStore) {
    let scan = store.library();
    if scan.skipped.is_empty() {
        return;
    }
    println!("\nNot models (left as they are):");
    for s in &scan.skipped {
        println!("  {}  {}", s.path.display(), s.reason);
    }
}

/// `eullm import`: what a scan of the libraries and the store's folder finds.
/// Writes nothing: every model found is listed and runs without a manifest,
/// and 0.7.95's import, which moved loose files into folders of their own,
/// changed a folder other programs may also read.
fn cmd_import(store: &ModelStore) {
    print_folders(store);
    let scan = store.library();
    println!();
    if scan.models.is_empty() {
        println!("No model found outside the store's downloaded models.");
    }
    for m in &scan.models {
        let projector = m
            .mmproj
            .as_deref()
            .and_then(|p| p.file_name())
            .map(|n| format!("  + {}", n.to_string_lossy()))
            .unwrap_or_default();
        println!(
            "  {:<32} {:>8}  {}{projector}",
            m.id,
            format_bytes(m.size_bytes),
            m.path.display()
        );
    }
    print_skipped(store);
    if let Some(first) = scan.models.first() {
        println!("\nNothing to import: they are listed and run as they are, e.g. eullm run {}", first.id);
    }
}

fn cmd_tuning(json: bool, forget: bool) -> Result<(), Box<dyn std::error::Error>> {
    use inference::profile;
    let Some(dir) = profile::dir() else {
        println!("Nothing is kept: {} is off.", profile::DIR_SETTING);
        return Ok(());
    };
    if forget {
        let gone = if dir.is_dir() { profile::forget(&dir)? } else { 0 };
        println!("{gone} profiles deleted from {}.", dir.display());
        return Ok(());
    }
    let kept = profile::kept(&dir);
    if json {
        println!("{}", serde_json::to_string_pretty(&kept)?);
    } else if kept.executions.is_empty() {
        println!(
            "Nothing learned yet: it takes an answer of a model that runs with --mtp.\n\
             It will be kept in {}.",
            dir.display()
        );
    } else {
        print!("{}", profile::report(&kept));
        println!("Kept in {}", dir.display());
    }
    Ok(())
}

fn cmd_list(store: &ModelStore) {
    match store.list_all() {
        Ok(models) if models.is_empty() => {
            print_folders(store);
            println!("\nNo models installed.");
            print_skipped(store);
            println!("\nAvailable models in EU catalog:");
            for entry in catalog::EU_CATALOG.iter() {
                println!(
                    "  {:<25} {:>3}GB  {}",
                    entry.id, entry.vram_gb, entry.description
                );
            }
            println!("\nPull with: eullm pull <model-name>");
            println!("Or run a local GGUF: eullm run ./path/to/model.gguf");
        }
        Ok(models) => {
            // NAME is the addressable id — exactly what you pass to `eullm run`.
            // The human-readable name is shown as a trailing description.
            print_folders(store);
            println!();
            println!(
                "{:<24} {:>8} {:>6} {:<16} DESCRIPTION",
                "NAME", "SIZE", "VRAM", "STATUS"
            );
            for m in &models {
                let size = format_bytes(m.size_bytes);
                let id = if m.id.is_empty() {
                    m.name.strip_prefix("eullm/").unwrap_or(&m.name)
                } else {
                    &m.id
                };
                // Prefer the current catalog name over the manifest's frozen
                // copy, so a stale display name (e.g. an old "(text-only)" tag)
                // self-corrects without a re-pull. External models fall back to
                // the manifest name.
                // A library model has no name of its own: its file says
                // what it is.
                let library_path = (m.status == "library")
                    .then(|| m.description.split_once(": ").map(|(_, p)| p))
                    .flatten();
                let desc = library_path
                    .or_else(|| catalog::find_model(id).map(|e| e.name.as_str()))
                    .unwrap_or(m.name.as_str());
                // `status` is whatever was written into the manifest at pull
                // time, so it keeps saying `ready` for a model whose GGUF is
                // missing. Check the disk instead of repeating the file.
                let status = if store.is_present(id) {
                    m.status.clone()
                } else {
                    format!("{} (file missing)", m.status)
                };
                println!(
                    "{:<24} {:>8} {:>4}GB  {:<16} {}",
                    id, size, m.vram_gb, status, desc
                );
            }
            println!(
                "\nRun one with: eullm run <NAME>   (e.g. eullm run {})",
                models
                    .first()
                    .map(|m| if m.id.is_empty() {
                        m.name.as_str()
                    } else {
                        m.id.as_str()
                    })
                    .unwrap_or("<NAME>")
            );
            print_skipped(store);
        }
        Err(e) => {
            eprintln!("Error listing models: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_show(store: &ModelStore, model: &str) {
    // First check local store, and the libraries
    match store.get_any(model) {
        Ok(Some(manifest)) => {
            // Show the addressable id and the fresh catalog name when known.
            let id = if manifest.id.is_empty() {
                model
            } else {
                &manifest.id
            };
            let display_name = catalog::find_model(id)
                .map(|e| e.name.clone())
                .unwrap_or_else(|| manifest.name.clone());
            println!("Name:        {id}");
            println!("Model:       {display_name}");
            println!("Description: {}", manifest.description);
            println!("Base:        {}", manifest.base);
            println!("Languages:   {}", manifest.languages.join(", "));
            println!("VRAM:        {}GB", manifest.vram_gb);
            println!("Size:        {}", format_bytes(manifest.size_bytes));
            println!("License:     {}", manifest.license);
            println!("Digest:      {}", manifest.digest);
            println!("Pulled:      {}", manifest.pulled_at);
            println!("Status:      {}", manifest.status);
        }
        Ok(None) => {
            // Check catalog
            if let Some(entry) = catalog::find_model(model) {
                println!("Model:       {} (not pulled)", entry.name);
                println!("Description: {}", entry.description);
                println!("Base:        {}", entry.base());
                println!("Languages:   {}", entry.languages.join(", "));
                println!("VRAM:        {}GB", entry.vram_gb);
                println!("Size:        {}", format_bytes(entry.size_bytes));
                println!("License:     {}", entry.license);
                println!("\nPull with: eullm pull {}", entry.id);
            } else {
                eprintln!("Error: model '{model}' not found.");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("Error reading model: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_rm(store: &ModelStore, model: &str, force: bool) {
    // Resolve the model to its on-disk manifest so we can show name + size
    // in the confirmation prompt. If there's no manifest, refuse.
    // A library's files belong to the user and to whatever else reads the
    // folder: EuLLM lists and runs them, and deletes nothing there.
    if store.get(model).ok().flatten().is_none()
        && let Some(m) = store.library_model(model)
    {
        eprintln!(
            "Error: '{model}' is {} in a model library, which EuLLM only reads.\n  \
             Delete the file yourself if you want it gone.",
            m.path.display()
        );
        std::process::exit(1);
    }
    let manifest = match store.get(model) {
        Ok(Some(m)) => m,
        Ok(None) => {
            eprintln!("Error: model '{model}' is not installed locally.");
            eprintln!("Run `eullm list` to see installed models.");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("Error reading model: {e}");
            std::process::exit(1);
        }
    };

    if !force {
        // Be explicit about what is going away — the confirmation has to
        // carry enough info that the user can't fat-finger it on a 45 GB
        // download they actually wanted to keep.
        print!(
            "Remove '{}' ({})? [y/N] ",
            manifest.name,
            format_bytes(manifest.size_bytes)
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let mut input = String::new();
        if std::io::stdin().read_line(&mut input).is_err() {
            eprintln!("Cancelled.");
            std::process::exit(1);
        }
        let answer = input.trim().to_lowercase();
        if answer != "y" && answer != "yes" {
            println!("Cancelled.");
            return;
        }
    }

    // Named before the model's file is gone, which is what tells whose they are.
    let heads = store
        .gguf_path(model)
        .map(|gguf| mtp::heads_in_store(&gguf, store.root_with_source().0))
        .unwrap_or_default();
    match store.delete(model) {
        // Weights a pull linked into a second id stay with that id.
        Ok(Some(removed)) if removed.shared > 0 => println!(
            "Removed '{}' ({} freed; {} stays on disk, shared with another model).",
            manifest.name,
            format_bytes(removed.freed),
            format_bytes(removed.shared)
        ),
        Ok(Some(removed)) => println!(
            "Removed '{}' ({} freed).",
            manifest.name,
            format_bytes(removed.freed)
        ),
        Ok(None) => println!("Nothing to remove (already gone)."),
        Err(e) => {
            eprintln!("Error removing model: {e}");
            std::process::exit(1);
        }
    }
    for head in heads {
        println!(
            "Its MTP head stays, for the model's other quantizations: {}",
            head.display()
        );
    }
}

/// Resolve a model argument to a GGUF file path.
///
/// Supports:
/// - Local GGUF file path: `./model.gguf` or `/path/to/model.gguf`
/// - Downloaded catalog model: `legal-it-7b` → `~/.eullm/models/legal-it-7b/*.gguf`
fn resolve_model_path(model: &str, store: &ModelStore) -> Option<PathBuf> {
    let path = PathBuf::from(model);

    // Direct GGUF file path
    if path.exists() && path.extension().is_some_and(|e| e == "gguf") {
        return Some(path);
    }

    // Check model store for downloaded GGUF files, then the libraries
    store.resolve_gguf(model)
}

/// `--max-loaded-models`, `--default-model` and `--auto-model`, resolved
/// against the store; exits when one of the models named is no model, as for
/// `--decision-model`, or when `--auto-model` is refused. `mmproj` is
/// `--mmproj`, which gives every model a projector; `no_mmproj` is
/// `--no-mmproj`, which takes every model's away.
fn residency_config(
    store: &ModelStore,
    mmproj: Option<&std::path::Path>,
    no_mmproj: bool,
    flags: api::ResidencyFlags,
) -> api::ResidencyConfig {
    api::ResidencyConfig::resolve(&flags, |arg| candidate_facts(arg, store, mmproj, no_mmproj))
        .unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        })
}

/// A generation model named on the command line, with what the store and
/// the catalog say it is, and whether it can read images: what
/// `--default-model` and `--auto-model` are resolved with. The store's
/// description is taken only when someone wrote one: not an external pull's
/// provenance, and not the catalog's text a catalog pull copied there.
fn candidate_facts(
    arg: &str,
    store: &ModelStore,
    mmproj: Option<&std::path::Path>,
    no_mmproj: bool,
) -> Option<api::CandidateFacts> {
    let model = named_model(arg, store)?;
    let entry = catalog::find_model(&model.name);
    let store_description = store
        .get(&model.name)
        .ok()
        .flatten()
        .and_then(|manifest| manifest.written_description().map(str::to_string))
        .filter(|text| entry.is_none_or(|entry| entry.description.trim() != text.as_str()));
    let has_projector = !no_mmproj
        && (mmproj.is_some()
            || store.mmproj_path(&model.name).is_some()
            || models::store::mmproj_beside(&model.path).is_some());
    Some(api::CandidateFacts {
        catalog: entry.map(|entry| api::CatalogFacts {
            description: entry.description.clone(),
            params_b: entry.params_b,
            domain: entry.domain.clone(),
        }),
        model,
        store_description,
        has_projector,
    })
}

/// A probability on the command line: a number from 0 to 1.
fn parse_probability(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(p) if (0.0..=1.0).contains(&p) => Ok(p),
        Ok(p) => Err(format!("{p} is not between 0 and 1")),
        Err(e) => Err(e.to_string()),
    }
}

/// `--n-batch` as `--n-ubatch` leaves it (see `inference::batch_for_ubatch`),
/// said out loud when the micro-batch raised it: a flag that changes another
/// flag's value without a word is the confusion the raise exists to avoid.
fn launch_n_batch(n_batch: u32, n_ubatch: u32) -> u32 {
    let raised = inference::batch_for_ubatch(n_batch, n_ubatch);
    if raised != n_batch {
        println!(
            "[EULLM] --n-batch raised from {n_batch} to {raised} to hold --n-ubatch {n_ubatch}."
        );
    }
    raised
}

/// A generation model named on the command line, under the name requests
/// will use for it (see `launch_companion_name`), and its GGUF. An Ollama
/// tag (`qwen3:8b`) is taken as the store name it stands for.
fn named_model(arg: &str, store: &ModelStore) -> Option<api::NamedModel> {
    let normalized = arg.replace(':', "-");
    let (arg, path) = resolve_model_path(arg, store)
        .map(|path| (arg, path))
        .or_else(|| {
            resolve_model_path(&normalized, store).map(|path| (normalized.as_str(), path))
        })?;
    Some(api::NamedModel {
        name: launch_companion_name(arg, &path),
        path,
    })
}

/// The name a request would use to ask for a model loaded at launch by
/// `--embedding-model` or `--decision-model`, or named by `--default-model`:
/// what was typed for a store name, the file name for a path.
///
/// The embedder used to take its file name in both cases. A stored model is
/// asked for by its store name, as `eullm list` shows it, and its file is
/// named after the release (`Qwen3-Embedding-0.6B-Q8_0.gguf` in
/// `qwen3-embedding-0.6b-gguf-q8_0`), so the first request naming it found
/// no model of that name loaded and loaded it again — as a model no longer
/// reserved, which the next generation load could evict.
fn launch_companion_name(arg: &str, path: &std::path::Path) -> String {
    if arg.ends_with(".gguf") || arg.contains(['/', '\\']) {
        path.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| arg.to_string())
    } else {
        arg.to_string()
    }
}

/// Build the `--embedding-model` companion's kept context now, at the size of
/// its longest input, and say what was loaded. Built before the generation
/// model is sized, it is memory already in use when `--fit` reads what is
/// free: a long input then never needs room the generation model took. When
/// it cannot be built — a card already full — the embedder still starts, and
/// its first input builds the context in whatever room is left.
fn keep_launch_embedding_context(
    model: &inference::embedding::EmbeddingModel,
    path: &std::path::Path,
    weights_bytes: u64,
) {
    match model.reserve_context() {
        Ok(()) => println!(
            "Embedding model loaded: {} ({weights_bytes} bytes, and a context for {} tokens kept \
             for every request; {} MiB kept free beside them)",
            path.display(),
            model.largest_context(),
            fit::EMBEDDING_COMPUTE_RESERVE_BYTES / (1024 * 1024)
        ),
        Err(e) => println!(
            "Embedding model loaded: {} ({weights_bytes} bytes). Its context could not be kept \
             yet ({e}): the first input builds it, in the room left then.",
            path.display()
        ),
    }
}

#[cfg(test)]
mod launch_companion_name_tests {
    use super::launch_companion_name;
    use std::path::Path;

    #[test]
    fn a_store_name_is_kept_as_typed() {
        let path = Path::new(
            "/home/u/.eullm/models/qwen3-embedding-0.6b-gguf-q8_0/Qwen3-Embedding-0.6B-Q8_0.gguf",
        );
        assert_eq!(
            launch_companion_name("qwen3-embedding-0.6b-gguf-q8_0", path),
            "qwen3-embedding-0.6b-gguf-q8_0"
        );
    }

    #[test]
    fn a_path_is_named_by_its_file() {
        let path = Path::new("/models/Qwen3-Embedding-0.6B-Q8_0.gguf");
        assert_eq!(
            launch_companion_name("/models/Qwen3-Embedding-0.6B-Q8_0.gguf", path),
            "Qwen3-Embedding-0.6B-Q8_0"
        );
        assert_eq!(
            launch_companion_name("Qwen3-Embedding-0.6B-Q8_0.gguf", path),
            "Qwen3-Embedding-0.6B-Q8_0"
        );
    }

    /// A model named on the command line goes by its store name, an Ollama
    /// tag of it included, or by its file's stem; one not there is none.
    #[test]
    fn a_named_model_is_found_under_the_name_requests_use() {
        let dir = std::env::temp_dir().join(format!("eullm-named-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("qwen3-8b")).unwrap();
        let weights = dir.join("qwen3-8b").join("Qwen3-8B-Q4_K_M.gguf");
        std::fs::write(&weights, b"GGUF").unwrap();
        let store = super::ModelStore::at(dir.clone());
        for arg in ["qwen3-8b", "qwen3:8b"] {
            let named = super::named_model(arg, &store).expect(arg);
            assert_eq!(named.name, "qwen3-8b", "{arg}");
            assert_eq!(named.path, weights);
        }
        let by_path = super::named_model(weights.to_str().unwrap(), &store).expect("a path");
        assert_eq!(by_path.name, "Qwen3-8B-Q4_K_M");
        assert!(super::named_model("qwen3-14b", &store).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What `--auto-model` reads about a model: the description someone
    /// wrote in its manifest, not the catalog's text a pull copied there;
    /// the catalog's facts; and a projector beside its weights.
    #[test]
    fn a_candidates_facts_come_from_its_manifest_the_catalog_and_its_directory() {
        let dir = std::env::temp_dir().join(format!("eullm-facts-{}", uuid::Uuid::new_v4()));
        let catalog = super::catalog::find_model("qwen3-8b").expect("in the catalog");
        let stored = |id: &str, description: &str, projector: bool| {
            std::fs::create_dir_all(dir.join(id)).unwrap();
            std::fs::write(dir.join(id).join("model.gguf"), b"GGUF").unwrap();
            if projector {
                std::fs::write(dir.join(id).join("mmproj-F16.gguf"), b"GGUF").unwrap();
            }
            let manifest = serde_json::json!({
                "id": id, "name": id, "description": description, "languages": [],
                "base": "x", "vram_gb": 0, "size_bytes": 0, "license": "MIT", "digest": "",
                "pulled_at": "2026-10-01T00:00:00Z", "status": "ready", "gguf_file": "model.gguf",
            });
            std::fs::write(dir.join(id).join("manifest.json"), manifest.to_string()).unwrap();
        };
        stored("qwen3-8b", &catalog.description, false);
        stored("mine", "Italian contracts and case law", true);
        stored("pulled", "External model pulled from hf.co/x/y", false);
        let store = super::ModelStore::at(dir.clone());
        let facts = |id| super::candidate_facts(id, &store, None, false).expect(id);

        let qwen = facts("qwen3-8b");
        assert_eq!(qwen.store_description, None, "the catalog's own text");
        assert_eq!(qwen.catalog.map(|c| c.params_b), Some(catalog.params_b));
        let mine = facts("mine");
        assert_eq!(
            mine.store_description.as_deref(),
            Some("Italian contracts and case law")
        );
        assert!(mine.has_projector && !qwen.has_projector);
        assert_eq!(facts("pulled").store_description, None, "only provenance");
        let projector = std::path::Path::new("/models/mmproj.gguf");
        assert!(
            super::candidate_facts("qwen3-8b", &store, Some(projector), false)
                .unwrap()
                .has_projector,
            "--mmproj gives every model one"
        );
        assert!(
            !super::candidate_facts("mine", &store, None, true)
                .unwrap()
                .has_projector,
            "--no-mmproj takes every model's away"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Check what service is running on a given port.
async fn detect_port_service(port: u16) -> Option<String> {
    use tokio::net::TcpStream;

    let addr = format!("127.0.0.1:{port}");
    if TcpStream::connect(&addr).await.is_err() {
        return None;
    }

    let url = format!("http://127.0.0.1:{port}/api/version");
    if let Ok(resp) = reqwest::get(&url).await
        && let Ok(body) = resp.text().await
        && body.contains("version")
    {
        if body.contains("eullm") {
            return Some("eullm (already running)".into());
        }
        return Some(format!("another service (response: {body})"));
    }

    Some("unknown service".into())
}

/// The ports a command will not start without, each with the flag that
/// moves it, checked before anything is loaded.
///
/// `eullm run` is the chat: with its UI port answered by another service the
/// browser would open someone else's page, so both ports must be free.
/// `eullm serve` is the API: since 0.8.5 it opens the chat UI too, but a UI
/// port already taken must not stop it, as the 0.8.5 changelog says;
/// `api::serve` logs that the UI could not be bound and serves the API. 0.8.5
/// refused it, and on a LUMI node, where every benchmark server has its own
/// API port, each server after the first exited at start (226 points of the
/// `r-v085` round, 01/02-11-2026).
fn ports_required(
    api_port: u16,
    ui_port: Option<u16>,
    ui_required: bool,
) -> Vec<(u16, &'static str)> {
    let mut ports = vec![(api_port, "--port")];
    if ui_required && let Some(p) = ui_port {
        ports.push((p, "--ui-port"));
    }
    ports
}

/// Ensure the port is available, or exit with a helpful message naming
/// `flag`, the option that moves it.
async fn ensure_port_available(port: u16, flag: &str, replace: bool) {
    if let Some(service) = detect_port_service(port).await {
        if replace {
            eprintln!("Port {port} is in use by {service}.");
            eprintln!("Attempting to take over...");
            eprintln!("Error: --replace is not yet implemented. Stop the service manually.");
            std::process::exit(1);
        } else {
            eprintln!("Error: port {port} is already in use by {service}.");
            eprintln!();
            eprintln!("Options:");
            eprintln!("  1. Stop the existing service on port {port}");
            eprintln!(
                "  2. Use a different port:  {flag} {}",
                port.saturating_add(1)
            );
            std::process::exit(1);
        }
    }
}

/// Open `url` in the user's default browser, cross-platform. Fire-and-forget:
/// spawns the OS handler and returns immediately (the engine keeps running).
fn open_browser(url: &str) -> std::io::Result<()> {
    use std::process::Command;
    #[cfg(target_os = "windows")]
    let mut cmd = {
        // `start` is a cmd builtin; the empty "" is the window-title argument.
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    // The handler's own diagnostics are not ours to print. On a machine with
    // no graphical browser, xdg-open walks its fallback list and reports each
    // miss, so the engine's startup ended in seven `command not found` lines
    // followed by `no method available` — noise that reads like the engine
    // failing, right after the banner said it was ready. Reported from a real
    // session (issue #286). The spawn result still decides which of the two
    // messages the caller prints, so a failure is still visible, in one line
    // and in our own words.
    cmd.stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
}

/// Download `head` into the store with a progress line. `None` when it could
/// not be, which is said: the model works without it.
async fn fetch_mtp_head(
    store: &ModelStore,
    head: &mtp::Published,
    info: &fit::GgufInfo,
) -> Option<PathBuf> {
    println!(
        "MTP: downloading {} ({}) from {}, once: the head this model writes faster with \
         (--mtp 0 does without).",
        head.file_name(),
        format_bytes(head.bytes),
        head.repo
    );
    let last_printed = std::sync::atomic::AtomicU64::new(0);
    let progress: registry::ProgressCallback = Box::new(move |downloaded, total| {
        use std::sync::atomic::Ordering;
        let last = last_printed.load(Ordering::Relaxed);
        if downloaded.saturating_sub(last) > 10_000_000 || (total > 0 && downloaded >= total) {
            last_printed.store(downloaded, Ordering::Relaxed);
            eprint!("\r  {}", registry::format_progress(downloaded, total));
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
    });
    let done = mtp::download(head, info, store.root_with_source().0, Some(progress)).await;
    eprintln!();
    match done {
        Ok(path) => Some(path),
        Err(e) => {
            println!("MTP: the head was not downloaded ({e}); going on without drafts.");
            None
        }
    }
}

/// `eullm pull`, once the model is here: the MTP head published for it, when
/// it is missing. Not for the pull `eullm run` makes of a model it does not
/// find: the launch that follows sees to the head, as `--mtp` asks.
async fn pull_missing_mtp_head(store: &ModelStore, id: &str) {
    let Some(gguf) = store.gguf_path(id) else {
        return;
    };
    let repo = store.recorded_repo(&gguf);
    let root = store.root_with_source().0;
    if let Some((head, info)) = mtp::published_for_pull(&gguf, repo.as_deref(), root).await {
        fetch_mtp_head(store, &head, &info).await;
    }
}

/// What the launch model is sized with, for the plans `--mtp auto` compares.
struct LaunchSizing<'a> {
    info: &'a fit::GgufInfo,
    layout: &'a fit::MoeLayout,
    file_size: u64,
    ctx_size: u32,
    kv_bpe_k: f64,
    kv_bpe_v: f64,
    n_ubatch: u32,
    /// Everything spoken for but the projector and the head.
    reserve: u64,
    mmproj_bytes: u64,
    flags: fit::OffloadFlags,
}

impl LaunchSizing<'_> {
    fn plan(&self, head_bytes: u64, own_head: bool) -> fit::OffloadPlan {
        fit::plan_offload(
            fit::vram_bytes(),
            Some(self.info),
            Some(self.layout),
            self.file_size,
            self.ctx_size,
            self.kv_bpe_k,
            self.kv_bpe_v,
            self.reserve.saturating_add(head_bytes),
            self.mmproj_bytes,
            fit::OffloadFlags {
                drafts_with_own_head: own_head,
                ..self.flags
            },
        )
    }

    /// Whether a head has room beside the model: the one in its GGUF, or one
    /// of `file_bytes` in a file, on this machine or still to download.
    fn room_for(&self, file_bytes: Option<u64>) -> Result<(), &'static str> {
        let (info, ctx, k, v) = (Some(self.info), self.ctx_size, self.kv_bpe_k, self.kv_bpe_v);
        let head_bytes = match file_bytes {
            Some(bytes) => fit::mtp_file_reserve_bytes(bytes, info, ctx, k, v, self.n_ubatch),
            None => fit::mtp_reserve_bytes(info, ctx, k, v, self.n_ubatch),
        };
        mtp::room_for(
            &self.plan(0, false),
            &self.plan(head_bytes, file_bytes.is_none()),
            file_bytes,
        )
    }
}

/// `--mtp N` for the launch model: where its GGUF has no head, the file to
/// draft with, found or downloaded. Whoever gives N has weighed the room.
async fn told_drafting(
    store: &ModelStore,
    gguf: &std::path::Path,
    drafting: mtp::Drafting,
    batch_size: usize,
) -> mtp::Drafting {
    if drafting.max == 0 || drafting.file.is_some() || batch_size != 1 {
        return drafting;
    }
    let Some(info) = fit::read_gguf_info(gguf) else {
        return drafting;
    };
    let Some(layout) = fit::read_model_moe_layout(gguf, info.n_layers) else {
        return drafting;
    };
    let root = store.root_with_source().0;
    let drafting = match mtp::with_local_file(drafting, gguf, &info, &layout, root) {
        Ok(ready) => return ready,
        Err(missing) => missing,
    };
    let recorded = store.recorded_repo(gguf);
    let file = match mtp::published(gguf, &info, &layout, recorded.as_deref(), root).await {
        Ok(Some(head)) => fetch_mtp_head(store, &head, &info).await,
        Ok(None) => None,
        Err(e) => {
            println!("MTP: could not look for this model's head online ({e}).");
            None
        }
    };
    mtp::Drafting { file, ..drafting }
}

/// `--mtp auto` for the launch model: the head to draft with, downloaded when
/// it is published and missing, or no drafts, and why.
async fn auto_drafting(
    store: &ModelStore,
    gguf: &std::path::Path,
    sizing: &LaunchSizing<'_>,
) -> mtp::Drafting {
    let root = store.root_with_source().0;
    let mut why_not = None;
    for drafting in mtp::local(gguf, sizing.info, sizing.layout, root) {
        let bytes = drafting
            .file
            .as_deref()
            .map(|f| std::fs::metadata(f).map_or(0, |m| m.len()));
        match sizing.room_for(bytes) {
            Ok(()) => return drafting,
            Err(why) => why_not = Some(why),
        }
    }
    let recorded = store.recorded_repo(gguf);
    match mtp::published(gguf, sizing.info, sizing.layout, recorded.as_deref(), root).await {
        Ok(Some(head)) => match sizing.room_for(Some(head.bytes)) {
            Ok(()) => {
                if let Some(file) = fetch_mtp_head(store, &head, sizing.info).await {
                    return mtp::Drafting {
                        file: Some(file),
                        max: inference::draft_pace::AUTO_MAX_DRAFTS,
                        auto: true,
                    };
                }
                return mtp::Drafting::default();
            }
            Err(why) => why_not = Some(why),
        },
        Ok(None) => {}
        Err(e) => println!("MTP: could not look for this model's head online ({e})."),
    }
    if let Some(why) = why_not {
        println!("MTP: no drafts, {why} (--mtp N drafts anyway).");
    }
    mtp::Drafting::default()
}

/// `--ctx-size auto`: the window this launch gets, printed with why. A dense
/// model is sized with [`fit::auto_context`], beside the MTP head it drafts
/// with; anything else (a MoE model, `--no-fit`, or a card or header that
/// cannot be read) takes the default of 4096, because the window and what
/// else is loaded trade against each other there and a number should be asked
/// for.
#[allow(clippy::too_many_arguments)]
fn resolve_auto_context(
    gguf_path: &std::path::Path,
    sized: bool,
    cache_type_k: &inference::KvCacheType,
    cache_type_v: &inference::KvCacheType,
    vram_reserve: u64,
    extra_reserve: u64,
    head: vram_claims::MtpHead<'_>,
    n_ubatch: u32,
    kv: fit::KvLayout,
) -> u32 {
    let default = fit::AUTO_CTX_FLOOR;
    let info = fit::read_gguf_info(gguf_path).map(|info| info.with_kv_layout(kv));
    let moe = info.as_ref().is_some_and(|i| {
        fit::read_model_moe_layout(gguf_path, i.n_layers).is_some_and(|l| l.is_moe())
    });
    if !sized || moe {
        println!(
            "[EULLM] --ctx-size auto: {} -> {default} tokens; give a number to choose.",
            if moe {
                "a MoE model trades the window against its experts"
            } else {
                "no sizing here (--no-fit)"
            }
        );
        return default;
    }
    // The slots divide the window, in blocks of 256 tokens.
    let slots = kv.slots;
    let align = slots * 256 / gcd(slots, 256);
    let kv_bpe_k = inference::cache_type_bytes_per_elem(cache_type_k);
    let kv_bpe_v = inference::cache_type_bytes_per_elem(cache_type_v);
    let file_size = fit::model_file_bytes(gguf_path);
    let window_beside = |head_bytes: u64| {
        fit::auto_context(
            fit::vram_bytes(),
            info.as_ref(),
            file_size,
            kv_bpe_k,
            kv_bpe_v,
            vram_reserve,
            extra_reserve.saturating_add(head_bytes),
            align,
        )
    };
    let head_bytes =
        |ctx: u32| head.reserve_bytes(info.as_ref(), ctx, kv_bpe_k, kv_bpe_v, n_ubatch);
    // The head's own cache grows with the window: sized beside the head of a
    // window that can only shrink from there, the second one leaves it room.
    match window_beside(head_bytes(default)).and_then(|auto| window_beside(head_bytes(auto.ctx))) {
        Some(auto) if auto.whole => {
            println!(
                "[EULLM] --ctx-size auto: {} tokens, the most that keeps every layer on the GPU.",
                auto.ctx
            );
            auto.ctx
        }
        Some(auto) => {
            println!(
                "[EULLM] --ctx-size auto: not every layer fits even at {} tokens; using that, \
                 and the split below.",
                auto.ctx
            );
            auto.ctx
        }
        None => {
            println!(
                "[EULLM] --ctx-size auto: could not read the card or the model; using {default} tokens."
            );
            default
        }
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Valid launch values for `--batch-size`.
///
/// 0 is sequential mode (also forced for the one-shot `--image`); 1..=64 are the
/// scheduler slots, the same ceiling request overrides already enforce.
/// Anything past that truncates through `as u32` into values that panic
/// divisions (`ctx_size / batch_size`) or size absurd queues, so refuse up
/// front instead of crashing after the model loaded.
fn validate_launch_batch_size(n: usize) -> Result<usize, String> {
    const MAX_LAUNCH_BATCH_SIZE: usize = 64;
    if n <= MAX_LAUNCH_BATCH_SIZE {
        Ok(n)
    } else {
        Err(format!(
            "--batch-size must be between 0 and {MAX_LAUNCH_BATCH_SIZE} (0 = sequential), got {n}"
        ))
    }
}

#[cfg(test)]
mod launch_batch_size_tests {
    use super::validate_launch_batch_size;

    #[test]
    fn sequential_and_normal_sizes_pass() {
        for n in [0, 1, 8, 64] {
            assert_eq!(validate_launch_batch_size(n), Ok(n));
        }
    }

    #[test]
    fn absurd_sizes_fail_including_u32_truncation() {
        // 2^32 is the sharp one: `as u32` turns it into zero slots, which
        // panics the per-sequence division at startup.
        for n in [65, 1_000_000, 4_294_967_296usize, usize::MAX] {
            assert!(validate_launch_batch_size(n).is_err(), "accepted {n}");
        }
    }
}

#[cfg(test)]
mod ports_required_tests {
    use super::ports_required;

    #[test]
    fn serve_needs_its_api_port_only_and_run_its_chat_port_too() {
        // `serve` with the chat UI on: another server holding 11435 is no
        // reason to refuse the API (a node of several benchmark servers).
        assert_eq!(
            ports_required(18020, Some(11435), false),
            vec![(18020, "--port")]
        );
        // `run` is the chat: its UI port taken stops it, naming the flag.
        assert_eq!(
            ports_required(11434, Some(11435), true),
            vec![(11434, "--port"), (11435, "--ui-port")]
        );
        // `--no-ui`: nothing but the API port, either way.
        assert_eq!(ports_required(11434, None, true), vec![(11434, "--port")]);
    }
}

#[allow(clippy::too_many_arguments)]
async fn cmd_run(
    store: &ModelStore,
    model: &str,
    port: u16,
    replace: bool,
    gpu_layers: i32,
    fit: bool,
    // True only when the user typed `--fit`. Automatic sizing (the
    // default) must never block on a prompt: see `run_fit_headless`.
    fit_explicit: bool,
    fit_strict: bool,
    cpu_moe: bool,
    n_cpu_moe: u32,
    rs_seq: u32,
    mtp: mtp::MtpAsk,
    mtp_p_min: f32,
    mtp_model: Option<PathBuf>,
    moe_cache: Option<fit::MoeCache>,
    vram_reserve: u32,
    no_mmap: bool,
    mmap: bool,
    moe_prefetch: u32,
    load_threads: readahead::LoadThreads,
    kv_unified: bool,
    gpu_split: gpu_split::GpuSplit,
    ctx_checkpoints: usize,
    checkpoint_min_step: u32,
    mut ctx_size: u32,
    threads: Option<u32>,
    batch_size: usize,
    flash_attn: bool,
    n_batch: u32,
    n_ubatch: Option<u32>,
    cache_type_k: inference::KvCacheType,
    cache_type_v: inference::KvCacheType,
    web: bool,
    ui_port: Option<u16>,
    open_chat: bool,
    image: Option<PathBuf>,
    rust_debug: bool,
    mmproj: Option<PathBuf>,
    mmproj_offload: Option<bool>,
    no_mmproj: bool,
    keep_alive: Option<std::time::Duration>,
    embedding_model: Option<String>,
    decision_model: Option<String>,
    decision_ctx: u32,
    residency: api::ResidencyConfig,
) {
    let vram_reserve = fit::vram_reserve_bytes(vram_reserve);
    let batch_size = validate_launch_batch_size(batch_size).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    // `--image` is a one-shot multimodal probe: load, send the bytes + prompt,
    // print the output, exit. Forces sequential mode (the scheduler does not
    // yet route media) and skips port binding because we won't serve an API.
    let multimodal_oneshot = image.is_some();
    let batch_size = if multimodal_oneshot { 0 } else { batch_size };
    // What the API server is told, kept separate from the value this
    // launch resolves for its own model (see the multimodal fallback below).
    let launch_batch_size = batch_size;
    let ui_port = if multimodal_oneshot { None } else { ui_port };

    // `--fit` may override this below once the GGUF file is resolved; until
    // then it is exactly the user-provided `--gpu-layers`.
    let mut gpu_layers = gpu_layers;
    // The MoE auto-sizing step (below, alongside `--fit`) may override these
    // too — only when the user hasn't already chosen one explicitly.
    let mut cpu_moe = cpu_moe;
    let mut n_cpu_moe = n_cpu_moe;
    // The expert cache `--moe-cache` comes to for the launch model, once sized.
    let mut moe_cache_bytes: u64 = 0;
    let mut moe_cache_grow: Option<fit::MoeCacheGrow> = None;
    // The slots of `--moe-prefetch` the launch model gets, once it is known
    // whether its experts are in RAM and pinned.
    let mut moe_prefetch_slots: u32 = 0;
    // Set where `--fit` keeps the experts of some layers in RAM: the load
    // checks that split against what llama.cpp measures (see
    // `inference::measured_fit`).
    let mut measured_fit: Option<inference::measured_fit::MeasuredFit> = None;
    // A MoE model with an expert cache, beside a GPU of another backend: the
    // first GPU alone (`fit::moe_cache_on_first_gpu_alone`).
    let mut first_gpu_only = false;
    // `--n-batch`, `--n-ubatch` and `--no-mmap` as given, for the API server,
    // which sizes every model it loads from them; the launch model's own may
    // change below with an expert cache (`fit::MOE_CACHE_N_UBATCH`,
    // `fit::plan_read_into_memory`).
    let (n_batch_flag, n_ubatch_flag, no_mmap_flag) = (n_batch, n_ubatch, no_mmap);
    let mut n_batch = n_batch;
    let mut n_ubatch = n_ubatch.unwrap_or(inference::DEFAULT_N_UBATCH);
    let mut no_mmap = no_mmap;
    let mut gpu_split = gpu_split;
    // What the user actually asked for, before --fit specializes the mut
    // bindings above to the LAUNCH model. The API server must inherit these
    // originals: with --fit it re-sizes each model it loads against them,
    // and handing it the launch model's computed split instead is exactly
    // the bug where a dense 27B's 43/64 split was reused to load a 22 GB
    // MoE and OOM'd.
    let flag_gpu_layers = gpu_layers;
    let flag_cpu_moe = cpu_moe;
    let flag_n_cpu_moe = n_cpu_moe;

    if !multimodal_oneshot {
        for (p, flag) in ports_required(port, ui_port, true) {
            ensure_port_available(p, flag, replace).await;
        }
    }

    let model_name: String;
    // The resolved GGUF path, kept for the API's launch-model allowance (see
    // `api::AppState::launch_model`) because `gguf_path` itself is moved into
    // the loader.
    let launch_gguf_path: Option<PathBuf>;
    // Carried out of the load block so the API can keep it as the fallback
    // projector for a later model swap.
    let mut api_mmproj: Option<PathBuf> = None;
    // What the launch model drafts with, for the banner.
    let mut drafting = mtp::Drafting::default();
    let mut engine: Option<Arc<InferenceEngine>> = None;
    let mut scheduler: Option<inference::SchedulerHandle> = None;
    let mut n_ctx_train: u32 = 0;
    let mut kv_k_mib: f64 = 0.0;
    let mut kv_v_mib: f64 = 0.0;
    // The cache types the context was built with, when not those asked for.
    let mut kv_fallback = None;

    let resolved_threads = threads.unwrap_or_else(inference::default_thread_count);

    // The one `LlamaBackend` this process will ever create — shared by the
    // embedding model below and by the generation model further down (and
    // by any later swap of either). See `inference::init_shared_backend`
    // for why: two independently-initialized backends can never coexist in
    // one process, which used to make bge and a loaded chat model fail on
    // the first request that tried to use both.
    let backend = inference::init_shared_backend().unwrap_or_else(|e| {
        eprintln!("Error initializing llama.cpp backend: {e}");
        std::process::exit(1);
    });
    // A build with Vulkan starts without it (patch 0017): say so where it
    // costs a card or the GPU itself (see `inference::vulkan_check`).
    if let Err(lines) = inference::vulkan_check::check(gpu_layers) {
        inference::vulkan_check::print_box("ERROR: this EuLLM cannot reach the GPU", &lines);
        std::process::exit(1);
    }

    // --embedding-model: load the companion embedding model now, before the
    // generation model's own --fit sizing runs below, and reserve its VRAM
    // off the top — see the flag's doc comment on `RuntimeOpts` for the
    // rationale. `embedding_reserve_bytes` feeds the fit calls further down;
    // `launch_embedding` becomes `ServeConfig.launch_embedding`.
    let mut launch_embedding: Option<api::EmbeddingSlot> = None;
    let mut embedding_reserve_bytes: u64 = 0;
    if let Some(ref emb_arg) = embedding_model {
        let emb_path = resolve_model_path(emb_arg, store).unwrap_or_else(|| {
            eprintln!("Error: embedding model '{emb_arg}' not found.");
            std::process::exit(1);
        });
        match inference::embedding::EmbeddingModel::load(
            &emb_path,
            resolved_threads,
            inference::embedding::DEFAULT_EMBEDDING_CTX,
            backend.clone(),
        ) {
            Ok(model) => {
                let weights_bytes = std::fs::metadata(&emb_path).map(|m| m.len()).unwrap_or(0);
                let emb_name = launch_companion_name(emb_arg, &emb_path);
                keep_launch_embedding_context(&model, &emb_path, weights_bytes);
                // Only a margin is reserved here — the model and its kept
                // context are already built above, so they already show up
                // as used VRAM in the free-VRAM figure `--fit` reads next;
                // reserving them again would subtract the embedder's
                // footprint twice. See `AppState::reserved_embedding_bytes`
                // for the full rationale (the same reservation runs again on
                // every later generation-model swap).
                embedding_reserve_bytes = fit::EMBEDDING_COMPUTE_RESERVE_BYTES;
                launch_embedding = Some(api::EmbeddingSlot {
                    model_name: emb_name,
                    model: Arc::new(model),
                    is_reserved_companion: true,
                });
            }
            Err(e) => {
                eprintln!("Error loading embedding model: {e}");
                std::process::exit(1);
            }
        }

        // If reserving the embedder's space would leave the generation
        // model no VRAM headroom at all, proceed anyway: drop the
        // reservation and let the embedder fall back to the ordinary
        // evict-on-generation-load path, exactly as if this flag had not
        // been given, rather than refusing to start over a sizing decision
        // automatic sizing already makes gracefully everywhere else.
        if let Some((free, _)) = fit::vram_bytes() {
            let usable_before_reserve = free.saturating_sub(vram_reserve);
            if embedding_reserve_bytes >= usable_before_reserve {
                println!(
                    "[EULLM] Warning: reserving {} MiB for the embedding model would leave the \
                     generation model no VRAM headroom. Proceeding without the reservation — \
                     the embedding model stays loaded but will be evicted like any on-demand \
                     one when the generation model is sized.",
                    embedding_reserve_bytes / (1024 * 1024)
                );
                if let Some(ref mut slot) = launch_embedding {
                    slot.is_reserved_companion = false;
                }
                embedding_reserve_bytes = 0;
            }
        }
    }

    // --decision-model: the same treatment for the /v1/systemone slot. What
    // it reserves is a request's whole context (KV cache at --decision-ctx
    // plus a compute buffer), which does not exist yet at launch and is
    // released before a generation model is sized later — see
    // `fit::decision_reserve_bytes`.
    let mut launch_decision: Option<api::DecisionSlot> = None;
    let mut decision_reserve_bytes: u64 = 0;
    if let Some(ref arg) = decision_model {
        let slot = load_launch_decision(
            arg,
            store,
            resolved_threads,
            decision_ctx,
            flash_attn,
            backend.clone(),
        );
        decision_reserve_bytes = slot.reserve_bytes;
        launch_decision = Some(slot);
        // Same fallback as the embedding companion above, counting both.
        if let Some((free, _)) = fit::vram_bytes() {
            let usable_before_reserve = free.saturating_sub(vram_reserve);
            if embedding_reserve_bytes.saturating_add(decision_reserve_bytes)
                >= usable_before_reserve
            {
                println!(
                    "[EULLM] Warning: reserving {} MiB for the decision model would leave the \
                     generation model no VRAM headroom. Proceeding without the reservation — \
                     the decision model stays loaded but will be evicted like any on-demand \
                     one when the generation model is sized.",
                    decision_reserve_bytes / (1024 * 1024)
                );
                if let Some(ref mut slot) = launch_decision {
                    slot.is_reserved_companion = false;
                }
                decision_reserve_bytes = 0;
            }
        }
    }
    // Everything a companion model needs kept free when the generation
    // model is sized below.
    let companion_reserve_bytes = embedding_reserve_bytes.saturating_add(decision_reserve_bytes);

    // Canonical, addressable name shown in the banner and the API model slot —
    // the same string the user types into `eullm run` and sees in `eullm list`
    // and the picker. For a catalog/store model that's the id; for a direct
    // .gguf path it's the file stem (the only sensible name); for a URL it's
    // the derived id. This deliberately does NOT use the GGUF file stem for
    // store models, so `gemma-4-12b` stays `gemma-4-12b` everywhere instead of
    // surfacing as `gemma-4-12b-it-Q4_K_M`.
    let canonical_name: String = if is_url(model) {
        url_to_model_id(model).0
    } else if let Some(hf) = registry::parse_hf_ref(model) {
        hf_ref_to_model_id(&hf)
    } else {
        let p = PathBuf::from(model);
        if p.exists() && p.extension().is_some_and(|e| e == "gguf") {
            p.file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| model.to_string())
        } else {
            model.strip_prefix("eullm/").unwrap_or(model).to_string()
        }
    };

    // Set when a bare HuggingFace repo ref resolves to a quant already on
    // disk, whose store id differs from the bare-repo id (see below), and
    // when the pull found the file already stored under another id that it
    // could not link (`models::pull::reuse_stored_weights`).
    let mut return_hf_id: Option<String> = None;
    // Try to resolve as a local GGUF file or downloaded model
    let gguf_path = if is_url(model) {
        // Direct URL: pull into the store (if not already there), then load
        // by the derived id.
        let (id, _) = url_to_model_id(model);
        if store.gguf_path(&id).is_none() {
            println!("Model not found locally. Pulling from URL...");
            cmd_pull_url(store, model).await;
        }
        store.gguf_path(&id)
    } else if let Some(hf) = registry::parse_hf_ref(model) {
        // HuggingFace shorthand: pull into the store (if not already there),
        // then load by the derived id.
        let id = hf_ref_to_model_id(&hf);
        if store.gguf_path(&id).is_none() {
            // A ref with no `:quant` asks for "this repo", and quants of it
            // may already be on disk under their own ids. Downloading
            // another copy of a file the user already has is the wrong
            // default (#345): use what is there, and say which one, since
            // the choice belongs to the user when several exist.
            let local = if hf.quant.is_none() {
                local_quants_of_repo(store, &hf)
            } else {
                Vec::new()
            };
            match local.as_slice() {
                [] => {
                    println!("Model not found locally. Pulling from HuggingFace...");
                    let stored = cmd_pull_hf(store, &hf).await;
                    if stored != id {
                        return_hf_id = Some(stored);
                    }
                }
                [only] => {
                    println!("Using the copy already downloaded: {only}");
                    return_hf_id = Some(only.clone());
                }
                many => {
                    eprintln!(
                        "Error: {} quants of this repo are already downloaded. Name the one to run:",
                        many.len()
                    );
                    for id in many {
                        eprintln!("  eullm run {id}");
                    }
                    std::process::exit(1);
                }
            }
        }
        store.gguf_path(return_hf_id.as_deref().unwrap_or(&id))
    } else if let Some(path) = resolve_model_path(model, store) {
        Some(path)
    } else {
        // Catalog model — try to pull if not available, then load GGUF
        // from wherever the pull put it: the id asked for, or another id that
        // already had the same file (see `cmd_pull`).
        let mut stored_as: Option<String> = None;
        if !store.exists(model) {
            if catalog::find_model(model).is_some() {
                println!("Model not found locally. Pulling...");
                stored_as = Some(cmd_pull(store, model).await);
            } else {
                eprintln!("Error: model '{model}' not found.");
                eprintln!();
                eprintln!("Usage:");
                eprintln!("  eullm run ./path/to/model.gguf         # Run a local GGUF file");
                eprintln!("  eullm run https://host/model.gguf      # Run any GGUF by URL");
                eprintln!("  eullm run hf.co/owner/repo[:quant]     # Run from HuggingFace");
                eprintln!("  eullm run qwen3-8b                     # Run a catalog model");
                eprintln!("  eullm run NAME                         # A model `eullm list` shows");
                std::process::exit(1);
            }
        }
        store.gguf_path(stored_as.as_deref().unwrap_or(model))
    };


    if let Some(gguf_path) = gguf_path {
        model_name = canonical_name.clone();
        launch_gguf_path = Some(gguf_path.clone());

        println!("Loading GGUF: {}", gguf_path.display());

        // Look up an mmproj projector for this model (if any was pulled
        // alongside the GGUF). On text-only builds the value is read but
        // ignored at InferenceConfig level; on multimodal builds it is
        // what enables `generate_multimodal`.
        // Order of precedence, most explicit first: what the user named, what
        // the store recorded when the model was pulled, and finally a
        // projector sitting next to the weights — the layout of every
        // HuggingFace vision repo, and the case that used to be unreachable.
        //
        // Resolved here, ahead of sizing, and not where it used to be: the
        // projector loads with the model every time, and sizing that has not
        // heard of it hands its VRAM to text layers, which the context probe
        // then finds missing.
        let mmproj_for_config = mmproj
            .clone()
            .or_else(|| store.resolve_mmproj(&model_name))
            .or_else(|| store.resolve_mmproj(model))
            .or_else(|| crate::models::store::mmproj_beside(&gguf_path));
        // `--no-mmproj` leaves it on disk, and so does `--mtp N`: see
        // `choose_projector`.
        let (mmproj_for_config, projector_note) = crate::models::store::choose_projector(
            mmproj_for_config,
            crate::models::store::ProjectorAsk {
                named: mmproj.is_some(),
                drafts: mtp.insists(batch_size),
                refused: no_mmproj,
            },
            &model_name,
        );
        if let Some(note) = projector_note {
            println!("{note}");
        }
        let mmproj_bytes = fit::mmproj_footprint_bytes(mmproj_for_config.as_deref());
        let mut mmproj_placement = fit::MmprojPlacement::from_flag(mmproj_offload);

        // --fit: auto-size the GPU offload to free VRAM before loading. Opt-in;
        // headless-safe (never prompts unless both stdin and stdout are TTYs).
        //
        // MoE auto-sizing (roadmap 0.7-E) decides FIRST: a MoE decision
        // always resolves to a loadable configuration (expert offload, in
        // the worst case combined with a reduced layer split down to
        // fully-CPU), so there is no "doesn't fit, continue anyway?" left to
        // ask — and asking it with the dense whole-layer numbers, as an
        // earlier ordering did, describes a split that MoE sizing is about
        // to override anyway. Only when the model is not MoE (or the user
        // already chose --cpu-moe/--n-cpu-moe themselves — explicit intent
        // beats a guess) does the dense run_fit flow, with its prompt and
        // its --fit-strict handling, take over.
        // How the context lays out its KV cache: what the sliding-window
        // layers of a Gemma take depends on it (`fit::SlidingWindow`).
        let kv_layout = fit::KvLayout::new(batch_size, n_ubatch, kv_unified);
        drafting = match mtp::asked(mtp, mtp_model.as_deref()) {
            Some(drafting) => told_drafting(store, &gguf_path, drafting, batch_size).await,
            None => {
                let info = fit::read_gguf_info(&gguf_path).map(|i| i.with_kv_layout(kv_layout));
                let layout = info
                    .as_ref()
                    .filter(|_| mtp::auto_applies(info.as_ref(), batch_size, fit, gpu_layers))
                    .and_then(|i| fit::read_model_moe_layout(&gguf_path, i.n_layers));
                match (&info, &layout) {
                    (Some(info), Some(layout)) => {
                        let sizing = LaunchSizing {
                            info,
                            layout,
                            file_size: fit::model_file_bytes(&gguf_path),
                            // `auto` gives the head its room out of the window.
                            ctx_size: if ctx_size == fit::CTX_AUTO {
                                fit::AUTO_CTX_FLOOR
                            } else {
                                ctx_size
                            },
                            kv_bpe_k: inference::cache_type_bytes_per_elem(&cache_type_k),
                            kv_bpe_v: inference::cache_type_bytes_per_elem(&cache_type_v),
                            n_ubatch,
                            reserve: companion_reserve_bytes
                                .saturating_add(fit::ubatch_reserve_bytes(n_ubatch)),
                            mmproj_bytes,
                            flags: fit::OffloadFlags {
                                gpu_layers,
                                cpu_moe,
                                n_cpu_moe,
                                mmproj_offload,
                                moe_cache: fit::effective_moe_cache(
                                    moe_cache, fit, cpu_moe, n_cpu_moe,
                                )
                                .filter(|_| fit::moe_cache_support().is_ok()),
                                auto_n_ubatch: n_ubatch_flag.is_none(),
                                moe_prefetch: fit::MoePrefetch {
                                    slots: if fit::moe_prefetch_support() {
                                        moe_prefetch
                                    } else {
                                        0
                                    },
                                    no_mmap,
                                    keep_mapped: mmap,
                                    ram: fit::Ram::now(),
                                },
                                vram_reserve,
                                drafts_with_own_head: false,
                            },
                        };
                        auto_drafting(store, &gguf_path, &sizing).await
                    }
                    _ => mtp::Drafting::default(),
                }
            }
        };
        if ctx_size == fit::CTX_AUTO {
            ctx_size = resolve_auto_context(
                &gguf_path,
                fit,
                &cache_type_k,
                &cache_type_v,
                vram_reserve,
                companion_reserve_bytes
                    .saturating_add(fit::ubatch_reserve_bytes(n_ubatch))
                    .saturating_add(if mmproj_offload == Some(false) {
                        0
                    } else {
                        mmproj_bytes
                    }),
                drafting.head(batch_size),
                n_ubatch,
                kv_layout,
            );
        }
        if fit {
            // What the user asked for with --gpu-layers, kept as an upper
            // bound: sizing may lower it, never raise it.
            let ceiling = gpu_layers;
            let kv_bpe_k = inference::cache_type_bytes_per_elem(&cache_type_k);
            let kv_bpe_v = inference::cache_type_bytes_per_elem(&cache_type_v);
            if mmproj_offload.is_none() {
                mmproj_placement = fit::decide_mmproj_placement(
                    &gguf_path,
                    mmproj_bytes,
                    ctx_size,
                    kv_bpe_k,
                    kv_bpe_v,
                    companion_reserve_bytes.saturating_add(fit::ubatch_reserve_bytes(n_ubatch)),
                    vram_reserve,
                    kv_layout,
                );
            }
            // The MTP head's context, built once the model has loaded (see
            // `fit::mtp_reserve_bytes`): only where it will draft, on the
            // scheduler's one slot.
            let head = drafting.head(batch_size);
            // Everything already spoken for before the text model is sized:
            // reserved embedding and decision companions, the projector
            // unless it is going to RAM, and the MTP head.
            let claims = vram_claims::VramClaims {
                companions: companion_reserve_bytes,
                projector: mmproj_placement.reserve(mmproj_bytes),
                mtp_head: head.reserve_bytes(
                    fit::read_gguf_info(&gguf_path).as_ref(),
                    ctx_size,
                    kv_bpe_k,
                    kv_bpe_v,
                    n_ubatch,
                ),
                micro_batch: fit::ubatch_reserve_bytes(n_ubatch),
            };
            let sizing_reserve = claims.total();
            // An expert cache, asked for and with room for one, places the
            // experts itself: all in RAM, the VRAM they leave to the cache.
            // Otherwise the usual MoE sizing below decides, as before.
            let ram = fit::Ram::now();
            let cache = fit::effective_moe_cache(moe_cache, fit, cpu_moe, n_cpu_moe)
                .and_then(|request| match fit::moe_cache_support() {
                Ok(()) => fit::run_moe_cache(
                    &gguf_path,
                    ctx_size,
                    kv_bpe_k,
                    kv_bpe_v,
                    sizing_reserve,
                    vram_reserve,
                    request,
                    cpu_moe,
                    n_cpu_moe,
                    n_ubatch_flag.is_none(),
                    // The prefetch runs where the cache does, on one GPU
                    // only, and needs pinned experts besides.
                    fit::MoePrefetch {
                        slots: if fit::moe_prefetch_support() {
                            moe_prefetch
                        } else {
                            0
                        },
                        no_mmap,
                        keep_mapped: mmap,
                        ram,
                    },
                    kv_layout,
                    head == vram_claims::MtpHead::BuiltIn,
                ),
                Err(why) => {
                    println!("[EULLM] --moe-cache: {why}; running without the cache.");
                    None
                }
            });
            if let Some(cache) = cache {
                println!(
                    "[EULLM] MoE model: expert tensors in CPU RAM, {} of VRAM caching the \
                     ones it uses most{}{}.",
                    fit::gib(cache.bytes),
                    cache
                        .asked_bytes
                        .map(|asked| format!(
                            " (--moe-cache asked for {}, that is what was left)",
                            fit::gib(asked)
                        ))
                        .unwrap_or_default(),
                    fit::prefetch_room(cache.prefetch_bytes)
                );
                cpu_moe = cache.cpu_moe;
                n_cpu_moe = cache.n_cpu_moe;
                gpu_layers = -1;
                moe_cache_bytes = cache.bytes;
                moe_cache_grow = cache.grow;
                // Several GPUs of the CUDA backend: the first caches, the
                // others hold whole layers, as llama.cpp measures them to fit
                // (`inference::measured_fit`). Beside one of another
                // backend, the first alone.
                if gpu_split.is_default() && fit::moe_cache_on_first_gpu_alone() {
                    first_gpu_only = true;
                    println!("[EULLM] {}.", fit::FIRST_GPU_ALONE_LINE);
                } else if gpu_split.is_default() && fit::device_vram().len() > 1 {
                    measured_fit = Some(inference::measured_fit::MeasuredFit {
                        keep_bytes: claims.beside_the_model(),
                        ubatch_raised: false,
                    });
                }
                // Not without flash attention: its compute buffer grows with the micro-batch
                // times the context, and at 2,048 tokens beside 65,536 of context on
                // Qwen3.8-Flash-Next it wanted 13,395 MiB; the load tried, logged the
                // out-of-memory errors, and fell back to the default anyway (28-11-2026).
                if let Some(larger) = cache.n_ubatch.filter(|_| flash_attn) {
                    n_ubatch = larger;
                    n_batch = inference::batch_for_ubatch(n_batch, larger);
                    println!(
                        "[EULLM] experts in RAM: reading prompts {larger} tokens at a time \
                         (--n-ubatch), so that the experts in RAM are copied to the GPU once \
                         per {larger} prompt tokens instead of {}.",
                        inference::DEFAULT_N_UBATCH
                    );
                }
                let (read_in, why) = fit::plan_read_into_memory(
                    no_mmap,
                    mmap,
                    cache.host_bytes,
                    ram,
                );
                if let Some(why) = why {
                    println!("[EULLM] {why}.");
                }
                no_mmap = read_in;
            } else {
                let moe_plan = if !cpu_moe && n_cpu_moe == 0 {
                    fit::run_moe_fit_plan(
                        &gguf_path,
                        ctx_size,
                        kv_bpe_k,
                        kv_bpe_v,
                        sizing_reserve,
                        vram_reserve,
                        n_ubatch_flag.is_none(),
                        kv_layout,
                    )
                } else {
                    fit::MoeFitPlan {
                        decision: fit::MoeFitDecision::NotMoe,
                        n_ubatch: None,
                        host_bytes: 0,
                    }
                };
                // With `--cpu-moe`/`--n-cpu-moe` the experts those flags keep
                // in RAM are not the GPU's to hold: only the rest is sized
                // (`fit::gpu_bytes_with_experts_in_ram`).
                let gpu_bytes = fit::gpu_bytes_with_experts_in_ram(&gguf_path, cpu_moe, n_cpu_moe);
                match moe_plan.decision {
                    fit::MoeFitDecision::Proceed { n_cpu_moe: computed } if computed > 0 => {
                        println!(
                            "[EULLM] MoE model: keeping expert tensors on CPU RAM for the \
                             first {computed} layers so the rest fits in VRAM."
                        );
                        n_cpu_moe = computed;
                        gpu_layers = -1;
                        // Weighed by the load against what llama.cpp measures,
                        // the compute buffer included, which the plan could
                        // only estimate. What stays free beside the model is
                        // what the plan kept for the rest.
                        measured_fit = Some(inference::measured_fit::MeasuredFit {
                            keep_bytes: claims.beside_the_model(),
                            ubatch_raised: moe_plan.n_ubatch.is_some() && flash_attn,
                        });
                        // Not without flash attention, as above.
                        if let Some(larger) = moe_plan.n_ubatch.filter(|_| flash_attn) {
                            n_ubatch = larger;
                            n_batch = inference::batch_for_ubatch(n_batch, larger);
                            println!(
                                "[EULLM] experts in RAM: reading prompts {larger} tokens at a \
                                 time (--n-ubatch), so that they are copied to the GPU once per \
                                 {larger} prompt tokens instead of {}.",
                                inference::DEFAULT_N_UBATCH
                            );
                        }
                        // Several GPUs: a split that gives each GPU what it
                        // holds (`fit::balance_moe_split`), where the user split
                        // nothing.
                        if gpu_split.is_default()
                            && let Some(split) = fit::run_balance_moe_split(
                                &gguf_path,
                                ctx_size,
                                kv_bpe_k,
                                kv_bpe_v,
                                computed,
                                n_ubatch,
                                sizing_reserve,
                                vram_reserve,
                                kv_layout,
                            )
                        {
                            println!(
                                "[EULLM] {}.",
                                fit::describe_balanced_split(&split, computed)
                            );
                            n_cpu_moe = split.n_cpu_moe;
                            gpu_split = gpu_split::GpuSplit {
                                mode: gpu_split::SplitMode::default(),
                                tensor_split: split.tensor_split,
                            };
                        }
                        let (read_in, why) = fit::plan_read_into_memory(
                            no_mmap,
                            mmap,
                            moe_plan.host_bytes,
                            ram,
                        );
                        if let Some(why) = why {
                            println!("[EULLM] {why}.");
                        }
                        no_mmap = read_in;
                    }
                    fit::MoeFitDecision::ProceedCpuMoeAndPartial { gpu_layers: gl } => {
                        println!(
                            "[EULLM] MoE model: even with every expert tensor on CPU RAM, the \
                             rest doesn't fit fully — offloading a reduced layer split too."
                        );
                        cpu_moe = true;
                        gpu_layers = gl;
                    }
                    // Dense model, a MoE that already fits fully as-is
                    // (computed == 0), or an unreadable layout.
                    // Only a `--fit` the user typed may stop and ask; automatic
                    // sizing applies the split and logs it, because a default
                    // that interrupts every launch of a model too big for the
                    // card is its own kind of failure.
                    _ => match if fit_explicit {
                        fit::run_fit(
                            &gguf_path,
                            gpu_layers,
                            ctx_size,
                            fit_strict,
                            kv_bpe_k,
                            kv_bpe_v,
                            sizing_reserve,
                            vram_reserve,
                            kv_layout,
                            gpu_bytes,
                        )
                    } else {
                        fit::run_fit_headless(
                            &gguf_path,
                            gpu_layers,
                            ctx_size,
                            fit_strict,
                            kv_bpe_k,
                            kv_bpe_v,
                            sizing_reserve,
                            vram_reserve,
                            kv_layout,
                            gpu_bytes,
                        )
                    } {
                        fit::FitOutcome::Proceed(n) => {
                            gpu_layers = n;
                            // Whole on several GPUs, split by nobody: the load
                            // measures each card's speed and fills the fastest
                            // first (`inference::measured_fit`).
                            if n < 0 && gpu_split.is_default() && fit::device_vram().len() > 1 {
                                measured_fit = Some(inference::measured_fit::MeasuredFit {
                                    keep_bytes: claims.beside_the_model(),
                                    ubatch_raised: false,
                                });
                            }
                        }
                        fit::FitOutcome::Abort => {
                            // Clean return: don't load, don't bind a port. If we
                            // were invoked from the picker flow, the user lands
                            // back there.
                            return;
                        }
                    },
                }
            }

            let capped = fit::apply_gpu_layers_ceiling(gpu_layers, ceiling);
            if capped != gpu_layers {
                println!(
                    "[EULLM] --gpu-layers {ceiling}: offloading {capped} layers instead of the                      {} that would fit. Drop the flag to use the whole card, or --no-fit to                      force a count past the estimate.",
                    if gpu_layers < 0 {
                        "all".to_string()
                    } else {
                        gpu_layers.to_string()
                    }
                );
                gpu_layers = capped;
            }
        } else if let Some(request) = moe_cache {
            // Without sizing, a size given in MiB is used as given and the
            // experts go where the user's own flags put them.
            match (request, fit::moe_cache_support()) {
                // `Default` needs --fit, so it does not come this way.
                (fit::MoeCache::Off | fit::MoeCache::Default, _) => {}
                (fit::MoeCache::Mib(mib), Ok(())) => moe_cache_bytes = u64::from(mib) << 20,
                (fit::MoeCache::Auto, Ok(())) => println!(
                    "[EULLM] --moe-cache auto needs --fit to size the cache; running without \
                     it. Give a size in MiB to use one with --no-fit."
                ),
                (_, Err(why)) => {
                    println!("[EULLM] --moe-cache: {why}; running without the cache.")
                }
            }
        }

        // Multimodal MVP: --image requires the `multimodal` feature build.
        // Refuse the flag upfront on text-only builds with an actionable
        // error so the user is not left guessing why the file was ignored.
        #[cfg(not(feature = "multimodal"))]
        if image.is_some() {
            eprintln!(
                "Error: --image requires a multimodal engine build. \
                 Rebuild with --features multimodal, or use the beta binary."
            );
            std::process::exit(2);
        }

        if let Some(ref p) = mmproj_for_config {
            println!("Found mmproj: {}", p.display());
            println!("  {}", mmproj_placement.describe());
        }
        // Only an explicit `--mmproj` becomes the server's fallback for
        // later swaps. A projector discovered for THIS model belongs to
        // this model: handing it to the next one produced
        // "mismatch between text model (n_embd = 2048) and mmproj
        // (n_embd = 2560)" and a failed load, after launching a vision
        // model and switching to anything else from the chat UI. Every
        // model that has its own projector still finds it in load_generation_model,
        // by store entry or by the file sitting beside its weights.
        api_mmproj = mmproj.clone();

        // A model that goes to the GPUs whole and is more than half the
        // memory, or on a network file system, is read in: mapped, it loads
        // slowly or not at all (`fit::read_in_whole_on_gpu`).
        if !no_mmap {
            let whole_on_gpu = fit::vram_bytes().is_some_and(|(_, total)| total > 0)
                && fit::every_layer_on_gpu(
                    gpu_layers,
                    fit::read_gguf_info(&gguf_path).map(|info| info.n_layers),
                    cpu_moe,
                    n_cpu_moe,
                    moe_cache_bytes,
                );
            if let Some(why) = fit::read_in_whole_on_gpu(
                fit::model_file_bytes(&gguf_path),
                whole_on_gpu,
                readahead::memory_for_cache(),
                readahead::network_file_system(&gguf_path),
                mmap,
            ) {
                println!("[EULLM] {why}.");
                no_mmap = true;
            }
        }

        // A lookup table llama.cpp would leave in the file, read in where the
        // free RAM holds it (`fit::plan_table_in_ram`).
        let (table_in_ram, why) = fit::run_table_in_ram(
            &gguf_path,
            gpu_layers,
            cpu_moe,
            n_cpu_moe,
            mmap,
            fit::Ram::now(),
        );
        if let Some(why) = why {
            println!("[EULLM] {why}.");
        }
        no_mmap |= table_in_ram;

        // The prefetch's slots, where experts are kept in RAM and pinned, on
        // the one CUDA or ROCm GPU it runs on.
        moe_prefetch_slots =
            if fit::moe_prefetch_support() && (fit::device_vram().len() <= 1 || first_gpu_only) {
                fit::prefetch_slots(moe_prefetch, no_mmap, cpu_moe, n_cpu_moe)
            } else {
                0
            };
        if moe_prefetch_slots > 0 {
            println!(
                "[EULLM] --moe-prefetch: the experts in RAM of a long prompt are copied to the \
                 GPU ahead of their layer, into {moe_prefetch_slots} slots of VRAM \
                 (--moe-prefetch 0 turns it off)."
            );
        }
        let config = InferenceConfig {
            model_path: gguf_path,
            gpu_layers,
            context_size: ctx_size,
            threads: resolved_threads,
            flash_attn,
            n_batch,
            n_ubatch,
            cache_type_k,
            cache_type_v,
            mmproj_path: mmproj_for_config.clone(),
            mmproj_on_gpu: mmproj_placement.on_gpu(),
            cpu_moe,
            n_cpu_moe,
            rs_seq,
            mtp: drafting.max,
            mtp_auto: drafting.auto,
            mtp_p_min,
            mtp_model: drafting.file.clone(),
            moe_cache_bytes,
            moe_cache_grow,
            vram_reserve,
            no_mmap,
            table_in_ram,
            moe_prefetch_slots,
            load_threads,
            kv_unified,
            gpu_split: gpu_split.clone(),
            measured_fit,
            op_offload: true,
            first_gpu_only,
        };

        // A model with a projector runs on the scheduler too, which reads a
        // request's images into its own sequence (`scheduler::SchedMedia`);
        // until 19-11-2026 it was forced onto the sequential engine here.
        // Only the one-shot `--image` still runs there (see above).

        if batch_size > 0 {
            // ── Continuous batching mode ────────────────────────────
            let sched_config = SchedulerConfig {
                max_batch_size: batch_size,
                queue_capacity: batch_size * 8,
                ctx_checkpoints,
                checkpoint_min_step,
                debug_logit_check: rust_debug,
            };
            let sched = BatchScheduler::new(config, sched_config);
            match sched.start(backend.clone()) {
                Ok((handle, model_info)) => {
                    n_ctx_train = model_info.n_ctx_train;
                    kv_k_mib = model_info.kv_k_mib;
                    kv_v_mib = model_info.kv_v_mib;
                    kv_fallback = model_info.kv_fallback;
                    // What the context was built with, for the banner.
                    n_batch = model_info.n_batch.unwrap_or(n_batch);
                    n_ubatch = model_info.n_ubatch.unwrap_or(n_ubatch);
                    n_cpu_moe = model_info.n_cpu_moe.unwrap_or(n_cpu_moe);
                    cpu_moe = model_info.cpu_moe.unwrap_or(cpu_moe);
                    moe_cache_bytes = model_info.moe_cache_bytes.unwrap_or(moe_cache_bytes);
                    scheduler = Some(handle);
                    println!("Model loaded (continuous batching, max_batch_size={batch_size}).");
                }
                Err(e) => {
                    eprintln!("Error starting scheduler: {e}");
                    exit_now(1);
                }
            }
        } else {
            // ── Sequential mode ────────────────────────────────────
            match InferenceEngine::load(config, backend.clone()) {
                Ok(eng) => {
                    let info = eng.ready_info();
                    n_ctx_train = info.n_ctx_train;
                    kv_k_mib = info.kv_k_mib;
                    kv_v_mib = info.kv_v_mib;
                    // May be smaller than what was passed in: `load()` shrinks
                    // it automatically when the requested size does not fit
                    // (see `InferenceEngine::probe_and_shrink_context`). The
                    // banner has to show what actually loaded, not what was
                    // asked for — otherwise it states a KV cost that belongs
                    // to a different context size than the one printed next
                    // to it.
                    ctx_size = eng.context_size();
                    engine = Some(Arc::new(eng));
                    println!("Model loaded (sequential mode).");
                }
                Err(e) => {
                    eprintln!("Error loading model: {e}");
                    exit_now(1);
                }
            }
        }
    } else {
        model_name = canonical_name.clone();
        launch_gguf_path = None;
        eprintln!("Warning: no GGUF file available for this model.");
        eprintln!("  The model may not have been published yet.");
        eprintln!("  API will start but inference requests will return 503.");
        eprintln!("  To test inference, use a local GGUF file:");
        eprintln!("    eullm run ./path/to/model.gguf");
        eprintln!();
    }
    // `auto` is resolved against a model; with none, the default window.
    if ctx_size == fit::CTX_AUTO {
        ctx_size = fit::AUTO_CTX_FLOOR;
    }

    let short = model_name.strip_prefix("eullm/").unwrap_or(&model_name);

    println!();
    println!(
        "eullm ready.  [v{} {}]",
        env!("CARGO_PKG_VERSION"),
        env!("EULLM_GIT_HASH")
    );
    println!("  API (EULLM):   http://localhost:{port}/api");
    println!("  API (OpenAI):  http://localhost:{port}/v1");
    if let Some(p) = ui_port {
        println!("  Chat UI:       http://localhost:{p}/");
    }
    if engine.is_some() || scheduler.is_some() {
        crate::banner::ModelBanner {
            model_name: short.to_string(),
            gpu_layers,
            cpu_moe,
            n_cpu_moe,
            rs_seq,
            // Drafts on the scheduler's one slot only.
            mtp: if batch_size == 1 { drafting.max } else { 0 },
            mtp_auto: drafting.auto,
            mtp_p_min,
            mtp_model: drafting.file.clone(),
            moe_cache_bytes,
            no_mmap,
            moe_prefetch_slots,
            ctx_checkpoints,
            checkpoint_min_step,
            batch_size,
            ctx_size,
            n_ctx_train,
            flash_attn,
            cache_type_k: kv_fallback.map_or(cache_type_k, |(k, _)| k),
            cache_type_v: kv_fallback.map_or(cache_type_v, |(_, v)| v),
            kv_k_mib,
            kv_v_mib,
            web,
            threads: resolved_threads,
            n_batch,
            n_ubatch,
            rust_debug,
        }
        .print();
    } else {
        println!("  Model:         {short}");
    }
    println!();

    // ── Multimodal one-shot probe ─────────────────────────────────────────
    // When --image was given we don't open an API or REPL; instead we run
    // a single multimodal generation and exit. MVP scope: vision/audio
    // only via the sequential engine path (Phase 1 of the mtmd plan).
    if multimodal_oneshot {
        #[cfg(feature = "multimodal")]
        {
            let image_path = image.expect("multimodal_oneshot implies image is Some");
            let eng = match engine.as_ref() {
                Some(e) => e.clone(),
                None => {
                    eprintln!(
                        "Error: multimodal one-shot needs the sequential engine but none is loaded."
                    );
                    std::process::exit(1);
                }
            };
            run_multimodal_oneshot(eng, image_path).await;
            return;
        }
        #[cfg(not(feature = "multimodal"))]
        unreachable!(
            "multimodal_oneshot==true is gated on --image, which is refused on text-only builds"
        );
    }

    // Take the REPL's backend before both halves move into api::serve.
    //
    // The REPL used to accept only a `SchedulerHandle`, and a sequentially
    // loaded model has none: anything run with --batch-size 0, and until
    // 0.9.1 every multimodal model. So `--cli` and `--no-ui` on such a model printed "Type a
    // message to chat", found no scheduler, fell out of the branch and ended
    // `main` — killing the API server that had just been spawned. Now the REPL
    // takes either backend and streams through the same channel, so the
    // terminal works for exactly the set of models the API works for.
    //
    // Prefer the scheduler when both exist: it is what serves the API, and two
    // decode loops over one model would contend for the same KV cache.
    let repl_backend = match (scheduler.clone(), engine.clone()) {
        (Some(s), _) => Some(ChatBackend::Batched(s)),
        (None, Some(e)) => Some(ChatBackend::Sequential(e)),
        (None, None) => None,
    };
    let is_tty = std::io::IsTerminal::is_terminal(&std::io::stdin());
    let repl_possible = repl_backend.is_some() && is_tty && !open_chat;

    // Banner must match what we're actually about to do. If the browser chat
    // is going to take over, telling the user to "Type a message" in this
    // terminal is a lie.
    if repl_possible {
        println!("Type a message to chat. /bye or Ctrl+D to quit, Ctrl+C to discard the line.\n");
    } else {
        // Asking for the terminal and not getting it must never be silent —
        // that is how the --cli bug stayed invisible. Only two things can stop
        // it now, and neither is about the model.
        if !open_chat && !repl_possible {
            if repl_backend.is_none() {
                println!("No model is loaded, so there is nothing to chat with in the terminal.");
            } else if !is_tty {
                println!(
                    "Standard input is not a terminal, so the terminal chat cannot run.\n\
                     Use the API on the port below, or run this from an interactive shell."
                );
            }
        }
        println!("Press Ctrl+C to stop.\n");
    }

    // Start the API server in the background.
    let api_model_name = model_name.clone();
    // The name/path pair the API may always resolve, even with
    // EULLM_ALLOW_MODEL_PATHS off: `/api/tags` advertises this name, so a
    // client echoing it back must not be refused. See
    // `api::AppState::launch_model`.
    let api_launch_model = launch_gguf_path.map(|p| (model_name.clone(), p));
    let api_store = ModelStore::default_store().expect("model store");
    let server = tokio::spawn(async move {
        if let Err(e) = api::serve(api::ServeConfig {
            port,
            // `run` resolves the projector itself and hands the loaded engine
            // over; this is only the fallback for a later swap.
            mmproj: api_mmproj,
            // The flag, not `mmproj_placement`: that was worked out for the
            // launch model, and each swap decides again for its own.
            mmproj_offload,
            no_mmproj,
            model_name: Some(api_model_name),
            engine,
            scheduler,
            gpu_layers: flag_gpu_layers,
            fit,
            fit_strict,
            ctx_size,
            threads: resolved_threads,
            flash_attn,
            n_batch: n_batch_flag,
            n_ubatch: n_ubatch_flag,
            cache_type_k,
            cache_type_v,
            batch_size: launch_batch_size,
            cpu_moe: flag_cpu_moe,
            n_cpu_moe: flag_n_cpu_moe,
            rs_seq,
            mtp,
            mtp_p_min,
            mtp_model,
            moe_cache,
            vram_reserve,
            no_mmap: no_mmap_flag,
            mmap,
            moe_prefetch,
            load_threads,
            kv_unified,
        gpu_split: gpu_split.clone(),
            ctx_checkpoints,
            checkpoint_min_step,
            rust_debug,
            web_enabled: web,
            store: api_store,
            ui_port,
            launch_model: api_launch_model,
            keep_alive,
            launch_embedding,
            launch_decision,
            decision_ctx,
            residency,
            // What the launch model itself got, for `/api/ps` only.
            launch_gpu_layers: Some(gpu_layers),
            backend,
        })
        .await
        {
            eprintln!("Server error: {e}");
            std::process::exit(1);
        }
    });

    // Give the API server a moment to bind.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // Auto-open the browser chat (default). Suppressed by --cli / --no-chat
    // (open_chat=false) or --no-ui (ui_port=None).
    if open_chat && let Some(p) = ui_port {
        let url = format!("http://localhost:{p}/");
        match open_browser(&url) {
            Ok(()) => println!(
                "Opening chat in your browser: {url}\n  (use --cli to stay in the terminal)\n"
            ),
            Err(_) => println!("Open the chat in your browser: {url}\n"),
        }
    }

    // The terminal REPL is the CLI counterpart to the browser chat: at most
    // one should be active at a time. If we opened the browser (default), the
    // user is chatting there — the REPL would just compete for the same model
    // on the same line discipline. Only drop into the REPL when the browser
    // was suppressed (--cli / --no-chat) or unavailable (--no-ui).
    if let Some(backend) = repl_backend.filter(|_| repl_possible) {
        interactive_chat(backend, &model_name, ctx_size, batch_size, web).await;
    } else {
        // No REPL: the process lasts as long as the API server, which stops
        // itself on SIGTERM or SIGINT (`api::serve`). Waiting for SIGINT here
        // instead left `eullm run` running after a SIGTERM had stopped the
        // server, and returning on SIGINT ended the process while the server
        // was still unloading its models.
        if server.await.is_err() {
            // The server's task panicked, and said why above.
            std::process::exit(1);
        }
        exit_after_serve();
    }
}

#[allow(clippy::too_many_arguments)]
async fn cmd_serve(
    port: u16,
    replace: bool,
    ui_port: Option<u16>,
    batch_size: usize,
    gpu_layers: i32,
    fit: bool,
    fit_strict: bool,
    mut ctx_size: u32,
    threads: Option<u32>,
    flash_attn: bool,
    n_batch: u32,
    n_ubatch: Option<u32>,
    cache_type_k: inference::KvCacheType,
    cache_type_v: inference::KvCacheType,
    web: bool,
    cpu_moe: bool,
    n_cpu_moe: u32,
    rs_seq: u32,
    mtp: mtp::MtpAsk,
    mtp_p_min: f32,
    mtp_model: Option<PathBuf>,
    moe_cache: Option<fit::MoeCache>,
    vram_reserve: u32,
    no_mmap: bool,
    mmap: bool,
    moe_prefetch: u32,
    load_threads: readahead::LoadThreads,
    kv_unified: bool,
    gpu_split: gpu_split::GpuSplit,
    ctx_checkpoints: usize,
    checkpoint_min_step: u32,
    rust_debug: bool,
    mmproj: Option<PathBuf>,
    mmproj_offload: Option<bool>,
    no_mmproj: bool,
    keep_alive: Option<std::time::Duration>,
    embedding_model: Option<String>,
    decision_model: Option<String>,
    decision_ctx: u32,
    residency: api::ResidencyConfig,
) {
    if ctx_size == fit::CTX_AUTO {
        println!(
            "[EULLM] --ctx-size auto sizes the model `eullm run` loads; the server loads its \
             models with {} tokens unless a request sets num_ctx.",
            fit::AUTO_CTX_FLOOR
        );
        ctx_size = fit::AUTO_CTX_FLOOR;
    }
    let batch_size = validate_launch_batch_size(batch_size).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    for (p, flag) in ports_required(port, ui_port, false) {
        ensure_port_available(p, flag, replace).await;
    }

    let threads = threads.unwrap_or_else(inference::default_thread_count);
    let store = ModelStore::default_store().expect("model store");

    // The one `LlamaBackend` this process will ever create — shared by the
    // embedding model below and by every generation model this server loads
    // later via `load_generation_model`. See `inference::init_shared_backend`.
    let backend = inference::init_shared_backend().unwrap_or_else(|e| {
        eprintln!("Error initializing llama.cpp backend: {e}");
        std::process::exit(1);
    });
    // A build with Vulkan starts without it (patch 0017): say so where it
    // costs a card or the GPU itself (see `inference::vulkan_check`).
    if let Err(lines) = inference::vulkan_check::check(gpu_layers) {
        inference::vulkan_check::print_box("ERROR: this EuLLM cannot reach the GPU", &lines);
        std::process::exit(1);
    }

    // --embedding-model: load the companion embedding model now. There is no
    // generation model loaded yet to size against, so the reservation only
    // starts to matter once one is loaded later via a request's "model"
    // field, through `AppState::reserved_embedding_bytes` inside
    // `load_generation_model`. See the flag's doc comment on `RuntimeOpts`.
    let launch_embedding = embedding_model.map(|emb_arg| {
        let emb_path = resolve_model_path(&emb_arg, &store).unwrap_or_else(|| {
            eprintln!("Error: embedding model '{emb_arg}' not found.");
            std::process::exit(1);
        });
        let model = inference::embedding::EmbeddingModel::load(
            &emb_path,
            threads,
            inference::embedding::DEFAULT_EMBEDDING_CTX,
            backend.clone(),
        )
        .unwrap_or_else(|e| {
            eprintln!("Error loading embedding model: {e}");
            std::process::exit(1);
        });
        let weights_bytes = std::fs::metadata(&emb_path).map(|m| m.len()).unwrap_or(0);
        let emb_name = launch_companion_name(&emb_arg, &emb_path);
        keep_launch_embedding_context(&model, &emb_path, weights_bytes);
        api::EmbeddingSlot {
            model_name: emb_name,
            model: Arc::new(model),
            is_reserved_companion: true,
        }
    });
    // --decision-model: same as above; `load_generation_model` protects its reserve
    // through `AppState::reserved_decision_bytes` once a generation model
    // is loaded.
    let launch_decision = decision_model.map(|arg| {
        load_launch_decision(
            &arg,
            &store,
            threads,
            decision_ctx,
            flash_attn,
            backend.clone(),
        )
    });

    println!("eullm ready (no model loaded — send a request with a \"model\" field to load one).");
    println!("  API (EULLM):   http://localhost:{port}/api");
    println!("  API (OpenAI):  http://localhost:{port}/v1");
    if let Some(p) = ui_port {
        println!("  Chat UI:       http://localhost:{p}/");
    }
    if rust_debug {
        println!("  Rust debug:    enabled (NaN/Inf logit check active — extra per-token cost)");
    }
    println!("\nPress Ctrl+C to stop.\n");

    if let Err(e) = api::serve(api::ServeConfig {
        port,
        mmproj,
        mmproj_offload,
        no_mmproj,
        model_name: None,
        engine: None,
        scheduler: None,
        gpu_layers,
        fit,
        fit_strict,
        ctx_size,
        threads,
        flash_attn,
        n_batch,
        n_ubatch,
        cache_type_k,
        cache_type_v,
        batch_size,
        cpu_moe,
        n_cpu_moe,
        rs_seq,
        mtp,
        mtp_p_min,
        mtp_model,
        moe_cache,
        vram_reserve: fit::vram_reserve_bytes(vram_reserve),
        no_mmap,
        mmap,
        moe_prefetch,
        load_threads,
        kv_unified,
        gpu_split: gpu_split.clone(),
        ctx_checkpoints,
        checkpoint_min_step,
        rust_debug,
        web_enabled: web,
        store,
        ui_port,
        // Headless serve starts with an empty slot: there is no launch model to
        // grandfather in, so every name goes through the normal resolution.
        launch_model: None,
        keep_alive,
        launch_embedding,
        launch_decision,
        decision_ctx,
        residency,
        launch_gpu_layers: None,
        backend,
    })
    .await
    {
        eprintln!("Server error: {e}");
        std::process::exit(1);
    }
    exit_after_serve();
}

/// Leave the process once `serve` has freed everything EuLLM owns, without
/// the C runtime's exit handlers. What is left for them is process-wide GPU
/// state that the system reclaims anyway, and on ROCm their order is not
/// ours to choose: ggml's static destructors can run after the runtime's
/// own teardown and abort, turning a clean stop into a core dump. Nothing of
/// EuLLM's waits on them: the audit log writes each line unbuffered, and
/// stdout and stderr are flushed here.
fn exit_after_serve() -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    unsafe {
        libc::_exit(0)
    }
    #[cfg(not(unix))]
    std::process::exit(0)
}

/// Load `--decision-model` at launch as a reserved companion — see the
/// flag's doc comment on `RuntimeOpts`. Exits when the model cannot be found
/// or loaded: it was asked for by name, and starting without it would only
/// move the error to the first `/v1/systemone` request.
fn load_launch_decision(
    arg: &str,
    store: &ModelStore,
    threads: u32,
    decision_ctx: u32,
    flash_attn: bool,
    backend: Arc<llama_cpp_2::llama_backend::LlamaBackend>,
) -> api::DecisionSlot {
    let path = resolve_model_path(arg, store).unwrap_or_else(|| {
        eprintln!("Error: decision model '{arg}' not found.");
        std::process::exit(1);
    });
    let model =
        inference::decision::DecisionModel::load(&path, threads, decision_ctx, flash_attn, backend)
            .unwrap_or_else(|e| {
                eprintln!("Error loading decision model: {e}");
                std::process::exit(1);
            });
    let reserve_bytes = fit::decision_reserve_bytes(&path, decision_ctx);
    let model_name = launch_companion_name(arg, &path);
    println!(
        "Decision model loaded: {} (up to {decision_ctx} tokens per request, {} MiB kept free \
         for a request's context)",
        path.display(),
        reserve_bytes / (1024 * 1024)
    );
    api::DecisionSlot {
        model_name,
        model: Arc::new(model),
        is_reserved_companion: true,
        reserve_bytes,
    }
}

/// `eullm unload` — free generation models' VRAM on a running `eullm
/// serve`/`eullm run` server, without restarting the process: every one, or
/// with `--model` that one only.
///
/// Thin CLI wrapper around `POST /api/unload`. The server keeps running; a
/// later request with a `model` field (or another `eullm run <model>`) loads
/// a model back in.
async fn cmd_unload(port: u16, model: Option<&str>) {
    let url = format!("http://127.0.0.1:{port}/api/unload");
    let client = match reqwest::Client::builder().build() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error building HTTP client: {e}");
            std::process::exit(1);
        }
    };
    let request = match model {
        Some(name) => client
            .post(&url)
            .json(&serde_json::json!({ "model": name })),
        None => client.post(&url),
    };
    let response = match request.send().await {
        Ok(r) => r,
        Err(e) => {
            eprintln!(
                "Error: could not reach eullm server at {url}: {e}\n  \
                 Is it running? (`eullm serve` or `eullm run <model>`)"
            );
            std::process::exit(1);
        }
    };
    if !response.status().is_success() {
        eprintln!("Error: server returned HTTP {}", response.status());
        std::process::exit(1);
    }
    match response.json::<serde_json::Value>().await {
        Ok(body) => {
            for line in unload_report(&body, model) {
                println!("{line}");
            }
        }
        Err(e) => eprintln!("Error reading response: {e}"),
    }
}

/// What `eullm unload` prints for the server's answer: every model the
/// server unloaded, or that there was none. `unloaded_all` lists them; a
/// server from before it did names one, in `unloaded`.
fn unload_report(body: &serde_json::Value, asked_for: Option<&str>) -> Vec<String> {
    let mut names: Vec<&str> = body
        .get("unloaded_all")
        .and_then(|v| v.as_array())
        .map(|all| all.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    if names.is_empty()
        && let Some(name) = body.get("unloaded").and_then(|v| v.as_str())
    {
        names.push(name);
    }
    if names.is_empty() {
        return vec![match asked_for {
            Some(name) => format!("'{name}' was not loaded."),
            None => "No model was loaded.".to_string(),
        }];
    }
    let mut lines: Vec<String> = names
        .iter()
        .map(|name| format!("Unloaded '{name}'."))
        .collect();
    lines.push("VRAM freed.".to_string());
    lines
}

#[allow(clippy::too_many_arguments)]
fn cmd_forge(
    source: &str,
    profile: Option<&str>,
    identity: Option<&str>,
    lang: Option<&str>,
    output: Option<&str>,
    target_vram: Option<u16>,
    estimate_only: bool,
    skip_pruning: bool,
    skip_distillation: bool,
    skip_quantization: bool,
    skip_identity: bool,
) {
    let mut args = vec!["forge".to_string(), source.to_string()];

    if let Some(p) = profile {
        args.push("--profile".into());
        args.push(p.into());
    }
    if let Some(i) = identity {
        args.push("--identity".into());
        args.push(i.into());
    }
    if let Some(l) = lang {
        args.push("--lang".into());
        args.push(l.into());
    }
    if let Some(o) = output {
        args.push("--output".into());
        args.push(o.into());
    }
    if let Some(v) = target_vram {
        args.push("--target-vram".into());
        args.push(v.to_string());
    }
    if estimate_only {
        args.push("--estimate-only".into());
    }
    if skip_pruning {
        args.push("--skip-pruning".into());
    }
    if skip_distillation {
        args.push("--skip-distillation".into());
    }
    if skip_quantization {
        args.push("--skip-quantization".into());
    }
    if skip_identity {
        args.push("--skip-identity".into());
    }

    println!("eullm forge — delegating to eullm-forge pipeline...\n");

    let status = std::process::Command::new("eullm-forge")
        .args(&args)
        .status();

    match status {
        Ok(s) if s.success() => {}
        Ok(s) => {
            std::process::exit(s.code().unwrap_or(1));
        }
        Err(_) => {
            let py_status = std::process::Command::new("python3")
                .arg("-m")
                .arg("eullm_forge.cli")
                .args(&args)
                .status();

            match py_status {
                Ok(s) if s.success() => {}
                Ok(s) => {
                    std::process::exit(s.code().unwrap_or(1));
                }
                Err(_) => {
                    eprintln!("Error: eullm-forge is not installed.");
                    eprintln!();
                    eprintln!("Install it with:");
                    eprintln!("  pip install eullm-forge");
                    eprintln!();
                    eprintln!("Or from source:");
                    eprintln!("  pip install git+https://github.com/eullm/forge.git#subdirectory=forge");
                    std::process::exit(1);
                }
            }
        }
    }
}

// ── Interactive chat REPL ─────────────────────────────────────────────────────

/// A single message in the conversation history.
struct ChatMessage {
    role: &'static str,
    content: String,
}

/// Where the terminal chat gets its tokens.
///
/// The REPL used to take a `SchedulerHandle` and nothing else, so a model that
/// loads sequentially — anything with `--batch-size 0`, and until 0.9.1
/// every multimodal one — had no terminal chat at all. Both sources emit
/// `StreamEvent`, so the loop is identical either way and only the submission
/// differs.
enum ChatBackend {
    Batched(inference::SchedulerHandle),
    Sequential(std::sync::Arc<inference::InferenceEngine>),
}

impl ChatBackend {
    fn submit(
        &self,
        request: inference::GenerateRequest,
    ) -> tokio::sync::mpsc::Receiver<inference::StreamEvent> {
        match self {
            Self::Batched(s) => s.submit(request),
            Self::Sequential(e) => {
                crate::api::routes::sequential_to_channel(std::sync::Arc::clone(e), request)
            }
        }
    }
}

/// Build the prompt (and matching stop sequences) for one `--cli` turn.
///
/// Mirrors `api::routes::build_chat_prompt` exactly, on purpose: the web/API
/// path and this terminal one are two doors onto the same loaded model, and
/// they must decide the same way or the same conversation answers
/// differently depending only on which door was used to ask — which is
/// exactly what happened before this existed (`--cli` never got the dynamic
/// GGUF template `build_chat_prompt` added for the web/API path). Tries the
/// model's own embedded chat template first — on both backends, the batched
/// one via the scheduler's weak model reference (see `SharedModel`); falls
/// back to the hardcoded per-family `template` otherwise, exactly as
/// `--cli` always has. The third element is the response prefix, as there.
fn build_cli_prompt(
    backend: &ChatBackend,
    template: &chat_template::ChatTemplate,
    pairs: &[(&str, &str)],
    think_arg: bool,
) -> (String, Vec<String>, String) {
    let dynamic = match backend {
        ChatBackend::Sequential(engine) => engine.apply_jinja_chat_template(pairs, think_arg),
        ChatBackend::Batched(scheduler) => scheduler.apply_jinja_chat_template(pairs, think_arg),
    };
    if let Some(dynamic) = dynamic {
        return (dynamic.prompt, Vec::new(), dynamic.preopened);
    }
    (
        template.build_prompt(pairs, think_arg),
        template.stop_sequences(),
        String::new(),
    )
}

/// How the model writes its answer, as llama.cpp knows its family, for the
/// terminal to read it as the API does (`api::thinking::AnswerReader`).
fn cli_answer_format(
    backend: &ChatBackend,
    pairs: &[(&str, &str)],
    think_arg: bool,
) -> Option<inference::AnswerFormat> {
    let messages: Vec<serde_json::Value> = pairs
        .iter()
        .map(|(role, content)| serde_json::json!({ "role": role, "content": content }))
        .collect();
    let messages_json = serde_json::to_string(&messages).ok()?;
    let template = match backend {
        ChatBackend::Sequential(engine) => {
            engine.apply_oai_chat_template(&messages_json, None, None, think_arg)
        }
        ChatBackend::Batched(scheduler) => {
            scheduler.apply_oai_chat_template(&messages_json, None, None, think_arg)
        }
    };
    template?.answer_format()
}

/// Replaces the log filter while the process runs (see `quiet_logs_for_chat`).
type SetLogFilter = Box<dyn Fn(&str) + Send + Sync>;
static LOG_FILTER: std::sync::OnceLock<SetLogFilter> = std::sync::OnceLock::new();

/// The terminal chat writes its answers where the log writes its lines, and
/// every request logged how its prompt was read between the question and the
/// answer. Once the chat is in use, only warnings and errors are shown, unless
/// `RUST_LOG` asks for more. The lines of the startup stay: they are written
/// before the first question.
fn quiet_logs_for_chat() {
    if crate::settings::var("RUST_LOG").is_some_and(|v| !v.trim().is_empty()) {
        return;
    }
    if let Some(set) = LOG_FILTER.get() {
        set("eullm=warn,llama-cpp-2=error");
    }
}

/// Whether a line typed in the terminal chat ends it: the commands, and
/// `exit` or `quit` typed on their own, which nobody means as a question and
/// which went to the model until 0.9.60.
fn ends_chat(input: &str) -> bool {
    matches!(
        input.trim().to_ascii_lowercase().as_str(),
        "/bye" | "/exit" | "/quit" | "/q" | "exit" | "quit"
    )
}

async fn interactive_chat(
    backend: ChatBackend,
    model_name: &str,
    ctx_size: u32,
    batch_size: usize,
    web_enabled: bool,
) {
    // Effective per-slot context — with continuous batching the total ctx
    // is divided among slots; injected web content must fit in one slot.
    let effective_ctx = if batch_size > 1 {
        ctx_size / batch_size as u32
    } else {
        ctx_size
    };
    // Resolved once, outside the loop: the policy cannot change while the
    // session runs, and reading the environment per fetch would make the log
    // line below a claim about a different policy than the one enforced.
    let web_policy = crate::tools::guard::WebPolicy::load();
    if web_enabled {
        eprintln!("[web] enabled — fetchable: {}", web_policy.describe());
    }
    use std::io::Write;

    let short = model_name.strip_prefix("eullm/").unwrap_or(model_name);

    let mut temperature: f32 = 0.8;
    // u32::MAX = unlimited: the request already clamps to the remaining
    // context budget, which is the real bound. A fixed default cap truncated
    // reasoning models mid-think (Qwen3.6 spent ~2000 tokens thinking about a
    // hard question and hit the old 2048 default before answering at all);
    // /maxtokens <n> still sets a cap, /maxtokens 0 returns to unlimited.
    let mut max_reply_tokens: u32 = u32::MAX;
    // Sticky reasoning toggle. ON by default (reasoning models need it). When
    // OFF we append the ` /no_think` soft-switch to each user turn AND, for
    // every model except the DeepSeek-R1 family, also force an empty
    // `<think></think>` block in the template — the mechanism the API's
    // `"think": false` param already uses. R1-style models are always-
    // reasoning and never learned to see a pre-closed empty think block as
    // anything but malformed input, so they keep relying on the soft-switch
    // text alone.
    let mut think_mode = true;
    let is_r1_family = {
        let lower = model_name.to_lowercase();
        lower.contains("deepseek-r1") || lower.contains("deepseek_r1")
    };

    let mut history: Vec<ChatMessage> = vec![ChatMessage {
        role: "system",
        content: "You are a helpful assistant.".into(),
    }];

    let mut reader = LineReader::new();

    loop {
        // Read user input (supports multi-line with trailing \). rustyline
        // prints the prompt itself, so the fallback path does it too rather
        // than the caller — otherwise a redrawn line would duplicate it.
        let mut input = String::new();
        let mut prompt = ">>> ";
        loop {
            match reader.read(prompt) {
                Line::Eof => {
                    println!();
                    return;
                }
                Line::Interrupted => {
                    // Drop the whole entry, including any continuation lines
                    // already accepted, and start over at the main prompt.
                    input.clear();
                    prompt = ">>> ";
                }
                Line::Text(line) => {
                    let trimmed = line.trim_end_matches('\n').trim_end_matches('\r');
                    if let Some(stripped) = trimmed.strip_suffix('\\') {
                        input.push_str(stripped);
                        input.push('\n');
                        prompt = "... ";
                        continue;
                    }
                    input.push_str(trimmed);
                    break;
                }
            }
        }

        let mut input = input.trim().to_string();
        if input.is_empty() {
            continue;
        }
        // Commands are recalled too: /temp 0.2 is exactly the kind of line
        // someone types, adjusts, and types again.
        reader.remember(&input);
        quiet_logs_for_chat();

        // Commands
        if ends_chat(&input) {
            println!("Bye!");
            return;
        } else if input == "/clear" {
            history.truncate(1);
            println!("Chat history cleared.\n");
            continue;
        } else if input == "/help" {
            println!("Commands:");
            println!("  /bye, /q, exit    Exit the chat (Ctrl+D does the same)");
            println!("  /clear            Clear conversation history");
            println!(
                "  /think            Enable reasoning (current: {})",
                if think_mode { "on" } else { "off" }
            );
            println!("  /no_think         Disable reasoning (sticky until /think)");
            println!("  /temp <0.0–2.0>   Set temperature (current: {temperature:.1})");
            let max_reply_display = if max_reply_tokens == u32::MAX {
                "unlimited".to_string()
            } else {
                max_reply_tokens.to_string()
            };
            println!("  /maxtokens <n>    Cap reply tokens, 0 = unlimited (current: {max_reply_display})");
            println!("  /system <text>    Replace system prompt");
            println!("  /help             Show this help\n");
            continue;
        } else if input == "/think" {
            think_mode = true;
            println!("Reasoning ON.\n");
            continue;
        } else if input == "/no_think" {
            think_mode = false;
            println!("Reasoning OFF (sticky — re-enable with /think).\n");
            continue;
        } else if let Some(rest) = input.strip_prefix("/no_think ") {
            // Inline form: disable reasoning AND send this message.
            think_mode = false;
            input = rest.trim().to_string();
        } else if let Some(rest) = input.strip_prefix("/think ") {
            think_mode = true;
            input = rest.trim().to_string();
        } else if let Some(val) = input.strip_prefix("/temp ") {
            match val.trim().parse::<f32>() {
                Ok(t) if (0.0..=2.0).contains(&t) => {
                    temperature = t;
                    println!("Temperature set to {temperature:.2}\n");
                }
                _ => eprintln!("Usage: /temp <0.0–2.0>\n"),
            }
            continue;
        } else if let Some(val) = input.strip_prefix("/maxtokens ") {
            match val.trim().parse::<u32>() {
                Ok(0) => {
                    max_reply_tokens = u32::MAX;
                    println!("Max reply tokens set to unlimited (context window is the cap)\n");
                }
                Ok(n) => {
                    max_reply_tokens = n;
                    println!("Max reply tokens set to {max_reply_tokens}\n");
                }
                _ => eprintln!("Usage: /maxtokens <n>  (0 = unlimited)\n"),
            }
            continue;
        } else if let Some(sys) = input.strip_prefix("/system ") {
            if let Some(first) = history.first_mut() {
                first.content = sys.trim().to_string();
                println!("System prompt updated.\n");
            }
            continue;
        } else if input.starts_with('/') && !input[1..].starts_with('/') {
            // An unrecognised slash command is a typo, not a message.
            //
            // Reported from a real session: someone typed `/q` to leave, it
            // fell through to here as ordinary text, and the model spent a
            // minute earnestly answering it. Silently sending a mistyped
            // command to a 4 tok/s model is the worst of both outcomes — the
            // user waits for something they did not ask for, and nothing on
            // screen says why.
            //
            // `//` is the escape hatch for a message that really does start
            // with a slash: it is stripped and the rest is sent as typed.
            let cmd = input.split_whitespace().next().unwrap_or(&input);
            eprintln!("Unknown command: {cmd}");
            eprintln!("  /help lists the commands. To send this as a message, start it with // instead.\n");
            continue;
        }

        // A message the user deliberately started with a slash: drop the
        // escaping first one and send the rest.
        if let Some(rest) = input.strip_prefix("//") {
            input = rest.to_string();
        }

        // Add user message to permanent history. When reasoning is toggled
        // off, append the ` /no_think` soft-switch the models actually honour.
        let user_content = if think_mode {
            input.clone()
        } else {
            format!("{input} /no_think")
        };
        history.push(ChatMessage {
            role: "user",
            content: user_content,
        });

        // Whether to let build_prompt open the assistant turn normally
        // (true) or force the empty `<think></think>` suppression (false).
        // Only suppress via the template when reasoning is actually off AND
        // the model isn't DeepSeek-R1-family (see think_mode's doc comment).
        let think_arg = think_mode || is_r1_family;

        // Build prompt using the model-appropriate chat template.
        // If web browsing is enabled, fetch URLs and inject content into a
        // TEMPORARY message list — web content is NOT stored in history so it
        // doesn't accumulate across turns and bloat the context.
        let template = crate::chat_template::ChatTemplate::detect(model_name);
        let (prompt, stop_sequences, response_prefix) = if web_enabled {
            let urls = crate::tools::extract_urls(&input);
            if !urls.is_empty() {
                let existing_chars: usize = history.iter().map(|m| m.content.len()).sum();
                let mut injected = Vec::new();
                for url in &urls {
                    match crate::tools::fetch_for_context(
                        url,
                        effective_ctx,
                        existing_chars,
                        &input,
                        &web_policy,
                    )
                    .await
                    {
                        Ok((content, truncated)) => {
                            let note = if truncated {
                                " [truncated to fit context]"
                            } else {
                                ""
                            };
                            injected.push(format!("[Web content from {url}{note}]\n\n{content}"));
                            eprintln!(
                                "[web] fetched {} ({} chars{})",
                                url,
                                content.len(),
                                if truncated { ", truncated" } else { "" }
                            );
                        }
                        Err(e) => {
                            injected.push(format!("[Failed to fetch {url}: {e}]"));
                            eprintln!("[web] fetch failed for {url}: {e}");
                        }
                    }
                }
                if !injected.is_empty() {
                    // Build a temporary message list with the web content injected
                    // just before the current user turn — not stored in history.
                    let web_msg = ChatMessage {
                        role: "system",
                        content: injected.join("\n\n---\n\n"),
                    };
                    let insert_at = history.len() - 1; // before last (user) msg
                    let mut tmp: Vec<&ChatMessage> = history[..insert_at].iter().collect();
                    tmp.push(&web_msg);
                    tmp.push(history.last().unwrap());
                    let pairs: Vec<(&str, &str)> =
                        tmp.iter().map(|m| (m.role, m.content.as_str())).collect();
                    build_cli_prompt(&backend, &template, &pairs, think_arg)
                } else {
                    let pairs: Vec<(&str, &str)> = history
                        .iter()
                        .map(|m| (m.role, m.content.as_str()))
                        .collect();
                    build_cli_prompt(&backend, &template, &pairs, think_arg)
                }
            } else {
                let pairs: Vec<(&str, &str)> = history
                    .iter()
                    .map(|m| (m.role, m.content.as_str()))
                    .collect();
                build_cli_prompt(&backend, &template, &pairs, think_arg)
            }
        } else {
            let pairs: Vec<(&str, &str)> = history
                .iter()
                .map(|m| (m.role, m.content.as_str()))
                .collect();
            build_cli_prompt(&backend, &template, &pairs, think_arg)
        };

        // Rough token estimate: ~4 chars per token. This is the real bound —
        // whatever room is left in the context after the prompt — with no
        // extra cap layered on top. A hardcoded `.min(2048)` used to sit here,
        // silently contradicting the "unlimited by default" comment on
        // `max_reply_tokens` above: with `--ctx-size 4096` and a 76-token
        // prompt, ~4000 tokens of real room were available, but every reply
        // still got cut at 2048 and reported as `truncated — out of context`
        // — a context exhaustion that never actually happened. `max_tokens`
        // is combined with `max_reply_tokens` below, so `/maxtokens <n>`
        // still works as an explicit cap; only the silent unconditional one
        // is gone.
        let estimated_prompt_tokens = prompt.len() as u32 / 4;
        let max_tokens = ctx_size.saturating_sub(estimated_prompt_tokens);

        if max_tokens < 32 {
            eprintln!("Warning: conversation too long for context window. Use /clear to reset.\n");
            history.pop();
            continue;
        }

        // The answer read as the API reads it: the reasoning apart from the
        // answer, whatever markers the model writes them with. Inkling 2 Mini
        // printed its block markers here (23-11-2026).
        let answer_format = {
            let pairs: Vec<(&str, &str)> = history
                .iter()
                .map(|m| (m.role, m.content.as_str()))
                .collect();
            cli_answer_format(&backend, &pairs, think_arg)
        };
        let filter_sequences = inference::keep_format_markers(
            inference::GenerateRequest::default().filter_sequences,
            answer_format.is_some(),
        );
        let mut reader = crate::api::thinking::AnswerReader::new(answer_format, &response_prefix);
        let mut answer_text = String::new();
        let mut printer = ReasoningPrinter::new();

        let request = inference::GenerateRequest {
            prompt,
            max_tokens: max_tokens.min(max_reply_tokens),
            temperature,
            stop_sequences,
            filter_sequences,
            // Starts the answer with the reasoning block the template
            // opened, so the history below can strip the block whole.
            response_prefix,
            ..Default::default()
        };

        // Submit to whichever backend is loaded and stream tokens.
        let mut rx = backend.submit(request);
        let mut response_text = String::new();
        let mut stats_line = String::new();

        while let Some(event) = rx.recv().await {
            match event {
                inference::StreamEvent::Token(piece) => {
                    for part in reader.push(&piece) {
                        printer.print(&part, &mut answer_text);
                    }
                    let _ = std::io::stdout().flush();
                    response_text.push_str(&piece);
                }
                inference::StreamEvent::Done {
                    tokens_generated,
                    tokens_prompt,
                    duration_ms,
                    stop_reason,
                    ..
                } => {
                    for part in std::mem::replace(
                        &mut reader,
                        crate::api::thinking::AnswerReader::plain(),
                    )
                    .finish()
                    {
                        printer.print(&part, &mut answer_text);
                    }
                    printer.end();
                    // Strip any trailing stop sequence that was printed as part of the stream.
                    // Use trim_end() before matching: some models append \n after the
                    // stop token (e.g. Gemma's <end_of_turn>\n), which would break
                    // an exact ends_with() check.
                    let trimmed = response_text.trim_end();
                    for stop in template.stop_sequences() {
                        if trimmed.ends_with(&stop) {
                            // Erase the stop token (+ any trailing whitespace) from
                            // the terminal using backspaces.
                            let suffix_len = response_text.len() - trimmed.len() + stop.len();
                            let erase_chars = response_text[response_text.len() - suffix_len..]
                                .chars()
                                .count();
                            let erase = "\x08 \x08".repeat(erase_chars);
                            print!("{erase}");
                            let _ = std::io::stdout().flush();
                            response_text.truncate(trimmed.len() - stop.len());
                            break;
                        }
                    }
                    let tps = if duration_ms > 0 {
                        tokens_generated as f64 / (duration_ms as f64 / 1000.0)
                    } else {
                        0.0
                    };
                    // Say it in the terminal too: an answer that stops because
                    // the slot ran out of context looks exactly like a finished
                    // one otherwise.
                    let truncated = match stop_reason {
                        inference::StopReason::Length => ", truncated — out of context",
                        inference::StopReason::Stop => "",
                    };
                    stats_line = format!(
                        "\n\n[{short}: {tokens_generated} tokens, {tokens_prompt} prompt, {:.1} tok/s{}]\n",
                        tps, truncated
                    );
                    break;
                }
                inference::StreamEvent::Error(e) => {
                    eprintln!("\nError: {e}\n");
                    break;
                }
            }
        }

        if !stats_line.is_empty() {
            print!("{stats_line}");
        }

        // Add assistant response to history.
        //
        // When thinking is on, the reasoning block is dropped before storing:
        // it existed to produce this answer, not to be re-read on every later
        // turn. Keeping it is what made a terminal conversation hit
        // `truncated — out of context` several exchanges before the same
        // conversation did in the web UI, which has always stripped it
        // (`ui/app.js`, `stripThink`) — a few hundred reasoning tokens per turn
        // add up far faster than the answers do.
        //
        // This does cost some prefix KV reuse: the reconstructed history no
        // longer matches the tokens actually resident in the cache, so reuse
        // now ends at the last user turn instead of covering the whole
        // conversation. The trade is clearly worth it — re-decoding one
        // stripped answer is a short prefill, while the reasoning it replaces
        // would otherwise occupy the context permanently, on every turn.
        //
        // When this turn suppressed thinking (think_arg == false) nothing is
        // stripped, and the model's decoded `think_suppression_prefix()` is
        // prepended instead: stored history must include it, or every later
        // turn reconstructs text that no longer matches this turn's KV cache
        // (see `ChatTemplate::build_prompt`'s doc comment).
        if !response_text.is_empty() {
            let content = if think_arg {
                // The answer as read, without its reasoning; a stop sequence
                // the fallback templates print is not part of it.
                let mut answer = answer_text.trim().to_string();
                for stop in template.stop_sequences() {
                    if let Some(rest) = answer.strip_suffix(stop.as_str()) {
                        answer = rest.trim_end().to_string();
                    }
                }
                if answer.is_empty() {
                    crate::chat_template::strip_reasoning_blocks(&response_text)
                } else {
                    answer
                }
            } else {
                format!("{}{response_text}", template.think_suppression_prefix())
            };
            history.push(ChatMessage {
                role: "assistant",
                content,
            });
        }
    }
}

/// Prints an answer read by `AnswerReader` in the terminal: the reasoning
/// dimmed when the output is a terminal, a blank line, then the answer,
/// which it also keeps.
struct ReasoningPrinter {
    in_reasoning: bool,
    styled: bool,
}

impl ReasoningPrinter {
    fn new() -> Self {
        use std::io::IsTerminal;
        Self {
            in_reasoning: false,
            styled: std::io::stdout().is_terminal(),
        }
    }

    fn print(&mut self, part: &crate::api::thinking::Part, answer: &mut String) {
        use crate::api::thinking::Part;
        match part {
            Part::Thinking(text) => {
                if !self.in_reasoning {
                    self.in_reasoning = true;
                    if self.styled {
                        print!("\x1b[2m");
                    }
                }
                print!("{text}");
            }
            Part::Content(text) => {
                if self.in_reasoning {
                    self.end();
                    println!("\n");
                }
                print!("{text}");
                answer.push_str(text);
            }
        }
    }

    /// Leave the reasoning's style, if the answer is still in it.
    fn end(&mut self) {
        if std::mem::take(&mut self.in_reasoning) && self.styled {
            print!("\x1b[0m");
        }
    }
}

/// Exit at once after a model failed to load, without the C and C++
/// destructors: llama.cpp's CUDA backend frees the pinned host memory of
/// the experts in RAM from one of them, after the CUDA driver has shut down,
/// and aborts there ("CUDA error: driver shutting down", then an attempt to
/// attach gdb), hiding the error that was the reason to exit (24-11-2026).
/// What is open goes back to the system as the process ends.
fn exit_now(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    // SAFETY: `_exit` ends the process; nothing runs after it.
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// Spawn a new copy of this process without --daemon, then exit.
///
/// We cannot use `fork()` because the tokio runtime has already created
/// threads — threads don't survive fork, causing an immediate segfault.
/// Instead, we re-exec the same binary with `--daemon` stripped from args
/// and the child's stdout/stderr redirected to a log file.
/// How long to wait before declaring a spawned daemon healthy.
///
/// Long enough for the failures that happen at startup — a bound port, an
/// unreadable model, malformed `EULLM_API_KEYS` — to have already killed the
/// child, short enough not to be felt when everything is fine. Model loading
/// continues well past this; we are only ruling out an immediate death.
const DAEMON_STARTUP_GRACE: std::time::Duration = std::time::Duration::from_millis(1200);

/// The value of `--flag VALUE` or `--flag=VALUE` in a raw argv, if present.
///
/// Used by the `--daemon` branch, which has to read a couple of flags before
/// clap parses anything.
fn arg_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq_prefix = format!("{flag}=");
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
        .or_else(|| {
            args.iter()
                .find_map(|a| a.strip_prefix(&eq_prefix))
                .filter(|v| !v.is_empty())
        })
}

/// Where the background daemon writes its output.
///
/// Precedence, and the reason for each step:
///
/// 1. `--logfile` — an explicit choice wins over everything.
/// 2. `--pidfile` set, `--logfile` not — keep the log beside the PID file,
///    which is what the engine did for every release up to 0.6.81 and what a
///    deployment that already redirects the PID file expects.
/// 3. Neither set — `~/.eullm/logs/eullm.log`, next to the model store and
///    the audit trail. The old default landed in `/tmp` because it was derived
///    from the PID file, and `/tmp` is small on many systems and is cleared on
///    reboot or under space pressure: the log disappears precisely when it is
///    the only account of why the daemon died (#354). A PID file is genuinely
///    worthless after a reboot, so that one stays in `/tmp`.
/// 4. No home directory at all (a service account with `HOME` unset) — the
///    system temp directory, because a daemon that cannot write a log should
///    still start.
fn resolve_daemon_log_path(
    logfile: Option<&str>,
    pidfile: Option<&str>,
    home: Option<&str>,
) -> PathBuf {
    if let Some(explicit) = logfile.map(str::trim).filter(|p| !p.is_empty()) {
        return PathBuf::from(explicit);
    }

    if let Some(pid) = pidfile.map(str::trim).filter(|p| !p.is_empty()) {
        // Only the extension changes; a path that does not end in `.pid` just
        // gains `.log`, rather than having `.pid` substituted anywhere inside it.
        return PathBuf::from(match pid.strip_suffix(".pid") {
            Some(stem) => format!("{stem}.log"),
            None => format!("{pid}.log"),
        });
    }

    match home.map(str::trim).filter(|h| !h.is_empty()) {
        Some(h) => PathBuf::from(h)
            .join(".eullm")
            .join("logs")
            .join("eullm.log"),
        None => std::env::temp_dir().join("eullm.log"),
    }
}

fn daemonize(pidfile: &str, log_path: &std::path::Path) {
    use std::io::Write;

    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("Error: cannot determine executable path: {e}");
            std::process::exit(1);
        }
    };

    // Rebuild args without --daemon and --pidfile.
    let args: Vec<String> = std::env::args()
        .skip(1) // skip argv[0]
        .filter(|a| a != "--daemon")
        .collect();

    // Filter out --pidfile and its value.
    let mut filtered_args = Vec::new();
    let mut skip_next = false;
    for arg in &args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--pidfile" {
            skip_next = true;
            continue;
        }
        if arg.starts_with("--pidfile=") {
            continue;
        }
        filtered_args.push(arg.clone());
    }

    // The default destination (`~/.eullm/logs/`) does not exist on a first
    // run, and neither does a directory an operator named on the command line.
    if let Some(parent) = log_path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        eprintln!(
            "Error: cannot create log directory {}: {e}",
            parent.display()
        );
        std::process::exit(1);
    }

    let log_file = match std::fs::File::create(log_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Error: cannot create log file {}: {e}", log_path.display());
            std::process::exit(1);
        }
    };
    let log_err = match log_file.try_clone() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Error: cannot clone log file handle: {e}");
            std::process::exit(1);
        }
    };

    let child = std::process::Command::new(&exe)
        .args(&filtered_args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(log_err))
        .spawn();

    match child {
        Ok(mut child) => {
            let pid = child.id();

            // Do not claim success until the child has survived long enough to
            // have failed. It used to print "daemon started (PID N)" the instant
            // spawn() returned, so a child that died immediately — the port
            // already in use is the common one — still produced a success
            // message, a PID file pointing at a dead process, and an exit code
            // of 0. A caller's teardown then tried to kill a PID that no longer
            // existed while the *previous* server kept answering, so subsequent
            // requests silently went to a server started with different flags.
            // That happened in the wild and quietly invalidated a tester's
            // results across five machines.
            let deadline = std::time::Instant::now() + DAEMON_STARTUP_GRACE;
            while std::time::Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        eprintln!("Error: the daemon exited immediately ({status}).");
                        // The child's own diagnostics went to the log file, so
                        // show them rather than making the operator go and look.
                        if let Ok(log) = std::fs::read_to_string(log_path) {
                            let tail: Vec<&str> = log.lines().rev().take(10).collect();
                            for line in tail.into_iter().rev() {
                                eprintln!("  {line}");
                            }
                        }
                        eprintln!("  Full log: {}", log_path.display());
                        // No PID file: a stale one is worse than none, because a
                        // stop script will believe it.
                        let _ = std::fs::remove_file(pidfile);
                        std::process::exit(1);
                    }
                    // Still running — good, that is what we want.
                    Ok(None) => std::thread::sleep(std::time::Duration::from_millis(100)),
                    Err(e) => {
                        eprintln!("Error: cannot check on the daemon process: {e}");
                        std::process::exit(1);
                    }
                }
            }

            // Write PID file. A missing or half-written pidfile is worse than
            // none — a stop script trusts it — so fail instead of claiming
            // success, mirroring the log-file handling above.
            //
            // Failing here cannot just exit, the way it can above. This is
            // spawn(), not fork(): the child is a separate process that has
            // already survived DAEMON_STARTUP_GRACE and is serving on the
            // port. Exiting alone would leave it running with nothing on disk
            // pointing at it, and the PID is only printed below — so the
            // operator would be told neither that it is up nor what to kill.
            // Stop it instead, which is the same rule the early-exit path
            // above follows: never leave a state a stop script would misread.
            let pidfile_err = match std::fs::File::create(pidfile) {
                Ok(mut f) => write!(f, "{pid}").err().map(|e| e.to_string()),
                Err(e) => Some(e.to_string()),
            };
            if let Some(e) = pidfile_err {
                eprintln!("Error: cannot write pidfile {pidfile}: {e}");
                eprintln!("  Stopping the daemon (PID {pid}): it would hold the port untracked.");
                let _ = child.kill();
                // Reap it before returning the shell, so a retry does not race
                // a dying process for the port.
                let _ = child.wait();
                // File::create may have succeeded and left an empty file.
                let _ = std::fs::remove_file(pidfile);
                std::process::exit(1);
            }
            println!("eullm daemon started (PID {pid}).");
            println!("  PID file: {pidfile}");
            println!("  Log file: {}", log_path.display());
            println!("  Stop with: kill {pid}");
            std::process::exit(0);
        }
        Err(e) => {
            eprintln!("Error: failed to start daemon: {e}");
            std::process::exit(1);
        }
    }
}

/// Install a signal handler for SIGABRT that prints diagnostic info.
///
/// llama.cpp's `GGML_ASSERT` calls `abort()` on failure, and so does the GPU
/// runtime on a fault it cannot recover from (ROCm's HSA "aborting with
/// error", CUDA's sticky errors): either way the process dies with a core
/// dump and the cause is the line printed just before. This handler says so
/// and lists what usually helps, before re-raising the signal for the
/// default handler.
#[cfg(unix)]
fn install_abort_handler() {
    unsafe {
        libc::signal(
            libc::SIGABRT,
            abort_handler as *const () as libc::sighandler_t,
        );
    }
}

#[cfg(unix)]
extern "C" fn abort_handler(_sig: libc::c_int) {
    // Only use async-signal-safe operations (write to stderr).
    //
    // It used to say that every abort was a GGML_ASSERT and to suggest
    // --no-flash-attn first; on LUMI-G the aborts it was printed for were a
    // GPU memory fault reported by ROCm and crashes while the server was
    // stopping (16-10-2026), where that advice pointed the wrong way.
    let msg = b"\n\
==========================================================\n\
EULLM ENGINE CRASHED (SIGABRT)\n\
==========================================================\n\
The process aborted. The cause is in the lines just above:\n\
  - \"GGML_ASSERT(...) failed\" with a file and line: a check in\n\
    llama.cpp failed;\n\
  - \"HSA_STATUS_ERROR_...\", \"Memory access fault\" or a CUDA error:\n\
    the GPU faulted, in a kernel or in a copy.\n\
\n\
What usually helps:\n\
  1. Out of GPU memory: a smaller --batch-size or --ctx-size, or\n\
     fewer --gpu-layers.\n\
  2. A kernel this model or quantization trips: --no-flash-attn, or\n\
     another quantization.\n\
  3. Run with RUST_LOG=eullm=debug,llama-cpp-2=info for llama.cpp's own\n\
     log up to the crash.\n\
==========================================================\n";
    unsafe {
        libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
        // Re-raise SIGABRT with default handler for core dump.
        libc::signal(libc::SIGABRT, libc::SIG_DFL);
        libc::raise(libc::SIGABRT);
    }
}

#[cfg(not(unix))]
fn install_abort_handler() {
    // No-op on non-Unix platforms.
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1}GB", bytes as f64 / 1_000_000_000.0)
    } else if bytes >= 1_000_000 {
        format!("{:.1}MB", bytes as f64 / 1_000_000.0)
    } else {
        format!("{bytes}B")
    }
}

/// One-shot multimodal probe: load the file at `image_path`, read a prompt
/// from stdin (or use a default), wrap it in the model's own chat template
/// with the mtmd media marker, run a single multimodal generation, stream
/// tokens to stdout, exit.
///
/// This is the MVP entry point for the mtmd integration — deliberately tiny.
/// API/UI multimodal surface is intentionally out of scope here.
#[cfg(feature = "multimodal")]
async fn run_multimodal_oneshot(engine: Arc<InferenceEngine>, image_path: PathBuf) {
    use llama_cpp_2::mtmd::mtmd_default_marker;
    use std::io::Read;
    use tokio::sync::mpsc;

    // 1. Load the media bytes.
    let media_bytes = match std::fs::read(&image_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading {}: {e}", image_path.display());
            std::process::exit(1);
        }
    };
    eprintln!(
        "Media loaded: {} ({} bytes)",
        image_path.display(),
        media_bytes.len()
    );

    // 2. Read the user prompt from stdin (if piped) or fall back to a default.
    let mut user_prompt = String::new();
    if !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        // Non-TTY: a prompt was piped in. Read it all.
        let _ = std::io::stdin().read_to_string(&mut user_prompt);
    }
    let user_prompt = user_prompt.trim();
    let user_prompt = if user_prompt.is_empty() {
        "Describe this image briefly."
    } else {
        user_prompt
    };

    // 3. Template the turn with the media marker inside the user content,
    //    using the model's own GGUF-embedded Jinja template — the same choice
    //    the API path makes in `multimodal_chat_prompt`. Hardcoding Gemma here
    //    was correct only while Gemma 4 was the sole multimodal model we
    //    shipped; a Qwen VL fed `<start_of_turn>` answers badly and says
    //    nothing about why.
    let marker = mtmd_default_marker();
    let marked = format!("{marker}\n{user_prompt}");
    let pairs: [(&str, &str); 1] = [("user", marked.as_str())];
    let (templated, stop_sequences, response_prefix) =
        match engine.apply_jinja_chat_template(&pairs, true) {
            // The model's own template ends generation on its EOG token, so
            // there is no stop sequence to add on top.
            Some(dynamic) => (dynamic.prompt, Vec::new(), dynamic.preopened),
            None => (
                format!("<start_of_turn>user\n{marked}<end_of_turn>\n<start_of_turn>model\n"),
                vec!["<end_of_turn>".to_string()],
                String::new(),
            ),
        };

    // 4. Build the request and stream the answer to stdout.
    let request = inference::GenerateRequest {
        prompt: templated,
        max_tokens: 512,
        temperature: 0.7,
        raw: true, // already templated, no extra BOS / formatting
        stop_sequences,
        response_prefix,
        ..Default::default()
    };

    let (tx, mut rx) = mpsc::channel(64);
    let eng_for_task = engine.clone();
    let request_for_task = request.clone();
    let media_for_task = vec![media_bytes];
    let join = tokio::task::spawn_blocking(move || {
        // One turn, one attachment, and it is what the prompt asks about.
        eng_for_task.generate_multimodal(&request_for_task, &media_for_task, 1, tx);
    });

    use std::io::Write;
    // Not `stdout().lock()`: the log lines go to stdout too, and the
    // generation thread writes some (`Multimodal stream: …`, or the batch
    // being raised for a large image) before its first token. Held across
    // this loop, the lock left that thread waiting on it and this loop
    // waiting on a token: every `run --image` hung after the prompt, with
    // nothing printed. Locking per write lets both through.
    let mut stdout = std::io::stdout();
    while let Some(ev) = rx.recv().await {
        match ev {
            inference::StreamEvent::Token(t) => {
                let _ = stdout.write_all(t.as_bytes());
                let _ = stdout.flush();
            }
            inference::StreamEvent::Done {
                tokens_generated,
                tokens_prompt,
                duration_ms,
                // The one-shot multimodal probe prints no stop reason.
                stop_reason: _,
                stats,
            } => {
                let _ = writeln!(stdout);
                let _ = writeln!(
                    stdout,
                    "[done — {tokens_generated} tokens, prompt {tokens_prompt} read in {} ms, \
                     {duration_ms} ms]",
                    stats.prompt_time.as_millis()
                );
            }
            inference::StreamEvent::Error(e) => {
                let _ = writeln!(stdout, "\n[error] {e}");
                let _ = join.await;
                std::process::exit(1);
            }
        }
    }
    let _ = join.await;
}

#[cfg(test)]
mod chat_exit_tests {
    use super::ends_chat;

    #[test]
    fn exit_typed_without_a_slash_ends_the_chat() {
        for line in ["/bye", "/q", "/exit", "/quit", "exit", "Exit", " quit ", "QUIT"] {
            assert!(ends_chat(line), "{line:?}");
        }
        for line in ["exit the loop", "how do I quit vim?", "bye", "/clear", "exit."] {
            assert!(!ends_chat(line), "{line:?}");
        }
    }
}

#[cfg(test)]
mod cli_default_parity_tests {
    use super::*;
    use clap::Parser;

    /// The shared runtime flags as `run` or `serve` parsed them.
    ///
    /// Both subcommands now flatten the same `RuntimeOpts`, so this cannot see
    /// two different field sets any more. The tests below are kept regardless:
    /// they assert the *values* a user gets, which is what the divergences they
    /// were written for actually broke, and they would still catch someone
    /// pulling a flag back out of the shared struct.
    fn runtime_opts(argv: &[&str]) -> RuntimeOpts {
        match Cli::parse_from(argv).command.expect("subcommand") {
            Commands::Run { opts, .. } | Commands::Serve { opts, .. } => opts,
            other => panic!(
                "unexpected subcommand: {:?}",
                std::mem::discriminant(&other)
            ),
        }
    }

    /// Whether the chat UI is served, as `run` and `serve` parsed their flags.
    fn ui_on(argv: &[&str]) -> bool {
        match Cli::parse_from(argv).command.expect("subcommand") {
            Commands::Run { no_ui, .. } | Commands::Serve { no_ui, .. } => !no_ui,
            other => panic!(
                "unexpected subcommand: {:?}",
                std::mem::discriminant(&other)
            ),
        }
    }

    /// The chat UI is on for both commands unless `--no-ui` (until 0.8.0 `serve`
    /// used to need `--ui`, which is still accepted so old scripts start).
    #[test]
    fn the_chat_ui_is_on_unless_told_otherwise() {
        assert!(ui_on(&["eullm", "run", "m.gguf"]));
        assert!(ui_on(&["eullm", "serve"]));
        assert!(ui_on(&["eullm", "serve", "--ui"]));
        assert!(!ui_on(&["eullm", "run", "m.gguf", "--no-ui"]));
        assert!(!ui_on(&["eullm", "serve", "--no-ui"]));
        assert!(Cli::try_parse_from(["eullm", "serve", "--ui", "--no-ui"]).is_err());
    }

    /// The KV cache defaults of `run` and `serve`.
    fn kv_defaults(argv: &[&str]) -> (String, String) {
        let o = runtime_opts(argv);
        (o.cache_type_k, o.cache_type_v)
    }

    /// Automatic sizing as both subcommand arms resolve it.
    fn sizing_on(argv: &[&str]) -> bool {
        !runtime_opts(argv).no_fit
    }

    /// Sizing is on by default (0.6.80): the alternative default is an
    /// out-of-memory error at load on any model bigger than the free VRAM,
    /// which is what a user hit while a model swap was choosing `all`.
    #[test]
    fn sizing_is_on_unless_told_otherwise() {
        assert!(sizing_on(&["eullm", "run", "m.gguf"]));
        assert!(sizing_on(&["eullm", "serve"]));
        assert!(sizing_on(&["eullm", "run", "m.gguf", "--fit"]));
    }

    /// An explicit `--gpu-layers` is a ceiling, not an off switch: sizing
    /// keeps running so the count cannot exceed what fits. Turning the
    /// guardrail off exactly when the user steers would hand back the
    /// out-of-memory failure this default exists to prevent — a count
    /// chosen for one model says nothing about the next one loaded.
    #[test]
    fn an_explicit_gpu_layers_keeps_sizing_on() {
        assert!(sizing_on(&["eullm", "run", "m.gguf", "--gpu-layers", "20"]));
        assert!(sizing_on(&["eullm", "serve", "--gpu-layers", "40"]));
        assert_eq!(
            runtime_opts(&["eullm", "run", "m.gguf", "--gpu-layers", "20"]).gpu_layers,
            Some(20)
        );
    }

    /// The ceiling itself: it lowers a computed offload, never raises one,
    /// and a negative value on either side means "no bound" (`-1` = all).
    #[test]
    fn the_gpu_layers_ceiling_only_ever_lowers() {
        use crate::fit::apply_gpu_layers_ceiling as cap;
        // Sizing says 43 fit; the user asked for at most 20.
        assert_eq!(cap(43, 20), 20);
        // The user asked for 60, only 43 fit: the estimate wins.
        assert_eq!(cap(43, 60), 43);
        // No ceiling set: whatever was computed, including "all".
        assert_eq!(cap(43, -1), 43);
        assert_eq!(cap(-1, -1), -1);
        // Everything fits, but the user wants only 20 on the card.
        assert_eq!(cap(-1, 20), 20);
        // CPU-only is a legitimate ceiling.
        assert_eq!(cap(43, 0), 0);
    }

    /// `--mtp-p-min` takes a probability, and 0 — llama.cpp's default,
    /// which drafts the full `--mtp` every step — unless asked.
    #[test]
    fn the_mtp_threshold_is_a_probability() {
        assert_eq!(runtime_opts(&["eullm", "serve"]).mtp_p_min, 0.0);
        let asked = runtime_opts(&["eullm", "serve", "--mtp", "3", "--mtp-p-min", "0.5"]);
        assert_eq!((asked.mtp, asked.mtp_p_min), (mtp::MtpAsk::Fixed(3), 0.5));
        assert_eq!(runtime_opts(&["eullm", "serve"]).mtp, mtp::MtpAsk::Auto);
        assert_eq!(
            runtime_opts(&["eullm", "run", "m.gguf", "--mtp", "off"]).mtp,
            mtp::MtpAsk::Fixed(0)
        );
        assert!(Cli::try_parse_from(["eullm", "serve", "--mtp", "9"]).is_err());
        for refused in ["1.5", "-0.1", "half"] {
            assert!(Cli::try_parse_from(["eullm", "serve", "--mtp-p-min", refused]).is_err());
        }
    }

    /// `--mtp-model` is unset unless asked, and exists on both subcommands.
    #[test]
    fn the_mtp_head_file_is_unset_unless_asked() {
        assert_eq!(runtime_opts(&["eullm", "serve"]).mtp_model, None);
        let asked = runtime_opts(&["eullm", "serve", "--mtp", "2", "--mtp-model", "head.gguf"]);
        assert_eq!(asked.mtp_model, Some(PathBuf::from("head.gguf")));
        let run = runtime_opts(&["eullm", "run", "m.gguf", "--mtp-model", "head.gguf"]);
        assert_eq!(run.mtp_model, Some(PathBuf::from("head.gguf")));
    }

    #[test]
    fn the_vram_reserve_is_one_gibibyte_on_both_commands_and_not_below_the_minimum() {
        assert_eq!(
            runtime_opts(&["eullm", "serve"]).vram_reserve,
            fit::DEFAULT_VRAM_RESERVE_MIB
        );
        assert_eq!(fit::DEFAULT_VRAM_RESERVE_MIB, 1024);
        assert_eq!(
            runtime_opts(&["eullm", "run", "x", "--vram-reserve", "512"]).vram_reserve,
            512
        );
        assert_eq!(
            runtime_opts(&["eullm", "serve", "--vram-reserve", "256"]).vram_reserve,
            256
        );
        // llama-server's name for the same margin.
        assert_eq!(
            runtime_opts(&["eullm", "run", "x", "--fit-target", "2048"]).vram_reserve,
            2048
        );
        for argv in [
            ["eullm", "serve", "--vram-reserve", "128"],
            ["eullm", "serve", "--vram-reserve", "lots"],
        ] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?}");
        }
    }

    #[test]
    fn the_context_is_4096_unless_asked_and_takes_auto_on_both_commands() {
        assert_eq!(runtime_opts(&["eullm", "serve"]).ctx_size, 4096);
        assert_eq!(
            runtime_opts(&["eullm", "run", "x", "--ctx-size", "auto"]).ctx_size,
            fit::CTX_AUTO
        );
        assert_eq!(
            runtime_opts(&["eullm", "serve", "-c", "32768"]).ctx_size,
            32768
        );
        assert!(Cli::try_parse_from(["eullm", "serve", "--ctx-size", "huge"]).is_err());
    }

    #[test]
    fn the_expert_cache_is_off_unless_asked_and_takes_auto_or_mib() {
        assert_eq!(runtime_opts(&["eullm", "serve"]).moe_cache, None);
        assert_eq!(
            runtime_opts(&["eullm", "serve", "--moe-cache", "auto"]).moe_cache,
            Some(fit::MoeCache::Auto)
        );
        assert_eq!(
            runtime_opts(&["eullm", "run", "x", "--moe-cache", "6000"]).moe_cache,
            Some(fit::MoeCache::Mib(6000))
        );
        assert!(Cli::try_parse_from(["eullm", "serve", "--moe-cache", "0"]).is_err());
    }

    /// `--moe-prefetch` is on with four slots unless told otherwise, on both
    /// subcommands; 0 turns it off, and one slot, or more than eight, is
    /// refused rather than quietly changed.
    #[test]
    fn the_prefetch_takes_four_slots_unless_told_otherwise() {
        assert_eq!(runtime_opts(&["eullm", "serve"]).moe_prefetch, 4);
        assert_eq!(runtime_opts(&["eullm", "run", "x"]).moe_prefetch, 4);
        assert_eq!(
            runtime_opts(&["eullm", "serve", "--moe-prefetch", "0"]).moe_prefetch,
            0
        );
        assert_eq!(
            runtime_opts(&["eullm", "run", "x", "--moe-prefetch", "8"]).moe_prefetch,
            8
        );
        for refused in ["1", "9", "-1", "four"] {
            assert!(
                Cli::try_parse_from(["eullm", "serve", "--moe-prefetch", refused]).is_err(),
                "accepted --moe-prefetch {refused}"
            );
        }
    }

    /// `--no-mmap` and `--mmap` are off unless asked, on both subcommands,
    /// and cannot be asked together.
    #[test]
    fn the_model_file_is_mapped_unless_no_mmap_is_asked() {
        let neither = runtime_opts(&["eullm", "serve"]);
        assert!(!neither.no_mmap && !neither.mmap);
        assert!(runtime_opts(&["eullm", "serve", "--no-mmap"]).no_mmap);
        assert!(runtime_opts(&["eullm", "run", "x", "--no-mmap"]).no_mmap);
        assert!(runtime_opts(&["eullm", "serve", "--mmap"]).mmap);
        assert!(Cli::try_parse_from(["eullm", "serve", "--mmap", "--no-mmap"]).is_err());
    }

    #[test]
    fn the_model_is_read_ahead_only_when_asked() {
        use readahead::LoadThreads;
        assert_eq!(
            runtime_opts(&["eullm", "serve"]).load_threads,
            LoadThreads::Fixed(0)
        );
        assert_eq!(
            runtime_opts(&["eullm", "run", "x", "--load-threads", "auto"]).load_threads,
            LoadThreads::Auto
        );
        assert_eq!(
            runtime_opts(&["eullm", "serve", "--load-threads", "0"]).load_threads,
            LoadThreads::Fixed(0)
        );
        assert_eq!(
            runtime_opts(&["eullm", "run", "x", "--load-threads", "16"]).load_threads,
            LoadThreads::Fixed(16)
        );
        assert!(Cli::try_parse_from(["eullm", "serve", "--load-threads", "many"]).is_err());
    }

    /// `--n-ubatch` is unset unless asked, on both subcommands: llama.cpp's
    /// 512 then, or an expert cache's choice (`fit::MOE_CACHE_N_UBATCH`). A
    /// micro-batch above `--n-batch` raises the batch to hold it, and a value
    /// outside 32..=16384 is refused when the command line is read.
    #[test]
    fn the_micro_batch_defaults_to_llama_cpps_and_raises_the_batch() {
        assert_eq!(runtime_opts(&["eullm", "run", "m.gguf"]).n_ubatch, None);
        assert_eq!(runtime_opts(&["eullm", "serve"]).n_ubatch, None);
        let asked = runtime_opts(&["eullm", "serve", "--n-ubatch", "4096"]);
        assert_eq!(asked.n_ubatch, Some(4096));
        assert_eq!(launch_n_batch(asked.n_batch, 4096), 4096);
        let larger = runtime_opts(&[
            "eullm",
            "run",
            "m.gguf",
            "--n-batch",
            "8192",
            "--n-ubatch",
            "4096",
        ]);
        assert_eq!(larger.n_ubatch, Some(4096));
        assert_eq!(launch_n_batch(larger.n_batch, 4096), 8192);
        for refused in ["16", "32768"] {
            assert!(Cli::try_parse_from(["eullm", "serve", "--n-ubatch", refused]).is_err());
        }
    }

    #[test]
    fn no_fit_turns_sizing_off_on_its_own() {
        assert!(!sizing_on(&["eullm", "run", "m.gguf", "--no-fit"]));
        assert!(!sizing_on(&["eullm", "serve", "--no-fit"]));
    }

    /// Neither flag leaves the projector to sizing; either one decides, on
    /// both subcommands, and asking for both is refused rather than resolved
    /// by whichever clap happened to read last.
    #[test]
    fn the_projector_flags_force_a_placement_and_exclude_each_other() {
        for sub in [&["eullm", "run", "m.gguf"][..], &["eullm", "serve"][..]] {
            let o = runtime_opts(sub);
            assert!(
                !o.mmproj_offload && !o.no_mmproj_offload,
                "unset by default"
            );

            let on = runtime_opts(&[sub, &["--mmproj-offload"]].concat());
            assert!(on.mmproj_offload && !on.no_mmproj_offload);

            let off = runtime_opts(&[sub, &["--no-mmproj-offload"]].concat());
            assert!(off.no_mmproj_offload && !off.mmproj_offload);

            let both =
                Cli::try_parse_from([sub, &["--mmproj-offload", "--no-mmproj-offload"]].concat());
            assert!(both.is_err(), "both flags at once must be refused");
        }
    }

    /// `--no-mmproj` is on both subcommands, off by default, and cannot be
    /// asked for beside a projector named with `--mmproj`.
    #[test]
    fn no_mmproj_is_on_both_commands_and_excludes_mmproj() {
        for sub in [&["eullm", "run", "m.gguf"][..], &["eullm", "serve"][..]] {
            assert!(!runtime_opts(sub).no_mmproj, "off by default");
            assert!(runtime_opts(&[sub, &["--no-mmproj"]].concat()).no_mmproj);
            let both = Cli::try_parse_from([sub, &["--no-mmproj", "--mmproj", "p.gguf"]].concat());
            assert!(
                both.is_err(),
                "--no-mmproj and --mmproj together must be refused"
            );
        }
    }

    #[test]
    fn eullm_unload_names_every_model_the_server_unloaded() {
        let report = |body: serde_json::Value, model| unload_report(&body, model);
        assert_eq!(
            report(
                serde_json::json!({ "unloaded": "a", "unloaded_all": ["a", "b"] }),
                None
            ),
            ["Unloaded 'a'.", "Unloaded 'b'.", "VRAM freed."]
        );
        // A server from before `unloaded_all`.
        assert_eq!(
            report(serde_json::json!({ "unloaded": "a" }), None),
            ["Unloaded 'a'.", "VRAM freed."]
        );
        assert_eq!(
            report(
                serde_json::json!({ "unloaded": null, "unloaded_all": [] }),
                None
            ),
            ["No model was loaded."]
        );
        assert_eq!(
            report(serde_json::json!({ "unloaded": null }), Some("qwen3-8b")),
            ["'qwen3-8b' was not loaded."]
        );
        let parsed = Cli::parse_from(["eullm", "unload", "--model", "qwen3-8b"]);
        assert!(matches!(
            parsed.command,
            Some(Commands::Unload { model: Some(ref m), .. }) if m == "qwen3-8b"
        ));
    }

    /// One generation model at a time unless asked: a second one only ever
    /// gets what the first left, so a default above 1 would divide the card
    /// for whoever loads second. Sixteen at most, and never none.
    #[test]
    fn max_loaded_models_defaults_to_one_on_both_commands() {
        for sub in [&["eullm", "run", "m.gguf"][..], &["eullm", "serve"][..]] {
            assert_eq!(runtime_opts(sub).max_loaded_models, 1);
            let four = runtime_opts(&[sub, &["--max-loaded-models", "4"]].concat());
            assert_eq!(four.max_loaded_models, 4);
            for refused in ["0", "17", "-1", "two"] {
                let parsed = Cli::try_parse_from([sub, &["--max-loaded-models", refused]].concat());
                assert!(
                    parsed.is_err(),
                    "--max-loaded-models {refused} must be refused"
                );
            }
        }
    }

    /// `--auto-model` repeats, keeping its order and the text after `=`
    /// whole; `--auto-timeout-ms` is 1000 unless given, from 10 to 60000.
    #[test]
    fn auto_model_repeats_and_its_timeout_is_bounded() {
        for sub in [&["eullm", "run", "m.gguf"][..], &["eullm", "serve"][..]] {
            let plain = runtime_opts(sub);
            assert!(plain.auto_model.is_empty());
            assert_eq!(plain.auto_timeout_ms, 1000);
            let routed = runtime_opts(
                &[
                    sub,
                    &[
                        "--auto-model",
                        "qwen3-4b=Short requests, simple facts",
                        "--auto-model",
                        "qwen3-8b",
                        "--auto-timeout-ms",
                        "250",
                    ],
                ]
                .concat(),
            );
            assert_eq!(
                routed.auto_model,
                ["qwen3-4b=Short requests, simple facts", "qwen3-8b"]
            );
            assert_eq!(routed.auto_timeout_ms, 250);
            for refused in ["9", "60001", "-1", "soon"] {
                let parsed = Cli::try_parse_from([sub, &["--auto-timeout-ms", refused]].concat());
                assert!(
                    parsed.is_err(),
                    "--auto-timeout-ms {refused} must be refused"
                );
            }
        }
    }

    /// `--default-model` is on both commands, and unset unless given.
    #[test]
    fn default_model_is_a_shared_flag_unset_by_default() {
        for sub in [&["eullm", "run", "m.gguf"][..], &["eullm", "serve"][..]] {
            assert_eq!(runtime_opts(sub).default_model, None);
            let named = runtime_opts(&[sub, &["--default-model", "qwen3-8b"]].concat());
            assert_eq!(named.default_model.as_deref(), Some("qwen3-8b"));
        }
    }

    /// `--gpu-layers` unset must reach the engine as the old default, so
    /// disabling sizing changes what decides the split, not the split.
    #[test]
    fn unset_gpu_layers_still_means_all() {
        let o = runtime_opts(&["eullm", "run", "m.gguf"]);
        assert_eq!(o.gpu_layers.unwrap_or(-1), -1);
    }

    #[test]
    fn run_and_serve_share_every_runtime_flag() {
        // One assertion covering all twenty shared defaults at once. Since
        // both subcommands flatten the same struct this can no longer fail by
        // drift — which is the point of H3-H — but it fails loudly if someone
        // pulls a flag back out into one variant, and it is the shortest
        // statement of the property the mandatory parity rule in `CLAUDE.md`
        // is trying to express.
        assert_eq!(
            runtime_opts(&["eullm", "run", "some-model"]),
            runtime_opts(&["eullm", "serve"]),
            "run and serve must agree on every shared runtime flag"
        );
    }

    /// Where a daemon's output lands (#354). The old default derived the log
    /// path from the PID file, so it went to `/tmp` — small on many systems,
    /// and cleared on reboot or under space pressure, which is exactly when
    /// the log is the only record of what the daemon was doing.
    #[test]
    fn the_daemon_log_defaults_under_the_eullm_home() {
        assert_eq!(
            resolve_daemon_log_path(None, None, Some("/home/u")),
            PathBuf::from("/home/u/.eullm/logs/eullm.log")
        );
    }

    /// An explicit `--logfile` beats everything, including a `--pidfile`
    /// pointing somewhere else.
    #[test]
    fn an_explicit_logfile_wins() {
        assert_eq!(
            resolve_daemon_log_path(
                Some("/var/log/eullm.log"),
                Some("/run/x.pid"),
                Some("/home/u")
            ),
            PathBuf::from("/var/log/eullm.log")
        );
    }

    /// The pre-0.6.81 convention, kept for anyone who already redirects the
    /// PID file: the log stays next to it. Only the extension is replaced —
    /// `.pid` occurring earlier in the path is left alone.
    #[test]
    fn a_custom_pidfile_still_carries_the_log_with_it() {
        assert_eq!(
            resolve_daemon_log_path(None, Some("/var/run/eullm/eullm.pid"), Some("/home/u")),
            PathBuf::from("/var/run/eullm/eullm.log")
        );
        assert_eq!(
            resolve_daemon_log_path(None, Some("/srv/a.pid.d/server"), None),
            PathBuf::from("/srv/a.pid.d/server.log")
        );
    }

    /// A service account with no home directory still gets a daemon: the log
    /// falls back to the temp directory rather than the start failing.
    #[test]
    fn no_home_falls_back_to_the_temp_directory() {
        assert_eq!(
            resolve_daemon_log_path(None, None, None),
            std::env::temp_dir().join("eullm.log")
        );
        // An empty HOME is the same as no HOME, not a path relative to `/`.
        assert_eq!(
            resolve_daemon_log_path(None, None, Some("  ")),
            std::env::temp_dir().join("eullm.log")
        );
    }

    /// Both spellings of a flag value, since the `--daemon` branch reads argv
    /// itself — clap has not run at that point and cannot.
    #[test]
    fn raw_argv_reads_both_flag_spellings() {
        let argv: Vec<String> = [
            "eullm",
            "serve",
            "--logfile",
            "/a/b.log",
            "--pidfile=/c/d.pid",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(arg_value(&argv, "--logfile"), Some("/a/b.log"));
        assert_eq!(arg_value(&argv, "--pidfile"), Some("/c/d.pid"));
        assert_eq!(arg_value(&argv, "--ctx-size"), None);
    }

    /// `--logfile` is a shared runtime flag, so it exists on both commands.
    #[test]
    fn logfile_is_available_to_run_and_serve() {
        assert_eq!(runtime_opts(&["eullm", "run", "m.gguf"]).logfile, None);
        assert_eq!(
            runtime_opts(&["eullm", "serve", "--logfile", "/var/log/eullm.log"]).logfile,
            Some("/var/log/eullm.log".to_string())
        );
        assert_eq!(
            runtime_opts(&["eullm", "run", "m.gguf", "--logfile", "/var/log/eullm.log"]).logfile,
            Some("/var/log/eullm.log".to_string())
        );
    }

    #[test]
    fn a_shared_flag_parses_the_same_on_both_commands() {
        // Defaults agreeing is not the same as the flags existing on both.
        // `--cache-type-k`, `--cache-type-v` and `--gpu-layers` were once
        // accepted by `run` and rejected by `serve`, so a `serve` deployment
        // had no way to override them at all.
        let flags = ["--gpu-layers", "20", "--ctx-size", "8192", "--cpu-moe"];
        let mut run_argv = vec!["eullm", "run", "some-model"];
        run_argv.extend_from_slice(&flags);
        let mut serve_argv = vec!["eullm", "serve"];
        serve_argv.extend_from_slice(&flags);
        assert_eq!(runtime_opts(&run_argv), runtime_opts(&serve_argv));
    }

    #[test]
    fn run_and_serve_default_to_the_same_kv_cache_types() {
        // Until v0.6.36 `serve` defaulted to q8_0 keys and q4_0 values while
        // `run` defaulted to f16/f16. The same model therefore produced
        // different output quality depending on which command started it, with
        // nothing in the output saying so — and a four-bit value cache is
        // aggressive enough for Qwen3 that external testing saw degraded
        // generations from it (issue #140).
        //
        // Quantizing the KV cache stays a supported and genuinely useful trade
        // at long context. It just has to be the operator's choice rather than
        // a side effect of the command name.
        let run = kv_defaults(&["eullm", "run", "some-model"]);
        let serve = kv_defaults(&["eullm", "serve"]);
        assert_eq!(
            run, serve,
            "run and serve must agree on the default KV cache types"
        );
        assert_eq!(run, ("f16".to_string(), "f16".to_string()));
    }

    #[test]
    fn an_explicit_kv_cache_type_still_overrides_the_default() {
        // The point of the change above is the *default*, not the capability.
        let serve = kv_defaults(&[
            "eullm",
            "serve",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q4_0",
        ]);
        assert_eq!(serve, ("q8_0".to_string(), "q4_0".to_string()));
    }

    #[test]
    fn run_and_serve_agree_on_context_size_too() {
        // Same class of divergence, checked while we are here: a default that
        // differs between the two commands is invisible to whoever hits it.
        let run = runtime_opts(&["eullm", "run", "some-model"]).ctx_size;
        let serve = runtime_opts(&["eullm", "serve"]).ctx_size;
        assert_eq!(
            run, serve,
            "run and serve must agree on the default context"
        );
    }
}

/// The help against the parser, the code and the documentation: a help that
/// names an option that does not exist, or leaves out a setting the code
/// reads, is how `eullm --help` came to list the commands and nothing else
/// while the README described options no command had.
#[cfg(test)]
mod help_tests {
    use super::*;
    use clap::CommandFactory;
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    /// Every long option of every command, visible aliases included.
    fn every_long_option() -> BTreeSet<String> {
        let mut cli = Cli::command();
        cli.build();
        let mut options = BTreeSet::new();
        for cmd in std::iter::once(&cli).chain(cli.get_subcommands()) {
            for arg in cmd.get_arguments() {
                options.extend(arg.get_long().map(|l| format!("--{l}")));
                for alias in arg.get_visible_aliases().unwrap_or_default() {
                    options.insert(format!("--{alias}"));
                }
            }
        }
        options
    }

    /// The `--option` words of a text, as written: two dashes at the start
    /// of a word, then lowercase letters, digits and dashes.
    fn options_named_in(text: &str) -> Vec<String> {
        let b = text.as_bytes();
        let mut found = Vec::new();
        let mut i = 0;
        while let Some(at) = text[i..].find("--") {
            let start = i + at;
            let mut end = start + 2;
            while end < b.len()
                && (b[end].is_ascii_lowercase() || b[end].is_ascii_digit() || b[end] == b'-')
            {
                end += 1;
            }
            let starts_a_word =
                start == 0 || !(b[start - 1].is_ascii_alphanumeric() || b[start - 1] == b'-');
            let word = text[start..end].trim_end_matches('-');
            if starts_a_word && word.len() > 2 && b[start + 2].is_ascii_lowercase() {
                found.push(word.to_string());
            }
            i = end.max(start + 2);
        }
        found
    }

    /// The names of the settings `settings_help!` lists.
    fn settings_in_the_help() -> BTreeSet<String> {
        settings_help!()
            .lines()
            .filter_map(|line| line.trim_start().split(['=', ' ']).next())
            .filter(|w| w.len() > 3 && w.chars().all(|c| c.is_ascii_uppercase() || c == '_'))
            .map(str::to_string)
            .collect()
    }

    /// The engine's own source files.
    fn source_files() -> Vec<PathBuf> {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        walk(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        files
    }

    #[test]
    fn every_option_the_help_names_exists() {
        let options = every_long_option();
        for (what, text) in [
            ("eullm --help", TOP_AFTER_HELP),
            ("eullm run --help", RUN_AFTER_HELP),
            ("eullm serve --help", SERVE_AFTER_HELP),
            ("eullm pull --help", PULL_AFTER_HELP),
        ] {
            for option in options_named_in(text) {
                assert!(
                    options.contains(&option),
                    "{what} names {option}, which no command has"
                );
            }
        }
    }

    /// The complaint this help answers: `eullm --help` listed the commands
    /// and nothing about starting one.
    #[test]
    fn the_top_help_shows_how_to_start_and_the_options_used_most() {
        let named: BTreeSet<String> = options_named_in(TOP_AFTER_HELP).into_iter().collect();
        for option in [
            "--ctx-size",
            "--batch-size",
            "--threads",
            "--port",
            "--ui-port",
            "--no-ui",
            "--cli",
            "--gpu-layers",
            "--cache-type-k",
            "--moe-cache",
            "--mtp",
            "--web",
            "--keep-alive",
            "--max-loaded-models",
            "--daemon",
        ] {
            assert!(named.contains(option), "eullm --help leaves out {option}");
        }
        for start in [
            "eullm run qwen3-8b",
            "eullm run hf.co/",
            "eullm run ./model.gguf",
            "eullm serve",
        ] {
            assert!(
                TOP_AFTER_HELP.contains(start),
                "eullm --help leaves out `{start}`"
            );
        }
        assert!(TOP_AFTER_HELP.contains("EULLM_ALLOWED_IPS"));
    }

    /// Every `EULLM_*` setting the code reads at run time is in the help.
    /// Variables only `--ignored` tests read are not settings, and are left
    /// out by name.
    #[test]
    fn every_setting_the_code_reads_is_in_the_help() {
        const TEST_ONLY: [&str; 2] = ["EULLM_JEV_REFERENCE", "EULLM_JEV_TOLERANCE"];
        const READERS: [&str; 5] = [
            "var(",
            "var_with_source(",
            "flag(",
            "env_i32(",
            "env_file_var(",
        ];
        let help = settings_in_the_help();
        let mut read = BTreeSet::new();
        for file in source_files() {
            if file.to_string_lossy().ends_with("tests.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&file).unwrap();
            for (at, _) in text.match_indices("\"EULLM_") {
                let name: String = text[at + 1..]
                    .chars()
                    .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                    .collect();
                let before = &text[at.saturating_sub(60)..at];
                let is_read = READERS.iter().any(|r| before.contains(r));
                if is_read && !name.contains("_TEST_") && !TEST_ONLY.contains(&name.as_str()) {
                    read.insert(name);
                }
            }
        }
        assert!(
            read.contains("EULLM_ALLOWED_IPS"),
            "the scan found nothing: {read:?}"
        );
        let missing: Vec<_> = read.difference(&help).collect();
        assert!(
            missing.is_empty(),
            "read by the code but not in the help: {missing:?}"
        );
    }

    /// And every setting the help lists is one the code reads.
    #[test]
    fn every_setting_the_help_names_is_read() {
        let sources: Vec<String> = source_files()
            .iter()
            .map(|f| std::fs::read_to_string(f).unwrap())
            .collect();
        let help = settings_in_the_help();
        assert!(
            help.len() > 10,
            "the help's settings were not found: {help:?}"
        );
        for name in help {
            let quoted = format!("\"{name}\"");
            assert!(
                sources.iter().any(|s| s.contains(&quoted)),
                "the help lists {name}, which the code never reads"
            );
        }
    }

    /// The option tables of the quick start and the engine reference name
    /// options that exist.
    #[test]
    fn every_option_in_the_documentation_tables_exists() {
        let options = every_long_option();
        let docs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs");
        for doc in ["quickstart.md", "engine.md"] {
            let text = std::fs::read_to_string(docs.join(doc)).unwrap();
            for row in text.lines().filter(|l| l.starts_with("| `-")) {
                let first_cell = row.split('|').nth(1).unwrap_or_default();
                for option in options_named_in(first_cell) {
                    assert!(
                        options.contains(&option),
                        "docs/{doc} lists {option}: {row}"
                    );
                }
            }
        }
    }

    #[test]
    fn options_named_in_reads_words_only() {
        assert_eq!(
            options_named_in("-c, --ctx-size <N>  split among --batch-size; eullm run --help"),
            ["--ctx-size", "--batch-size", "--help"]
        );
        assert!(options_named_in("a -- b, x--y, ---z, --A").is_empty());
    }
}
