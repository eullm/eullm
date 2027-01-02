//! `--mtp`: which head a load drafts with, and how many tokens at a time.
//!
//! `--mtp auto`, the default, drafts where it is known to pay and leaves the
//! rest as it was. The head is the one in the model's own GGUF, or a file
//! published beside it (unsloth's `mtp-*.gguf`): found next to the weights or
//! in the store, and downloaded once where it is missing, by `eullm pull` and
//! by `eullm run`, which may be starting a file this program never pulled.
//! Never at the cost of the model: a head for which the model would give up a
//! layer, or much of its expert cache, is left out. How many tokens each step
//! drafts is then measured while writing (`inference::draft_pace`).
//!
//! A server swapping models uses the heads it finds and downloads none: a
//! request is waiting, and nobody asked it to go and fetch gigabytes.

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use crate::fit::{GgufInfo, MoeLayout, OffloadBasis, OffloadPlan};
use crate::vram_claims::MtpHead;

/// The architectures `--mtp auto` drafts for: those whose head was measured
/// to pay (`docs/engine-guide.md`). `--mtp N` drafts for any other.
const AUTO_ARCHITECTURES: [&str; 3] = ["qwen35", "qwen35moe", "qwen4exp"];

/// The most drafts `--mtp N` takes.
pub const MAX_DRAFTS: u32 = 8;

/// The most of an expert cache's room a head in a file of its own may take.
/// Every step reads the cache, and what the head takes from it slows them
/// all, which the measure while writing cannot see. Qwen3.8-Flash-Next
/// IQ2_XS on a 16 GB card is over it with its smallest head (2.8 GB, a cache
/// of 7.7 GiB down to 5.2), and there the cache looks worth more: 74 tokens/s
/// with all of it, 61 to 66 in an earlier build with a head beside 5.5 GiB
/// (`docs/engine-guide.md`). Not the same build, so a caution, not an optimum.
const FILE_MAX_SHARE: f64 = 1.0 / 3.0;

/// Below this much VRAM in all, a head to download is the smallest worth
/// having: its publisher gives Q4_K_M two drafts in a hundred fewer than
/// Q8_0, and on a 16 GB card the 1.4 GB between them hold experts or context.
const SMALL_CARD_BYTES: u64 = 20 << 30;

/// How long "nobody publishes a head for this file" is believed.
const NO_HEAD_FOR: Duration = Duration::from_secs(30 * 24 * 3600);

/// `--mtp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MtpAsk {
    /// Draft where it pays, as many tokens as pay.
    #[default]
    Auto,
    /// This many at every step; 0 for none.
    Fixed(u32),
}

impl FromStr for MtpAsk {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Fixed(0)),
            n => match n.parse() {
                Ok(n) if n <= MAX_DRAFTS => Ok(Self::Fixed(n)),
                _ => Err(format!(
                    "give auto, off, or a number from 0 to {MAX_DRAFTS}"
                )),
            },
        }
    }
}

impl std::fmt::Display for MtpAsk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Fixed(n) => write!(f, "{n}"),
        }
    }
}

impl MtpAsk {
    /// Whether this load was told to draft: a projector found for the model
    /// then gives way (`models::store::choose_projector`).
    pub fn insists(self, batch_size: usize) -> bool {
        matches!(self, Self::Fixed(n) if n > 0) && batch_size == 1
    }
}

/// What one load drafts with.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Drafting {
    /// The most tokens a step drafts; 0 for no drafts.
    pub max: u32,
    /// How many each step drafts is measured, up to `max`.
    pub auto: bool,
    /// The head's own file; `None` for the one in the model's GGUF.
    pub file: Option<PathBuf>,
}

impl Drafting {
    /// Told to draft (`--mtp N`) without a word on where the head is: when
    /// the model's GGUF has none, it is in a file to find.
    fn needs_a_file(&self, info: &GgufInfo, layout: &MoeLayout) -> bool {
        self.max > 0 && self.file.is_none() && !built_in(info, layout)
    }

    /// The head this load makes room for.
    pub fn head(&self, batch_size: usize) -> MtpHead<'_> {
        MtpHead::of(self.max, self.file.as_deref(), batch_size)
    }

    fn auto(file: Option<PathBuf>) -> Self {
        use crate::inference::draft_pace::{AUTO_MAX_BLOCK_DRAFTS, AUTO_MAX_DRAFTS};
        let drafts_a_block = file
            .as_deref()
            .and_then(crate::fit::read_gguf_info)
            .is_some_and(|info| info.architecture.as_deref() == Some("dflash"));
        Self {
            max: if drafts_a_block {
                AUTO_MAX_BLOCK_DRAFTS
            } else {
                AUTO_MAX_DRAFTS
            },
            auto: true,
            file,
        }
    }
}

/// What the flags settle on their own: `None` when `auto` has to look at the
/// model. A head named with `--mtp-model` is used as asked.
pub fn asked(ask: MtpAsk, file: Option<&Path>) -> Option<Drafting> {
    match (ask, file) {
        (MtpAsk::Fixed(max), file) => Some(Drafting {
            max,
            auto: false,
            file: file.map(Path::to_path_buf),
        }),
        (MtpAsk::Auto, Some(file)) => Some(Drafting::auto(Some(file.to_path_buf()))),
        (MtpAsk::Auto, None) => None,
    }
}

/// Whether `auto` considers this load at all: one request at a time, sized
/// against a GPU, an architecture whose head was measured.
pub fn auto_applies(
    info: Option<&GgufInfo>,
    batch_size: usize,
    fit: bool,
    gpu_layers: i32,
) -> bool {
    batch_size == 1
        && fit
        && gpu_layers != 0
        && crate::fit::vram_bytes().is_some()
        && known_architecture(info)
}

fn known_architecture(info: Option<&GgufInfo>) -> bool {
    info.and_then(|i| i.architecture.as_deref())
        .is_some_and(|arch| AUTO_ARCHITECTURES.contains(&arch))
}

/// Whether the model's own GGUF carries its head: the layers it declares, and
/// their tensors, which some conversions leave out.
fn built_in(info: &GgufInfo, layout: &MoeLayout) -> bool {
    info.nextn_layers
        .is_some_and(|n| n > 0 && n < info.n_layers)
        && layout.has_mtp_head
}

/// The heads on this machine for a model `auto` considers, the one to try
/// first at the front.
pub fn local(gguf: &Path, info: &GgufInfo, layout: &MoeLayout, store: &Path) -> Vec<Drafting> {
    if built_in(info, layout) {
        return vec![Drafting::auto(None)];
    }
    heads_on_disk(gguf, info, store, small_card())
        .into_iter()
        .map(|file| Drafting::auto(Some(file)))
        .collect()
}

/// `--mtp N` for a model with no head in its GGUF: the best of the files on
/// this machine, whatever room it takes, which is what N asks for. `Err` with
/// the same drafting when there is none.
pub fn with_local_file(
    drafting: Drafting,
    gguf: &Path,
    info: &GgufInfo,
    layout: &MoeLayout,
    store: &Path,
) -> Result<Drafting, Drafting> {
    if !drafting.needs_a_file(info, layout) {
        return Ok(drafting);
    }
    match heads_on_disk(gguf, info, store, small_card())
        .into_iter()
        .next()
    {
        Some(file) => Ok(Drafting {
            file: Some(file),
            ..drafting
        }),
        None => Err(drafting),
    }
}

/// Whether the head fits beside the model, from the plan of the load
/// `without` it and `with` it. `Err` says what the model would lose.
pub fn room_for(
    without: &OffloadPlan,
    with: &OffloadPlan,
    file_bytes: Option<u64>,
) -> Result<(), &'static str> {
    if without.gpu_layers == 0 {
        return Err("the model is computed by the CPU, where drafts cost what they save");
    }
    if with.gpu_layers != without.gpu_layers || with.mmproj != without.mmproj {
        return Err("the GPU has no room for it beside the model");
    }
    match (&without.basis, &with.basis) {
        (OffloadBasis::MoeCache { bytes, .. }, OffloadBasis::MoeCache { .. }) => {
            if file_bytes.unwrap_or(0) as f64 > *bytes as f64 * FILE_MAX_SHARE {
                Err("it would take too much of the expert cache")
            } else {
                Ok(())
            }
        }
        (OffloadBasis::MoeCache { .. }, _) => Err("the expert cache would have no room left"),
        _ if (with.cpu_moe, with.n_cpu_moe) != (without.cpu_moe, without.n_cpu_moe) => {
            Err("it would send more of the model's experts to RAM")
        }
        _ => Ok(()),
    }
}

// ── Head files ──────────────────────────────────────────────────────────

fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Whether a `.gguf` holds a draft head and not a model, by the name every
/// publisher gives them: `mtp-*.gguf`, and `dflash-*.gguf` beside them. They
/// are no model to list, or to pull as one.
pub fn is_head_file(name: &str) -> bool {
    let name = file_name(name).to_ascii_lowercase();
    name.ends_with(".gguf") && (name.starts_with("mtp-") || name.starts_with("dflash-"))
}

/// The model an MTP head file is for, and its quantization, both lowercase:
/// `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` is `qwen3.8-flash-next`, `q8_0`. `None`
/// for a file this engine cannot draft with: split ones, and those that
/// borrow the model's embeddings (`-shared-`), which llama.cpp loads only
/// with changes it has not taken.
fn head_for(name: &str) -> Option<(String, String)> {
    let lower = file_name(name).to_ascii_lowercase();
    let stem = lower.strip_prefix("mtp-")?.strip_suffix(".gguf")?;
    if crate::registry::parse_shard(&lower).is_some() || stem.contains("-shared") {
        return None;
    }
    let (model, quant) = split_quant(stem);
    (!model.is_empty()).then(|| (model.to_string(), quant.to_string()))
}

/// A file's stem without its quantization, and the quantization:
/// `Qwen3.8-Flash-Next-UD-IQ2_XS` is `Qwen3.8-Flash-Next` and `IQ2_XS`.
fn split_quant(stem: &str) -> (&str, &str) {
    let Some((model, last)) = stem.rsplit_once('-') else {
        return (stem, "");
    };
    let upper = last.to_ascii_uppercase();
    let digit_after = |prefix: &str| {
        upper
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
    };
    let is_quant = ["Q", "IQ", "TQ", "MXFP", "BF", "F"]
        .iter()
        .any(|p| digit_after(p));
    if !is_quant {
        return (stem, "");
    }
    let model = match model.rsplit_once('-') {
        Some((rest, ud)) if ud.eq_ignore_ascii_case("ud") => rest,
        _ => model,
    };
    (model, last)
}

/// The name a model's file gives it, without split and quantization.
fn model_stem(gguf: &Path) -> Option<&str> {
    let name = gguf.file_name()?.to_str()?;
    let stem = match crate::registry::parse_shard(name) {
        Some((stem, _, _)) => stem,
        None => name.get(..name.len().checked_sub(5)?)?,
    };
    Some(split_quant(stem).0)
}

/// Which head to take of several quantizations; lower is better. Q8_0 is the
/// one measured to write fastest; on a small card a smaller one leaves the
/// difference to the model.
fn quant_rank(quant: &str, small_card: bool) -> usize {
    const LARGE: [&str; 6] = ["q8_0", "q6", "q5", "q4_k_m", "q4", "bf16"];
    const SMALL: [&str; 6] = ["q4_k_m", "q4", "q5", "q6", "q8_0", "bf16"];
    let order = if small_card { SMALL } else { LARGE };
    order
        .iter()
        .position(|q| quant.starts_with(q))
        .unwrap_or(order.len())
}

fn small_card() -> bool {
    crate::fit::vram_bytes().is_some_and(|(_, total)| total < SMALL_CARD_BYTES)
}

/// Whether the head in `head` fits a model of `info`: its architecture, its
/// width, and the layers it stands after. `Err` says what does not.
fn check_head(head: &Path, info: &GgufInfo) -> Result<(), String> {
    let of = crate::fit::read_gguf_info(head).ok_or("its header cannot be read")?;
    if of.architecture != info.architecture {
        return Err(format!(
            "it is for {}",
            of.architecture.as_deref().unwrap_or("another architecture")
        ));
    }
    let layers = of.nextn_layers.filter(|&n| n > 0 && n < of.n_layers);
    let Some(layers) = layers else {
        return Err("it declares no MTP layers".to_string());
    };
    let model_layers = info.n_layers
        - info
            .nextn_layers
            .filter(|&n| n < info.n_layers)
            .unwrap_or(0);
    if of.n_embd != info.n_embd || of.n_layers - layers != model_layers {
        return Err("it is for a model of another size".to_string());
    }
    match crate::fit::read_model_moe_layout(head, of.n_layers) {
        Some(layout) if layout.has_mtp_head => Ok(()),
        _ => Err("it holds no MTP head".to_string()),
    }
}

fn heads_dir(store: &Path) -> PathBuf {
    store.join("mtp-heads")
}

fn names_the_model(head: &str, gguf: &Path) -> bool {
    let Some(model) = model_stem(gguf).map(str::to_ascii_lowercase) else {
        return false;
    };
    head_for(head).is_some_and(|(of, _)| of == model)
}

/// The heads for `gguf` already on this machine, by name and by header, best
/// first: beside the weights as repositories lay them out (the same folder,
/// its `MTP/`, and the folder above, where each quantization has its own),
/// and those the store downloaded.
fn heads_on_disk(gguf: &Path, info: &GgufInfo, store: &Path, small_card: bool) -> Vec<PathBuf> {
    let Some(dir) = gguf.parent() else {
        return Vec::new();
    };
    let mut dirs = vec![dir.to_path_buf(), dir.join("MTP")];
    if let Some(above) = dir.parent() {
        dirs.extend([above.join("MTP"), above.to_path_buf()]);
    }
    if let Ok(repos) = std::fs::read_dir(heads_dir(store)) {
        dirs.extend(repos.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
    }
    let mut heads: Vec<(usize, usize, PathBuf)> = Vec::new();
    for (place, dir) in dirs.iter().enumerate() {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str().filter(|n| names_the_model(n, gguf)) else {
                continue;
            };
            let quant = head_for(name).map(|(_, q)| q).unwrap_or_default();
            heads.push((quant_rank(&quant, small_card), place, entry.path()));
        }
    }
    heads.sort();
    heads.dedup_by(|a, b| a.0 == b.0 && a.2.file_name() == b.2.file_name());
    heads
        .into_iter()
        .map(|(_, _, path)| path)
        .filter(|path| match check_head(path, info) {
            Ok(()) => true,
            Err(why) => {
                tracing::debug!("MTP: {} is not this model's head: {why}", path.display());
                false
            }
        })
        .collect()
}

/// The heads the store downloaded for the model of this file, for `eullm rm`
/// to name: other quantizations of the model use them too.
pub fn heads_in_store(gguf: &Path, store: &Path) -> Vec<PathBuf> {
    let Ok(repos) = std::fs::read_dir(heads_dir(store)) else {
        return Vec::new();
    };
    repos
        .flatten()
        .filter_map(|repo| std::fs::read_dir(repo.path()).ok())
        .flat_map(|files| files.flatten())
        .filter(|f| {
            f.file_name()
                .to_str()
                .is_some_and(|n| names_the_model(n, gguf))
        })
        .map(|f| f.path())
        .collect()
}

// ── Where a missing head is published ───────────────────────────────────

fn is_repo_part(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 96
        && !s.starts_with(['.', '-'])
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// The repositories a file on disk may come from, likeliest first: the one
/// its download recorded, the ones its folders name, and the one its header
/// and its name add up to.
///
/// A folder is read as a repository only where a downloader's layout says it
/// is one (`models--owner--repo`, `models/owner/repo`, a commit below it) or
/// where its owner is who quantized the file. Any other pair of folder names
/// is the user's own business and is not sent to anybody.
fn repo_candidates(gguf: &Path, recorded: Option<&str>, org: Option<&str>) -> Vec<String> {
    if let Some(repo) = recorded {
        return vec![repo.to_string()];
    }
    let mut found: Vec<String> = Vec::new();
    let mut add = |owner: &str, repo: &str| {
        let name = format!("{owner}/{repo}");
        if is_repo_part(owner)
            && is_repo_part(repo)
            && !found.iter().any(|f| f.eq_ignore_ascii_case(&name))
        {
            found.push(name);
        }
    };
    let folders: Vec<&str> = gguf
        .ancestors()
        .skip(1)
        .take(6)
        .map(|p| p.file_name().and_then(|n| n.to_str()).unwrap_or(""))
        .collect();
    let is_commit = |s: &str| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit());
    for (i, folder) in folders.iter().enumerate() {
        if let Some((owner, repo)) = folder
            .strip_prefix("models--")
            .and_then(|rest| rest.split_once("--"))
        {
            add(owner, repo);
        }
        let Some(owner) = folders.get(i + 1) else {
            continue;
        };
        let below_is_commit = i > 0 && is_commit(folders[i - 1]);
        let in_models = folders
            .get(i + 2)
            .is_some_and(|f| f.eq_ignore_ascii_case("models"));
        let by_its_maker = org.is_some_and(|org| org.eq_ignore_ascii_case(owner));
        if folder.to_ascii_lowercase().contains("gguf")
            && (below_is_commit || in_models || by_its_maker)
        {
            add(owner, folder);
        }
    }
    if let (Some(org), Some(stem)) = (org, model_stem(gguf)) {
        add(org, &format!("{stem}-GGUF"));
    }
    found
}

/// Who published the file, from the address its header carries
/// (`general.repo_url`, `https://huggingface.co/unsloth`).
fn publisher(gguf: &Path) -> Option<String> {
    let url = crate::models::library::gguf_string(gguf, "general.repo_url")
        .ok()
        .flatten()?;
    let org = url
        .strip_prefix("https://huggingface.co/")?
        .trim_end_matches('/')
        .split('/')
        .next()?;
    is_repo_part(org).then(|| org.to_string())
}

/// The head to download of those a repository lists, with its size.
fn choose_head(files: &[(String, u64)], gguf: &Path, small_card: bool) -> Option<(String, u64)> {
    files
        .iter()
        .filter(|(path, _)| names_the_model(path, gguf))
        .min_by_key(|(path, size)| {
            let quant = head_for(path).map(|(_, q)| q).unwrap_or_default();
            // A copy at the root and one under `MTP/` are the same file.
            (quant_rank(&quant, small_card), *size, path.len())
        })
        .cloned()
}

/// The note that nobody publishes a head for a file, so that the Hub is not
/// asked again at every launch.
struct NoHeadNote(PathBuf);

impl NoHeadNote {
    fn of(gguf: &Path, store: &Path) -> Option<Self> {
        let name = gguf.file_name()?.to_str()?;
        Some(Self(heads_dir(store).join(format!("{name}.none"))))
    }

    fn holds(&self) -> bool {
        std::fs::metadata(&self.0)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|at| at.elapsed().ok())
            .is_some_and(|age| age < NO_HEAD_FOR)
    }

    fn write(&self) {
        if let Some(dir) = self.0.parent() {
            let _ = crate::models::store::create_model_dir(dir);
        }
        if let Err(e) = std::fs::write(&self.0, "") {
            tracing::debug!("MTP: could not write {}: {e}", self.0.display());
        }
    }
}

/// A head that is published and not on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Published {
    pub repo: String,
    pub path: String,
    pub bytes: u64,
}

impl Published {
    pub fn file_name(&self) -> &str {
        file_name(&self.path)
    }
}

/// Look for a published head for `gguf`, a model with none on this machine.
/// `recorded` is the repository its download recorded. `Ok(None)` when there
/// is none; `Err` when the Hub could not be asked.
pub async fn published(
    gguf: &Path,
    info: &GgufInfo,
    layout: &MoeLayout,
    recorded: Option<&str>,
    store: &Path,
) -> Result<Option<Published>, String> {
    if built_in(info, layout) {
        return Ok(None);
    }
    let note = NoHeadNote::of(gguf, store);
    if note.as_ref().is_some_and(NoHeadNote::holds) {
        return Ok(None);
    }
    let weights = gguf.file_name().and_then(|n| n.to_str()).unwrap_or("");
    for repo in repo_candidates(gguf, recorded, publisher(gguf).as_deref()) {
        let Some(files) = crate::registry::hf_gguf_files(&repo)
            .await
            .map_err(|e| e.to_string())?
        else {
            continue;
        };
        // A repository worked out from names is this file's only if it has it.
        if recorded.is_none() && !files.iter().any(|(path, _)| file_name(path) == weights) {
            continue;
        }
        if let Some((path, bytes)) = choose_head(&files, gguf, small_card()) {
            return Ok(Some(Published { repo, path, bytes }));
        }
    }
    if let Some(note) = note {
        note.write();
    }
    Ok(None)
}

/// Whether `--mtp auto` would use a head of `bytes` on this machine's GPUs
/// with nothing else on them and the default settings: what `eullm pull`,
/// which sizes no load, goes by.
fn of_use_here(gguf: &Path, info: &GgufInfo, layout: &MoeLayout, bytes: u64) -> bool {
    use crate::fit;
    let Some((_, vram)) = fit::vram_bytes() else {
        return false;
    };
    // The KV cache's default type, f16.
    let (ctx, kv) = (fit::AUTO_CTX_FLOOR, 2.0);
    let head = fit::mtp_file_reserve_bytes(
        bytes,
        Some(info),
        ctx,
        kv,
        kv,
        crate::inference::DEFAULT_N_UBATCH,
    );
    let plan = |reserve: u64| {
        fit::plan_offload(
            Some((vram, vram)),
            Some(info),
            Some(layout),
            fit::model_file_bytes(gguf),
            ctx,
            kv,
            kv,
            reserve,
            0,
            fit::OffloadFlags {
                gpu_layers: -1,
                cpu_moe: false,
                n_cpu_moe: 0,
                mmproj_offload: None,
                moe_cache: fit::moe_cache_support()
                    .is_ok()
                    .then_some(fit::MoeCache::Auto),
                auto_n_ubatch: true,
                moe_prefetch: fit::MoePrefetch {
                    slots: 0,
                    no_mmap: false,
                    keep_mapped: false,
                    ram: fit::Ram::default(),
                },
                vram_reserve: fit::vram_reserve_bytes(fit::DEFAULT_VRAM_RESERVE_MIB),
                drafts_with_own_head: false,
            },
        )
    };
    room_for(&plan(0), &plan(head), Some(bytes)).is_ok()
}

/// [`published`] for `eullm pull`: nothing without a GPU, or for a head
/// [`of_use_here`] leaves out.
pub async fn published_for_pull(
    gguf: &Path,
    recorded: Option<&str>,
    store: &Path,
) -> Option<(Published, GgufInfo)> {
    let info = crate::fit::read_gguf_info(gguf)?;
    let layout = crate::fit::read_model_moe_layout(gguf, info.n_layers)?;
    if !known_architecture(Some(&info)) || !local(gguf, &info, &layout, store).is_empty() {
        return None;
    }
    // `eullm pull` has not started llama.cpp; a server has.
    let _backend = match crate::fit::vram_bytes() {
        Some(_) => None,
        None => crate::inference::init_shared_backend().ok(),
    };
    crate::fit::vram_bytes()?;
    let head = published(gguf, &info, &layout, recorded, store)
        .await
        .ok()??;
    of_use_here(gguf, &info, &layout, head.bytes).then_some((head, info))
}

/// Download `head` into the store, where every quantization of its model
/// finds it, and check that it is this model's.
pub async fn download(
    head: &Published,
    info: &GgufInfo,
    store: &Path,
    progress: Option<crate::registry::ProgressCallback>,
) -> Result<PathBuf, String> {
    let dest = heads_dir(store)
        .join(head.repo.replace('/', "--"))
        .join(head.file_name());
    crate::registry::download_from_huggingface(&head.repo, &head.path, &dest, None, progress)
        .await
        .map_err(|e| e.to_string())?;
    check_head(&dest, info).map_err(|why| {
        // Ours, just written, and no use to any load.
        let _ = std::fs::remove_file(&dest);
        format!("{} is not this model's head: {why}", head.file_name())
    })?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::MmprojPlacement;

    const FLASH: &str = "/m/unsloth/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-UD-IQ2_XS.gguf";

    #[test]
    fn the_flag_takes_auto_off_and_numbers() {
        assert_eq!("auto".parse(), Ok(MtpAsk::Auto));
        assert_eq!("off".parse(), Ok(MtpAsk::Fixed(0)));
        assert_eq!("0".parse(), Ok(MtpAsk::Fixed(0)));
        assert_eq!("8".parse(), Ok(MtpAsk::Fixed(8)));
        for refused in ["9", "-1", "", "yes"] {
            assert!(refused.parse::<MtpAsk>().is_err(), "{refused}");
        }
        assert_eq!(MtpAsk::default().to_string(), "auto");
    }

    /// The user's own choice wins, and only `auto` alone looks at the model.
    #[test]
    fn flags_that_decide_are_taken_as_given() {
        let head = Path::new("head.gguf");
        assert_eq!(asked(MtpAsk::Auto, None), None);
        assert_eq!(asked(MtpAsk::Fixed(0), None), Some(Drafting::default()));
        let fixed = asked(MtpAsk::Fixed(2), Some(head)).unwrap();
        assert_eq!((fixed.max, fixed.auto), (2, false));
        assert_eq!(fixed.head(1), MtpHead::File(head));
        let auto = asked(MtpAsk::Auto, Some(head)).unwrap();
        assert_eq!((auto.max, auto.auto), (3, true));
        assert!(MtpAsk::Fixed(1).insists(1));
        assert!(!MtpAsk::Fixed(1).insists(4) && !MtpAsk::Auto.insists(1));
    }

    #[test]
    fn head_files_are_told_from_models() {
        for head in [
            "MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
            "mtp-Qwen3.8-27B-Q4_0.gguf",
            "MTP/dflash-Qwen3.8-Flash-Next-Q8_0.gguf",
        ] {
            assert!(is_head_file(head), "{head}");
        }
        for model in [
            "Qwen3.5-9B-MTP-Q4_K_M.gguf",
            "MTP/model.gguf",
            "mtp-notes.txt",
        ] {
            assert!(!is_head_file(model), "{model}");
        }
        let of = |n: &str| head_for(n);
        assert_eq!(
            of("MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf"),
            Some(("qwen3.8-flash-next".to_string(), "q8_0".to_string()))
        );
        assert_eq!(of("mtp-Qwen3.8-27B-BF16.gguf").unwrap().1, "bf16");
        assert_eq!(of("MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"), None);
        assert_eq!(of("MTP/dflash-Qwen3.8-Flash-Next-Q8_0.gguf"), None);
        assert_eq!(of("mtp-X-Q8_0-00001-of-00002.gguf"), None);
    }

    #[test]
    fn a_file_names_its_model_without_split_and_quantization() {
        let stem = |n: &str| model_stem(Path::new(n)).unwrap().to_string();
        assert_eq!(stem(FLASH), "Qwen3.8-Flash-Next");
        assert_eq!(stem("Qwen4-35B-A3B-UD-Q4_K_M.gguf"), "Qwen4-35B-A3B");
        assert_eq!(stem("Qwen3.8-27B-Q8_0-00001-of-00002.gguf"), "Qwen3.8-27B");
        assert_eq!(stem("Qwen3.8-27B-BF16.gguf"), "Qwen3.8-27B");
        // Not a quantization: part of the name.
        assert_eq!(stem("Qwen3.8-Flash.gguf"), "Qwen3.8-Flash");
        assert!(names_the_model(
            "mtp-Qwen3.8-Flash-Next-Q8_0.gguf",
            Path::new(FLASH)
        ));
        assert!(!names_the_model(
            "mtp-Qwen3.8-27B-Q8_0.gguf",
            Path::new(FLASH)
        ));
    }

    #[test]
    fn the_repository_comes_from_the_record_the_folders_or_the_header() {
        let of = |path: &str, recorded: Option<&str>, org: Option<&str>| {
            repo_candidates(Path::new(path), recorded, org)
        };
        let repo = "unsloth/Qwen3.8-Flash-Next-GGUF";
        assert_eq!(of("/x/a.gguf", Some(repo), None), [repo]);
        let file = "Qwen3.8-Flash-Next-UD-IQ2_XS.gguf";
        let commit = "0123456789abcdef0123456789abcdef01234567";
        for layout in [
            format!("/disk/{repo}/{commit}/UD-IQ2_XS/{file}"),
            format!("/disk/models/{repo}/{file}"),
            format!("/c/hub/models--unsloth--Qwen3.8-Flash-Next-GGUF/snapshots/{commit}/{file}"),
        ] {
            assert_eq!(of(&layout, None, None), [repo], "{layout}");
        }
        // Moved to a folder of the user's: its header and its name.
        assert_eq!(
            of(&format!("/home/anna/llm/{file}"), None, Some("unsloth")),
            [repo]
        );
    }

    /// Folder names that no downloader wrote never leave the machine.
    #[test]
    fn private_folder_names_are_not_taken_for_a_repository() {
        for path in [
            "/home/anna/my-gguf-files/Qwen3.8-Flash-Next-UD-IQ2_XS.gguf",
            "/home/anna/clients/acme-GGUF/Qwen3.8-Flash-Next-UD-IQ2_XS.gguf",
        ] {
            assert!(
                repo_candidates(Path::new(path), None, None).is_empty(),
                "{path}"
            );
            assert_eq!(
                repo_candidates(Path::new(path), None, Some("unsloth")),
                ["unsloth/Qwen3.8-Flash-Next-GGUF"]
            );
        }
        assert!(!is_repo_part("../x") && !is_repo_part("a b") && !is_repo_part(""));
    }

    #[test]
    fn the_head_to_download_depends_on_the_card() {
        let files: Vec<(String, u64)> = [
            ("Qwen3.8-Flash-Next-UD-IQ2_XS.gguf", 60_000),
            ("MTP/mtp-Qwen3.8-Flash-Next-BF16.gguf", 7_000),
            ("MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", 2_790),
            ("MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 4_140),
            ("MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf", 1_500),
            ("MTP/dflash-Qwen3.8-Flash-Next-Q4_K_M.gguf", 900),
            ("mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 4_140),
        ]
        .map(|(p, s)| (p.to_string(), s))
        .to_vec();
        let gguf = Path::new(FLASH);
        assert_eq!(
            choose_head(&files, gguf, true).unwrap().0,
            "MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"
        );
        assert_eq!(
            choose_head(&files, gguf, false).unwrap().0,
            "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"
        );
        assert_eq!(choose_head(&files[..2], gguf, true).unwrap().1, 7_000);
        assert_eq!(choose_head(&files[..1], gguf, true), None);
    }

    fn plan(gpu_layers: i32, basis: OffloadBasis) -> OffloadPlan {
        OffloadPlan {
            gpu_layers,
            cpu_moe: false,
            n_cpu_moe: 0,
            mmproj: MmprojPlacement::Gpu,
            basis,
            full: true,
            free_vram: Some(16 << 30),
            capped_from: None,
            moe_cache_bytes: 0,
            moe_cache_host_bytes: 0,
            n_ubatch: None,
            moe_prefetch_bytes: 0,
            moe_cache_grow: None,
            kept_bytes: 0,
        }
    }

    /// The model comes first: no layer, projector or expert gives way.
    #[test]
    fn a_head_never_costs_the_model_its_place() {
        use crate::fit::FitDecision;
        let whole = || plan(-1, OffloadBasis::Dense(FitDecision::FitsFully));
        let split = |layers| {
            plan(
                layers,
                OffloadBasis::Dense(FitDecision::Partial {
                    layers,
                    n_layers: 64,
                }),
            )
        };
        assert!(room_for(&whole(), &whole(), None).is_ok());
        assert!(room_for(&whole(), &split(60), None).is_err());
        assert!(room_for(&split(60), &split(58), None).is_err());
        assert!(room_for(&split(0), &split(0), None).is_err());
        let projector_out = OffloadPlan {
            mmproj: MmprojPlacement::Cpu,
            ..whole()
        };
        assert!(room_for(&whole(), &projector_out, None).is_err());
        let experts_out = OffloadPlan {
            n_cpu_moe: 3,
            ..whole()
        };
        assert!(room_for(&whole(), &experts_out, None).is_err());

        let cache = |gib: u64| {
            plan(
                -1,
                OffloadBasis::MoeCache {
                    bytes: gib << 30,
                    asked_bytes: None,
                },
            )
        };
        assert!(room_for(&cache(11), &cache(8), Some(2_790 << 20)).is_ok());
        assert!(room_for(&cache(9), &cache(5), Some(4_140 << 20)).is_err());
        assert!(room_for(&cache(2), &whole(), Some(1 << 20)).is_err());
    }

    /// Against the Hub: the head of a file whose folders say nothing, found
    /// from its header and its name, downloaded, checked, and found again on
    /// disk. The file's header is enough (a sparse file of its size does).
    #[tokio::test]
    #[ignore = "needs the network, and a GGUF with a published head in EULLM_MTP_HEAD_TEST_GGUF"]
    async fn real_hub_head_is_found_downloaded_and_found_again() {
        let gguf = PathBuf::from(std::env::var("EULLM_MTP_HEAD_TEST_GGUF").expect("a GGUF"));
        let store = std::env::temp_dir().join(format!("eullm-heads-{}", uuid::Uuid::new_v4()));
        let info = crate::fit::read_gguf_info(&gguf).expect("header");
        let mut layout = crate::fit::read_model_moe_layout(&gguf, info.n_layers).expect("layout");
        println!("{info:?}\nhead inside: {}", built_in(&info, &layout));
        // As if the conversion had left it out, where it did not.
        layout.has_mtp_head = false;
        assert!(local(&gguf, &info, &layout, &store).is_empty());
        let head = published(&gguf, &info, &layout, None, &store)
            .await
            .expect("the Hub answers")
            .expect("a head");
        println!("{head:?}");
        if std::env::var_os("EULLM_MTP_HEAD_TEST_DOWNLOAD").is_some() {
            let file = download(&head, &info, &store, None)
                .await
                .expect("download");
            let found = local(&gguf, &info, &layout, &store);
            assert_eq!(found[0].file.as_deref(), Some(file.as_path()));
            assert_eq!(heads_in_store(&gguf, &store), [file]);
        }
        let _ = std::fs::remove_dir_all(&store);
    }
}
