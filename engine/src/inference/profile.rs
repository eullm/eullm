//! What the engine learned of this machine, kept between one start and the
//! next: three profiles, apart by what each depends on.
//!
//! - hardware: the devices, their driver, the CPU. What a byte copied to the
//!   GPU takes holds for any model.
//! - model: the weights and the draft model. How far the draft can be trusted
//!   holds on any hardware.
//! - execution: both, and how the model is loaded. The times of its steps.
//!
//! Another key is another profile: nothing measured elsewhere is taken for a
//! measure. Without one of its own, a load starts from the times of the same
//! model loaded another way, in proportion only and replaced by the first
//! steps. A file that cannot be read, or holds what no step could have
//! written, is ignored.
//!
//! Technical data only, on this machine only: times, bytes, counts, and the
//! names of devices and models. Never a prompt, an answer, a token, or the
//! path of a file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Another layout of the files is another version: the old ones are ignored.
const VERSION: u32 = 1;
/// The setting: a folder, or `off`.
pub const DIR_SETTING: &str = "EULLM_PROFILE_DIR";
/// The profiles are written after an answer, no more often than this.
const SAVE_EVERY: Duration = Duration::from_secs(5);
/// What one more step leaves of the ones before it, in [`Steps`].
const DECAY: f64 = 0.998;

/// Tokens in the context up to which the times are kept together; the last
/// band has no end.
pub const BANDS: [u32; 3] = [4096, 16384, 65536];

/// The band of `used` tokens in the context.
pub fn band(used: u32) -> usize {
    BANDS.iter().take_while(|&&end| used > end).count()
}

/// Some decayed sum and the decayed weight that made it.
pub type Mean = (f64, f64);

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Device {
    pub name: String,
    pub description: String,
    pub memory_mib: u64,
}

/// What tells a machine from another.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Machine {
    pub devices: Vec<Device>,
    pub driver: String,
    pub cpu: String,
    pub cores: usize,
    pub ram_gib: u64,
    pub system: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Hardware {
    pub version: u32,
    pub machine: Machine,
    /// Bytes a second the threads read from RAM, timed once.
    pub ram_bandwidth: Option<f64>,
    /// Bytes a second of the copies from RAM to the GPU, from the steps that
    /// waited for them.
    pub copy_bandwidth: Option<f64>,
}

/// What tells a model from another: its metadata, not its file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Weights {
    pub name: String,
    pub architecture: String,
    pub file_type: String,
    pub bytes: u64,
    pub parameters: u64,
    pub layers: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub version: u32,
    pub weights: Weights,
    /// The draft model, where it is a file of its own.
    pub draft: Option<Weights>,
    /// (kept, seen) drafts by how sure the draft model was of them.
    pub sure: Vec<Mean>,
    /// (kept, tried) of the first draft, the second, ...
    pub kept: Vec<Mean>,
}

/// The steps taken with a number of drafts, decayed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Steps {
    pub steps: f64,
    pub tokens: f64,
    pub secs: f64,
    /// Of those seconds, the ones it took to have the drafts.
    pub draft_secs: f64,
}

/// What is known with the context filled up to one of [`BANDS`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Band {
    /// (seconds computed, steps) by number of drafts, copies apart.
    pub times: Vec<Mean>,
    /// The steps as they were, by number of drafts.
    pub steps: Vec<Steps>,
}

/// What [`super::draft_pace::DraftPace`] knows of its times.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Pace {
    pub cost: Vec<f64>,
    pub doubt: Vec<Vec<f64>>,
    pub change_secs: f64,
    pub now: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Execution {
    pub version: u32,
    /// The keys of the other two profiles.
    pub hardware: String,
    pub model: String,
    /// How the model is loaded, and the build that loads it.
    pub settings: BTreeMap<String, String>,
    pub bands: Vec<Band>,
    pub pace: Option<Pace>,
    /// What was chosen, and why, in the words of the log.
    pub strategy: String,
    pub reason: String,
    pub answers: u64,
    /// Free on the GPUs once the model was loaded.
    pub free_vram_mib: Option<u64>,
    /// Seconds since 1970.
    pub updated: u64,
}

/// Where the times a load starts from come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// This model, loaded this way, on this machine.
    Same,
    /// The same model and machine, loaded another way.
    Near,
    /// Nothing measured.
    Family,
}

/// The profiles of one loaded model.
#[derive(Debug)]
pub struct Profiles {
    dir: Option<PathBuf>,
    pub from: Origin,
    pub hardware: Hardware,
    pub model: Model,
    pub execution: Execution,
    saved: Option<Instant>,
}

/// The folder, `None` where nothing is to be kept: [`DIR_SETTING`] or
/// `~/.eullm/profiles`.
pub fn dir() -> Option<PathBuf> {
    // The tests load models: they neither read nor write the user's profiles.
    if cfg!(test) {
        return None;
    }
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE"));
    resolve(
        crate::settings::var(DIR_SETTING).as_deref(),
        home.ok().as_deref(),
    )
}

fn resolve(setting: Option<&str>, home: Option<&str>) -> Option<PathBuf> {
    match setting.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v)
            if ["off", "none", "false", "0"]
                .iter()
                .any(|off| v.eq_ignore_ascii_case(off)) =>
        {
            None
        }
        Some(v) => Some(PathBuf::from(v)),
        None => Some(Path::new(home?).join(".eullm").join("profiles")),
    }
}

/// The first twelve digits of the digest of what tells `of` from the others.
fn key(of: &impl Serialize) -> String {
    let text = serde_json::to_vec(of).unwrap_or_default();
    Sha256::digest(&text)
        .iter()
        .take(6)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn good(means: &[Mean]) -> bool {
    means
        .iter()
        .all(|m| m.0.is_finite() && m.1.is_finite() && m.0 >= 0.0 && m.1 >= 0.0)
}

impl Hardware {
    fn valid(&self) -> bool {
        let speed = |v: Option<f64>| v.is_none_or(|v| v.is_finite() && v > 0.0);
        self.version == VERSION && speed(self.ram_bandwidth) && speed(self.copy_bandwidth)
    }
}

impl Model {
    fn valid(&self) -> bool {
        let shares = |means: &[Mean]| good(means) && means.iter().all(|m| m.0 <= m.1);
        self.version == VERSION && shares(&self.sure) && shares(&self.kept)
    }
}

impl Execution {
    fn valid(&self) -> bool {
        let pace = self.pace.as_ref().is_none_or(|pace| {
            let n = pace.cost.len();
            pace.now < n
                && pace.change_secs.is_finite()
                && pace.cost.iter().all(|v| v.is_finite())
                && pace.doubt.len() == n
                && pace.doubt.iter().enumerate().all(|(i, row)| {
                    row.len() == n && row[i] >= 0.0 && row.iter().all(|v| v.is_finite())
                })
        });
        self.version == VERSION
            && self.bands.len() == BANDS.len() + 1
            && self.bands.iter().all(|band| good(&band.times))
            && pace
    }
}

impl Execution {
    /// Tokens a second of the steps with drafts and of those without, once
    /// there are some of both.
    pub fn speeds(&self) -> Option<(f64, f64)> {
        let speed = |drafts: bool| {
            let of = self.bands.iter().flat_map(|band| {
                let (plain, more) = band.steps.split_at(band.steps.len().min(1));
                if drafts { more } else { plain }
            });
            let (steps, tokens, secs) = of.fold((0.0, 0.0, 0.0), |all, s| {
                (all.0 + s.steps, all.1 + s.tokens, all.2 + s.secs)
            });
            (steps >= 8.0).then_some(tokens / secs)
        };
        Some((speed(true)?, speed(false)?))
    }
}

fn read<T: DeserializeOwned>(path: &Path, valid: impl Fn(&T) -> bool) -> Option<T> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok().filter(valid)
}

/// Whole or not at all: to a file beside it, then in its place. Another
/// process may be writing the same one.
fn write(path: &Path, of: &impl Serialize) -> std::io::Result<()> {
    let beside = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&beside, serde_json::to_vec_pretty(of)?)?;
    std::fs::rename(&beside, path)
}

/// Every profile of one kind in `dir`, with its key.
fn all<T: DeserializeOwned>(
    dir: &Path,
    kind: &str,
    valid: impl Fn(&T) -> bool,
) -> Vec<(String, T)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<(String, T)> = entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let key = path
                .file_name()?
                .to_str()?
                .strip_prefix(kind)?
                .strip_prefix('-')?
                .strip_suffix(".json")?
                .to_string();
            Some((key, read(&path, &valid)?))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

impl Profiles {
    /// Those of `weights`, with `draft`, loaded with `settings` on `machine`.
    pub fn open(
        dir: Option<PathBuf>,
        machine: Machine,
        weights: Weights,
        draft: Option<Weights>,
        settings: BTreeMap<String, String>,
    ) -> Self {
        let hardware_key = key(&machine);
        let model_key = key(&(&weights, &draft));
        let path = |kind: &str, key: &str| {
            dir.as_ref()
                .map(|dir| dir.join(format!("{kind}-{key}.json")))
        };
        let hardware = path("hardware", &hardware_key)
            .and_then(|path| read(&path, Hardware::valid))
            .unwrap_or_else(|| Hardware {
                version: VERSION,
                machine,
                ..Hardware::default()
            });
        let model = path("model", &model_key)
            .and_then(|path| read(&path, Model::valid))
            .unwrap_or_else(|| Model {
                version: VERSION,
                weights,
                draft,
                ..Model::default()
            });
        let own = path("execution", &key(&(&hardware_key, &model_key, &settings)))
            .and_then(|path| read(&path, Execution::valid));
        let (from, execution) = match own {
            Some(own) => (Origin::Same, own),
            None => {
                let near = dir
                    .as_deref()
                    .map(|dir| all(dir, "execution", Execution::valid))
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(_, other)| other)
                    .filter(|other| other.hardware == hardware_key && other.model == model_key)
                    .max_by_key(|other| other.updated);
                let from = if near.is_some() {
                    Origin::Near
                } else {
                    Origin::Family
                };
                let near = near.unwrap_or_default();
                let execution = Execution {
                    version: VERSION,
                    hardware: hardware_key,
                    model: model_key,
                    settings,
                    // The times alone: the steps were not taken this way.
                    bands: (0..=BANDS.len())
                        .map(|i| Band {
                            times: near
                                .bands
                                .get(i)
                                .map(|b| b.times.clone())
                                .unwrap_or_default(),
                            steps: Vec::new(),
                        })
                        .collect(),
                    pace: near.pace,
                    ..Execution::default()
                };
                (from, execution)
            }
        };
        Self {
            dir,
            from,
            hardware,
            model,
            execution,
            saved: None,
        }
    }

    /// Whether anything is kept.
    pub fn kept(&self) -> bool {
        self.dir.is_some()
    }

    /// A step with `drafts` drafts and `used` tokens in the context wrote
    /// `tokens` in `secs`, the first `draft_secs` of them to have the drafts.
    pub fn step(&mut self, used: u32, drafts: usize, tokens: usize, secs: f64, draft_secs: f64) {
        let steps = &mut self.execution.bands[band(used)].steps;
        if steps.len() <= drafts {
            steps.resize(drafts + 1, Steps::default());
        }
        let of = &mut steps[drafts];
        *of = Steps {
            steps: of.steps * DECAY + 1.0,
            tokens: of.tokens * DECAY + tokens as f64,
            secs: of.secs * DECAY + secs,
            draft_secs: of.draft_secs * DECAY + draft_secs,
        };
    }

    /// Whether it is time to write them: not at every short answer.
    pub fn due(&self) -> bool {
        self.kept() && self.saved.is_none_or(|at| at.elapsed() >= SAVE_EVERY)
    }

    /// Writes them. What cannot be written is said once and not tried again:
    /// the engine learns as much, for as long as it runs.
    pub fn save(&mut self) {
        let Some(dir) = &self.dir else { return };
        self.execution.updated = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |at| at.as_secs());
        let e = &self.execution;
        let execution_key = key(&(&e.hardware, &e.model, &e.settings));
        let written = std::fs::create_dir_all(dir)
            .and_then(|()| {
                write(
                    &dir.join(format!("hardware-{}.json", e.hardware)),
                    &self.hardware,
                )
            })
            .and_then(|()| write(&dir.join(format!("model-{}.json", e.model)), &self.model))
            .and_then(|()| write(&dir.join(format!("execution-{execution_key}.json")), e));
        self.saved = Some(Instant::now());
        if let Err(e) = written {
            tracing::warn!(
                "What was learned of this machine cannot be kept in {} ({e}): it is learned again \
                 at the next start. {DIR_SETTING} names another folder, or off",
                dir.display()
            );
            self.dir = None;
        }
    }
}

/// Bytes a second `threads` threads read from RAM: the best of three passes
/// over 256 MiB, more than any cache holds.
pub fn ram_bandwidth(threads: usize) -> Option<f64> {
    const WORDS: usize = 32 << 20;
    let words: Vec<u64> = (0..WORDS as u64).collect();
    let part = WORDS.div_ceil(threads.max(1));
    let best = (0..3)
        .map(|_| {
            let started = Instant::now();
            std::thread::scope(|scope| {
                for words in words.chunks(part) {
                    scope.spawn(move || {
                        std::hint::black_box(words.iter().fold(0u64, |a, w| a.wrapping_add(*w)))
                    });
                }
            });
            started.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min);
    (best > 0.0).then_some((WORDS * 8) as f64 / best)
}

/// Everything kept in `dir`, for `eullm tuning`.
#[derive(Debug, Serialize)]
pub struct Kept {
    pub hardware: BTreeMap<String, Hardware>,
    pub models: BTreeMap<String, Model>,
    /// The latest first.
    pub executions: Vec<Execution>,
}

pub fn kept(dir: &Path) -> Kept {
    let mut executions: Vec<Execution> = all(dir, "execution", Execution::valid)
        .into_iter()
        .map(|(_, execution)| execution)
        .collect();
    executions.sort_by_key(|e| std::cmp::Reverse(e.updated));
    Kept {
        hardware: all(dir, "hardware", Hardware::valid).into_iter().collect(),
        models: all(dir, "model", Model::valid).into_iter().collect(),
        executions,
    }
}

/// Deletes the profiles in `dir`, and nothing else there; gives how many
/// files that were.
pub fn forget(dir: &Path) -> std::io::Result<usize> {
    let mut gone = 0;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let ours = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            n.ends_with(".json")
                && ["hardware-", "model-", "execution-"]
                    .iter()
                    .any(|kind| n.starts_with(kind))
        });
        if ours {
            std::fs::remove_file(&path)?;
            gone += 1;
        }
    }
    Ok(gone)
}

fn model_line(model: &Model) -> String {
    let of = |w: &Weights| {
        format!(
            "{} ({:.1} GiB)",
            if w.name.is_empty() {
                &w.architecture
            } else {
                &w.name
            },
            w.bytes as f64 / f64::from(1 << 30)
        )
    };
    match &model.draft {
        Some(draft) => format!("{}, drafts by {}", of(&model.weights), of(draft)),
        None => of(&model.weights),
    }
}

/// What `eullm tuning` prints.
pub fn report(kept: &Kept) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for (hardware_key, hardware) in &kept.hardware {
        let m = &hardware.machine;
        let _ = writeln!(
            out,
            "Hardware\n  {}, {} threads, {} GiB",
            m.cpu, m.cores, m.ram_gib
        );
        for d in &m.devices {
            let gib = d.memory_mib as f64 / 1024.0;
            let _ = writeln!(out, "  {}: {}, {gib:.1} GiB", d.name, d.description);
        }
        if !m.driver.is_empty() {
            let _ = writeln!(out, "  driver {}", m.driver);
        }
        let speed = |v: Option<f64>| {
            v.map_or("not measured yet".into(), |v| {
                format!("{:.1} GB/s", v / 1e9)
            })
        };
        let _ = writeln!(out, "  RAM read at {}", speed(hardware.ram_bandwidth));
        if !m.devices.is_empty() {
            let copies = speed(hardware.copy_bandwidth);
            let _ = writeln!(out, "  copies from RAM to the GPU at {copies}");
        }
        for e in kept
            .executions
            .iter()
            .filter(|e| &e.hardware == hardware_key)
        {
            let name = kept
                .models
                .get(&e.model)
                .map_or_else(|| e.model.clone(), model_line);
            let _ = writeln!(out, "\n  {name}");
            let _ = writeln!(out, "    chosen: {}", e.strategy);
            let _ = writeln!(out, "    why: {}", e.reason);
            for (i, band) in e.bands.iter().enumerate() {
                if band.steps.iter().all(|s| s.steps < 1.0) {
                    continue;
                }
                let context = BANDS.get(i).map_or_else(
                    || format!("over {} tokens", BANDS[BANDS.len() - 1]),
                    |end| format!("up to {end} tokens"),
                );
                let _ = writeln!(
                    out,
                    "    context in use {context}\n      drafts   steps  ms a step  of them to \
                     draft  tokens a step  tokens/s"
                );
                for (n, s) in band
                    .steps
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.steps >= 1.0)
                {
                    let _ = writeln!(
                        out,
                        "      {n:>6} {:>7.0} {:>10.1} {:>17.1} {:>14.2} {:>9.1}",
                        s.steps,
                        1000.0 * s.secs / s.steps,
                        1000.0 * s.draft_secs / s.steps,
                        s.tokens / s.steps,
                        s.tokens / s.secs
                    );
                }
            }
            let settings: Vec<String> = e
                .settings
                .iter()
                .map(|(name, value)| format!("{name} {value}"))
                .collect();
            let _ = writeln!(out, "    loaded with: {}", settings.join(", "));
            if let Some(free) = e.free_vram_mib {
                let _ = writeln!(out, "    VRAM left free: {free} MiB");
            }
            let at = chrono::DateTime::from_timestamp(e.updated as i64, 0)
                .map(|at| at.format("%Y-%m-%d %H:%M UTC").to_string())
                .unwrap_or_default();
            let _ = writeln!(out, "    {} answers, the last on {at}", e.answers);
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own, deleted at the end.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("eullm-profile-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn open(dir: &Path, gpu: &str, model: &str, ubatch: &str) -> Profiles {
        let device = Device {
            name: "CUDA0".into(),
            description: gpu.into(),
            memory_mib: 16_000,
        };
        Profiles::open(
            Some(dir.into()),
            Machine {
                devices: vec![device],
                ..Machine::default()
            },
            Weights {
                name: model.into(),
                ..Weights::default()
            },
            None,
            BTreeMap::from([("micro-batch".into(), ubatch.into())]),
        )
    }

    /// One load's worth of learning, written.
    fn learn(dir: &Path) {
        let mut a = open(dir, "one", "m", "512");
        assert_eq!(a.from, Origin::Family);
        a.hardware.copy_bandwidth = Some(25e9);
        a.model.sure = vec![(1.0, 2.0)];
        a.execution.bands[0].times = vec![(0.5, 50.0), (0.6, 40.0)];
        a.step(100, 1, 2, 0.01, 0.002);
        a.step(5000, 1, 2, 0.02, 0.002);
        assert_eq!(a.execution.speeds(), None, "nothing without drafts");
        for _ in 0..20 {
            a.step(100, 0, 1, 0.01, 0.0);
            a.step(100, 1, 2, 0.01, 0.002);
        }
        let (with, without) = a.execution.speeds().unwrap();
        assert!(
            with > 190.0 && (without - 100.0).abs() < 1e-6,
            "{with} {without}"
        );
        a.execution.strategy = "one draft".into();
        a.save();
        assert!(!a.due(), "just written");
    }

    #[test]
    fn what_was_learned_is_found_again() {
        let folder = Folder::new("again");
        learn(&folder.0);
        let again = open(&folder.0, "one", "m", "512");
        assert_eq!(again.from, Origin::Same);
        assert_eq!(again.hardware.copy_bandwidth, Some(25e9));
        assert_eq!(again.model.sure, [(1.0, 2.0)]);
        assert_eq!(again.execution.bands[0].times, [(0.5, 50.0), (0.6, 40.0)]);
        assert_eq!(again.execution.bands[1].steps[1].steps, 1.0);
        let said = report(&kept(&folder.0));
        for part in [
            "one draft",
            "25.0 GB/s",
            "up to 4096 tokens",
            "up to 16384 tokens",
        ] {
            assert!(said.contains(part), "{part} in {said}");
        }
    }

    /// Each profile outlives the change of what it does not depend on.
    #[test]
    fn only_what_still_holds_is_used_again() {
        let folder = Folder::new("holds");
        learn(&folder.0);
        let near = open(&folder.0, "one", "m", "2048");
        assert_eq!(near.from, Origin::Near);
        assert_eq!(near.execution.bands[0].times.len(), 2);
        assert!(near.execution.bands[0].steps.is_empty() && near.execution.strategy.is_empty());

        let model = open(&folder.0, "one", "other", "512");
        assert_eq!(model.from, Origin::Family);
        assert_eq!(model.hardware.copy_bandwidth, Some(25e9));
        assert!(model.model.sure.is_empty());

        let card = open(&folder.0, "two", "m", "512");
        assert_eq!(card.from, Origin::Family);
        assert_eq!(card.hardware.copy_bandwidth, None);
        assert_eq!(card.model.sure, [(1.0, 2.0)]);
    }

    #[test]
    fn a_wrong_file_is_ignored() {
        let folder = Folder::new("wrong");
        learn(&folder.0);
        for entry in std::fs::read_dir(&folder.0).unwrap() {
            let path = entry.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap();
            std::fs::write(&path, &text[..text.len() / 2]).unwrap();
        }
        let mut a = open(&folder.0, "one", "m", "512");
        assert_eq!(a.from, Origin::Family);
        assert!(a.model.sure.is_empty() && a.hardware.copy_bandwidth.is_none());
        // Read whole, and impossible: more drafts kept than seen.
        a.model.sure = vec![(3.0, 2.0)];
        a.save();
        assert!(open(&folder.0, "one", "m", "512").model.sure.is_empty());
    }

    #[test]
    fn it_forgets_its_own_files_only() {
        let folder = Folder::new("forget");
        learn(&folder.0);
        std::fs::write(folder.0.join("notes.json"), "{}").unwrap();
        assert_eq!(forget(&folder.0).unwrap(), 3);
        assert!(folder.0.join("notes.json").exists());
        assert!(kept(&folder.0).executions.is_empty());
    }

    #[test]
    fn the_folder_and_the_bands() {
        let of = |v, home| resolve(v, home);
        assert_eq!(of(Some("off"), Some("/h")), None);
        assert_eq!(of(Some(" /p "), None), Some("/p".into()));
        assert_eq!(of(None, Some("/h")), Some("/h/.eullm/profiles".into()));
        assert_eq!(of(None, None), None);
        for (used, expected) in [(0, 0), (4096, 0), (4097, 1), (65536, 2), (100_000, 3)] {
            assert_eq!(band(used), expected, "{used}");
        }
    }

    #[test]
    fn the_ram_has_a_speed() {
        assert!(ram_bandwidth(2).unwrap() > 1e8);
    }
}
