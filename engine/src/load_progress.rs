//! What a model's load has read so far, how long it has taken and about how
//! long is left, while llama.cpp loads it.
//!
//! A load has two phases, and llama.cpp reports only the second:
//!
//! 1. With the file mapped (the default) Linux reads the whole of it inside
//!    `mmap` (`MAP_POPULATE`), before llama.cpp calls its progress callback
//!    once. From a hard disk this is nearly all of the time: a 50 GB model
//!    took 5 minutes and 26 seconds, silent (24-12-2026). What is read is
//!    measured from outside: the pages of the file in the page cache
//!    (`cachestat`, Linux 6.5), or else the bytes this process had read from
//!    storage (`/proc/self/io`). Where neither says anything only the time
//!    is shown.
//! 2. llama.cpp places the tensors, on the GPU or in memory, and calls the
//!    callback with the share done. Without mmap this is where the file is read.
//!
//! On a terminal it is one line on stderr, rewritten in place; elsewhere a log
//! line every [`LOG_EVERY`]. Nothing is shown for a load shorter than
//! [`QUIET`], nor where the log is quiet (the terminal chat in use, where a
//! model swapped from the browser would write over the question being typed).

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Loads shorter than this show nothing.
const QUIET: Duration = Duration::from_secs(3);
/// How often the line on a terminal is rewritten.
const REDRAW_EVERY: Duration = Duration::from_secs(1);
/// How often a log line is written where stderr is not a terminal.
const LOG_EVERY: Duration = Duration::from_secs(30);
/// No estimate of the time left before a phase has run this long.
const ESTIMATE_AFTER: Duration = Duration::from_secs(5);
/// The share before llama.cpp has called the callback.
const NOT_CALLED: u32 = u32::MAX;

/// A load being followed. Dropping it, whichever way the load ended, clears
/// the line; [`LoadProgress::finish`] also logs what the load took.
pub struct LoadProgress {
    /// The bits of the last share llama.cpp gave, or [`NOT_CALLED`].
    share: Arc<AtomicU32>,
    stop: Option<mpsc::Sender<()>>,
    watcher: Option<JoinHandle<()>>,
    total: u64,
    started: Instant,
}

impl LoadProgress {
    /// Follow the load of `path`, every part of a split model.
    pub fn start(path: &Path) -> Self {
        let parts = crate::fit::gguf_parts(path);
        let total = parts
            .iter()
            .map(|p| std::fs::metadata(p).map_or(0, |m| m.len()))
            .sum();
        let share = Arc::new(AtomicU32::new(NOT_CALLED));
        let started = Instant::now();
        let (stop, stopped) = mpsc::channel();
        let watcher = tracing::enabled!(tracing::Level::INFO)
            .then(|| {
                let share = share.clone();
                std::thread::Builder::new()
                    .name("load-progress".into())
                    .spawn(move || watch(&parts, total, started, &share, &stopped))
                    .ok()
            })
            .flatten();
        Self {
            share,
            stop: Some(stop),
            watcher,
            total,
            started,
        }
    }

    /// The callback for `LlamaModelParams::with_progress_callback`. It never
    /// stops the load.
    pub fn callback(&self) -> impl FnMut(f32) -> bool + 'static {
        let share = self.share.clone();
        move |done| {
            share.store(done.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
            true
        }
    }

    /// The model is loaded: clear the line and log how long it took.
    pub fn finish(mut self) {
        self.clear();
        let took = self.started.elapsed();
        if took >= QUIET {
            tracing::info!(
                "Model loaded: {:.1} GB in {}",
                self.total as f64 / 1e9,
                duration(took)
            );
        }
    }

    fn clear(&mut self) {
        // Dropping the sender ends the wait of the watcher at once.
        self.stop.take();
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
    }
}

impl Drop for LoadProgress {
    fn drop(&mut self) {
        self.clear();
    }
}

fn watch(
    parts: &[PathBuf],
    total: u64,
    started: Instant,
    share: &AtomicU32,
    stopped: &mpsc::Receiver<()>,
) {
    let terminal = std::io::stderr().is_terminal();
    let every = if terminal { REDRAW_EVERY } else { LOG_EVERY };
    let mut disk = DiskReads::new(parts);
    let mut reading = Phase::new(started, disk.done());
    let mut placing: Option<Phase> = None;
    let mut width = 0;
    let mut wait = if terminal { QUIET } else { LOG_EVERY };
    while stopped.recv_timeout(wait) == Err(mpsc::RecvTimeoutError::Timeout) {
        wait = every;
        let bits = share.load(Ordering::Relaxed);
        let text = if bits == NOT_CALLED {
            reading.now(disk.done());
            line("Reading the model", &reading, total, started.elapsed())
        } else {
            let done = (f64::from(f32::from_bits(bits)) * total as f64) as u64;
            let phase = placing.get_or_insert_with(|| Phase::new(Instant::now(), done));
            phase.now(done);
            line("Loading the model", phase, total, started.elapsed())
        };
        if terminal {
            let mut err = std::io::stderr().lock();
            // Spaces over what a longer line left: no escape codes, which
            // the classic Windows console may show as text.
            let _ = write!(err, "\r  {text:width$}");
            let _ = err.flush();
            width = text.len();
        } else {
            tracing::info!("{text}");
        }
    }
    if terminal && width > 0 {
        let mut err = std::io::stderr().lock();
        let _ = write!(err, "\r  {:width$}\r", "");
        let _ = err.flush();
    }
}

/// One phase of a load: where it began and where it is.
struct Phase {
    since: Instant,
    /// Bytes done when the phase began: in the page cache already, say.
    first: Option<u64>,
    done: Option<u64>,
    ran: Duration,
}

impl Phase {
    fn new(since: Instant, done: impl Into<Option<u64>>) -> Self {
        let done = done.into();
        Self {
            since,
            first: done,
            done,
            ran: Duration::ZERO,
        }
    }

    fn now(&mut self, done: impl Into<Option<u64>>) {
        self.done = done.into().max(self.done);
        self.first = self.first.or(self.done);
        self.ran = self.since.elapsed();
    }

    /// The time left at the average speed of the phase.
    fn left(&self, total: u64) -> Option<Duration> {
        let (first, done) = (self.first?, self.done?);
        let new = done.checked_sub(first).filter(|&n| n > 0)?;
        if self.ran < ESTIMATE_AFTER || done >= total {
            return None;
        }
        let secs = self.ran.as_secs_f64() * (total - done) as f64 / new as f64;
        Duration::try_from_secs_f64(secs).ok()
    }
}

/// `Reading the model: 18.4 of 50.0 GB (36%), 1m 32s, about 2m 38s left`
fn line(what: &str, phase: &Phase, total: u64, elapsed: Duration) -> String {
    let gb = |bytes: u64| bytes as f64 / 1e9;
    let elapsed = duration(elapsed);
    match phase.done.filter(|&d| d > 0 && total > 0) {
        Some(done) => {
            let done = done.min(total);
            let left = phase
                .left(total)
                .filter(|d| d.as_secs() > 0)
                .map(|d| format!(", about {} left", duration(d)))
                .unwrap_or_default();
            format!(
                "{what}: {:.1} of {:.1} GB ({}%), {elapsed}{left}",
                gb(done),
                gb(total),
                (done as f64 / total as f64 * 100.0) as u32
            )
        }
        None => format!("{what} ({:.1} GB): {elapsed}", gb(total)),
    }
}

/// `45s`, `2m 05s`, `1h 03m`
fn duration(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m {:02}s", s / 60, s % 60),
        _ => format!("{}h {:02}m", s / 3600, s % 3600 / 60),
    }
}

/// How much of the model has been read from storage.
struct DiskReads {
    /// The parts, while the kernel says how much of them it holds.
    files: Vec<std::fs::File>,
    /// Bytes this process had read when the load began.
    before: Option<u64>,
}

impl DiskReads {
    fn new(parts: &[PathBuf]) -> Self {
        let files: Vec<_> = parts
            .iter()
            .filter_map(|p| std::fs::File::open(p).ok())
            .collect();
        let cached = files.len() == parts.len() && cached(&files).is_some();
        Self {
            files: if cached { files } else { Vec::new() },
            before: storage_reads(),
        }
    }

    fn done(&mut self) -> Option<u64> {
        if self.files.is_empty() {
            return Some(storage_reads()?.saturating_sub(self.before?));
        }
        cached(&self.files)
    }
}

/// Bytes of `files` in the page cache, by `cachestat`. `None` where the
/// kernel has no such call (before Linux 6.5), or refuses it for a file of
/// another user.
#[cfg(target_os = "linux")]
fn cached(files: &[std::fs::File]) -> Option<u64> {
    use std::os::fd::AsRawFd;
    /// The same number on every architecture.
    const SYS_CACHESTAT: libc::c_long = 451;
    #[repr(C)]
    struct Range {
        off: u64,
        len: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Stat {
        cache: u64,
        dirty: u64,
        writeback: u64,
        evicted: u64,
        recently_evicted: u64,
    }
    // SAFETY: sysconf only reads a constant of the system.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    let mut bytes = 0;
    for file in files {
        // A length of 0 is up to the end of the file.
        let range = Range { off: 0, len: 0 };
        let mut stat = Stat::default();
        // SAFETY: the descriptor is open, and both structs have the layout
        // of the kernel's and outlive the call.
        let ret = unsafe {
            libc::syscall(
                SYS_CACHESTAT,
                file.as_raw_fd(),
                &raw const range,
                &raw mut stat,
                0,
            )
        };
        if ret != 0 {
            return None;
        }
        bytes += stat.cache * page;
    }
    Some(bytes)
}

#[cfg(not(target_os = "linux"))]
fn cached(_files: &[std::fs::File]) -> Option<u64> {
    None
}

/// Bytes this process has had read from storage, mapped files included.
/// `None` off Linux.
fn storage_reads() -> Option<u64> {
    read_bytes(&std::fs::read_to_string("/proc/self/io").ok()?)
}

fn read_bytes(io: &str) -> Option<u64> {
    io.lines()
        .find_map(|l| l.strip_prefix("read_bytes:"))?
        .trim()
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    fn phase(first: Option<u64>, done: Option<u64>, secs: u64) -> Phase {
        Phase {
            since: Instant::now(),
            first,
            done,
            ran: Duration::from_secs(secs),
        }
    }

    #[test]
    fn the_line_says_what_is_read_the_time_and_about_what_is_left() {
        let p = phase(Some(0), Some(20 * GB), 100);
        assert_eq!(
            line("Reading the model", &p, 50 * GB, Duration::from_secs(100)),
            "Reading the model: 20.0 of 50.0 GB (40%), 1m 40s, about 2m 30s left"
        );
    }

    #[test]
    fn what_was_in_memory_before_does_not_count_as_speed() {
        // 10 of the 20 GB were cached: 10 GB in 100 s, 30 GB to go.
        let p = phase(Some(10 * GB), Some(20 * GB), 100);
        assert_eq!(p.left(50 * GB), Some(Duration::from_secs(300)));
    }

    #[test]
    fn no_estimate_too_early_without_progress_or_at_the_end() {
        assert_eq!(phase(Some(0), Some(GB), 2).left(50 * GB), None);
        assert_eq!(phase(Some(GB), Some(GB), 60).left(50 * GB), None);
        assert_eq!(phase(Some(0), Some(50 * GB), 60).left(50 * GB), None);
        assert_eq!(phase(None, None, 60).left(50 * GB), None);
    }

    #[test]
    fn where_the_system_does_not_say_only_the_time_is_shown() {
        for done in [None, Some(0)] {
            assert_eq!(
                line(
                    "Reading the model",
                    &phase(done, done, 7),
                    50 * GB,
                    Duration::from_secs(7)
                ),
                "Reading the model (50.0 GB): 7s"
            );
        }
        // Less than a second is not worth a number.
        let p = phase(Some(0), Some(49 * GB + GB * 9 / 10), 60);
        assert_eq!(
            line("Reading the model", &p, 50 * GB, Duration::from_secs(60)),
            "Reading the model: 49.9 of 50.0 GB (99%), 1m 00s"
        );
        // Read-ahead past the end of the file is not more than the file.
        let p = phase(Some(0), Some(51 * GB), 60);
        assert_eq!(
            line("Reading the model", &p, 50 * GB, Duration::from_secs(60)),
            "Reading the model: 50.0 of 50.0 GB (100%), 1m 00s"
        );
    }

    #[test]
    fn a_phase_never_goes_back() {
        let mut p = phase(Some(0), Some(5 * GB), 1);
        p.now(3 * GB);
        assert_eq!(p.done, Some(5 * GB));
        p.now(None);
        assert_eq!(p.done, Some(5 * GB));
    }

    #[test]
    fn durations_are_short() {
        let text = |s| duration(Duration::from_secs(s));
        assert_eq!(text(9), "9s");
        assert_eq!(text(326), "5m 26s");
        assert_eq!(text(3780), "1h 03m");
    }

    #[test]
    fn the_bytes_read_are_taken_from_proc_self_io() {
        let io = "rchar: 9\nwchar: 1\nread_bytes: 4096\nwrite_bytes: 0\n";
        assert_eq!(read_bytes(io), Some(4096));
        assert_eq!(read_bytes("rchar: 9\n"), None);
    }

    #[test]
    fn the_callback_keeps_the_share_and_never_stops_the_load() {
        let load = LoadProgress::start(Path::new("/no/such/model.gguf"));
        let mut callback = load.callback();
        assert_eq!(load.share.load(Ordering::Relaxed), NOT_CALLED);
        assert!(callback(0.0));
        assert!(callback(0.5));
        assert_eq!(f32::from_bits(load.share.load(Ordering::Relaxed)), 0.5);
        load.finish();
    }
}
