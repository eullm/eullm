//! What a step costs on this machine, for whatever chooses between ways of
//! writing ([`super::draft_pace`], [`super::draft_sure`]): one table, which
//! starts from what is known of the kind of backend and is replaced by what
//! the steps take here.
//!
//! No card is the reference for the others. Each family of backends starts
//! from its own values, and one that was never measured from cautious ones:
//! drafts dearer than on any GPU measured, so that the first answers draft
//! little until the machine has shown what it does. Choosing with the times of
//! another machine costs up to half of what choosing gains (5.0% in place of
//! 9.5%, replaying 5,039 steps recorded on an RTX 5070 Ti).

/// The kinds of backend told apart, by the name ggml gives a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Cuda,
    Rocm,
    Vulkan,
    Metal,
    /// No GPU: every step reads the weights from RAM.
    Cpu,
    Unknown,
}

/// What a family starts from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Start {
    /// The time of a step with 0, 1, 2, ... drafts of an MTP head, which makes
    /// a pass for each, against one without.
    pub head: &'static [f64],
    /// The same for a DFlash2 draft model, which makes one pass for them all.
    pub block: &'static [f64],
    /// Seconds a byte copied from RAM adds to a step.
    pub copy_secs: f64,
    /// These come from no measurement: start with few drafts, and take the
    /// first ones of this machine for more.
    pub cautious: bool,
}

impl Family {
    /// Of a device as ggml names it (`CUDA0`, `ROCm0`, `Vulkan1`, `MTL0`);
    /// `None` where no GPU is used.
    pub fn of(device: Option<&str>) -> Self {
        let Some(name) = device else {
            return Self::Cpu;
        };
        let families = [
            ("CUDA", Self::Cuda),
            ("ROCm", Self::Rocm),
            ("Vulkan", Self::Vulkan),
            ("MTL", Self::Metal),
            ("Metal", Self::Metal),
        ];
        families
            .iter()
            .find(|(start, _)| name.starts_with(start))
            .map_or(Self::Unknown, |&(_, family)| family)
    }

    /// The numbers of drafts `--mtp auto` chooses from at each step with a
    /// DFlash2 draft model, where that was measured. On Vulkan no expert cache
    /// spares the CPU the experts, so a step with two drafts takes 1.6 to 2.1
    /// times one without (RX 6700 XT, RTX 5070 Ti), and none is one of them.
    pub fn lengths(self) -> Option<&'static str> {
        match self {
            Self::Cuda => Some("2,5"),
            Self::Vulkan => Some("0,2,5"),
            _ => None,
        }
    }

    pub fn start(self) -> Start {
        match self {
            // Qwen4-35B-A3B on an RTX 5070 Ti, PCIe 4.0 x16: the first for its
            // MTP head, the second for its DFlash2 draft model.
            Self::Cuda => Start {
                head: &[1.0, 1.45, 1.65],
                block: &[1.0, 1.37, 1.48, 1.67, 1.85, 2.02],
                copy_secs: 1.0 / 27.0e9,
                cautious: false,
            },
            // Five models on an MI250X, the medians worked out from the speeds
            // and the drafts kept (docs/engine-guide.md); its link carried
            // 16-24 GB/s. No DFlash2 draft was measured there.
            Self::Rocm => Start {
                head: &[1.0, 1.40, 1.72, 2.40],
                block: CAUTIOUS,
                copy_secs: 1.0 / 20.0e9,
                cautious: false,
            },
            // A step reads the experts of every token it checks, and nothing
            // but the RAM holds them: checking seven tokens was worked out at
            // four and a half steps on a CIX P1.
            Self::Cpu => Start {
                head: &[1.0, 1.65, 2.30],
                block: &[1.0, 1.65, 2.30, 2.95],
                copy_secs: 1.0 / 20.0e9,
                cautious: true,
            },
            // The same model, its experts on the CPU: an RX 6700 XT and, a
            // little steeper, an RTX 5070 Ti. No MTP head was measured.
            Self::Vulkan => Start {
                head: CAUTIOUS,
                block: &[1.0, 1.60, 1.85, 2.15, 2.50, 2.75],
                copy_secs: 1.0 / 12.0e9,
                cautious: true,
            },
            Self::Metal | Self::Unknown => Start {
                head: CAUTIOUS,
                block: CAUTIOUS,
                copy_secs: 1.0 / 12.0e9,
                cautious: true,
            },
        }
    }
}

const CAUTIOUS: &[f64] = &[1.0, 1.50, 1.90];

/// `table` at `n`; past its end a draft more adds the last difference again.
pub fn at(table: &[f64], n: usize) -> f64 {
    let last = table.len() - 1;
    let more = n.saturating_sub(last) as f64;
    table[n.min(last)] + more * (table[last] - table[last - 1])
}

/// What a byte copied adds to a step, from how the two move together between
/// a step and the next: the sums of their products and squares.
#[derive(Debug, Clone)]
pub struct CopyCost {
    together: f64,
    alone: f64,
    last: Option<(f64, f64)>,
}

/// The weight of the starting value, as the square of some bytes.
const COPY_TRUST: f64 = 4.0e15;

impl CopyCost {
    pub fn new(secs: f64) -> Self {
        Self {
            together: secs * COPY_TRUST,
            alone: COPY_TRUST,
            last: None,
        }
    }

    /// Seconds a byte adds.
    pub fn secs(&self) -> f64 {
        (self.together / self.alone).max(0.0)
    }

    /// Whether steps were seen to copy, enough for [`Self::secs`] to be theirs.
    pub fn measured(&self) -> bool {
        self.alone > 2.0 * COPY_TRUST
    }

    /// A step like the one before it took `secs` and copied `bytes`.
    pub fn record(&mut self, secs: f64, bytes: f64) {
        if let Some((secs_before, bytes_before)) = self.last.replace((secs, bytes)) {
            let more = bytes - bytes_before;
            self.together = 0.999 * self.together + more * (secs - secs_before);
            self.alone = 0.999 * self.alone + more * more;
        }
    }

    /// The next step is not like the last one.
    pub fn apart(&mut self) {
        self.last = None;
    }
}

/// What one more step leaves of the ones before it with as many drafts, in
/// the times.
const DECAY: f64 = 0.998;
/// Steps of a length the starting values count for.
const TRUST: f64 = 30.0;
/// A step this many times the usual is something else that ran.
const PAUSE: f64 = 3.0;
/// Steps the times of another start of the engine count for.
const KEPT: f64 = 60.0;
/// And the steps the starting values count for against them.
const KEPT_TRUST: f64 = 3.0;
/// The steps of late against the usual: how far apart, as a logarithm, and for
/// how many steps, is another speed (a hot card, a game on it); the weight of
/// the step just taken in the fast average; and the steps after which the new
/// speed is the machine's.
const MOVED: f64 = 0.18;
const MOVED_STEPS: u32 = 100;
const FAST: f64 = 1.0 / 40.0;
const SETTLED: u32 = 5000;
/// Steps the usual counts for once the speed has moved.
const MOVED_TRUST: f64 = 8.0;

/// The time of a step with each number of drafts, as far as it is known.
#[derive(Debug, Clone)]
pub struct StepTimes {
    start: Vec<f64>,
    trust: f64,
    /// Decayed (seconds computed, steps) of each.
    seen: Vec<(f64, f64)>,
    copies: CopyCost,
    /// How the time seen differs from the start, as a logarithm, for each
    /// number of drafts; only the differences mean something.
    off: Vec<f64>,
    /// How far the steps of late are from the usual, and for how many steps
    /// that has been more than [`MOVED`].
    fast: f64,
    moving: u32,
    /// The usual when that began; then, the speed having moved, the steps since.
    usual: Option<Vec<(f64, f64)>>,
    before: Option<(Vec<(f64, f64)>, u32)>,
}

impl StepTimes {
    /// For up to `max` drafts, from `table` (`Start::head` or `Start::block`).
    pub fn new(max: usize, table: &[f64], start: &Start) -> Self {
        Self {
            start: (0..=max).map(|n| at(table, n)).collect(),
            trust: if start.cautious { TRUST / 3.0 } else { TRUST },
            seen: vec![(0.0, 0.0); max + 1],
            copies: CopyCost::new(start.copy_secs),
            off: vec![0.0; max + 1],
            fast: 0.0,
            moving: 0,
            usual: None,
            before: None,
        }
    }

    /// What was measured here at another start of the engine: the proportions
    /// are where this one starts from, and the times count as some steps, so
    /// that those of now soon weigh more.
    pub fn remember(&mut self, times: &[(f64, f64)]) {
        *self = self.like(times);
        for (seen, &(secs, steps)) in self.seen.iter_mut().zip(times) {
            if steps >= 1.0 && secs > 0.0 {
                let share = (KEPT / steps).min(1.0);
                *seen = (secs * share, steps * share);
            }
        }
        if self.seen.iter().any(|seen| seen.1 >= 1.0) {
            self.fit();
        }
    }

    /// A start from times measured another way, or with another context: the
    /// proportions between them, and nothing counted as measured.
    pub fn like(&self, times: &[(f64, f64)]) -> Self {
        let mut near = self.clone();
        for (n, seen) in near.seen.iter_mut().enumerate() {
            *seen = times
                .get(n)
                .copied()
                .filter(|t| t.0 > 0.0)
                .unwrap_or_default();
        }
        if near.seen.iter().any(|seen| seen.1 >= 1.0) {
            near.trust = KEPT_TRUST;
            near.fit();
            near.trust = self.trust;
        }
        near.start = (0..near.start.len()).map(|n| near.relative(n)).collect();
        near.seen.fill((0.0, 0.0));
        near.off.fill(0.0);
        near.before = None;
        near.usual = None;
        (near.fast, near.moving) = (0.0, 0);
        near.copies.apart();
        near
    }

    /// (seconds computed, steps) of each number of drafts, to be kept: those
    /// of before, while the machine goes at another speed than its own.
    pub fn times(&self) -> &[(f64, f64)] {
        self.before
            .as_ref()
            .map_or(&self.seen, |(before, _)| before)
    }

    /// The speed moved: how many times longer a step takes than it used to.
    pub fn moved(&self) -> Option<f64> {
        let (before, _) = self.before.as_ref()?;
        let most = (0..before.len())
            .filter(|&n| before[n].1 >= 1.0 && self.seen[n].1 >= 1.0)
            .max_by(|&a, &b| self.seen[a].1.total_cmp(&self.seen[b].1))?;
        let each = |seen: (f64, f64)| seen.0 / seen.1;
        Some(each(self.seen[most]) / each(before[most]))
    }

    /// A step with `n` drafts computed for `work` seconds: whether the machine
    /// still goes at its usual speed.
    fn watch(&mut self, n: usize, work: f64) {
        let moved = self.before.is_some();
        let (secs, steps) = self.times()[n];
        if steps >= if moved { 1.0 } else { KEPT / 2.0 } {
            self.fast += FAST * ((work * steps / secs).ln() - self.fast);
        }
        // Apart once it has moved, and together again once it is back.
        let now = if moved {
            self.fast.abs() < MOVED / 2.0
        } else {
            self.fast.abs() > MOVED
        };
        self.moving = if now { self.moving + 1 } else { 0 };
        if let Some((before, since)) = self.before.as_mut() {
            *since += 1;
            let back = self.moving >= MOVED_STEPS;
            if back {
                self.seen.clone_from(before);
            }
            if back || *since >= SETTLED {
                self.before = None;
                (self.fast, self.moving) = (0.0, 0);
            }
        } else if self.moving == 1 {
            // As it was before the steps that may be of another speed.
            self.usual = Some(self.seen.clone());
        } else if self.moving >= MOVED_STEPS {
            self.before = self.usual.take().map(|usual| (usual, 0));
            for seen in &mut self.seen {
                let share = (MOVED_TRUST / seen.1.max(MOVED_TRUST)).min(1.0);
                *seen = (seen.0 * share, seen.1 * share);
            }
            self.moving = 0;
        }
    }

    /// A step with `n` drafts, like the one before it, took `secs` and waited
    /// for `copied` bytes.
    pub fn record(&mut self, n: usize, secs: f64, copied: f64) {
        if n >= self.seen.len() || !secs.is_finite() || secs <= 0.0 {
            return;
        }
        let work = (secs - copied * self.copies.secs()).max(0.1 * secs);
        let (sum, steps) = self.seen[n];
        if steps >= 8.0 && work > PAUSE * sum / steps {
            self.copies.apart();
            return;
        }
        self.copies.record(secs, copied);
        self.watch(n, work);
        let seen = &mut self.seen[n];
        *seen = (seen.0 * DECAY + work, seen.1 * DECAY + 1.0);
        self.fit();
    }

    /// The step about to be taken is not like the last one.
    pub fn apart(&mut self) {
        self.copies.apart();
    }

    /// The time of a step with `n` drafts against one with none, copies apart.
    pub fn relative(&self, n: usize) -> f64 {
        let n = n.min(self.start.len() - 1);
        self.start[n] * (self.off[n] - self.off[0]).exp()
    }

    /// Seconds a step with `n` drafts computes, from those of every length;
    /// `None` before any was timed.
    pub fn secs(&self, n: usize) -> Option<f64> {
        let most =
            (0..self.seen.len()).max_by(|&a, &b| self.seen[a].1.total_cmp(&self.seen[b].1))?;
        let (ms, _) = self.seen(most)?;
        Some(ms / 1000.0 * self.relative(n) / self.relative(most))
    }

    /// Milliseconds a step with `n` drafts computed, and how many steps say so.
    pub fn seen(&self, n: usize) -> Option<(f64, f64)> {
        let &(secs, steps) = self.seen.get(n)?;
        (steps >= 1.0).then_some((1000.0 * secs / steps, steps))
    }

    /// Whether that was measured here.
    pub fn copies_seen(&self) -> bool {
        self.copies.measured()
    }

    /// Bytes a second the copies from RAM go at.
    pub fn bandwidth(&self) -> f64 {
        1.0 / self.copies.secs().max(1e-15)
    }

    /// The lengths timed say by how much the start was wrong for them; those
    /// between two of them are as wrong as both, the others as the nearest.
    fn fit(&mut self) {
        let timed: Vec<(usize, f64, f64)> = self
            .seen
            .iter()
            .enumerate()
            .filter(|(_, seen)| seen.1 >= 1.0)
            .map(|(n, &(secs, steps))| {
                let ratio = (secs / steps / self.start[n]).ln();
                (n, ratio, steps / (steps + self.trust))
            })
            .collect();
        let weight: f64 = timed.iter().map(|t| t.2).sum();
        let scale = timed.iter().map(|t| t.1 * t.2).sum::<f64>() / weight;
        for (n, off) in self.off.iter_mut().enumerate() {
            let below = timed.iter().rev().find(|t| t.0 <= n);
            let above = timed.iter().find(|t| t.0 >= n);
            let wrong = |t: &(usize, f64, f64)| (t.1 - scale) * t.2;
            *off = match (below, above) {
                (Some(a), Some(b)) if a.0 < b.0 => {
                    let along = (n - a.0) as f64 / (b.0 - a.0) as f64;
                    wrong(a) + along * (wrong(b) - wrong(a))
                }
                (Some(t), _) | (_, Some(t)) => wrong(t),
                (None, None) => 0.0,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steps(times: &mut StepTimes, n: usize, secs: f64, count: usize) {
        for _ in 0..count {
            times.record(n, secs, 0.0);
        }
    }

    #[test]
    fn what_was_measured_before_is_a_start() {
        let start = Family::Unknown.start();
        let mut first = StepTimes::new(5, start.block, &start);
        steps(&mut first, 0, 0.010, 2000);
        steps(&mut first, 5, 0.012, 2000);
        let mut again = StepTimes::new(5, start.block, &start);
        again.remember(first.times());
        assert!(
            (again.relative(5) - 1.2).abs() < 0.1,
            "{}",
            again.relative(5)
        );
        assert!(again.seen(5).unwrap().1 <= KEPT);
        // Loaded another way: the proportions, and no speed.
        let near = StepTimes::new(5, start.block, &start).like(first.times());
        assert!((near.relative(5) - 1.2).abs() < 0.1, "{}", near.relative(5));
        assert_eq!(near.seen(5), None);
        // Nothing to go by: as it would have started.
        let none = StepTimes::new(5, start.block, &start).like(&[]);
        assert_eq!(none.relative(2), 1.90);
    }

    /// While something else slows the card down the steps are timed as they
    /// are, and what is kept is the machine's own speed.
    #[test]
    fn another_speed_is_not_kept_as_the_machines() {
        let start = Family::Cuda.start();
        let mut times = StepTimes::new(5, start.block, &start);
        steps(&mut times, 2, 0.010, 1000);
        steps(&mut times, 2, 0.015, 400);
        let kept = times.times()[2];
        assert!((kept.0 / kept.1 - 0.010).abs() < 0.002, "{kept:?}");
        assert!(times.seen(2).unwrap().0 > 14.0, "{:?}", times.seen(2));
        assert!(times.moved().unwrap() > 1.3);
        // Back to it.
        steps(&mut times, 2, 0.010, 200);
        assert_eq!(times.moved(), None);
        // For good: it is the speed of the machine now.
        steps(&mut times, 2, 0.015, 6000);
        assert_eq!(times.moved(), None);
        let kept = times.times()[2];
        assert!((kept.0 / kept.1 - 0.015).abs() < 0.0005, "{kept:?}");
    }

    #[test]
    fn families_by_device_name() {
        for (name, family) in [
            ("CUDA0", Family::Cuda),
            ("ROCm1", Family::Rocm),
            ("Vulkan0", Family::Vulkan),
            ("MTL0", Family::Metal),
            ("SYCL0", Family::Unknown),
            ("", Family::Unknown),
        ] {
            assert_eq!(Family::of(Some(name)), family, "{name}");
        }
        assert_eq!(Family::of(None), Family::Cpu);
    }

    /// Every table grows with the drafts, and one nobody measured never makes
    /// drafts look cheaper than where they were measured.
    #[test]
    fn what_was_not_measured_is_cautious() {
        let cuda = Family::Cuda.start();
        for family in [
            Family::Cuda,
            Family::Rocm,
            Family::Vulkan,
            Family::Metal,
            Family::Cpu,
            Family::Unknown,
        ] {
            let start = family.start();
            for table in [start.head, start.block] {
                assert!(table.len() >= 2 && table[0] == 1.0);
                assert!(
                    (0..8).all(|n| at(table, n) < at(table, n + 1)),
                    "{family:?}"
                );
            }
            if start.cautious {
                for n in 1..8 {
                    assert!(at(start.block, n) > at(cuda.block, n), "{family:?} {n}");
                    assert!(at(start.head, n) > at(cuda.head, n), "{family:?} {n}");
                }
            }
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a / b - 1.0).abs() < 0.04
    }

    /// From the cautious start to another machine's times, with the copies
    /// taken out at the speed they turn out to have.
    #[test]
    fn it_learns_this_machine() {
        let start = Family::Unknown.start();
        let mut times = StepTimes::new(5, start.block, &start);
        assert!(close(times.relative(2), 1.90));
        let machine = |n: usize| 0.006 + 0.0012 * n as f64;
        for step in 0..3000 {
            let n = [0, 2, 5][step / 20 % 3];
            let bytes = (step * 7919 % 97) as f64 * 1.0e6;
            if step % 20 == 0 {
                times.apart();
            }
            // Something else runs now and then.
            let pause = if step % 211 == 0 { 0.2 } else { 0.0 };
            times.record(n, machine(n) + bytes / 15.0e9 + pause, bytes);
        }
        for n in [0, 2, 5] {
            let truth = machine(n) / machine(0);
            assert!(
                close(times.relative(n), truth),
                "{n}: {}",
                times.relative(n)
            );
        }
        // Between two lengths timed it is not far off either.
        assert!((times.relative(3) / (machine(3) / machine(0)) - 1.0).abs() < 0.08);
        assert!((times.bandwidth() / 15.0e9 - 1.0).abs() < 0.05);
    }

    #[test]
    fn odd_times_do_no_harm() {
        let start = Family::Cuda.start();
        let mut times = StepTimes::new(3, start.head, &start);
        for secs in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            times.record(1, secs, 0.0);
        }
        times.record(9, 0.01, 0.0);
        times.record(1, 0.01, 1.0e12);
        assert!((0..=3).all(|n| times.relative(n).is_finite() && times.relative(n) > 0.0));
    }
}
