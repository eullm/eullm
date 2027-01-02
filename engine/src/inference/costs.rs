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
            Self::Vulkan | Self::Metal | Self::Unknown => Start {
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

    /// Milliseconds a step with `n` drafts computed, and how many steps say so.
    pub fn seen(&self, n: usize) -> Option<(f64, f64)> {
        let &(secs, steps) = self.seen.get(n)?;
        (steps >= 1.0).then_some((1000.0 * secs / steps, steps))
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
