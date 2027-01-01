//! How many tokens are drafted at each step with `--mtp auto`, by an MTP head
//! or a DFlash2 draft model: the number that writes the most tokens per
//! second on this machine, with this model, on this text, none when no number
//! pays.
//!
//! A step with `n` drafts writes `1 + p1 + p1·p2 + …` tokens on average, `pi`
//! the share of i-th drafts kept among those whose predecessors were, and
//! takes a time that depends on the machine: proposing the drafts, checking
//! them (on an expert cache, with the experts the longer step reads) and
//! handing the result back. Both are measured while writing, as moving
//! averages.
//!
//! The shares come from every step, whatever its length, and weigh the last
//! hundred or so. They depend on the text far more than on the place of a draft
//! (16,000 steps of Qwen4-35B-A3B with a DFlash2 draft: 0.53 on prose, 0.84 on
//! maths, at every place), so what the first drafts do tells of the ones not
//! tried.
//!
//! The times come from probes: a few steps taken with another length, and
//! compared with the steps in use right before and right after them. Only that
//! ratio is kept. Times of different moments are never compared, because a
//! step slows down and speeds up as an expert cache fills: three drafts stayed
//! on prose for that, where two wrote 15% more (Qwen4-35B-A3B on an RTX 5070
//! Ti, prose after code).
//!
//! Changing length costs by itself: llama.cpp builds the graph of the new
//! batch size at the first step, and the GPU backend captures it at the
//! second, 13 ms in all there, as much as a step. Ten changes an answer made
//! the choice lose 3% to a fixed length. So the cost of a change is measured,
//! another length must earn it back, and probes are rare: the ratio of two
//! lengths is the machine's, and changes little.
//!
//! Comparing the speeds of stretches written with each length, the obvious
//! way, takes hundreds of steps to tell 5% apart: the tokens of a step vary
//! from one to all of them.

/// The most drafts `--mtp auto` asks an MTP head for, which makes one pass
/// per draft. On the GPUs measured a third draft pays on some models and
/// texts (Q8_0, code) and a fourth on none (`docs/engine-guide.md`).
pub const AUTO_MAX_DRAFTS: u32 = 3;
/// The same for a DFlash2 draft model, which makes one pass for them all.
pub const AUTO_MAX_BLOCK_DRAFTS: u32 = 5;

/// What one more step leaves of the ones before it, in the shares of drafts
/// kept: about the last hundred count.
const KEPT_DECAY: f64 = 0.99;
/// What a new prompt leaves of them: its text may be another.
const KEPT_AT_PROMPT: f64 = 0.1;
/// The share of drafts kept that is assumed before any was tried, and how
/// many observations that assumption is worth.
const KEPT_PRIOR: f64 = 0.7;
const PRIOR_WEIGHT: f64 = 12.0;
/// How many observations the share of all the drafts is worth in the share of
/// one place.
const POOL_WEIGHT: f64 = 30.0;
/// How much longer a step takes with 0, 1, 2, ... drafts, until measured; a
/// draft more than these adds the last difference again.
const COST_PRIOR: [f64; 3] = [1.0, 1.45, 1.65];
/// Steps timed with the length probed, and with the one in use on each side.
const PROBE_STEPS: usize = 16;
/// Steps after a change that are slower for it, and not timed with the others.
const CHANGE_STEPS: u32 = 2;
/// The least weight of a new probe in a length's time: a moving average over
/// the last few.
const PROBE_WEIGHT: f64 = 0.25;
/// How far, as a logarithm, the first probe of a length has to be from the
/// time assumed for it to replace it whole.
const FAR_OFF: f64 = 0.10;
/// Steps between two probes: at first, and at most (doubled each time).
const PROBE_FIRST: u32 = 24;
const PROBE_LAST: u32 = 1536;
/// How much better than measured a length may still be after one probe, for
/// the choice of what to probe; less with more of them.
const DOUBT: f64 = 0.06;
/// A length has to be expected this much faster than the one in use to
/// replace it, beyond what the change costs, which it is given this many
/// steps to earn back, with the way back; and the one in use to have served
/// this many steps.
const SWITCH_GAIN: f64 = 1.03;
const EARN_BACK: f64 = 200.0;
const MIN_STAY: u32 = 24;
/// Probes in a row without drafts winning before the head is put to rest.
const PROBES_TO_REST: u32 = 3;
/// Steps the head rests, the first time and at most (doubled each time).
const REST_FIRST: u32 = 4096;
const REST_LAST: u32 = 65_536;

/// Where a probe is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The length in use, and no probe under way.
    Steady,
    /// Taking steps with this length.
    Probing(usize),
    /// Back to the length in use, timing it again beside the one probed.
    Back(usize),
}

/// The choice of the draft length, step after step, for one loaded model.
#[derive(Debug)]
pub struct DraftPace {
    /// Decayed (kept, tried) of the i-th draft, among the steps whose drafts
    /// before it were all kept.
    kept: Vec<(f64, f64)>,
    /// Logarithm of the time of a step with each length, of which only the
    /// differences mean something.
    cost: Vec<f64>,
    /// Probes that measured each length; the ones in use count with them.
    probed: Vec<u32>,
    /// Seconds of a step with the length in use, a moving average.
    secs: Option<f64>,
    /// The number in use.
    now: usize,
    phase: Phase,
    /// Steps left that are slower for a change of length, or for a prompt,
    /// and whether it was a change.
    unsettled: u32,
    changed: bool,
    /// Seconds a change of length costs, a moving average; and the change
    /// under way so far.
    change_secs: f64,
    changing: f64,
    /// The last times of the length in use, up to `PROBE_STEPS`, before a
    /// probe; of the length probed; and of the one in use after it.
    before: Vec<f64>,
    during: Vec<f64>,
    after: Vec<f64>,
    /// Steps with the length in use since it was chosen or last probed.
    stayed: u32,
    until_probe: u32,
    interval: u32,
    probes_without: u32,
    /// Steps left of the head's rest; `None` while it reads along.
    resting: Option<u32>,
    rest: u32,
}

impl DraftPace {
    /// Up to `max` drafts, starting from two, or from three where five are
    /// within reach: a block drafted in one pass.
    pub fn new(max: u32) -> Self {
        let max = max as usize;
        let start = if max > AUTO_MAX_DRAFTS as usize { 3 } else { 2 };
        let cost = |n: usize| {
            let last = COST_PRIOR.len() - 1;
            let more = n.saturating_sub(last) as f64;
            (COST_PRIOR[n.min(last)] + more * (COST_PRIOR[last] - COST_PRIOR[last - 1])).ln()
        };
        Self {
            kept: vec![(0.0, 0.0); max],
            cost: (0..=max).map(cost).collect(),
            probed: vec![0; max + 1],
            secs: None,
            now: max.min(start),
            phase: Phase::Steady,
            unsettled: CHANGE_STEPS,
            changed: false,
            change_secs: 0.0,
            changing: 0.0,
            before: Vec::new(),
            during: Vec::new(),
            after: Vec::new(),
            stayed: 0,
            until_probe: PROBE_FIRST,
            interval: PROBE_FIRST,
            probes_without: 0,
            resting: None,
            rest: REST_FIRST,
        }
    }

    /// Drafts to ask for at the next step.
    pub fn drafts(&self) -> usize {
        match (self.resting, self.phase) {
            (Some(_), _) => 0,
            (None, Phase::Probing(n)) => n,
            (None, _) => self.now,
        }
    }

    /// Whether the head reads what the model reads. At rest it does not, and
    /// a step costs what it costs without a head.
    pub fn head_reads(&self) -> bool {
        self.resting.is_none()
    }

    /// A new prompt is about to be read: a rest that is over ends here, where
    /// the head can start again from what it reads. Returns whether it does.
    pub fn at_prompt(&mut self) -> bool {
        // A probe under way goes on: where every answer is a tool call of a
        // few steps, none would ever end otherwise.
        self.unsettled = self.unsettled.max(1);
        for (kept, tried) in &mut self.kept {
            *kept *= KEPT_AT_PROMPT;
            *tried *= KEPT_AT_PROMPT;
        }
        // The graph is another after a prompt in any case: a change is free.
        if self.phase == Phase::Steady && self.resting.is_none() {
            let rate = |n: usize| self.rate(n).unwrap_or(0.0);
            let best = (0..self.cost.len())
                .filter(|&n| n == self.now || self.probed[n] > 0)
                .max_by(|&a, &b| rate(a).total_cmp(&rate(b)));
            self.take(best.unwrap_or(self.now));
        }
        if self.resting != Some(0) {
            return false;
        }
        self.resting = None;
        self.phase = Phase::Steady;
        self.before.clear();
        self.probes_without = PROBES_TO_REST - 1;
        self.kept.fill((0.0, 0.0));
        self.interval = PROBE_FIRST;
        self.until_probe = PROBE_FIRST;
        true
    }

    /// A step was taken: `asked` drafts asked for, `tried` checked, the first
    /// `kept` of them kept, in `secs` seconds. Returns `true` when this step
    /// put the head to rest.
    pub fn record(&mut self, asked: usize, tried: usize, kept: usize, secs: f64) -> bool {
        if let Some(left) = self.resting.as_mut() {
            *left = left.saturating_sub(1);
            return false;
        }
        // All of them fade, seen or not: what the fifth draft did on another
        // text says little of this one.
        for (i, seen) in self.kept.iter_mut().enumerate() {
            let counted = tried > i && kept >= i;
            seen.0 = seen.0 * KEPT_DECAY + f64::from(u8::from(counted && kept > i));
            seen.1 = seen.1 * KEPT_DECAY + f64::from(u8::from(counted));
        }
        // Not a step of the length asked for: nothing to time.
        if asked != self.drafts() || !secs.is_finite() || secs <= 0.0 {
            return false;
        }
        if self.unsettled > 0 {
            self.unsettled -= 1;
            if self.changed {
                // Against the time expected of this length.
                let length = self.drafts();
                let usual = (self.cost[length] - self.cost[self.now]).exp();
                self.changing += secs - self.secs.unwrap_or(secs) * usual;
                if self.unsettled == 0 {
                    self.changed = false;
                    let cost = self.changing.max(0.0);
                    self.change_secs += 0.3 * (cost - self.change_secs);
                }
            }
            return false;
        }
        match self.phase {
            Phase::Steady => {
                self.secs = Some(self.secs.map_or(secs, |s| s + 0.1 * (secs - s)));
                if self.before.len() == PROBE_STEPS {
                    self.before.remove(0);
                }
                self.before.push(secs);
                self.stayed += 1;
                self.until_probe = self.until_probe.saturating_sub(1);
                if self.stayed >= MIN_STAY && self.settle() {
                    return false;
                }
                // A text that asks for a length never measured does not wait.
                let due = self.until_probe == 0
                    || (self.stayed >= MIN_STAY && self.faster(false).is_some());
                due && self.before.len() == PROBE_STEPS && self.start_probe()
            }
            Phase::Probing(n) => {
                self.during.push(secs);
                if self.during.len() == PROBE_STEPS {
                    self.phase = Phase::Back(n);
                    self.change();
                }
                false
            }
            Phase::Back(n) => {
                self.after.push(secs);
                self.after.len() == PROBE_STEPS && self.end_probe(n)
            }
        }
    }

    /// Tokens a step with `n` drafts writes on average.
    fn tokens(&self, n: usize) -> f64 {
        let (kept, tried) = self
            .kept
            .iter()
            .fold((0.0, 0.0), |all, seen| (all.0 + seen.0, all.1 + seen.1));
        let pool = (kept + PRIOR_WEIGHT * KEPT_PRIOR) / (tried + PRIOR_WEIGHT);
        let (mut tokens, mut all_kept) = (1.0, 1.0);
        for &(kept, tried) in &self.kept[..n] {
            all_kept *= (kept + POOL_WEIGHT * pool) / (tried + POOL_WEIGHT);
            tokens += all_kept;
        }
        tokens
    }

    /// Tokens per second to expect with `n` drafts; `None` before any step
    /// was timed.
    pub fn rate(&self, n: usize) -> Option<f64> {
        let relative = (self.cost.get(n)? - self.cost[self.now]).exp();
        Some(self.tokens(n) / (self.secs? * relative))
    }

    /// What was chosen and why, for the log: the tokens per second expected
    /// with no draft, one, two, ..., and the time lost at each change.
    pub fn summary(&self) -> String {
        let speeds: Vec<String> = (0..self.cost.len())
            .map(|n| self.rate(n).map_or("-".into(), |r| format!("{r:.1}")))
            .collect();
        let state = if self.head_reads() {
            format!("{} drafts a step", self.now)
        } else {
            "the head rests".to_string()
        };
        format!(
            "{state}; tokens/s expected with 0, 1, 2, ... drafts: {}; \
             another length costs {:.1} ms",
            speeds.join(", "),
            self.change_secs * 1000.0
        )
    }

    /// `n` is the length in use from here on.
    fn take(&mut self, n: usize) {
        if n == self.now {
            return;
        }
        let ratio = (self.cost[n] - self.cost[self.now]).exp();
        self.secs = self.secs.map(|secs| secs * ratio);
        self.now = n;
        self.stayed = 0;
        self.before.clear();
    }

    /// The next steps are of another length.
    fn change(&mut self) {
        self.unsettled = CHANGE_STEPS;
        self.changed = true;
        self.changing = 0.0;
    }

    /// The measured length expected to be faster than the one in use by enough
    /// to pay for the change; or, of those not measured yet, the one that may
    /// be.
    fn faster(&self, measured: bool) -> Option<usize> {
        let rate = |n: usize| self.rate(n).unwrap_or(0.0);
        let secs = self.secs.unwrap_or(f64::INFINITY);
        let needed = SWITCH_GAIN + 2.0 * self.change_secs / (EARN_BACK * secs);
        let needed = needed - if measured { 0.0 } else { DOUBT };
        (0..self.cost.len())
            .filter(|&n| n != self.now && (self.probed[n] > 0) == measured)
            .filter(|&n| rate(n) > rate(self.now) * needed)
            .max_by(|&a, &b| rate(a).total_cmp(&rate(b)))
    }

    /// Change length if a measured one is faster. Returns whether it did.
    fn settle(&mut self) -> bool {
        let Some(best) = self.faster(true) else {
            return false;
        };
        self.take(best);
        self.change();
        true
    }

    /// Probe the length that may be the fastest, for all that is known: the
    /// less it was measured, the more it is given. None if none may be.
    /// Returns `true` when that put the head to rest.
    fn start_probe(&mut self) -> bool {
        let hope = |n: usize| {
            let doubt = DOUBT / f64::from(self.probed[n].max(1)).sqrt();
            let unseen = if self.probed[n] == 0 { DOUBT } else { 0.0 };
            self.rate(n).unwrap_or(0.0) * (1.0 + doubt + unseen)
        };
        // Not far past what was measured.
        let near = |n: usize| n.abs_diff(self.now) <= 2 || self.probed[n] > 0;
        let next = (0..self.cost.len())
            .filter(|&n| n != self.now && near(n))
            .filter(|&n| hope(n) > self.rate(self.now).unwrap_or(0.0))
            .max_by(|&a, &b| hope(a).total_cmp(&hope(b)));
        // No drafts at all are measured first, and in any case: whether to
        // draft matters more than how much.
        let plain = self.now != 0 && self.probed[0] == 0;
        let Some(next) = plain.then_some(0).or(next) else {
            self.until_probe = PROBE_FIRST;
            return self.rest_if_useless();
        };
        self.during.clear();
        self.after.clear();
        self.phase = Phase::Probing(next);
        self.change();
        false
    }

    /// The probe of `n` is over: its time against the mean of the steps
    /// before and after it. Returns `true` when it put the head to rest.
    fn end_probe(&mut self, n: usize) -> bool {
        let around = 0.5 * (typical(&self.before).ln() + typical(&self.after).ln());
        let measured = typical(&self.during).ln() - around;
        self.probed[n] = self.probed[n].saturating_add(1);
        self.probed[self.now] = self.probed[self.now].saturating_add(1);
        let off = measured - (self.cost[n] - self.cost[self.now]);
        // The time assumed at the start counts as a probe, one of sixteen
        // steps being off by a few percent itself, unless it is plainly not
        // this machine's.
        let first = self.probed[n] == 1 && off.abs() > FAR_OFF;
        let weight = if first {
            1.0
        } else {
            (1.0 / f64::from(self.probed[n] + 1)).max(PROBE_WEIGHT)
        };
        let off = weight * off;
        // A length past it that was never measured goes along with it.
        let now = self.now;
        for m in 0..self.cost.len() {
            let past = (m > n && n > now) || (m < n && n < now && m > 0);
            if m == n || (past && self.probed[m] == 0) {
                self.cost[m] += off;
            }
        }
        self.phase = Phase::Steady;
        std::mem::swap(&mut self.before, &mut self.after);
        self.stayed = self.stayed.max(MIN_STAY);
        self.until_probe = self.interval;
        self.interval = (self.interval * 2).min(PROBE_LAST);
        self.settle();
        self.rest_if_useless()
    }

    /// What to probe was looked at: if no drafts are in use again, put the
    /// head to rest. Returns whether it did.
    fn rest_if_useless(&mut self) -> bool {
        self.probes_without = if self.now == 0 {
            self.probes_without + 1
        } else {
            0
        };
        if self.now != 0 {
            self.rest = REST_FIRST;
        }
        if self.probes_without < PROBES_TO_REST {
            return false;
        }
        self.resting = Some(self.rest);
        self.rest = (self.rest * 2).min(REST_LAST);
        true
    }
}

/// The time of a step among those timed: their mean without the slowest, held
/// up perhaps by something else.
fn typical(steps: &[f64]) -> f64 {
    let slowest = steps.iter().copied().fold(0.0, f64::max);
    let others = steps.len().saturating_sub(1).max(1) as f64;
    let rest = steps.iter().sum::<f64>() - slowest;
    if steps.len() > 1 {
        rest / others
    } else {
        slowest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The most drafts a `World` knows the cost of.
    const MOST: usize = 5;

    /// A machine and a text: seconds of a step by drafts, and how often each
    /// draft is kept once those before it were.
    struct World {
        secs: [f64; MOST + 1],
        kept: [f64; MOST],
        seed: u64,
        /// Seconds the first and the second step after a change of length take
        /// beside, the length of the last step, and the steps since a change.
        change: [f64; 2],
        last: usize,
        since: usize,
        /// Tokens written and seconds spent.
        tokens: f64,
        time: f64,
    }

    impl World {
        fn new(secs: [f64; MOST + 1], kept: [f64; MOST]) -> Self {
            Self {
                secs,
                kept,
                seed: 7,
                change: [0.0; 2],
                last: usize::MAX,
                since: 2,
                tokens: 0.0,
                time: 0.0,
            }
        }

        fn random(&mut self) -> f64 {
            // splitmix64
            self.seed = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }

        /// `steps` steps, each `slow(step)` times as long; how many were
        /// taken with each length.
        fn write(
            &mut self,
            pace: &mut DraftPace,
            steps: u32,
            slow: impl Fn(u32) -> f64,
        ) -> [u32; MOST + 1] {
            let mut used = [0; MOST + 1];
            for step in 0..steps {
                let n = pace.drafts();
                used[n] += 1;
                let mut kept = 0;
                while kept < n && self.random() < self.kept[kept] {
                    kept += 1;
                }
                let jitter = 0.95 + 0.1 * self.random();
                self.since = if n == self.last { self.since + 1 } else { 0 };
                self.last = n;
                let change = self.change.get(self.since).copied().unwrap_or(0.0);
                let secs = self.secs[n] * slow(step) * jitter + change;
                pace.record(n, n, kept, secs);
                self.tokens += 1.0 + kept as f64;
                self.time += secs;
            }
            used
        }

        fn rate(&self) -> f64 {
            self.tokens / self.time
        }

        fn ideal(&self, n: usize) -> f64 {
            let (mut tokens, mut all) = (1.0, 1.0);
            for share in &self.kept[..n] {
                all *= share;
                tokens += all;
            }
            tokens / self.secs[n]
        }
    }

    const STEADY: fn(u32) -> f64 = |_| 1.0;

    /// Qwen3.5-9B on an RTX 5070 Ti, prose: two drafts, or one, and close to
    /// the best of them once the visits are paid.
    #[test]
    fn it_settles_on_the_length_that_writes_fastest() {
        let mut world = World::new(
            [9.1e-3, 12.5e-3, 14.0e-3, 19.0e-3, 23.0e-3, 27.0e-3],
            [0.8, 0.75, 0.7, 0.7, 0.7],
        );
        let mut pace = DraftPace::new(3);
        assert_eq!(pace.drafts(), 2);
        let used = world.write(&mut pace, 3000, STEADY);
        assert!(used[2] > 2700, "{used:?}");
        assert!(world.rate() > 0.97 * world.ideal(2), "{}", world.rate());
    }

    /// Text changes under it: three drafts on code, one on hard prose.
    #[test]
    fn it_follows_the_text() {
        let mut world = World::new(
            [9.0e-3, 11.0e-3, 13.0e-3, 14.5e-3, 18.5e-3, 22.5e-3],
            [0.95, 0.93, 0.92, 0.92, 0.92],
        );
        let mut pace = DraftPace::new(3);
        world.write(&mut pace, 600, STEADY);
        assert_eq!(pace.drafts(), 3);
        world.kept = [0.55, 0.25, 0.2, 0.2, 0.2];
        world.write(&mut pace, 600, STEADY);
        assert_eq!(pace.drafts(), 1);
        world.kept = [0.95, 0.93, 0.92, 0.92, 0.92];
        world.write(&mut pace, 600, STEADY);
        assert_eq!(pace.drafts(), 3);
    }

    /// Prose after code, each text slow at its start while the expert cache
    /// reads its experts, and then faster: the length in use must not look
    /// fast for that. Three drafts stayed on prose, 135 tokens/s where 156
    /// were possible.
    #[test]
    fn times_of_different_moments_are_not_compared() {
        for seed in 0..50 {
            let secs = [7.5e-3, 10.6e-3, 12.9e-3, 15.0e-3, 19.0e-3, 23.0e-3];
            let mut world = World::new(secs, [0.95, 0.93, 0.92, 0.4, 0.4]);
            world.seed = seed;
            let mut pace = DraftPace::new(3);
            let slow = |step: u32| if step < 150 { 1.5 } else { 1.0 };
            world.write(&mut pace, 500, slow);
            assert_eq!(pace.now, 3, "code, seed {seed}");
            pace.at_prompt();
            world.kept = [0.6, 0.45, 0.3, 0.3, 0.3];
            world.write(&mut pace, 400, slow);
            assert!(
                pace.now == 1 || pace.now == 2,
                "{} on prose, seed {seed}",
                pace.now
            );
        }
    }

    /// Answers all shorter than the wait at their start, as tool calls are:
    /// the lengths are timed again all the same.
    #[test]
    fn short_answers_do_not_put_off_the_rounds_for_ever() {
        let mut world = World::new(
            [7.5e-3, 10.6e-3, 12.9e-3, 15.0e-3, 19.0e-3, 23.0e-3],
            [0.7, 0.6, 0.5, 0.5, 0.5],
        );
        let mut pace = DraftPace::new(3);
        for _ in 0..200 {
            pace.at_prompt();
            world.write(&mut pace, 20, STEADY);
        }
        let probes: u32 = pace.probed.iter().sum();
        assert!(probes >= 10, "{probes} probes");
    }

    /// Whatever the machine does at the start of an answer, drafting pays
    /// here and the head is never put to rest.
    #[test]
    fn slow_starts_do_not_put_a_head_that_pays_to_rest() {
        for seed in 0..200 {
            let mut world = World::new(
                [7.5e-3, 10.6e-3, 12.9e-3, 15.0e-3, 19.0e-3, 23.0e-3],
                [0.63, 0.56, 0.45, 0.45, 0.45],
            );
            world.seed = seed;
            let mut pace = DraftPace::new(3);
            for _ in 0..4 {
                pace.at_prompt();
                world.write(&mut pace, 900, |step| 1.0 + (-f64::from(step) / 60.0).exp());
                assert!(pace.head_reads(), "seed {seed}");
            }
        }
    }

    /// A small model on a CPU, where a draft costs nearly a token: the head
    /// is put to rest, the text is written as without it, and it tries again
    /// only at a prompt once the rest is over, for a round.
    #[test]
    fn it_stops_where_drafting_does_not_pay() {
        let mut world = World::new(
            [50e-3, 85e-3, 118e-3, 150e-3, 154.0e-3, 158.0e-3],
            [0.5, 0.45, 0.4, 0.4, 0.4],
        );
        let mut pace = DraftPace::new(3);
        world.write(&mut pace, 200, STEADY);
        assert!(!pace.head_reads());
        assert_eq!(pace.drafts(), 0);
        assert!(!pace.at_prompt(), "the rest is not over");
        world.write(&mut pace, REST_FIRST, STEADY);
        assert!(!pace.head_reads(), "it wakes only where a prompt is read");
        assert!(pace.at_prompt());
        assert!(pace.head_reads());
        world.write(&mut pace, 80, STEADY);
        assert!(!pace.head_reads(), "one probe is enough the second time");
        world.write(&mut pace, REST_FIRST, STEADY);
        assert!(!pace.at_prompt(), "the second rest is longer");
    }

    /// An expert cache that fills while the first answer is written makes
    /// every step faster than the one before: the last length visited is not
    /// taken for the fastest, and the head is not put to rest for it.
    #[test]
    fn a_machine_that_warms_up_does_not_turn_drafting_off() {
        for seed in 0..50 {
            let mut world = World::new(
                [7.5e-3, 9.5e-3, 11.0e-3, 14.0e-3, 18.0e-3, 22.0e-3],
                [0.8, 0.7, 0.65, 0.65, 0.65],
            );
            world.seed = seed;
            let mut pace = DraftPace::new(3);
            let warming = |step: u32| 1.0 + 3.0 * (-f64::from(step) / 25.0).exp();
            world.write(&mut pace, 300, warming);
            assert!(pace.head_reads(), "seed {seed}");
            // The choice, not a length being visited at that step.
            while pace.phase != Phase::Steady {
                world.write(&mut pace, 1, STEADY);
            }
            assert_eq!(pace.drafts(), 2, "seed {seed}");
        }
    }

    /// One step held up (another program, a page read from disk) does not
    /// change the choice.
    #[test]
    fn a_single_slow_step_changes_nothing() {
        let mut world = World::new(
            [9.1e-3, 12.5e-3, 14.0e-3, 19.0e-3, 23.0e-3, 27.0e-3],
            [0.85, 0.8, 0.7, 0.7, 0.7],
        );
        let mut pace = DraftPace::new(3);
        world.write(&mut pace, 60, STEADY);
        let before = pace.drafts();
        assert_eq!(before, 2);
        pace.record(2, 2, 1, 4.0);
        assert_eq!(pace.drafts(), before);
    }

    /// With one draft at most there is nothing past it to visit.
    #[test]
    fn a_lower_maximum_is_respected() {
        let mut world = World::new(
            [9.0e-3, 9.1e-3, 9.2e-3, 9.3e-3, 13.3e-3, 17.3e-3],
            [0.9, 0.9, 0.9, 0.9, 0.9],
        );
        let mut pace = DraftPace::new(1);
        let used = world.write(&mut pace, 500, STEADY);
        assert_eq!((used[2], used[3]), (0, 0));
        assert!(used[1] > 440, "{used:?}");
    }

    /// A DFlash2 draft on Qwen4-35B-A3B and an RTX 5070 Ti, four texts in
    /// turn with the times and shares measured there, where the two steps
    /// after a change of length take 5 and 8 ms more: written faster than with
    /// three drafts always, the best single length, and with few changes. Ten
    /// of them an answer cost 3%.
    #[test]
    fn four_texts_are_written_faster_than_with_any_one_length() {
        let texts = [
            ([7.4, 10.6, 11.6, 13.2, 14.5, 15.8], 0.53),
            ([7.4, 10.9, 12.0, 13.8, 15.2, 16.7], 0.65),
            ([7.6, 11.2, 12.7, 14.4, 16.1, 17.7], 0.84),
            ([8.0, 12.3, 14.0, 15.9, 17.7, 19.6], 0.83),
        ];
        let (mut gain, mut changes) = (0.0, 0);
        for seed in 0..50 {
            let mut pace = DraftPace::new(5);
            let mut world = World::new([7.5e-3; 6], [0.5; 5]);
            world.change = [5e-3, 8e-3];
            world.seed = seed;
            for (ms, kept) in texts.iter().cycle().take(20) {
                world.secs = ms.map(|ms| ms / 1000.0);
                world.kept = [*kept; 5];
                (world.tokens, world.time) = (0.0, 0.0);
                pace.at_prompt();
                while world.tokens < 800.0 {
                    world.write(&mut pace, 1, STEADY);
                    changes += u32::from(world.since == 0);
                }
                gain += (world.rate() / world.ideal(3)).ln();
            }
        }
        let gain = (gain / 1000.0).exp();
        assert!(gain > 1.01, "{gain}");
        assert!(changes < 2 * 1000, "{changes} changes in 1000 answers");
    }
}
