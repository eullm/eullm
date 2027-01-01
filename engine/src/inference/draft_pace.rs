//! How many tokens the MTP head drafts at each step with `--mtp auto`: the
//! number that writes the most tokens per second on this machine, with this
//! model, on this text, none when no number pays.
//!
//! A step with `n` drafts writes `1 + p1 + p1·p2 + …` tokens on average, `pi`
//! the share of i-th drafts kept among those whose predecessors were, and
//! takes a time that depends on the machine. Both are measured while writing.
//! The shares come from every step, whatever its length, so a change of text
//! (prose to code) shows within a hundred tokens; the times from short visits
//! to each length, repeated less and less often, since they move slowly.
//!
//! Comparing the speeds of stretches written with each length, the obvious
//! way, takes hundreds of steps to tell 5% apart: the tokens of a step vary
//! from one to all of them.

/// The most drafts `--mtp auto` tries. On the GPUs measured a third draft
/// pays on some models and texts (Q8_0, code) and a fourth on none
/// (`docs/engine-guide.md`).
pub const AUTO_MAX_DRAFTS: u32 = 3;

/// What one more observation leaves of the ones before it, in the shares of
/// drafts kept: about the last hundred count.
const KEPT_DECAY: f64 = 0.99;
/// Weight of a new step in the time of its length.
const TIME_WEIGHT: f64 = 0.2;
/// The share of first drafts kept that is assumed before any was tried.
const KEPT_PRIOR: f64 = 0.75;
/// How many observations that assumption is worth.
const PRIOR_WEIGHT: f64 = 2.0;
/// Timed steps of a visit to a length; one more before them is not timed,
/// the one that builds the graph of the new batch size.
const VISIT_STEPS: u32 = 6;
/// Steps between two rounds of visits: the first interval, doubled at each
/// round up to the last. The first is short because an expert cache is still
/// filling when a model starts to write.
const REFRESH_FIRST: u32 = 64;
const REFRESH_LAST: u32 = 1024;
/// A length has to be this much faster than the one in use to replace it.
const SWITCH_GAIN: f64 = 1.02;
/// Rounds in a row without drafts winning before the head is put to rest.
const ROUNDS_TO_REST: u32 = 2;
/// Steps the head rests, the first time and at most (doubled each time).
const REST_FIRST: u32 = 4096;
const REST_LAST: u32 = 65_536;

/// The choice of the draft length, step after step, for one loaded model.
#[derive(Debug)]
pub struct DraftPace {
    /// Decayed (kept, tried) of the i-th draft, among the steps whose drafts
    /// before it were all kept.
    kept: Vec<(f64, f64)>,
    /// Seconds a step takes, by the number of drafts asked for.
    secs: Vec<Option<f64>>,
    /// The number in use.
    now: usize,
    /// The next step is the first with this number, or after a prompt.
    unsettled: bool,
    /// Lengths still to visit in this round, the next one last.
    round: Vec<usize>,
    /// Timed steps left of the visit under way.
    visit_left: u32,
    /// Steps until the next round, and the interval after it.
    until_round: u32,
    refresh: u32,
    rounds_without: u32,
    /// Steps left of the head's rest; `None` while it reads along.
    resting: Option<u32>,
    rest: u32,
}

impl DraftPace {
    /// Up to `max` drafts, starting from two.
    pub fn new(max: u32) -> Self {
        let max = max as usize;
        let mut pace = Self {
            kept: vec![(0.0, 0.0); max],
            secs: vec![None; max + 1],
            now: max.min(2),
            unsettled: true,
            round: Vec::new(),
            visit_left: 0,
            until_round: 0,
            refresh: REFRESH_FIRST,
            rounds_without: 0,
            resting: None,
            rest: REST_FIRST,
        };
        pace.start_round();
        pace
    }

    /// Drafts to ask for at the next step.
    pub fn drafts(&self) -> usize {
        if self.resting.is_some() { 0 } else { self.now }
    }

    /// Whether the head reads what the model reads. At rest it does not, and
    /// a step costs what it costs without a head.
    pub fn head_reads(&self) -> bool {
        self.resting.is_none()
    }

    /// A new prompt is about to be read: a rest that is over ends here, where
    /// the head can start again from what it reads. Returns whether it does.
    pub fn at_prompt(&mut self) -> bool {
        self.unsettled = true;
        if self.resting != Some(0) {
            return false;
        }
        self.resting = None;
        self.rounds_without = ROUNDS_TO_REST - 1;
        self.refresh = REFRESH_FIRST;
        self.kept.fill((0.0, 0.0));
        self.start_round();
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
        for (i, seen) in self.kept.iter_mut().enumerate().take(tried.min(kept + 1)) {
            seen.0 = seen.0 * KEPT_DECAY + f64::from(u8::from(kept > i));
            seen.1 = seen.1 * KEPT_DECAY + 1.0;
        }
        // Not a step of the length in use: nothing to time.
        if asked != self.now || !secs.is_finite() || secs <= 0.0 {
            return false;
        }
        if self.unsettled {
            self.unsettled = false;
            return false;
        }
        let visiting = self.visit_left > 0;
        let first_of_visit = visiting && self.visit_left == VISIT_STEPS;
        self.secs[asked] = Some(match self.secs[asked] {
            // A step held up by something else counts for a slow one, no more.
            Some(before) if !first_of_visit => {
                before + TIME_WEIGHT * (secs.min(before * 1.5) - before)
            }
            _ => secs,
        });
        if visiting {
            self.visit_left -= 1;
            return self.visit_left == 0 && self.next_visit();
        }
        self.until_round = self.until_round.saturating_sub(1);
        if self.until_round == 0 {
            self.start_round();
        } else {
            self.settle();
        }
        false
    }

    /// Tokens per second to expect with `n` drafts; `None` before that length
    /// was timed.
    pub fn rate(&self, n: usize) -> Option<f64> {
        let secs = (*self.secs.get(n)?)?;
        let (mut tokens, mut all_kept, mut before) = (1.0, 1.0, KEPT_PRIOR);
        for &(kept, tried) in &self.kept[..n] {
            // Little seen, a draft is taken to be kept as the one before it.
            let share = (kept + PRIOR_WEIGHT * before) / (tried + PRIOR_WEIGHT);
            all_kept *= share;
            tokens += all_kept;
            before = share;
        }
        Some(tokens / secs)
    }

    fn best(&self) -> usize {
        let rate = |n: usize| self.rate(n).unwrap_or(0.0);
        (0..self.secs.len()).fold(self.now, |best, n| {
            let needed = if best == self.now { SWITCH_GAIN } else { 1.0 };
            if rate(n) > rate(best) * needed {
                n
            } else {
                best
            }
        })
    }

    fn use_length(&mut self, n: usize) {
        self.unsettled |= n != self.now;
        self.now = n;
    }

    fn settle(&mut self) {
        self.use_length(self.best());
    }

    /// Visit every length again, the one in use first: from there one draft
    /// fewer, one more, and none.
    fn start_round(&mut self) {
        let mut order: Vec<usize> = (0..self.secs.len()).collect();
        let now = self.now;
        order.sort_by_key(|&n| (n == 0 && now != 0, n.abs_diff(now), n));
        order.reverse();
        self.round = order;
        self.next_visit();
    }

    /// The next length of the round, or the end of it. Returns `true` when
    /// the round ended with the head put to rest.
    fn next_visit(&mut self) -> bool {
        if let Some(n) = self.round.pop() {
            self.use_length(n);
            self.visit_left = VISIT_STEPS;
            return false;
        }
        self.settle();
        self.until_round = self.refresh;
        self.refresh = (self.refresh * 2).min(REFRESH_LAST);
        self.rounds_without = if self.now == 0 {
            self.rounds_without + 1
        } else {
            0
        };
        if self.now != 0 {
            self.rest = REST_FIRST;
        }
        if self.rounds_without < ROUNDS_TO_REST {
            return false;
        }
        self.resting = Some(self.rest);
        self.rest = (self.rest * 2).min(REST_LAST);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine and a text: seconds of a step by drafts, and how often each
    /// draft is kept once those before it were.
    struct World {
        secs: [f64; 4],
        kept: [f64; 3],
        seed: u64,
        /// Tokens written and seconds spent.
        tokens: f64,
        time: f64,
    }

    impl World {
        fn new(secs: [f64; 4], kept: [f64; 3]) -> Self {
            Self {
                secs,
                kept,
                seed: 7,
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
        ) -> [u32; 4] {
            let mut used = [0; 4];
            for step in 0..steps {
                let n = pace.drafts();
                used[n] += 1;
                let mut kept = 0;
                while kept < n && self.random() < self.kept[kept] {
                    kept += 1;
                }
                let jitter = 0.95 + 0.1 * self.random();
                let secs = self.secs[n] * slow(step) * jitter;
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
        let mut world = World::new([9.1e-3, 12.5e-3, 14.0e-3, 19.0e-3], [0.8, 0.75, 0.7]);
        let mut pace = DraftPace::new(3);
        assert_eq!(pace.drafts(), 2);
        let used = world.write(&mut pace, 3000, STEADY);
        assert!(used[2] > 2700, "{used:?}");
        assert!(world.rate() > 0.97 * world.ideal(2), "{}", world.rate());
    }

    /// Text changes under it: three drafts on code, one on hard prose.
    #[test]
    fn it_follows_the_text() {
        let mut world = World::new([9.0e-3, 11.0e-3, 13.0e-3, 14.5e-3], [0.95, 0.93, 0.92]);
        let mut pace = DraftPace::new(3);
        world.write(&mut pace, 600, STEADY);
        assert_eq!(pace.drafts(), 3);
        world.kept = [0.55, 0.25, 0.2];
        world.write(&mut pace, 600, STEADY);
        assert_eq!(pace.drafts(), 1);
        world.kept = [0.95, 0.93, 0.92];
        world.write(&mut pace, 600, STEADY);
        assert_eq!(pace.drafts(), 3);
    }

    /// A small model on a CPU, where a draft costs nearly a token: the head
    /// is put to rest, the text is written as without it, and it tries again
    /// only at a prompt once the rest is over, for a round.
    #[test]
    fn it_stops_where_drafting_does_not_pay() {
        let mut world = World::new([50e-3, 85e-3, 118e-3, 150e-3], [0.5, 0.45, 0.4]);
        let mut pace = DraftPace::new(3);
        world.write(&mut pace, 200, STEADY);
        assert!(!pace.head_reads());
        assert_eq!(pace.drafts(), 0);
        assert!(!pace.at_prompt(), "the rest is not over");
        world.write(&mut pace, REST_FIRST, STEADY);
        assert!(!pace.head_reads(), "it wakes only where a prompt is read");
        assert!(pace.at_prompt());
        assert!(pace.head_reads());
        world.write(&mut pace, 40, STEADY);
        assert!(!pace.head_reads(), "one round is enough the second time");
        world.write(&mut pace, REST_FIRST, STEADY);
        assert!(!pace.at_prompt(), "the second rest is longer");
    }

    /// An expert cache that fills while the first answer is written makes
    /// every step faster than the one before: the last length visited is not
    /// taken for the fastest, and the head is not put to rest for it.
    #[test]
    fn a_machine_that_warms_up_does_not_turn_drafting_off() {
        let mut world = World::new([7.5e-3, 9.5e-3, 11.0e-3, 14.0e-3], [0.8, 0.7, 0.65]);
        let mut pace = DraftPace::new(3);
        world.write(&mut pace, 300, |step| {
            1.0 + 3.0 * (-f64::from(step) / 25.0).exp()
        });
        assert!(pace.head_reads());
        assert_eq!(pace.drafts(), 2);
    }

    /// One step held up (another program, a page read from disk) does not
    /// change the choice.
    #[test]
    fn a_single_slow_step_changes_nothing() {
        let mut world = World::new([9.1e-3, 12.5e-3, 14.0e-3, 19.0e-3], [0.85, 0.8, 0.7]);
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
        let mut world = World::new([9.0e-3, 9.1e-3, 9.2e-3, 9.3e-3], [0.9, 0.9, 0.9]);
        let mut pace = DraftPace::new(1);
        let used = world.write(&mut pace, 500, STEADY);
        assert_eq!((used[2], used[3]), (0, 0));
        assert!(used[1] > 440, "{used:?}");
    }
}
