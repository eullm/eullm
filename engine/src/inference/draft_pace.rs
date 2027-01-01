//! How many tokens the MTP head drafts at each step with `--mtp auto`: the
//! number that writes the most tokens per second on this machine, with this
//! model, on this text, none when no number pays.
//!
//! A step with `n` drafts writes `1 + p1 + p1·p2 + …` tokens on average, `pi`
//! the share of i-th drafts kept among those whose predecessors were, and
//! takes a time that depends on the machine. Both are measured while writing.
//! The shares come from every step, whatever its length, so a change of text
//! (prose to code) shows within a hundred tokens; the times from rounds of
//! short visits to every length, repeated less and less often.
//!
//! Only times of the same round are compared. A step takes longer while an
//! expert cache fills, after a change of text above all, and then less: a
//! time kept up to date for the length in use, against one of another length
//! from a slower moment, kept three drafts on prose where two write 15% more
//! (Qwen4-35B-A3B on an RTX 5070 Ti, prose after code). A round goes through
//! the lengths and back, so that a machine that speeds up or slows down
//! meanwhile favours none.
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
/// Weight of a new round in the times, from the third on. The second replaces
/// the first, taken while the model was writing its first tokens.
const ROUND_WEIGHT: f64 = 0.5;
/// The share of first drafts kept that is assumed before any was tried.
const KEPT_PRIOR: f64 = 0.75;
/// How many observations that assumption is worth. With 2, a few unlucky
/// drafts in the first tokens could put the head to rest where it pays.
const PRIOR_WEIGHT: f64 = 8.0;
/// Timed steps of a visit to a length, two visits in a round; one more before
/// them is not timed, the one that builds the graph of the new batch size.
const VISIT_STEPS: u32 = 4;
/// Steps of an answer before a round that is due starts: the first ones read
/// the experts of a new text.
const ANSWER_START: u32 = 32;
/// Steps a round that is due waits at most, where every answer is shorter
/// than that (tool calls).
const WAIT_LAST: u32 = 128;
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
    /// Seconds a step takes, by the number of drafts asked for: what the
    /// rounds so far say together, on the speed of the last one.
    secs: Vec<Option<f64>>,
    /// The steps timed in the round under way.
    timed: Vec<Vec<f64>>,
    /// Rounds finished.
    rounds: u32,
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
    /// Steps of the answer under way, and of the wait of a round that is due.
    answer_steps: u32,
    waited: u32,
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
            timed: vec![Vec::new(); max + 1],
            rounds: 0,
            now: max.min(2),
            unsettled: true,
            round: Vec::new(),
            visit_left: 0,
            until_round: 0,
            refresh: REFRESH_FIRST,
            answer_steps: 0,
            waited: 0,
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
        self.answer_steps = 0;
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
        self.answer_steps = self.answer_steps.saturating_add(1);
        for (i, seen) in self.kept.iter_mut().enumerate().take(tried.min(kept + 1)) {
            seen.0 = seen.0 * KEPT_DECAY + f64::from(u8::from(kept > i));
            seen.1 = seen.1 * KEPT_DECAY + 1.0;
        }
        if self.visit_left == 0 {
            self.until_round = self.until_round.saturating_sub(1);
            let due = self.until_round == 0;
            self.waited += u32::from(due);
            if due && (self.answer_steps > ANSWER_START || self.waited > WAIT_LAST) {
                self.start_round();
            } else {
                self.settle();
            }
            return false;
        }
        // Not a step of the length visited: nothing to time.
        if asked != self.now || !secs.is_finite() || secs <= 0.0 {
            return false;
        }
        if self.unsettled {
            self.unsettled = false;
            return false;
        }
        self.timed[asked].push(secs);
        self.visit_left -= 1;
        self.visit_left == 0 && self.next_visit()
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

    /// What was chosen and why, for the log: the tokens per second expected
    /// with no draft, one, two, ...
    pub fn summary(&self) -> String {
        let speeds: Vec<String> = (0..self.secs.len())
            .map(|n| self.rate(n).map_or("-".into(), |r| format!("{r:.1}")))
            .collect();
        let state = if self.head_reads() {
            format!("{} drafts a step", self.now)
        } else {
            "the head rests".to_string()
        };
        format!(
            "{state}; tokens/s expected with 0, 1, 2, ... drafts: {}",
            speeds.join(", ")
        )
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
    /// fewer, one more, and none; then back.
    fn start_round(&mut self) {
        let mut order: Vec<usize> = (0..self.secs.len()).collect();
        let now = self.now;
        order.sort_by_key(|&n| (n == 0 && now != 0, n.abs_diff(now), n));
        self.round = order.iter().chain(order.iter().rev()).copied().collect();
        self.timed.iter_mut().for_each(Vec::clear);
        self.waited = 0;
        self.next_visit();
    }

    /// The times of a finished round, into those of the rounds before: these
    /// are first brought to the speed of this one, so that what is averaged
    /// is how the lengths compare.
    fn read_round(&mut self) {
        let round: Vec<f64> = self.timed.iter().map(|steps| typical(steps)).collect();
        let before: Option<Vec<f64>> = self.secs.iter().copied().collect();
        self.secs = match before {
            Some(before) if self.rounds >= 2 => {
                let speed = round.iter().sum::<f64>() / before.iter().sum::<f64>();
                let mixed = before.iter().zip(&round);
                mixed
                    .map(|(old, new)| Some(old * speed + ROUND_WEIGHT * (new - old * speed)))
                    .collect()
            }
            _ => round.into_iter().map(Some).collect(),
        };
        self.rounds += 1;
    }

    /// The next length of the round, or the end of it. Returns `true` when
    /// the round ended with the head put to rest.
    fn next_visit(&mut self) -> bool {
        if let Some(n) = self.round.pop() {
            self.use_length(n);
            self.visit_left = VISIT_STEPS;
            return false;
        }
        self.read_round();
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

    /// Prose after code, where every round of visits fell in a slow moment (an
    /// expert cache reading the new text's experts) and the steps after it
    /// were faster: the length in use must not look fast for that. Three
    /// drafts stayed on prose, 135 tokens/s where 156 were possible.
    #[test]
    fn times_of_different_moments_are_not_compared() {
        for seed in 0..50 {
            let mut world = World::new([7.5e-3, 10.6e-3, 12.9e-3, 15.0e-3], [0.95, 0.93, 0.92]);
            world.seed = seed;
            let mut pace = DraftPace::new(3);
            let mut write = |kept: [f64; 3], steps: u32| {
                world.kept = kept;
                for _ in 0..steps {
                    let slow = if pace.visit_left > 0 { 1.5 } else { 1.0 };
                    world.write(&mut pace, 1, |_| slow);
                }
                pace.drafts()
            };
            assert_eq!(write([0.95, 0.93, 0.92], 500), 3, "code, seed {seed}");
            let prose = write([0.6, 0.45, 0.3], 400);
            assert!(prose == 1 || prose == 2, "{prose} on prose, seed {seed}");
        }
    }

    /// Answers all shorter than the wait at their start, as tool calls are:
    /// the lengths are timed again all the same.
    #[test]
    fn short_answers_do_not_put_off_the_rounds_for_ever() {
        let mut world = World::new([7.5e-3, 10.6e-3, 12.9e-3, 15.0e-3], [0.7, 0.6, 0.5]);
        let mut pace = DraftPace::new(3);
        for _ in 0..200 {
            pace.at_prompt();
            world.write(&mut pace, 20, STEADY);
        }
        assert!(pace.rounds >= 5, "{} rounds", pace.rounds);
    }

    /// Whatever the machine does at the start of an answer, drafting pays
    /// here and the head is never put to rest.
    #[test]
    fn slow_starts_do_not_put_a_head_that_pays_to_rest() {
        for seed in 0..200 {
            let mut world = World::new([7.5e-3, 10.6e-3, 12.9e-3, 15.0e-3], [0.63, 0.56, 0.45]);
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
        for seed in 0..50 {
            let mut world = World::new([7.5e-3, 9.5e-3, 11.0e-3, 14.0e-3], [0.8, 0.7, 0.65]);
            world.seed = seed;
            let mut pace = DraftPace::new(3);
            let warming = |step: u32| 1.0 + 3.0 * (-f64::from(step) / 25.0).exp();
            world.write(&mut pace, 300, warming);
            assert!(pace.head_reads(), "seed {seed}");
            // The choice, not a length being visited at that step.
            while pace.visit_left > 0 {
                world.write(&mut pace, 1, STEADY);
            }
            assert_eq!(pace.drafts(), 2, "seed {seed}");
        }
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
