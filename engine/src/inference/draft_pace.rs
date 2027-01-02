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
//! sixty or so. They depend on the text far more than on the place of a draft
//! (16,000 steps of Qwen4-35B-A3B with a DFlash2 draft: 0.53 on prose, 0.84 on
//! maths, at every place), so what the first drafts do tells of the ones not
//! tried.
//!
//! The time of a step is two things. What it computes is the length's: 10.3
//! ms with two drafts, 11.3 with three, 13.4 with five, on every text
//! (Qwen4-35B-A3B on an RTX 5070 Ti). The experts it copies from RAM are the
//! text's and the moment's, and come in bursts: up to half the step. Taken
//! together, three drafts measured while the expert cache filled looked
//! slower than four measured after, and were never used again, for 5,000
//! steps. So the bytes copied are taken out of the time, by what a byte is
//! seen to cost, and put back for every length alike, a little more for the
//! longer ones.
//!
//! What a length computes comes from probes: a few steps taken with it, and
//! compared with the steps in use right before and right after. Only that
//! ratio is kept, with how uncertain it is, and a noisy probe changes it
//! little. Lengths near each other correct each other. The doubt grows again
//! with time, and now and then an answer starts with the length least certain:
//! none stays ruled out.
//!
//! Changing length costs by itself: llama.cpp builds the graph of the new
//! batch size at the first step, and the GPU backend captures it at the
//! second, 13 ms in all there, as much as a step. Ten changes an answer made
//! the choice lose 3% to a fixed length. So the cost of a change is measured,
//! and another length must earn it back; at a new prompt it is free, the graph
//! being another there in any case.
//!
//! Comparing the speeds of stretches written with each length, the obvious
//! way, takes hundreds of steps to tell 5% apart: the tokens of a step vary
//! from one to all of them.

use super::costs::{self, CopyCost, Start};
use super::profile::{Mean, Pace};

/// The most drafts `--mtp auto` asks an MTP head for, which makes one pass
/// per draft. On the GPUs measured a third draft pays on some models and
/// texts (Q8_0, code) and a fourth on none (`docs/engine-guide.md`).
pub const AUTO_MAX_DRAFTS: u32 = 3;
/// The same for a DFlash2 draft model, which makes one pass for them all.
pub const AUTO_MAX_BLOCK_DRAFTS: u32 = 5;

/// What one more step leaves of the ones before it, in the shares of drafts
/// kept: about the last sixty count.
const KEPT_DECAY: f64 = 0.985;
/// What a new prompt leaves of them: its text may be another.
const KEPT_AT_PROMPT: f64 = 0.1;
/// The share of drafts kept that is assumed before any was tried, and how
/// many observations that assumption is worth.
const KEPT_PRIOR: f64 = 0.7;
const PRIOR_WEIGHT: f64 = 12.0;
/// How many observations the share of all the drafts is worth in the share of
/// one place.
const POOL_WEIGHT: f64 = 30.0;
/// Steps timed with the length probed, and with the one in use on each side.
const PROBE_STEPS: usize = 16;
/// Steps after a change that are slower for it, and not timed with the others.
const CHANGE_STEPS: u32 = 2;
/// How far the times assumed may be from this machine's, as standard
/// deviations of a logarithm: of what the first draft adds, of what each one
/// more does, and of each length by itself.
const DOUBT_FIRST: f64 = 0.3;
const DOUBT_MORE: f64 = 0.1;
const DOUBT_EACH: f64 = 0.06;
/// How many times more where no machine of the kind was measured.
const DOUBT_CAUTIOUS: f64 = 1.5;
/// Of the doubt there is before any measure, how much is added to that of
/// times measured at another start of the engine, and of those of the model
/// loaded another way.
const AGAIN: f64 = 0.05;
const ANOTHER_WAY: f64 = 0.5;
/// What a length's time may drift from one probe to the next.
const DRIFT: f64 = 0.02;
/// The least a probe may be wrong by, and how many times more than its steps
/// say, which are not independent: experts are copied in bursts.
const PROBE_ERROR: f64 = 0.02;
const IN_BURSTS: f64 = 2.0;
/// A length is known, and can be taken, once its time against the one in use
/// is less doubtful than this.
const KNOWN: f64 = 0.10;
/// How the experts copied grow with the drafts: as if by these more tokens.
/// Measured with 2 to 5 drafts, on four kinds of text.
const COPY_BASE: f64 = 3.0;
/// Prompts between two lengths timed again at the start of an answer: at
/// first, and at most (doubled each time).
const REVIEW_FIRST: u32 = 1;
const REVIEW_LAST: u32 = 8;
/// Steps between two probes: at first, and at most (doubled each time).
const PROBE_FIRST: u32 = 24;
const PROBE_LAST: u32 = 1536;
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
    /// How uncertain they are: the covariance of each two. Lengths near each
    /// other are wrong together, so the probe of one corrects the others.
    doubt: Vec<Vec<f64>>,
    /// Of a step with the length in use, as moving averages: the seconds it
    /// computes, and the bytes of experts it waits for.
    work: Option<f64>,
    copied: f64,
    /// What a byte copied adds to a step.
    copies: CopyCost,
    /// Prompts until a length is timed again, and the wait after that.
    until_review: u32,
    review: u32,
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
    /// within reach: a block drafted in one pass. `start` is what the kind of
    /// backend is known to take; where it was never measured, from one.
    pub fn new(max: u32, start: &Start) -> Self {
        let max = max as usize;
        let block = max > AUTO_MAX_DRAFTS as usize;
        let (table, now) = if block {
            (start.block, 3)
        } else {
            (start.head, 2)
        };
        let now = if start.cautious { 1 } else { now };
        let wide = if start.cautious {
            DOUBT_CAUTIOUS * DOUBT_CAUTIOUS
        } else {
            1.0
        };
        Self {
            kept: vec![(0.0, 0.0); max],
            cost: (0..=max).map(|n| costs::at(table, n).ln()).collect(),
            doubt: (0..=max)
                .map(|n| (0..=max).map(|m| wide * assumed_doubt(n, m)).collect())
                .collect(),
            work: None,
            copied: 0.0,
            copies: CopyCost::new(start.copy_secs),
            until_review: REVIEW_FIRST,
            review: REVIEW_FIRST,
            now: max.min(now),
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

    /// Starts from what was learned before: the drafts kept, and the times,
    /// `same` if they are of this model loaded this way on this machine. What
    /// was measured then is a little less sure now, and much less for another
    /// way of loading it.
    pub fn remember(&mut self, kept: &[Mean], times: Option<&Pace>, same: bool) {
        if kept.len() == self.kept.len() {
            for (now, &(kept, tried)) in self.kept.iter_mut().zip(kept) {
                *now = (kept * KEPT_AT_PROMPT, tried * KEPT_AT_PROMPT);
            }
        }
        let Some(times) = times.filter(|t| t.cost.len() == self.cost.len()) else {
            return;
        };
        let less_sure = if same { AGAIN } else { ANOTHER_WAY };
        for (n, row) in self.doubt.iter_mut().enumerate() {
            for (m, doubt) in row.iter_mut().enumerate() {
                *doubt = times.doubt[n][m] + less_sure * *doubt;
            }
        }
        self.cost.clone_from(&times.cost);
        // None at all is for the first steps to find again.
        self.now = times.now.max(1);
        if same {
            self.change_secs = times.change_secs.max(0.0);
        }
    }

    /// What to keep of it.
    pub fn learned(&self) -> (&[Mean], Pace) {
        let times = Pace {
            cost: self.cost.clone(),
            doubt: self.doubt.clone(),
            change_secs: self.change_secs,
            now: self.now,
        };
        (&self.kept, times)
    }

    /// Whether that was measured here.
    pub fn copies_seen(&self) -> bool {
        self.copies.measured()
    }

    /// Bytes a second the copies from RAM go at.
    pub fn bandwidth(&self) -> f64 {
        1.0 / self.copies.secs().max(1e-15)
    }

    /// Whether any step was timed.
    pub fn timed(&self) -> bool {
        self.work.is_some()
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
        if self.phase == Phase::Steady && self.resting.is_none() && self.timed() {
            let rate = |n: usize| self.rate(n).unwrap_or(0.0);
            let best = (0..self.cost.len())
                .filter(|&n| self.known(n))
                .max_by(|&a, &b| rate(a).total_cmp(&rate(b)));
            self.take(best.unwrap_or(self.now));
        }
        self.review();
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
    /// put the head to rest. `copied` is the bytes of experts it waited for,
    /// 0 where there is no expert cache or nothing counts them.
    pub fn record(
        &mut self,
        asked: usize,
        tried: usize,
        kept: usize,
        secs: f64,
        copied: f64,
    ) -> bool {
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
        let work = (secs - copied * self.copies.secs()).max(0.1 * secs);
        if self.unsettled > 0 {
            self.unsettled -= 1;
            self.copies.apart();
            if self.changed {
                // Against the time expected of this length.
                let length = self.drafts();
                let usual = (self.cost[length] - self.cost[self.now]).exp();
                self.changing += work - self.work.unwrap_or(work) * usual;
                if self.unsettled == 0 {
                    self.changed = false;
                    let cost = self.changing.max(0.0);
                    self.change_secs += 0.3 * (cost - self.change_secs);
                }
            }
            return false;
        }
        self.copies.record(secs, copied);
        match self.phase {
            Phase::Steady => {
                self.copied +=
                    if self.work.is_some() { 0.05 } else { 1.0 } * (copied - self.copied);
                self.work = Some(self.work.map_or(work, |w| w + 0.1 * (work - w)));
                if self.before.len() == PROBE_STEPS {
                    self.before.remove(0);
                }
                self.before.push(work);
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
                self.during.push(work);
                if self.during.len() == PROBE_STEPS {
                    self.phase = Phase::Back(n);
                    self.change();
                }
                false
            }
            Phase::Back(n) => {
                self.after.push(work);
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
        Some(self.tokens(n) / self.step(n)?)
    }

    /// Seconds to expect of a step with `n` drafts: what it computes, which is
    /// the length's, and the experts it waits for, which are mostly the
    /// text's and the moment's.
    fn step(&self, n: usize) -> Option<f64> {
        let work = self.work? * (self.cost.get(n)? - self.cost[self.now]).exp();
        Some(work + self.copied * self.more_copied(n) * self.copies.secs())
    }

    /// How many times more a step with `n` drafts copies than the one in use.
    fn more_copied(&self, n: usize) -> f64 {
        (n as f64 + COPY_BASE) / (self.now as f64 + COPY_BASE)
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
        self.work = self.work.map(|work| work * ratio);
        self.copied *= self.more_copied(n);
        self.now = n;
        self.stayed = 0;
        self.before.clear();
    }

    /// At the start of some answers, time again the length least certain among
    /// those near the one in use: the graph is a new one there in any case,
    /// and no length stays ruled out for what was measured once.
    fn review(&mut self) {
        if self.phase != Phase::Steady || self.resting.is_some() || self.work.is_none() {
            return;
        }
        self.until_review = self.until_review.saturating_sub(1);
        if self.until_review > 0 || self.now == 0 {
            return;
        }
        self.until_review = self.review;
        self.review = (self.review * 2).min(REVIEW_LAST);
        let least = (1..self.cost.len())
            .filter(|&n| n != self.now && n.abs_diff(self.now) <= 2)
            .max_by(|&a, &b| self.unsure(a).total_cmp(&self.unsure(b)));
        // No drafts at all, until measured once: short answers have no room
        // for it later.
        if let Some(n) = self.plain_unknown().then_some(0).or(least) {
            self.before.clear();
            self.probe(n);
        }
    }

    /// The next steps are of another length.
    fn change(&mut self) {
        self.unsettled = CHANGE_STEPS;
        self.changed = true;
        self.changing = 0.0;
    }

    /// How uncertain the time of a step with `n` drafts is against the one in
    /// use: the standard deviation of the logarithm of their ratio.
    fn unsure(&self, n: usize) -> f64 {
        let (d, now) = (&self.doubt, self.now);
        (d[n][n] + d[now][now] - 2.0 * d[n][now]).max(0.0).sqrt()
    }

    /// Whether a step without drafts was never timed beside the others.
    fn plain_unknown(&self) -> bool {
        self.now != 0 && self.unsure(0) > DOUBT_FIRST / 2.0
    }

    fn known(&self, n: usize) -> bool {
        self.unsure(n) <= KNOWN
    }

    /// The length expected to be faster than the one in use by enough to pay
    /// for the change, among those known or those not.
    fn faster(&self, known: bool) -> Option<usize> {
        let rate = |n: usize| self.rate(n).unwrap_or(0.0);
        let secs = self.step(self.now).unwrap_or(f64::INFINITY);
        let needed = SWITCH_GAIN + 2.0 * self.change_secs / (EARN_BACK * secs);
        (0..self.cost.len())
            .filter(|&n| n != self.now && self.known(n) == known)
            .filter(|&n| rate(n) > rate(self.now) * needed)
            .max_by(|&a, &b| rate(a).total_cmp(&rate(b)))
    }

    /// Change length if one known is faster. Returns whether it did.
    fn settle(&mut self) -> bool {
        let Some(best) = self.faster(true) else {
            return false;
        };
        self.take(best);
        self.change();
        true
    }

    /// Probe the length that may be the fastest, for all that is known: the
    /// less is known of it, the more it is given. None if none may be.
    /// Returns `true` when that put the head to rest.
    fn start_probe(&mut self) -> bool {
        let hope = |n: usize| self.rate(n).unwrap_or(0.0) * self.unsure(n).exp();
        // Not far past the one in use.
        let next = (0..self.cost.len())
            .filter(|&n| n != self.now && (n.abs_diff(self.now) <= 2 || self.known(n)))
            .filter(|&n| hope(n) > self.rate(self.now).unwrap_or(0.0) * SWITCH_GAIN)
            .max_by(|&a, &b| hope(a).total_cmp(&hope(b)));
        // No drafts at all are measured first, and in any case: whether to
        // draft matters more than how much.
        let Some(next) = self.plain_unknown().then_some(0).or(next) else {
            self.until_probe = PROBE_FIRST;
            return self.rest_if_useless();
        };
        self.probe(next);
        false
    }

    fn probe(&mut self, n: usize) {
        for (m, row) in self.doubt.iter_mut().enumerate() {
            row[m] += DRIFT * DRIFT;
        }
        self.during.clear();
        self.after.clear();
        self.phase = Phase::Probing(n);
        self.change();
    }

    /// The probe of `n` is over: its time against the mean of the steps
    /// before and after it. Returns `true` when it put the head to rest.
    fn end_probe(&mut self, n: usize) -> bool {
        let mean = |steps: &[f64]| steps.iter().sum::<f64>() / steps.len() as f64;
        // At the start of an answer there are no steps before it.
        let sides = [&self.before, &self.after];
        let sides: Vec<_> = sides
            .into_iter()
            .filter(|steps| !steps.is_empty())
            .collect();
        let share = 1.0 / sides.len() as f64;
        let around: f64 = sides.iter().map(|steps| share * mean(steps).ln()).sum();
        let measured = mean(&self.during).ln() - around;
        let error = PROBE_ERROR * PROBE_ERROR
            + IN_BURSTS
                * (scatter(&self.during)
                    + sides
                        .iter()
                        .map(|s| share * share * scatter(s))
                        .sum::<f64>());
        // What the probe says and what was expected are weighed by how
        // uncertain each is, for every length at once (a Kalman filter).
        let now = self.now;
        let off = measured - (self.cost[n] - self.cost[now]);
        let with: Vec<f64> = self.doubt.iter().map(|d| d[n] - d[now]).collect();
        let whole = with[n] - with[now] + error;
        for (m, row) in self.doubt.iter_mut().enumerate() {
            self.cost[m] += off * with[m] / whole;
            for (doubt, other) in row.iter_mut().zip(&with) {
                *doubt -= with[m] * other / whole;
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

/// How uncertain the assumed times of steps with `n` and with `m` drafts are
/// together, as a covariance: no drafts at all are what the others are
/// measured against.
fn assumed_doubt(n: usize, m: usize) -> f64 {
    if n == 0 || m == 0 {
        return 0.0;
    }
    let more = ((n - 1) * (m - 1)) as f64;
    let each = if n == m { DOUBT_EACH * DOUBT_EACH } else { 0.0 };
    DOUBT_FIRST * DOUBT_FIRST + more * DOUBT_MORE * DOUBT_MORE + each
}

/// How uncertain the mean time of these steps is, as the variance of its
/// logarithm.
fn scatter(steps: &[f64]) -> f64 {
    let count = steps.len() as f64;
    let mean = steps.iter().sum::<f64>() / count;
    let spread = steps.iter().map(|s| (s / mean - 1.0).powi(2)).sum::<f64>();
    spread / (count * count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::costs::Family;

    fn new_pace(max: u32) -> DraftPace {
        DraftPace::new(max, &Family::Cuda.start())
    }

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
        /// Of the time of a step, the MiB of experts it copies with three
        /// drafts, and how many times more it copies now.
        mib: f64,
        copies: f64,
        /// Tokens written and seconds spent.
        tokens: f64,
        time: f64,
    }

    const MIB: f64 = 1024.0 * 1024.0;

    /// Copies vary from a third to five thirds of the usual.
    fn slow_copies(times: f64, random: f64) -> f64 {
        times * (1.0 + (random - 0.5) * 4.0 / 3.0)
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
                mib: 0.0,
                copies: 1.0,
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
                // `secs` holds what 47 MiB cost with three drafts.
                let usual = self.mib * (n as f64 + 3.0) / 6.0;
                let copied = usual * slow_copies(self.copies, self.random());
                let secs = secs + (copied - usual) * MIB / 27.0e9;
                pace.record(n, n, kept, secs, copied * MIB);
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
        let mut pace = new_pace(3);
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
        let mut pace = new_pace(3);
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
            let mut pace = new_pace(3);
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
        let mut pace = new_pace(3);
        for _ in 0..200 {
            pace.at_prompt();
            world.write(&mut pace, 20, STEADY);
        }
        for n in 1..=3 {
            assert!(pace.known(n), "{n} drafts: {}", pace.unsure(n));
        }
        assert!(!pace.plain_unknown(), "no drafts: {}", pace.unsure(0));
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
            let mut pace = new_pace(3);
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
        let mut pace = new_pace(3);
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
            let mut pace = new_pace(3);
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
        let mut pace = new_pace(3);
        world.write(&mut pace, 60, STEADY);
        let before = pace.drafts();
        assert_eq!(before, 2);
        pace.record(2, 2, 1, 4.0, 0.0);
        assert_eq!(pace.drafts(), before);
    }

    /// What one start of the engine measured is where the next one starts;
    /// loaded another way, the same number of drafts with more doubt.
    #[test]
    fn the_next_start_goes_on_from_here() {
        let mut world = World::new(
            [9.0e-3, 9.1e-3, 9.2e-3, 9.3e-3, 13.3e-3, 17.3e-3],
            [0.9, 0.9, 0.9, 0.9, 0.9],
        );
        let mut first = new_pace(3);
        world.write(&mut first, 2000, STEADY);
        let (kept, times) = first.learned();
        assert_eq!(times.now, 3);
        let mut again = new_pace(3);
        again.remember(kept, Some(&times), true);
        assert_eq!(again.drafts(), 3);
        again.at_prompt();
        assert_eq!(again.drafts(), 3, "nothing timed yet: no other is faster");
        let mut near = new_pace(3);
        near.remember(kept, Some(&times), false);
        assert!(near.unsure(0) > again.unsure(0));
        assert!(new_pace(3).unsure(0) > near.unsure(0));
        let used = world.write(&mut again, 300, STEADY);
        assert!(used[3] > 240, "{used:?}");
        // Of a head that drafts more, nothing fits.
        let mut other = new_pace(1);
        other.remember(kept, Some(&times), true);
        assert_eq!(other.drafts(), 1);
    }

    /// With one draft at most there is nothing past it to visit.
    #[test]
    fn a_lower_maximum_is_respected() {
        let mut world = World::new(
            [9.0e-3, 9.1e-3, 9.2e-3, 9.3e-3, 13.3e-3, 17.3e-3],
            [0.9, 0.9, 0.9, 0.9, 0.9],
        );
        let mut pace = new_pace(1);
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
            let mut pace = new_pace(5);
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

    /// Qwen4-35B-A3B with a DFlash2 draft on an RTX 5070 Ti, a cold start:
    /// while the expert cache fills, steps copy twice as much as usual, and
    /// more with three drafts than with four because of when each was tried.
    /// The length computes what it computes, and three drafts are used where
    /// they are the best. They were not, for 5,000 steps.
    #[test]
    fn copies_of_experts_are_not_taken_for_the_time_of_a_length() {
        for seed in 0..100 {
            let mut pace = new_pace(5);
            let mut world = World::new(
                [7.4e-3, 11.0e-3, 12.0e-3, 13.2e-3, 15.0e-3, 16.5e-3],
                [0.72; 5],
            );
            world.change = [5e-3, 8e-3];
            world.mib = 47.0;
            world.seed = seed;
            for _ in 0..100 {
                world.copies = if pace.drafts() == 3 { 2.3 } else { 0.8 };
                world.write(&mut pace, 1, STEADY);
            }
            world.copies = 1.0;
            for _ in 0..4 {
                pace.at_prompt();
                world.write(&mut pace, 300, STEADY);
            }
            let four = (pace.cost[4] - pace.cost[3]).exp();
            assert!(
                four > 1.02,
                "four drafts compute {four} of three, seed {seed}"
            );
        }
    }

    /// A length taken for much slower than it is comes back: answers start
    /// with the one least certain now and then.
    #[test]
    fn no_length_is_ruled_out_for_good() {
        for seed in 0..100 {
            let mut pace = new_pace(5);
            let mut world = World::new(
                [7.4e-3, 11.0e-3, 12.4e-3, 13.2e-3, 15.6e-3, 18.0e-3],
                [0.78; 5],
            );
            world.seed = seed;
            world.write(&mut pace, 1500, STEADY);
            pace.take(2);
            pace.cost[3] += 0.25;
            let mut answers = 0;
            while pace.now != 3 {
                pace.at_prompt();
                world.write(&mut pace, 200, STEADY);
                answers += 1;
                assert!(answers < 40, "seed {seed}: {}", pace.summary());
            }
        }
    }
}
