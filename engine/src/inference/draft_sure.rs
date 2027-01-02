//! How many of a DFlash2 draft's tokens to check at each step, by how sure
//! the draft is of them: what `--mtp auto` does with such a draft model on an
//! NVIDIA card (`EULLM_DRAFT_BY_SURE` chooses it, or not, anywhere).
//!
//! A DFlash2 draft proposes its whole block in one pass and says how sure it
//! is of each token. That is worth listening to: of 5,000 drafts of five for
//! Qwen4-35B-A3B, those it was 90% sure of or more were kept 92 times in a
//! hundred, and 29 in a hundred where it was 40 to 50% sure. It says too much
//! in between (60 in a hundred at 80 to 90%), so what it says is measured
//! against what the model keeps, while it writes.
//!
//! Each step checks the number of drafts that gains the most tokens over what
//! its time would write otherwise. On an RTX 5070 Ti, choosing between two and
//! five wrote 5.8% more than three always over 40 answers, in two orders.
//!
//! Only where changing length costs next to nothing, though: one change costs
//! as much as a step unless the graph of each length is kept ready
//! (`LlamaContext::set_keep_graphs`). So with `--mtp auto` it gives way to
//! [`super::draft_pace`], which changes length seldom and measures every
//! length, drafts or none: for good where changes turn out to be dear or the
//! draft does not say how sure it is, and for the rest of an answer where no
//! drafts would write faster.

use super::costs::{Start, StepTimes};
use super::profile::{self, BANDS, Mean};

/// Kinds of sureness told apart, closer together towards certainty.
const KINDS: usize = 12;
/// The sureness past which all is the same kind, as `-ln(1 - sure)`.
const CERTAIN: f64 = 9.3;
/// What the draft says counts as this many drafts seen, in each kind.
const TRUST: f64 = 3.0;
/// What one more draft of a kind leaves of the ones before it.
const DECAY: f64 = 0.998;
/// What one more step leaves of the ones before it, in the speed.
const SPEED_DECAY: f64 = 0.98;
/// The number of drafts whose step is the unit of time of the speed.
const UNIT: usize = 3;
/// Decayed tokens and time a new speed starts from.
const SPEED_START: (f64, f64) = (110.0, 50.0);
/// The graphs kept ready in each context: one for each length, and for what
/// the draft context reads of it, with the shorter steps that end an answer.
pub const GRAPHS: u32 = 6;
/// Changes of length timed before they are judged.
const CHANGES: f64 = 60.0;
/// A change dearer than this share of a step eats most of what choosing
/// gains, at about one change in five steps.
const DEAR: f64 = 0.3;
/// Times in a row a change is found dear before giving up: a pause of the
/// machine is not the cost of a change.
const DEAR_IN_A_ROW: u32 = 2;
/// A step that takes more than this many times the usual is counted as this:
/// something else ran.
const PAUSE: f64 = 4.0;
/// Steps without drafts at the start of some answers, to know what drafting
/// is measured against: the second answer, and then twice as many answers
/// later each time, up to the last.
const PLAIN_STEPS: u32 = 16;
const PLAIN_FIRST: u32 = 2;
const PLAIN_LAST: u32 = 64;
/// Steps timed without drafts, and with them, before no drafts can be found
/// faster.
const TIMED: f64 = 8.0;
const JUDGED: u32 = 50;
/// And by how much: the last fifty steps say their speed to some percent.
const LOSS: f64 = 1.05;
/// Answers in a row where no drafts were faster before it gives up: not the
/// text, the machine.
const LOST_IN_A_ROW: u32 = 3;
/// Steps of drafts that pay before the answers that lost are forgotten.
const PAYS: u32 = 200;
/// What a step that checks no drafts takes off what was learned of them.
const FORGET: f64 = 0.02;
/// Answers until steps without drafts are timed again, where an earlier start
/// of the engine timed them.
const PLAIN_KNOWN: u32 = 16;

/// Whether the choice is in use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Use {
    Yes,
    /// Not until the next answer: no drafts would write faster here.
    Rests,
    GaveUp,
}

/// The last steps with drafts.
#[derive(Debug, Default)]
struct Lately {
    count: u32,
    steps: f64,
    tokens: f64,
    secs: f64,
    /// Bytes copied for each token read, as [`StepTimes`] has them grow with
    /// the drafts: as if by three more tokens.
    copied: f64,
}

/// (time, steps) of one length: right after another length, one step later,
/// and after that.
type Times = [(f64, f64); 3];

/// The choice, step after step, for one loaded model.
#[derive(Debug)]
pub struct DraftSure {
    /// The lengths it chooses from, in order.
    lengths: Vec<usize>,
    /// Decayed (kept, seen) drafts of each kind.
    kinds: [(f64, f64); KINDS],
    /// Decayed tokens written and time spent, in steps of three drafts.
    tokens: f64,
    time: f64,
    in_use: Use,
    /// What a step with each number of drafts takes on this machine.
    costs: StepTimes,
    /// The same, with the context filled as far as another band of it
    /// ([`super::profile::BANDS`]), and the band of `costs`.
    other_bands: Vec<Option<StepTimes>>,
    band: usize,
    lately: Lately,
    lost: u32,
    /// Seconds it takes to have the drafts, a moving average, and whether
    /// the last step had any.
    draft_secs: f64,
    drafted: bool,
    /// Tokens the last step wrote.
    wrote: f64,
    /// Steps without drafts still to take, answers until the next ones, and
    /// until those after them: 0 where nothing else could be done about it.
    plain: u32,
    until_plain: u32,
    plain_wait: u32,
    /// What steps of each length took, by [`Times`], since last judged.
    times: Vec<Times>,
    /// The length of the last step, `usize::MAX` at the start of an answer, and
    /// how many steps in a row had it.
    last: (usize, usize),
    dear: u32,
    /// Steps of each length.
    steps: Vec<u64>,
}

impl DraftSure {
    /// From lengths such as `2,5`; `None` if there is nothing to choose
    /// between, or one is not from 1 to `max`.
    pub fn parse(lengths: &str, max: usize, start: &Start) -> Option<Self> {
        let mut lengths = lengths
            .split(',')
            .map(|n| n.trim().parse().ok().filter(|n| (0..=max).contains(n)))
            .collect::<Option<Vec<usize>>>()?;
        lengths.sort_unstable();
        lengths.dedup();
        (lengths.len() > 1).then(|| Self {
            lengths,
            kinds: std::array::from_fn(|i| (TRUST * says(i), TRUST)),
            tokens: SPEED_START.0,
            time: SPEED_START.1,
            in_use: Use::Yes,
            costs: StepTimes::new(max, start.block, start),
            other_bands: vec![None; BANDS.len() + 1],
            band: 0,
            lately: Lately::default(),
            lost: 0,
            draft_secs: 0.0,
            drafted: false,
            wrote: 1.0,
            plain: 0,
            until_plain: 0,
            plain_wait: PLAIN_FIRST,
            times: vec![Times::default(); max + 1],
            last: (usize::MAX, 0),
            dear: 0,
            steps: vec![0; max + 1],
        })
    }

    /// There is another choice to give way to: steps without drafts are timed
    /// now and then.
    pub fn with_fallback(mut self, start: &Start) -> Self {
        self.until_plain = if start.cautious { 1 } else { PLAIN_FIRST };
        self
    }

    /// Starts from what was learned before: how far the draft could be
    /// trusted, and the times in each band, `same` if they are of this model
    /// loaded this way on this machine. `gave_up`: it did not pay then, and
    /// one more answer where it does not is enough.
    pub fn remember(&mut self, sure: &[Mean], times: &[Vec<Mean>], same: bool, gave_up: bool) {
        if sure.len() == KINDS {
            for (kind, &(kept, seen)) in self.kinds.iter_mut().zip(sure) {
                if seen > 0.0 {
                    // No less than what it starts with.
                    let share = (TRUST / seen).max(0.5);
                    *kind = (kept * share, seen * share);
                }
            }
        }
        for (band, times) in times.iter().enumerate().take(self.other_bands.len()) {
            if times.iter().all(|t| t.1 < 1.0) {
                continue;
            }
            let known = if same {
                let mut known = self.costs.clone();
                known.remember(times);
                known
            } else {
                self.costs.like(times)
            };
            if band == self.band {
                self.costs = known;
            } else {
                self.other_bands[band] = Some(known);
            }
        }
        if gave_up {
            self.lost = LOST_IN_A_ROW - 1;
        }
        // What steps without drafts take is known: no hurry to time them.
        if same && self.until_plain > 0 && self.plain_timed() {
            self.until_plain = PLAIN_KNOWN;
            self.plain_wait = 2 * PLAIN_KNOWN;
        }
    }

    fn plain_timed(&self) -> bool {
        self.costs.seen(0).is_some_and(|(_, steps)| steps >= TIMED)
    }

    /// The context holds `used` tokens: the times are those of its band. One
    /// never seen starts from the proportions of the one before.
    pub fn at_context(&mut self, used: u32) {
        let band = profile::band(used);
        if band == self.band {
            return;
        }
        let new = self.other_bands[band]
            .take()
            .unwrap_or_else(|| self.costs.like(self.costs.times()));
        let old = std::mem::replace(&mut self.costs, new);
        self.other_bands[self.band] = Some(old);
        self.band = band;
        self.times.fill(Times::default());
        self.costs.apart();
        if self.until_plain > 0 && !self.plain_timed() {
            self.until_plain = 1;
        }
    }

    /// What to keep of it: the trust in the draft, and the times by band.
    pub fn learned(&self) -> (&[Mean], Vec<&[Mean]>) {
        let of = |band: usize| {
            if band == self.band {
                return self.costs.times();
            }
            self.other_bands[band]
                .as_ref()
                .map_or(&[][..], StepTimes::times)
        };
        (&self.kinds, (0..self.other_bands.len()).map(of).collect())
    }

    /// Whether that was measured here.
    pub fn copies_seen(&self) -> bool {
        self.costs.copies_seen()
    }

    /// Bytes a second the copies from RAM go at.
    pub fn bandwidth(&self) -> f64 {
        self.costs.bandwidth()
    }

    /// The lengths it chooses from, in words.
    pub fn lengths(&self) -> String {
        let all: Vec<String> = self.lengths.iter().map(usize::to_string).collect();
        let (last, others) = all.split_last().expect("two lengths or more");
        format!("{} or {last}", others.join(", "))
    }

    /// How many times longer a step takes than it used to, while the machine
    /// goes at another speed.
    pub fn moved(&self) -> Option<f64> {
        self.costs.moved()
    }

    /// Whether it may choose no drafts: then, where drafting does not pay, it
    /// takes steps without, and nothing else has to be measured instead.
    fn may_stop(&self) -> bool {
        self.lengths[0] == 0
    }

    /// Whether this step is its to choose.
    pub fn in_use(&self) -> bool {
        self.in_use == Use::Yes || (self.in_use == Use::Rests && self.may_stop())
    }

    /// Gives up for as long as the model is loaded.
    pub fn give_up(&mut self) {
        self.in_use = Use::GaveUp;
    }

    /// Chooses whatever it costs: it was asked for by hand.
    pub fn keep_on(&mut self) {
        self.in_use = Use::Yes;
    }

    /// A new answer starts: its text may be another.
    pub fn at_prompt(&mut self) {
        self.last = (usize::MAX, 0);
        self.plain = 0;
        if self.until_plain > 0 {
            self.until_plain -= 1;
            if self.until_plain == 0 {
                self.plain = PLAIN_STEPS;
                self.until_plain = self.plain_wait;
                self.plain_wait = (self.plain_wait * 2).min(PLAIN_LAST);
            }
        }
        if self.in_use == Use::Rests {
            self.in_use = Use::Yes;
            self.lately = Lately::default();
            (self.tokens, self.time) = SPEED_START;
        }
    }

    /// Whether no drafts would write faster: it rests until the next answer.
    /// Measured on both sides, the last steps against steps without drafts: a
    /// starting value is not enough to stop drafting.
    pub fn loses(&mut self) -> bool {
        let lately = &self.lately;
        let Some((ms, _)) = self.costs.seen(0).filter(|(_, steps)| *steps >= TIMED) else {
            return false;
        };
        // A step without drafts reads the experts of one token, and copies as
        // if by three more.
        let copies = 3.0 * lately.copied / lately.steps.max(1.0) / self.costs.bandwidth();
        let plain = 1.0 / (ms / 1000.0 + copies);
        let lately_long = lately.count >= PAYS;
        let loses = self.in_use == Use::Yes
            && lately.count >= JUDGED
            && lately.tokens * LOSS < plain * lately.secs;
        if loses {
            self.lost += 1;
            self.in_use = if self.lost < LOST_IN_A_ROW || self.may_stop() {
                Use::Rests
            } else {
                Use::GaveUp
            };
        } else if lately_long {
            self.lost = 0;
        }
        loses
    }

    /// A step with `checked` drafts took `secs`, `copied` bytes of experts
    /// among it. Gives what a change of length costs, as a share of a step,
    /// when it is too dear: it gives up.
    pub fn timed(
        &mut self,
        checked: usize,
        secs: f64,
        draft_secs: f64,
        copied: f64,
    ) -> Option<f64> {
        if self.drafted {
            let share = if self.draft_secs > 0.0 { 0.05 } else { 1.0 };
            self.draft_secs += share * (draft_secs - self.draft_secs);
        }
        let whole = secs;
        // What a step takes without drafts is the same whether there were some.
        let secs = if checked == 0 {
            (secs - draft_secs).max(0.1 * secs)
        } else {
            secs
        };
        let times = self.times.get_mut(checked)?;
        let (length, row) = self.last;
        // The first step of an answer follows its prompt, not another length.
        let first = length == usize::MAX;
        let row = if length == checked { row + 1 } else { 0 };
        self.last = (checked, row);
        self.steps[checked] += 1;
        if self.drafted {
            let lately = &mut self.lately;
            lately.count += 1;
            lately.steps = lately.steps * SPEED_DECAY + 1.0;
            lately.tokens = lately.tokens * SPEED_DECAY + self.wrote;
            lately.secs = lately.secs * SPEED_DECAY + whole;
            lately.copied = lately.copied * SPEED_DECAY + copied / (checked as f64 + 3.0);
        }
        if row == 0 {
            self.costs.apart();
        } else {
            self.costs.record(checked, secs, copied);
        }
        if first || !self.lengths.contains(&checked) || !self.lengths.contains(&length) {
            return None;
        }
        let secs = (secs - copied / self.costs.bandwidth()).max(0.1 * secs);
        let (usual, steps) = times[2];
        let secs = if steps >= 8.0 {
            secs.min(PAUSE * usual / steps)
        } else {
            secs
        };
        let of = &mut times[row.min(2)];
        *of = (of.0 + secs, of.1 + 1.0);

        let changes: f64 = self.times.iter().map(|t| t[0].1).sum();
        if changes < CHANGES {
            return None;
        }
        // What the first and the second step after a change took beyond the
        // later ones of their length, over what those take.
        let (mut extra, mut steps, mut usual) = (0.0, 0.0, 0.0);
        for [first, second, later] in &self.times {
            if later.1 < 8.0 {
                continue;
            }
            let each = later.0 / later.1;
            extra += first.0 - first.1 * each + second.0 - second.1 * each;
            steps += first.1;
            usual += first.1 * each;
        }
        self.times.fill(Times::default());
        if steps < CHANGES / 2.0 {
            return None;
        }
        let share = extra / usual;
        self.dear = if share > DEAR { self.dear + 1 } else { 0 };
        (self.dear >= DEAR_IN_A_ROW).then(|| {
            self.give_up();
            share
        })
    }

    /// For the log: the steps so far.
    pub fn summary(&self) -> String {
        let steps: Vec<String> = (0..self.steps.len())
            .filter(|&n| self.steps[n] > 0)
            .map(|n| format!("{} with {n}", self.steps[n]))
            .collect();
        let times: Vec<String> = (0..self.steps.len())
            .filter_map(|n| {
                self.costs
                    .seen(n)
                    .map(|(ms, _)| format!("{ms:.1} ms with {n}"))
            })
            .collect();
        format!(
            "drafts checked by how sure the draft is, steps {}; a step computes {}",
            steps.join(", "),
            times.join(", ")
        )
    }

    /// The drafts to ask for: the most it may check, or none.
    pub fn most(&self) -> usize {
        if self.plain > 0 || self.in_use == Use::Rests {
            return 0;
        }
        self.lengths.last().copied().unwrap_or(0)
    }

    /// The time of a step with `n` drafts, in steps with [`UNIT`] of them.
    fn time_of(&self, n: usize) -> f64 {
        let unit = self.costs.relative(UNIT);
        if n > 0 {
            return self.costs.relative(n) / unit;
        }
        // None checked of those there are: a step without, and the drafts.
        let secs = self.costs.secs(UNIT);
        let drafts = secs.map_or(0.0, |secs| self.draft_secs / secs);
        self.costs.relative(0) / unit + if self.drafted { drafts } else { 0.0 }
    }

    /// How many drafts to check, of as many as `sure` says how sure the draft
    /// is of: the lengths there are not enough drafts for are left out.
    pub fn choose(&self, sure: &[f32]) -> usize {
        let speed = self.tokens / self.time;
        let (mut tokens, mut all_kept) = (1.0, 1.0);
        let mut best = (f64::NEG_INFINITY, sure.len().min(self.most()));
        if self.lengths[0] == 0 {
            best = (1.0 - speed * self.time_of(0), 0);
        }
        for (i, &sure) in sure.iter().enumerate() {
            let (kept, seen) = self.kinds[kind(sure)];
            all_kept *= kept / seen;
            tokens += all_kept;
            let gain = tokens - speed * self.time_of(i + 1);
            if self.lengths.contains(&(i + 1)) && gain > best.0 {
                best = (gain, i + 1);
            }
        }
        best.1
    }

    /// A step checked `checked` drafts, the draft being `sure` of them, and
    /// kept the first `kept`.
    pub fn record(&mut self, sure: &[f32], checked: usize, kept: usize) {
        // Those after the first not kept say nothing: they followed it.
        for (i, &sure) in sure.iter().enumerate().take(checked.min(kept + 1)) {
            let seen = &mut self.kinds[kind(sure)];
            seen.0 = seen.0 * DECAY + f64::from(u8::from(i < kept));
            seen.1 = seen.1 * DECAY + 1.0;
        }
        self.wrote = 1.0 + kept as f64;
        self.drafted = !sure.is_empty();
        if checked == 0
            && let Some(&sure) = sure.first()
        {
            // Not checked, so nothing seen: what it was worth is less and less
            // certain, back to what it says of itself.
            let kind = kind(sure);
            let seen = &mut self.kinds[kind];
            seen.0 += FORGET * (seen.1 * says(kind) - seen.0);
        }
        if self.in_use == Use::Rests {
            return;
        }
        if self.plain > 0 {
            self.plain -= 1;
            return;
        }
        self.tokens = self.tokens * SPEED_DECAY + 1.0 + kept as f64;
        self.time = self.time * SPEED_DECAY + self.time_of(checked);
    }
}

/// How often a draft of this kind is kept, as it says of itself.
fn says(kind: usize) -> f64 {
    let middle = (kind as f64 + 0.5) * CERTAIN / KINDS as f64;
    1.0 - (-middle).exp()
}

fn kind(sure: f32) -> usize {
    let doubt = (1.0 - f64::from(sure)).max(1e-4);
    // A sureness that is not a number is the least.
    ((-doubt.ln() * KINDS as f64 / CERTAIN) as usize).min(KINDS - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::costs::Family;

    fn pick(max: usize) -> DraftSure {
        DraftSure::parse("2,5", max, &Family::Cuda.start()).unwrap()
    }

    /// An RTX 5070 Ti on Vulkan, the experts on the CPU: 20 ms a step without
    /// drafts, 41 with two, 62 with five, 2 to have them.
    #[test]
    fn where_drafts_are_dear_none_is_a_choice_too() {
        let start = Family::Vulkan.start();
        let lengths = Family::Vulkan.lengths().unwrap();
        let mut pick = DraftSure::parse(lengths, 7, &start)
            .unwrap()
            .with_fallback(&start);
        assert_eq!(pick.lengths(), "0, 2 or 5");
        let ms = [20.0, 34.6, 41.4, 48.8, 56.2, 62.3];
        let mut step = |pick: &mut DraftSure, sure: f32, kept: usize| {
            let sure = vec![sure; pick.most()];
            let n = pick.choose(&sure);
            let drafts = if sure.is_empty() { 0.0 } else { 0.002 };
            pick.record(&sure, n, kept.min(n));
            let whole = ms[n] / 1000.0 + if n == 0 { drafts } else { 0.0 };
            pick.timed(n, whole, drafts, 0.0);
            pick.loses();
            n
        };
        // Sure drafts, all kept: five. Doubtful ones, seldom kept: none, and
        // within the same answer.
        for _ in 0..2 {
            pick.at_prompt();
            for _ in 0..60 {
                step(&mut pick, 0.99, 5);
            }
        }
        assert_eq!(step(&mut pick, 0.99, 5), 5);
        let used: Vec<usize> = (0..30).map(|i| step(&mut pick, 0.3, i % 3 / 2)).collect();
        assert!(used[10..].iter().all(|&n| n == 0), "{used:?}");
        assert_eq!(step(&mut pick, 0.99, 5), 5, "and five again");
        // A whole answer of them: the draft model rests, until the next one.
        for _ in 0..300 {
            step(&mut pick, 0.3, 0);
        }
        assert!(pick.in_use() && pick.most() == 0);
        pick.at_prompt();
        pick.at_prompt();
        assert_eq!(pick.most(), 5);
    }

    /// A draft no better than a coin, on a machine where a step with five
    /// drafts takes as long as one with two: the next start knows both, and
    /// another way of loading the model the proportion only.
    #[test]
    fn the_next_start_goes_on_from_here() {
        let mut first = pick(5);
        for _ in 0..3 {
            for n in [0, 2, 5] {
                for _ in 0..100 {
                    first.record(&vec![0.9; n], n, n / 2);
                    first.timed(n, if n == 0 { 0.008 } else { 0.010 }, 0.0, 0.0);
                }
            }
        }
        let (sure, times) = first.learned();
        let times: Vec<Vec<Mean>> = times.into_iter().map(<[Mean]>::to_vec).collect();
        for same in [true, false] {
            let mut next = pick(5);
            next.remember(sure, &times, same, false);
            let ratio = next.costs.relative(5) / next.costs.relative(2);
            assert!((ratio - 1.0).abs() < 0.05, "{same}: {ratio}");
            assert_eq!(next.costs.seen(5).is_some(), same);
            let (kept, seen) = next.kinds[kind(0.9)];
            let (kept_then, seen_then) = first.kinds[kind(0.9)];
            assert!((kept / seen - kept_then / seen_then).abs() < 1e-9);
        }
    }

    #[test]
    fn each_band_of_the_context_has_its_times() {
        let mut pick = pick(5);
        let step = |pick: &mut DraftSure, n: usize, secs: f64| {
            for _ in 0..100 {
                pick.timed(n, secs, 0.0, 0.0);
            }
        };
        step(&mut pick, 2, 0.010);
        pick.at_context(20_000);
        assert_eq!(pick.costs.seen(2), None, "not measured there");
        step(&mut pick, 2, 0.020);
        pick.at_context(100);
        assert!((pick.costs.seen(2).unwrap().0 - 10.0).abs() < 0.1);
        pick.at_context(20_000);
        assert!((pick.costs.seen(2).unwrap().0 - 20.0).abs() < 0.1);
    }

    #[test]
    fn it_reads_the_lengths() {
        let of = |s: &str| DraftSure::parse(s, 7, &Family::Cuda.start()).map(|d| d.lengths);
        assert_eq!(of("2,5"), Some(vec![2, 5]));
        assert_eq!(of(" 5, 2,2 "), Some(vec![2, 5]));
        for wrong in ["", "3", "2,2", "2,8", "2,x", "2,,5"] {
            assert_eq!(of(wrong), None, "{wrong:?}");
        }
    }

    #[test]
    fn a_sure_draft_is_checked_whole_and_a_doubtful_one_is_not() {
        let pick = pick(7);
        assert_eq!(pick.most(), 5);
        assert_eq!(pick.choose(&[0.99; 5]), 5);
        assert_eq!(pick.choose(&[0.99, 0.5, 0.3, 0.3, 0.3]), 2);
        // Near the end of an answer fewer are drafted.
        assert_eq!(pick.choose(&[0.99; 3]), 2);
        assert_eq!(pick.choose(&[0.99]), 1);
        assert_eq!(pick.choose(&[]), 0);
    }

    /// A draft that says 90% and is right a time in three is not believed for
    /// long; and again, once it is right.
    #[test]
    fn it_learns_what_the_draft_is_worth() {
        let mut pick = pick(7);
        let sure = [0.9; 5];
        assert_eq!(pick.choose(&sure), 5);
        for step in 0..60 {
            let n = pick.choose(&sure);
            pick.record(&sure, n, usize::from(step % 3 == 0));
        }
        assert_eq!(pick.choose(&sure), 2);
        for _ in 0..600 {
            let n = pick.choose(&sure);
            pick.record(&sure, n, n);
        }
        assert_eq!(pick.choose(&sure), 5);
    }

    /// Steps of 10 ms with two drafts and 13 with five, a change every fourth
    /// step, the two steps after it `first` and `second` ms longer.
    fn change_costs(first: f64, second: f64, steps: usize) -> DraftSure {
        let mut pick = pick(5);
        pick.at_prompt();
        for step in 0..steps {
            let n = if step / 4 % 2 == 0 { 2 } else { 5 };
            let ms = 4.0 + 2.0 * n as f64 + [first, second, 0.0, 0.0][step % 4];
            // A pause of the machine now and then.
            let pause = if step % 97 == 0 { 300.0 } else { 0.0 };
            if pick.timed(n, (ms + pause) / 1000.0, 0.0, 0.0).is_some() {
                break;
            }
        }
        pick
    }

    #[test]
    fn it_gives_up_where_a_change_is_dear() {
        // The two measured on an RTX 5070 Ti: graphs kept, and built again.
        assert!(change_costs(0.4, 0.3, 4000).in_use());
        assert!(!change_costs(4.5, 6.0, 4000).in_use());
        // Not on the first look.
        assert!(change_costs(4.5, 6.0, 300).in_use());
        let mut pick = change_costs(4.5, 6.0, 4000);
        pick.at_prompt();
        assert!(!pick.in_use(), "for good");
    }

    #[test]
    fn it_rests_where_no_drafts_would_be_faster() {
        let mut pick = pick(5).with_fallback(&Family::Cuda.start());
        let sure = [0.5; 5];
        assert!(!pick.loses(), "never timed");
        // The second answer starts without drafts.
        pick.at_prompt();
        assert_eq!(pick.most(), 5);
        pick.at_prompt();
        for _ in 0..PLAIN_STEPS {
            assert_eq!(pick.most(), 0);
            pick.record(&[], 0, 0);
            pick.timed(0, 0.006, 0.0, 0.0);
        }
        assert_eq!(pick.most(), 5);
        // Prose measured there keeps 0.97 a step: worth it.
        let step = |pick: &mut DraftSure, kept: usize| {
            pick.record(&sure, 2, kept);
            pick.timed(2, 0.010, 0.0, 0.0);
            pick.loses()
        };
        for i in 0..400 {
            assert!(!step(&mut pick, i % 3), "step {i}");
        }
        let rests = (0..200).any(|i| step(&mut pick, usize::from(i % 5 == 0)));
        assert!(rests && !pick.in_use());
        pick.at_prompt();
        assert!(pick.in_use() && !pick.loses());
        // Answer after answer: it is not the text. Short ones count too.
        for _ in 0..40 {
            for _ in 0..10 {
                step(&mut pick, 0);
            }
            pick.at_prompt();
        }
        assert!(!pick.in_use(), "gives up");
    }

    #[test]
    fn odd_sureness_does_no_harm() {
        let mut pick = pick(7);
        let odd = [f32::NAN, 1.0, 0.0, -1.0, 2.0];
        let n = pick.choose(&odd);
        assert!(n == 2 || n == 5, "{n}");
        pick.record(&odd, n, n);
        assert!(pick.choose(&[0.99; 5]) > 0);
    }
}
