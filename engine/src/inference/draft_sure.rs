//! How many of a DFlash2 draft's tokens to check at each step, by how sure
//! the draft is of them (`EULLM_DRAFT_BY_SURE`, experimental).
//!
//! A DFlash2 draft proposes its whole block in one pass and says how sure it
//! is of each token. That is worth listening to: of 5,000 drafts of five for
//! Qwen4-35B-A3B, those it was 90% sure of or more were kept 92 times in a
//! hundred, and 29 in a hundred where it was 40 to 50% sure. It says too much
//! in between (60 in a hundred at 80 to 90%), so what it says is measured
//! against what the model keeps, while it writes.
//!
//! Each step checks the number of drafts that gains the most tokens over what
//! its time would write otherwise. Replayed on those drafts, choosing between
//! two and five writes 9% more than three always, where the best single
//! length of each answer, known in advance, gives 3%. Only where changing
//! length costs nothing, though: see `LLAMA_KEEP_GRAPHS` and the patch that
//! adds it. One change costs 13 ms without it, as much as a step.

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
/// The time of a step with 0, 1, 2, ... drafts checked against the one with
/// three (Qwen4-35B-A3B on an RTX 5070 Ti); past these, as much more for each
/// as between the last two. Only how much they differ matters, and little.
const TIMES: [f64; 6] = [0.60, 0.82, 0.89, 1.0, 1.11, 1.21];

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
}

impl DraftSure {
    /// From lengths such as `2,5`; `None` if there is nothing to choose
    /// between, or one is not from 1 to `max`.
    pub fn parse(lengths: &str, max: usize) -> Option<Self> {
        let mut lengths = lengths
            .split(',')
            .map(|n| n.trim().parse().ok().filter(|n| (1..=max).contains(n)))
            .collect::<Option<Vec<usize>>>()?;
        lengths.sort_unstable();
        lengths.dedup();
        (lengths.len() > 1).then(|| Self {
            lengths,
            kinds: std::array::from_fn(|i| {
                let middle = (i as f64 + 0.5) * CERTAIN / KINDS as f64;
                (TRUST * (1.0 - (-middle).exp()), TRUST)
            }),
            tokens: 110.0,
            time: 50.0,
        })
    }

    /// The drafts to ask for: the most it may check.
    pub fn most(&self) -> usize {
        self.lengths.last().copied().unwrap_or(0)
    }

    /// How many drafts to check, of as many as `sure` says how sure the draft
    /// is of: the lengths there are not enough drafts for are left out.
    pub fn choose(&self, sure: &[f32]) -> usize {
        let speed = self.tokens / self.time;
        let (mut tokens, mut all_kept) = (1.0, 1.0);
        let mut best = (f64::NEG_INFINITY, sure.len().min(self.most()));
        for (i, &sure) in sure.iter().enumerate() {
            let (kept, seen) = self.kinds[kind(sure)];
            all_kept *= kept / seen;
            tokens += all_kept;
            let gain = tokens - speed * time(i + 1);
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
        self.tokens = self.tokens * SPEED_DECAY + 1.0 + kept as f64;
        self.time = self.time * SPEED_DECAY + time(checked);
    }
}

fn kind(sure: f32) -> usize {
    let doubt = (1.0 - f64::from(sure)).max(1e-4);
    // A sureness that is not a number is the least.
    ((-doubt.ln() * KINDS as f64 / CERTAIN) as usize).min(KINDS - 1)
}

fn time(drafts: usize) -> f64 {
    let last = TIMES.len() - 1;
    let more = drafts.saturating_sub(last) as f64;
    TIMES[drafts.min(last)] + more * (TIMES[last] - TIMES[last - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_reads_the_lengths() {
        let of = |s: &str| DraftSure::parse(s, 7).map(|d| d.lengths);
        assert_eq!(of("2,5"), Some(vec![2, 5]));
        assert_eq!(of(" 5, 2,2 "), Some(vec![2, 5]));
        for wrong in ["", "3", "2,2", "0,3", "2,8", "2,x", "2,,5"] {
            assert_eq!(of(wrong), None, "{wrong:?}");
        }
    }

    #[test]
    fn a_sure_draft_is_checked_whole_and_a_doubtful_one_is_not() {
        let pick = DraftSure::parse("2,5", 7).unwrap();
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
        let mut pick = DraftSure::parse("2,5", 7).unwrap();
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

    #[test]
    fn odd_sureness_does_no_harm() {
        let mut pick = DraftSure::parse("2,5", 7).unwrap();
        let odd = [f32::NAN, 1.0, 0.0, -1.0, 2.0];
        let n = pick.choose(&odd);
        assert!(n == 2 || n == 5, "{n}");
        pick.record(&odd, n, n);
        assert!(pick.choose(&[0.99; 5]) > 0);
    }
}
