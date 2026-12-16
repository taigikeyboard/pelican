//! How often the expected text is among the converter's `n` cheapest
//! candidates (roadmap phase 7): the ceiling of a re-ranker that only picks
//! among them.

use crate::report::percent;
use crate::score::letters;

/// Candidate counts reported; the last is how many are asked for.
const RANKS: [usize; 5] = [1, 4, 8, 16, 64];
pub const CANDIDATES: usize = RANKS[RANKS.len() - 1];

/// Longest sentence of each bucket, in typed syllables.
const BUCKETS: [(usize, &str); 4] = [(8, "1-8"), (16, "9-16"), (32, "17-32"), (usize::MAX, "33+")];

#[derive(Default, Clone, Copy)]
struct Bucket {
    sentences: usize,
    characters: usize,
    /// Per rank in `RANKS`: sentences with an errorless candidate within it,
    /// and the fewest errors of any candidate within it, summed.
    exact: [usize; RANKS.len()],
    errors: [usize; RANKS.len()],
}

/// One form's oracle totals.
#[derive(Default)]
pub struct Oracle {
    buckets: [Bucket; BUCKETS.len()],
}

impl Oracle {
    /// Adds a sentence whose written form is `written`, with the expected
    /// characters and the errors of each candidate, cheapest first.
    pub fn add(&mut self, written: &str, candidates: impl Iterator<Item = (usize, usize)>) {
        let (characters, errors): (Vec<usize>, Vec<usize>) = candidates.unzip();
        let length = syllables(written);
        let i = BUCKETS.iter().position(|(max, _)| length <= *max);
        let bucket = &mut self.buckets[i.expect("the last bucket is open")];
        bucket.sentences += 1;
        bucket.characters += characters[0];
        for (i, rank) in RANKS.into_iter().enumerate() {
            let fewest = errors.iter().take(rank).min().copied().unwrap_or(0);
            bucket.exact[i] += usize::from(fewest == 0);
            bucket.errors[i] += fewest;
        }
    }

    pub fn print(&self) {
        println!(
            "best of N            {}",
            RANKS.map(|r| format!("{r:>6}")).join(" ")
        );
        let mut all = Bucket::default();
        for (bucket, (_, name)) in self.buckets.iter().zip(BUCKETS) {
            if bucket.sentences == 0 {
                continue;
            }
            bucket.print(name);
            all.sentences += bucket.sentences;
            all.characters += bucket.characters;
            for i in 0..RANKS.len() {
                all.exact[i] += bucket.exact[i];
                all.errors[i] += bucket.errors[i];
            }
        }
        all.print("all");
    }
}

impl Bucket {
    fn print(&self, name: &str) {
        let line = |rates: [f64; RANKS.len()]| rates.map(|r| format!("{r:>5.1}%")).join(" ");
        println!(
            "  {name:<6} exact       {}  ({} sentences)",
            line(self.exact.map(|n| percent(n, self.sentences))),
            self.sentences
        );
        println!(
            "  {name:<6} characters  {}",
            line(self.errors.map(|n| 100.0 - percent(n, self.characters)))
        );
    }
}

/// Syllables of a text typed with its spaces and hyphens.
fn syllables(written: &str) -> usize {
    written
        .split(|c: char| c.is_whitespace() || segmenter::is_hyphen(c))
        .filter(|s| letters(s) > 0)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rank_counts_the_best_candidate_up_to_it() {
        let mut oracle = Oracle::default();
        // trace: four syllables → bucket 0. Errors in rank order 2, 1, 1, 1,
        // 0: best of 1 = 2, of 4 = 1, of 8 and up = 0, the exact fifth.
        oracle.add(
            "tsit4-ma2 beh4 khi3",
            [2, 1, 1, 1, 0].into_iter().map(|errors| (4, errors)),
        );
        assert_eq!(oracle.buckets[0].sentences, 1);
        assert_eq!(oracle.buckets[0].exact, [0, 0, 1, 1, 1]);
        assert_eq!(oracle.buckets[0].errors, [2, 1, 0, 0, 0]);
    }

    #[test]
    fn syllables_are_counted_in_the_written_form() {
        assert_eq!(syllables("Lí bô tsò m̄-tio̍h, bián kiann!"), 7);
        assert_eq!(syllables("khì--ah 2008"), 2);
    }
}
