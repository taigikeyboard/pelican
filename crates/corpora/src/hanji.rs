//! Reads a run of Hanji as dictionary words, so a word published in Hanji
//! counts for the readings a romanized word would have.
//!
//! The lattice of the earlier Han-Lo segmenter (`d38a591`): one edge per
//! dictionary word matching at a position, a penalized single-character edge
//! where none does, Viterbi on negative log frequency. Hanji does not show
//! which reading the author meant (會 huē / ē), so each word comes with all
//! its readings, each with its share of the word's dictionary frequency.
//! Picking the most frequent reading instead would hand every Hanji count to
//! one reading and make the others look always romanized.

use std::collections::HashMap;

/// Above an unseen word's cost, so any covered path wins.
const UNKNOWN_PENALTY: f64 = 4.0;

/// A reading of a Hanji word and its share of the word's frequency.
pub type Reading = (String, f64);

pub struct HanjiReader {
    /// Hanji → total frequency and readings with their shares.
    words: HashMap<String, (u64, Vec<Reading>)>,
    max_chars: usize,
    total: f64,
}

impl HanjiReader {
    /// Builds from the `build-index` TSV (`hanzi\ttl\tfrequency`).
    pub fn from_index_tsv(text: &str) -> Self {
        let mut counts: HashMap<String, Vec<(String, u64)>> = HashMap::new();
        let mut total = 0u64;
        for line in text.lines() {
            let mut fields = line.split('\t');
            let (Some(hanzi), Some(tl), Some(frequency)) =
                (fields.next(), fields.next(), fields.next())
            else {
                continue;
            };
            let frequency: u64 = frequency.parse().unwrap_or(0);
            total += frequency;
            counts
                .entry(hanzi.to_owned())
                .or_default()
                .push((tl.to_owned(), frequency));
        }
        let words: HashMap<String, (u64, Vec<Reading>)> = counts
            .into_iter()
            .map(|(hanzi, readings)| {
                let sum: u64 = readings.iter().map(|(_, f)| f).sum();
                // Frequency + 1, so a word whose readings all count 0 still
                // shares evenly.
                let smoothed_sum = (sum + readings.len() as u64) as f64;
                let weight = |f: u64| (f + 1) as f64 / smoothed_sum;
                let shares = readings
                    .into_iter()
                    .map(|(tl, f)| (tl, weight(f)))
                    .collect();
                (hanzi, (sum, shares))
            })
            .collect();
        let max_chars = words.keys().map(|w| w.chars().count()).max().unwrap_or(1);
        HanjiReader {
            words,
            max_chars,
            total: (total + 1) as f64,
        }
    }

    /// The words of `run` (Hanji only), each as its length in characters and
    /// its readings; readings `None` for a Hanji no dictionary word covers.
    pub fn read(&self, run: &[char]) -> Vec<(usize, Option<&[Reading]>)> {
        let n = run.len();
        let unknown_cost = self.total.ln() + UNKNOWN_PENALTY;
        // best[i] = (cost, start of the last word, its readings)
        let mut best: Vec<(f64, usize, Option<&[Reading]>)> = vec![(f64::INFINITY, 0, None); n + 1];
        best[0].0 = 0.0;
        for start in 0..n {
            let base = best[start].0;
            if base.is_infinite() {
                continue;
            }
            let mut covered_one = false;
            let mut word = String::new();
            for end in start + 1..=n.min(start + self.max_chars) {
                word.push(run[end - 1]);
                if let Some((frequency, readings)) = self.words.get(&word) {
                    covered_one |= end == start + 1;
                    let cost = base + self.total.ln() - ((frequency + 1) as f64).ln();
                    if cost < best[end].0 {
                        best[end] = (cost, start, Some(readings.as_slice()));
                    }
                }
            }
            if !covered_one && base + unknown_cost < best[start + 1].0 {
                best[start + 1] = (base + unknown_cost, start, None);
            }
        }
        let mut words = Vec::new();
        let mut end = n;
        while end > 0 {
            let (_, start, readings) = best[end];
            words.push((end - start, readings));
            end = start;
        }
        words.reverse();
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_words_with_reading_shares_and_marks_uncovered_hanji() {
        let reader = HanjiReader::from_index_tsv(
            "會\thuē\t7\n會\tē\t1\n食飯\ttsia̍h-pn̄g\t40000\n食\ttsia̍h\t90000\n飯\tpn̄g\t50000\n",
        );
        let chars: Vec<char> = "食飯會龘".chars().collect();
        let words = reader.read(&chars);
        assert_eq!(words.len(), 3);
        assert_eq!(words[0].0, 2);
        assert_eq!(words[0].1.unwrap(), [("tsia̍h-pn̄g".to_owned(), 1.0)]);
        // trace: 會 huē 7, ē 1 → shares (7+1)/(8+2) = 0.8 and 2/10 = 0.2.
        assert_eq!(
            words[1].1.unwrap(),
            [("huē".to_owned(), 0.8), ("ē".to_owned(), 0.2)]
        );
        assert_eq!(words[2], (1, None));
    }
}
