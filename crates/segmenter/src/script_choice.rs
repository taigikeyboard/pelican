//! Hàn-Lô lām: whether a word is written in Hanji or in romanization.
//!
//! Learned from published Han-Lo text (`train-script` counts how often each
//! reading appears romanized and in Hanji). A word written in Hanji
//! shows no reading, so its count is shared among its dictionary readings
//! by frequency. A reading's chance of being
//! romanized is its count smoothed toward a prior: high for a word on the
//! LKK recommended-romanization list, low otherwise. A word is romanized when
//! that chance passes one half.

use std::collections::HashMap;

use crate::index::ParseError;

/// Weight of the prior, in pseudo-occurrences.
const PRIOR_WEIGHT: f64 = 2.0;
/// Prior for a word on the LKK recommended-romanization list.
const LKK_PRIOR: f64 = 0.9;
/// Prior for any other word: published Han-Lo text writes most in Hanji.
const BASE_PRIOR: f64 = 0.05;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Counts {
    romanized: f64,
    hanji: f64,
    lkk: bool,
}

/// Script counts per reading key (`reading_key`).
#[derive(Debug, Default)]
pub struct ScriptModel {
    readings: HashMap<String, Counts>,
}

impl ScriptModel {
    /// Parses `key\tromanized\thanji\tlkk` lines. Counts may be fractional (a
    /// Hanji word's count is shared among its readings); `lkk` is 0 or 1.
    pub fn from_tsv(text: &str) -> Result<Self, ParseError> {
        let mut readings = HashMap::new();
        for (number, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let error = |reason| ParseError {
                line: number + 1,
                reason,
            };
            let fields: Vec<&str> = line.split('\t').collect();
            let [key, romanized, hanji, lkk] = fields.as_slice() else {
                return Err(error("expected 4 tab-separated fields"));
            };
            let count = |s: &str| {
                s.parse::<f64>()
                    .ok()
                    .filter(|c| *c >= 0.0)
                    .ok_or_else(|| error("count is not a non-negative number"))
            };
            let lkk = match *lkk {
                "0" => false,
                "1" => true,
                _ => return Err(error("lkk is not 0 or 1")),
            };
            readings.insert(
                (*key).to_owned(),
                Counts {
                    romanized: count(romanized)?,
                    hanji: count(hanji)?,
                    lkk,
                },
            );
        }
        Ok(ScriptModel { readings })
    }

    /// Chance that the word read `key` is written in romanization.
    pub fn romanized_share(&self, key: &str) -> f64 {
        let counts = self.readings.get(key).copied().unwrap_or_default();
        let prior = if counts.lkk { LKK_PRIOR } else { BASE_PRIOR };
        let seen = counts.romanized + counts.hanji;
        (counts.romanized + PRIOR_WEIGHT * prior) / (seen + PRIOR_WEIGHT)
    }

    /// Whether the word read `key` is written in romanization.
    pub fn romanize(&self, key: &str) -> bool {
        self.romanized_share(key) > 0.5
    }

    /// Number of readings with counts or an LKK mark.
    pub fn len(&self) -> usize {
        self.readings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.readings.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ScriptModel {
        ScriptModel::from_tsv("e5\t900\t10\t1\nai3\t40\t60\t0\nsi7\t15\t3000\t0\nleh4\t0\t0\t1\n")
            .unwrap()
    }

    #[test]
    fn counts_decide_where_published_text_is_clear() {
        // trace: ê (900 romanized, 10 Hanji) → (900 + 1.8) / 912 ≈ 0.99;
        // sī (15 / 3000) → (15 + 0.1) / 3017 ≈ 0.005.
        assert!(model().romanize("e5"));
        assert!(!model().romanize("si7"));
    }

    #[test]
    fn a_mixed_word_follows_its_majority() {
        // trace: ài 40 / 60 → (40 + 0.1) / 102 ≈ 0.39 → Hanji.
        assert!(!model().romanize("ai3"));
    }

    #[test]
    fn unseen_words_fall_back_to_the_prior() {
        // trace: leh4 unseen but LKK → 1.8 / 2 = 0.9; unknown → 0.05.
        assert!(model().romanize("leh4"));
        assert!(!model().romanize("tsiah8-png7"));
    }

    #[test]
    fn malformed_lines_name_the_line() {
        assert_eq!(
            ScriptModel::from_tsv("e5\t1\t2\t1\nai3\t1\t2\n").unwrap_err(),
            ParseError {
                line: 2,
                reason: "expected 4 tab-separated fields"
            }
        );
    }
}
