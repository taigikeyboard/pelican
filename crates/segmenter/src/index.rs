//! The word index, keyed by reading: toneless TL syllables → the words that
//! read so, each with its Hanji, its TL reading, its tones and frequency.
//!
//! Built from the TSV that `build-index` writes (`hanzi\ttl\tfrequency` per
//! line). A word is the `(hanzi, tl)` pair.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::romanization::{parse_reading, reading_key};

/// One dictionary word.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub hanzi: String,
    pub tl: String,
    /// One tone (1–9) per syllable.
    pub tones: Vec<u8>,
    /// `reading_key` of `tl`: what the script counts are keyed by.
    pub reading_key: String,
    pub frequency: u64,
}

/// Toneless reading key → words, highest frequency first (equal frequencies
/// keep TSV order, which `build-index` sets).
#[derive(Debug, Default)]
pub struct Index {
    entries: HashMap<String, Vec<Entry>>,
    /// Every proper prefix of a key, so a lattice walk stops as soon as no
    /// longer word can match.
    prefixes: HashSet<String>,
    /// Every toneless syllable of a reading.
    syllables: HashSet<String>,
    max_syllables: usize,
    word_count: usize,
    skipped: usize,
    total_frequency: u64,
}

/// A TSV line that is not `hanzi\ttl\tfrequency`.
#[derive(Debug, PartialEq)]
pub struct ParseError {
    pub line: usize,
    pub reason: &'static str,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "index line {}: {}", self.line, self.reason)
    }
}

impl std::error::Error for ParseError {}

/// The lookup key of a toneless syllable sequence.
pub fn key<'a>(bases: impl IntoIterator<Item = &'a str>) -> String {
    bases.into_iter().collect::<Vec<_>>().join("-")
}

impl Index {
    /// Parses the `build-index` TSV. Empty lines are skipped; a reading that
    /// does not parse as TL / POJ syllables is counted in `skipped`.
    pub fn from_tsv(text: &str) -> Result<Self, ParseError> {
        let mut index = Index::default();
        for (number, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let error = |reason| ParseError {
                line: number + 1,
                reason,
            };
            let mut fields = line.split('\t');
            let (Some(hanzi), Some(tl), Some(frequency), None) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                return Err(error("expected 3 tab-separated fields"));
            };
            if hanzi.is_empty() || tl.is_empty() {
                return Err(error("empty hanzi or tl"));
            }
            let frequency = frequency
                .parse::<u64>()
                .map_err(|_| error("frequency is not an unsigned integer"))?;
            index.insert(hanzi, tl, frequency);
        }
        for entries in index.entries.values_mut() {
            // Stable: equal frequencies keep TSV order.
            entries.sort_by_key(|e| std::cmp::Reverse(e.frequency));
        }
        Ok(index)
    }

    fn insert(&mut self, hanzi: &str, tl: &str, frequency: u64) {
        let Some(syllables) = parse_reading(tl) else {
            self.skipped += 1;
            return;
        };
        let bases: Vec<&str> = syllables.iter().map(|s| s.base.as_str()).collect();
        for n in 1..bases.len() {
            self.prefixes.insert(key(bases[..n].iter().copied()));
        }
        self.syllables.extend(bases.iter().map(|b| (*b).to_owned()));
        self.max_syllables = self.max_syllables.max(bases.len());
        self.word_count += 1;
        self.total_frequency += frequency;
        self.entries.entry(key(bases)).or_default().push(Entry {
            hanzi: hanzi.to_owned(),
            tl: tl.to_owned(),
            tones: syllables.iter().map(|s| s.tone.unwrap_or(1)).collect(),
            reading_key: reading_key(&syllables),
            frequency,
        });
    }

    /// Words reading `key`, highest frequency first; empty when none.
    pub fn entries(&self, key: &str) -> &[Entry] {
        self.entries.get(key).map_or(&[], Vec::as_slice)
    }

    /// Whether some longer key starts with `key`.
    pub fn is_prefix(&self, key: &str) -> bool {
        self.prefixes.contains(key)
    }

    /// Whether `base` is a syllable of some reading.
    pub fn has_syllable(&self, base: &str) -> bool {
        self.syllables.contains(base)
    }

    /// Syllables in the longest reading.
    pub fn max_syllables(&self) -> usize {
        self.max_syllables
    }

    /// Number of words: `(hanzi, tl)` pairs.
    pub fn word_count(&self) -> usize {
        self.word_count
    }

    /// Lines whose reading did not parse.
    pub fn skipped(&self) -> usize {
        self.skipped
    }

    /// Sum of every word's frequency.
    pub fn total_frequency(&self) -> u64 {
        self.total_frequency
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_are_keyed_by_toneless_reading_and_ordered_by_frequency() {
        let index = Index::from_tsv("重\ttāng\t10\n重\ttîng\t30\n動\ttāng\t20\n").unwrap();
        let hanzi: Vec<_> = index
            .entries("tang")
            .iter()
            .map(|e| e.hanzi.as_str())
            .collect();
        assert_eq!(hanzi, ["動", "重"]);
        assert_eq!(index.entries("ting")[0].tones, [5]);
        assert_eq!(index.word_count(), 3);
        assert_eq!(index.total_frequency(), 60);
    }

    #[test]
    fn prefixes_and_syllables_cover_multi_syllable_readings() {
        let index = Index::from_tsv("食飯\ttsia̍h-pn̄g\t1\n一個外月\ttsi̍t kò-guā-gue̍h\t1\n").unwrap();
        assert!(index.is_prefix("tsiah"));
        assert!(!index.is_prefix("tsiah-png"));
        assert!(index.is_prefix("tsit-ko-gua"));
        assert_eq!(index.entries("tsit-ko-gua-gueh")[0].hanzi, "一個外月");
        assert!(index.has_syllable("png"));
        assert_eq!(index.max_syllables(), 4);
    }

    #[test]
    fn unparsable_readings_are_skipped_not_fatal() {
        let index = Index::from_tsv("會\t原住民\t1\n我\tguá\t1\n").unwrap();
        assert_eq!(index.skipped(), 1);
        assert_eq!(index.word_count(), 1);
    }

    #[test]
    fn malformed_lines_name_the_line() {
        assert_eq!(
            Index::from_tsv("我\tguá\t1\n你\tlí\n").unwrap_err(),
            ParseError {
                line: 2,
                reason: "expected 3 tab-separated fields"
            }
        );
    }
}
