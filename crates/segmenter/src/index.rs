//! The word index: Hanji surface → its TL readings with frequencies.
//!
//! Built from the TSV that `build-index` writes (`hanzi\ttl\tfrequency` per
//! line). A word is the `(hanzi, tl)` pair; one surface keeps every reading.

use std::collections::HashMap;
use std::fmt;

/// One TL reading of a surface.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    pub tl: String,
    pub frequency: u64,
}

/// Hanji surface → readings, ordered by frequency (highest first). Equal
/// frequencies keep TSV order, which `build-index` sets (Kautian's main
/// reading first, then the more widespread accent).
#[derive(Debug, Default)]
pub struct Index {
    entries: HashMap<String, Vec<Reading>>,
    word_count: usize,
    max_chars: usize,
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

impl Index {
    /// Parses the `build-index` TSV. Empty lines are skipped.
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
        for readings in index.entries.values_mut() {
            // Stable: equal frequencies keep TSV order.
            readings.sort_by_key(|r| std::cmp::Reverse(r.frequency));
        }
        Ok(index)
    }

    fn insert(&mut self, hanzi: &str, tl: &str, frequency: u64) {
        self.max_chars = self.max_chars.max(hanzi.chars().count());
        self.total_frequency += frequency;
        self.word_count += 1;
        self.entries
            .entry(hanzi.to_owned())
            .or_default()
            .push(Reading {
                tl: tl.to_owned(),
                frequency,
            });
    }

    /// Readings of `surface`, highest frequency first; empty when unknown.
    pub fn readings(&self, surface: &str) -> &[Reading] {
        self.entries.get(surface).map_or(&[], Vec::as_slice)
    }

    /// Length in chars of the longest surface.
    pub fn max_chars(&self) -> usize {
        self.max_chars
    }

    /// Sum of every reading's frequency.
    pub fn total_frequency(&self) -> u64 {
        self.total_frequency
    }

    /// Number of words: `(hanzi, tl)` pairs.
    pub fn word_count(&self) -> usize {
        self.word_count
    }

    /// Number of distinct surfaces.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_are_ordered_by_frequency_then_file_order() {
        let index = Index::from_tsv("重\ttāng\t10\n重\ttîng\t30\n重\ttiōng\t10\n").unwrap();
        let tls: Vec<_> = index.readings("重").iter().map(|r| r.tl.as_str()).collect();
        assert_eq!(tls, ["tîng", "tāng", "tiōng"]);
        assert_eq!(index.total_frequency(), 50);
    }

    #[test]
    fn max_chars_counts_chars_not_bytes() {
        let index = Index::from_tsv("𪜶\tin\t1\n台灣\ttâi-uân\t2\n").unwrap();
        assert_eq!(index.max_chars(), 2);
        assert_eq!(index.len(), 2);
    }

    #[test]
    fn word_count_counts_hanzi_tl_pairs() {
        let index = Index::from_tsv("重\ttāng\t1\n重\ttîng\t1\n我\tguá\t1\n").unwrap();
        assert_eq!(index.word_count(), 3);
        assert_eq!(index.len(), 2);
    }

    #[test]
    fn unknown_surface_has_no_readings() {
        let index = Index::from_tsv("我\tguá\t1\n").unwrap();
        assert!(index.readings("你").is_empty());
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
        assert_eq!(
            Index::from_tsv("我\tguá\tmany\n").unwrap_err().reason,
            "frequency is not an unsigned integer"
        );
    }
}
