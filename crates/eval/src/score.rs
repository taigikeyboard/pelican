//! Compares a segmentation with a Kautian Tâi-lô sentence.
//!
//! Kautian writes one word per space-separated item, its syllables joined by
//! hyphens (`sin-khu`, neutral tone `--á`). Both sides become a list of words,
//! each a list of lowercase syllables. A sentence is *aligned* when both sides
//! have the same number of syllables; only aligned sentences are scored,
//! because syllable i of one side is then syllable i of the other.

use std::ops::AddAssign;

use segmenter::{Analysis, Index, TokenKind, is_hyphen};

pub type Words = Vec<Vec<String>>;

/// Words of a Tâi-lô sentence, cut by the segmenter's own romanized-word
/// rule (`segment` with no dictionary), so both sides tokenize romanization
/// the same way.
pub fn gold_words(tailo: &str) -> Words {
    predicted_words(&segmenter::segment(&Index::default(), tailo))
}

/// Words of a segmentation: a dictionary or romanized word's reading, `?`
/// per unknown Hanji, a number as one syllable; punctuation and spaces
/// dropped. A dictionary entry whose reading has spaces
/// (`一個外月` tsi̍t kò-guā-gue̍h) counts as one word per space-separated
/// item, as Kautian writes it.
pub fn predicted_words(analysis: &Analysis) -> Words {
    let mut words = Words::new();
    for token in &analysis.tokens {
        match token.kind {
            TokenKind::Word | TokenKind::Roman => {
                let tl = token.tl.as_deref().unwrap_or_default();
                words.extend(tl.split_whitespace().map(syllables));
            }
            TokenKind::Unknown => words.push(vec!["?".to_owned()]),
            TokenKind::Number => words.push(vec![token.surface.to_lowercase()]),
            TokenKind::Other => {}
        }
    }
    words
}

fn syllables(word: &str) -> Vec<String> {
    word.split(is_hyphen)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// The syllable offsets where words end.
fn boundaries(words: &Words) -> Vec<usize> {
    words
        .iter()
        .scan(0, |at, word| {
            *at += word.len();
            Some(*at)
        })
        .collect()
}

/// Counters summed over sentences.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Counts {
    pub syllables: usize,
    pub correct_readings: usize,
    /// Word ends found in both, only in the prediction, only in the gold.
    pub boundaries_both: usize,
    pub boundaries_extra: usize,
    pub boundaries_missed: usize,
}

impl AddAssign for Counts {
    fn add_assign(&mut self, other: Counts) {
        self.syllables += other.syllables;
        self.correct_readings += other.correct_readings;
        self.boundaries_both += other.boundaries_both;
        self.boundaries_extra += other.boundaries_extra;
        self.boundaries_missed += other.boundaries_missed;
    }
}

/// How one sentence scored.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Sentence {
    pub aligned: bool,
    pub counts: Counts,
    /// (predicted, gold) for every wrong syllable.
    pub confusions: Vec<(String, String)>,
}

impl Sentence {
    pub fn readings_exact(&self) -> bool {
        self.aligned && self.counts.correct_readings == self.counts.syllables
    }

    pub fn boundaries_exact(&self) -> bool {
        self.aligned && self.counts.boundaries_extra == 0 && self.counts.boundaries_missed == 0
    }
}

pub fn score(gold: &Words, predicted: &Words) -> Sentence {
    let gold_syllables: Vec<&String> = gold.iter().flatten().collect();
    let predicted_syllables: Vec<&String> = predicted.iter().flatten().collect();
    if gold_syllables.len() != predicted_syllables.len() {
        return Sentence::default();
    }
    let mut sentence = Sentence {
        aligned: true,
        ..Sentence::default()
    };
    let counts = &mut sentence.counts;
    counts.syllables = gold_syllables.len();
    for (p, g) in predicted_syllables.iter().zip(&gold_syllables) {
        if p == g {
            counts.correct_readings += 1;
        } else {
            sentence.confusions.push(((*p).clone(), (*g).clone()));
        }
    }
    let (gold_ends, predicted_ends) = (boundaries(gold), boundaries(predicted));
    counts.boundaries_both = predicted_ends
        .iter()
        .filter(|e| gold_ends.contains(e))
        .count();
    counts.boundaries_extra = predicted_ends.len() - counts.boundaries_both;
    counts.boundaries_missed = gold_ends.len() - counts.boundaries_both;
    sentence
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(items: &[&[&str]]) -> Words {
        items
            .iter()
            .map(|w| w.iter().map(|s| s.to_string()).collect())
            .collect()
    }

    #[test]
    fn gold_splits_words_and_syllables() {
        assert_eq!(
            gold_words("Âng-enn-á khàu, gín--á tsi̍t-ē sí."),
            words(&[
                &["âng", "enn", "á"],
                &["khàu"],
                &["gín", "á"],
                &["tsi̍t", "ē"],
                &["sí"]
            ])
        );
    }

    #[test]
    fn readings_and_boundaries_are_scored_by_syllable() {
        // gold: âng-enn-á | khàu ; predicted: âng-inn | á | khàu
        let gold = words(&[&["âng", "enn", "á"], &["khàu"]]);
        let predicted = words(&[&["âng", "inn"], &["á"], &["khàu"]]);
        let s = score(&gold, &predicted);
        assert!(s.aligned);
        assert_eq!((s.counts.syllables, s.counts.correct_readings), (4, 3));
        assert_eq!(s.confusions, [("inn".to_owned(), "enn".to_owned())]);
        // gold ends {3, 4}; predicted ends {2, 3, 4}
        assert_eq!(
            (
                s.counts.boundaries_both,
                s.counts.boundaries_extra,
                s.counts.boundaries_missed
            ),
            (2, 1, 0)
        );
        assert!(!s.readings_exact());
        assert!(!s.boundaries_exact());
    }

    #[test]
    fn predicted_words_split_spaced_readings_and_keep_unknowns_and_numbers() {
        let index =
            segmenter::Index::from_tsv("一個外月\ttsi̍t kò-guā-gue̍h\t5\n伊\ti\t5\n").unwrap();
        let analysis = segmenter::segment(&index, "伊一個外月，2026𪜶");
        assert_eq!(
            predicted_words(&analysis),
            words(&[&["i"], &["tsi̍t"], &["kò", "guā", "gue̍h"], &["2026"], &["?"]])
        );
    }

    #[test]
    fn different_syllable_counts_are_not_aligned() {
        let s = score(&words(&[&["a", "b"]]), &words(&[&["a"]]));
        assert!(!s.aligned);
        assert_eq!(s.counts.syllables, 0);
    }
}
