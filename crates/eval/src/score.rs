//! Scoring one converted sentence against Kautian's Hanji.
//!
//! - Hanji: the Han characters of the output against those of Kautian's
//!   Hanji (punctuation, digits and romanized words left out on both sides),
//!   aligned by edit distance. Variant characters (台 / 臺) count as errors.
//! - Word boundaries: positions between words, counted in letters of the
//!   typed text, against the spaces of Kautian's Tâi-lô.

use std::collections::BTreeSet;
use std::ops::AddAssign;

use segmenter::{
    Analysis, TokenKind, is_attached_mark, is_han, is_hyphen, is_roman_letter, is_tone_mark,
};
use unicode_normalization::UnicodeNormalization;

/// How the Kautian Tâi-lô is typed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// As written: tone marks, spaces and hyphens.
    Written,
    /// Tone marks removed.
    Toneless,
    /// Tone marks, spaces and hyphens removed: continuous typing.
    Continuous,
}

impl Form {
    pub const ALL: [Form; 3] = [Form::Written, Form::Toneless, Form::Continuous];

    pub fn name(self) -> &'static str {
        match self {
            Form::Written => "written",
            Form::Toneless => "toneless",
            Form::Continuous => "continuous",
        }
    }

    /// The text a reader would type for `tailo` in this form.
    pub fn input(self, tailo: &str) -> String {
        let toneless = |c: &char| !is_tone_mark(*c);
        match self {
            Form::Written => tailo.to_owned(),
            Form::Toneless => tailo.nfd().filter(toneless).nfc().collect(),
            Form::Continuous => tailo
                .nfd()
                .filter(toneless)
                .filter(|&c| !c.is_whitespace() && !is_hyphen(c))
                .nfc()
                .collect(),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Counts {
    /// Han characters in the gold Hanji.
    pub hanji: usize,
    /// Edit distance between gold and output Han characters.
    pub hanji_errors: usize,
    pub boundaries_both: usize,
    pub boundaries_extra: usize,
    pub boundaries_missed: usize,
}

impl AddAssign for Counts {
    fn add_assign(&mut self, other: Counts) {
        self.hanji += other.hanji;
        self.hanji_errors += other.hanji_errors;
        self.boundaries_both += other.boundaries_both;
        self.boundaries_extra += other.boundaries_extra;
        self.boundaries_missed += other.boundaries_missed;
    }
}

#[derive(Debug, PartialEq)]
pub struct Sentence {
    pub counts: Counts,
    /// `(output, gold)` Han characters substituted for each other.
    pub substitutions: Vec<(char, char)>,
}

impl Sentence {
    pub fn hanji_exact(&self) -> bool {
        self.counts.hanji_errors == 0
    }

    pub fn boundaries_exact(&self) -> bool {
        self.counts.boundaries_extra == 0 && self.counts.boundaries_missed == 0
    }
}

pub fn score(gold_hanji: &str, gold_tailo: &str, analysis: &Analysis) -> Sentence {
    let gold: Vec<char> = gold_hanji.chars().filter(|&c| is_han(c)).collect();
    let output: Vec<char> = analysis.text().chars().filter(|&c| is_han(c)).collect();
    let (hanji_errors, substitutions) = edit_distance(&output, &gold);

    let gold_boundaries = boundaries(gold_tailo.split_whitespace());
    let output_boundaries = boundaries(
        analysis
            .tokens
            .iter()
            .filter(|t| matches!(t.kind, TokenKind::Word | TokenKind::Roman))
            .map(|t| t.surface.as_str()),
    );
    let both = gold_boundaries.intersection(&output_boundaries).count();
    Sentence {
        counts: Counts {
            hanji: gold.len(),
            hanji_errors,
            boundaries_both: both,
            boundaries_extra: output_boundaries.len() - both,
            boundaries_missed: gold_boundaries.len() - both,
        },
        substitutions,
    }
}

/// Letters in `word`: base letters after NFD, with marks, digits and
/// punctuation left out — the same count in every typed form.
fn letters(word: &str) -> usize {
    word.nfd()
        .filter(|&c| is_roman_letter(c) && !is_attached_mark(c))
        .count()
}

/// Letter offsets between consecutive words, the text's ends excluded.
fn boundaries<'a>(words: impl Iterator<Item = &'a str>) -> BTreeSet<usize> {
    let mut offset = 0;
    let mut set: BTreeSet<usize> = words
        .map(|w| {
            offset += letters(w);
            offset
        })
        .collect();
    set.remove(&0);
    set.remove(&offset);
    set
}

/// Levenshtein distance from `output` to `gold`, with the substituted
/// `(output, gold)` pairs of one cheapest alignment.
fn edit_distance(output: &[char], gold: &[char]) -> (usize, Vec<(char, char)>) {
    let (n, m) = (output.len(), gold.len());
    let mut d = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let substitution = d[i - 1][j - 1] + usize::from(output[i - 1] != gold[j - 1]);
            d[i][j] = substitution.min(d[i - 1][j] + 1).min(d[i][j - 1] + 1);
        }
    }
    let mut substitutions = Vec::new();
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        let same = output[i - 1] == gold[j - 1];
        if d[i][j] == d[i - 1][j - 1] + usize::from(!same) {
            if !same {
                substitutions.push((output[i - 1], gold[j - 1]));
            }
            i -= 1;
            j -= 1;
        } else if d[i][j] == d[i - 1][j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    substitutions.reverse();
    (d[n][m], substitutions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use segmenter::Index;

    #[test]
    fn forms_strip_tones_then_separators() {
        let tailo = "Lí bô tsò m̄-tio̍h, bián kiann!";
        assert_eq!(Form::Written.input(tailo), tailo);
        assert_eq!(Form::Toneless.input(tailo), "Li bo tso m-tioh, bian kiann!");
        assert_eq!(Form::Continuous.input(tailo), "Libotsomtioh,biankiann!");
    }

    #[test]
    fn edit_distance_counts_and_pairs_substitutions() {
        let chars = |s: &str| s.chars().collect::<Vec<_>>();
        assert_eq!(
            edit_distance(&chars("我卜去"), &chars("我欲去")),
            (1, vec![('卜', '欲')])
        );
        assert_eq!(edit_distance(&chars("我去"), &chars("我欲去")), (1, vec![]));
        assert_eq!(edit_distance(&[], &[]), (0, vec![]));
    }

    #[test]
    fn boundaries_count_letters_between_words() {
        // trace: "tsia̍h-pn̄g" = 8 letters, "bē," = 2 → {8}; ends excluded.
        assert_eq!(
            boundaries(["tsia̍h-pn̄g", "bē,"].into_iter()),
            BTreeSet::from([8])
        );
        assert_eq!(boundaries(["guá"].into_iter()), BTreeSet::new());
    }

    #[test]
    fn scores_hanji_and_boundaries_of_a_conversion() {
        let index = Index::from_tsv("我\tguá\t10\n卜\tbeh\t10\n食飯\ttsia̍h-pn̄g\t10\n").unwrap();
        let tailo = "Guá beh tsia̍h-pn̄g.";
        let analysis = segmenter::convert(&index, &Form::Continuous.input(tailo));
        let sentence = score("我欲食飯。", tailo, &analysis);
        // trace: output 我卜食飯 vs gold 我欲食飯 → one substitution;
        // gold boundaries {3, 6}; output words guá|beh|tsiahpng → {3, 6}.
        assert_eq!(
            sentence.counts,
            Counts {
                hanji: 4,
                hanji_errors: 1,
                boundaries_both: 2,
                boundaries_extra: 0,
                boundaries_missed: 0,
            }
        );
        assert_eq!(sentence.substitutions, [('卜', '欲')]);
        assert!(!sentence.hanji_exact());
        assert!(sentence.boundaries_exact());
    }
}
