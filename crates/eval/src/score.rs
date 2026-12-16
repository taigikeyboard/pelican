//! Scoring one converted sentence.
//!
//! - `score` (Kautian): the Han characters of the output against those of
//!   Kautian's Hanji (punctuation, digits and romanized words left out on
//!   both sides), aligned by edit distance; word boundaries in letters of
//!   the typed text against the spaces of Kautian's Tâi-lô.
//! - `score_words` (iCorpus, tsbp): gold words with known readings, aligned
//!   with the output by letter offsets, so Hanji (word choice) and script
//!   are scored apart.
//!
//! Variant characters (台 / 臺) count as errors in both.

use std::collections::BTreeSet;
use std::ops::AddAssign;

use segmenter::{
    Conversion, Token, TokenKind, is_attached_mark, is_han, is_hyphen, is_roman_letter,
    is_tone_mark, parse_reading, reading_key,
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

    /// The text a reader would type for `tailo` (tone marks or tone digits)
    /// in this form.
    pub fn input(self, tailo: &str) -> String {
        let toneless = |c: &char| !is_tone_mark(*c);
        match self {
            Form::Written => tailo.to_owned(),
            Form::Toneless => strip_tone_digits(tailo)
                .nfd()
                .filter(toneless)
                .nfc()
                .collect(),
            Form::Continuous => strip_tone_digits(tailo)
                .nfd()
                .filter(toneless)
                .filter(|&c| !c.is_whitespace() && !is_hyphen(c))
                .nfc()
                .collect(),
        }
    }
}

/// Drops a tone digit 1–9 written right after a letter (`tsit4` → `tsit`);
/// numbers standing alone stay.
fn strip_tone_digits(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut after_letter = false;
    for c in text.chars() {
        if after_letter && ('1'..='9').contains(&c) {
            continue;
        }
        after_letter = is_roman_letter(c);
        out.push(c);
    }
    out
}

/// One word of a gold sentence whose reading is known word by word.
#[derive(Debug, Clone, PartialEq)]
pub struct GoldWord {
    /// Letters of its reading (`letters`): where it sits in any typed form.
    pub letters: usize,
    /// Its reading, as typed in the written form (`tsit4-ma2`).
    pub reading: String,
    /// Its Han characters, or `None` when the author wrote it romanized.
    pub hanji: Option<String>,
    /// A Hanji word with one dictionary reading: its script is decided by
    /// the word alone (reported apart from the ambiguous ones).
    pub single_reading: bool,
}

/// The text a reader sees, cut into units: a Han character, or a syllable
/// with its tone for a romanized word.
fn units<'a>(words: impl Iterator<Item = (Option<&'a str>, &'a str)>) -> Vec<String> {
    let mut units = Vec::new();
    for (hanji, reading) in words {
        match hanji {
            Some(hanji) => units.extend(hanji.chars().filter(|&c| is_han(c)).map(String::from)),
            None => match parse_reading(reading) {
                Some(syllables) => {
                    units.extend(syllables.chunks(1).map(reading_key));
                }
                None => units.push(reading.to_owned()),
            },
        }
    }
    units
}

/// Units in the gold text, and the edit distance of `output` from it. Unlike
/// `score_words`, which scores the chosen word's Hanji whatever its script
/// and takes any romanization of a romanized word, this compares what is
/// shown: `ê` for `ē`, or `ê` for 的, is an error.
pub fn shown_errors(gold: &[GoldWord], output: &Conversion) -> (usize, usize) {
    let gold = units(
        gold.iter()
            .map(|w| (w.hanji.as_deref(), w.reading.as_str())),
    );
    let shown = units(
        output
            .tokens
            .iter()
            .filter_map(|t| match (t.kind, t.candidates.first()) {
                (TokenKind::Word, Some(c)) if t.romanized => Some((None, c.tl.as_str())),
                (TokenKind::Word, Some(c)) => Some((Some(c.hanzi.as_str()), "")),
                (TokenKind::Roman, _) => Some((None, t.surface.as_str())),
                _ => None,
            }),
    );
    (gold.len(), edit_distance(&shown, &gold).0)
}

/// Script choice on gold words: (right, total) per class. A word counts as
/// right only when one output token covers exactly its letters.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct ScriptCounts {
    pub all: (usize, usize),
    pub romanized: (usize, usize),
    pub single_reading: (usize, usize),
}

impl AddAssign for ScriptCounts {
    fn add_assign(&mut self, o: ScriptCounts) {
        for (a, b) in [
            (&mut self.all, o.all),
            (&mut self.romanized, o.romanized),
            (&mut self.single_reading, o.single_reading),
        ] {
            a.0 += b.0;
            a.1 += b.1;
        }
    }
}

/// A sentence scored word by word.
#[derive(Debug, PartialEq)]
pub struct WordSentence {
    pub sentence: Sentence,
    pub script: ScriptCounts,
}

impl WordSentence {
    /// Every Hanji right and every word in the author's script.
    pub fn han_lo_exact(&self) -> bool {
        self.sentence.hanji_exact() && self.script.all.0 == self.script.all.1
    }
}

/// Scores `output` against gold words aligned by letter offsets.
///
/// - Hanji: the Han characters of the gold Hanji words against those of the
///   words the converter chose (each token's first candidate, whatever
///   script it is written in), output words inside a stretch of
///   gold romanized words left out — the author gave no Hanji to compare
///   with.
/// - Boundaries: gold word ends against output token ends, in letters.
/// - Script: per gold word, whether every output token overlapping its
///   letters is in the author's script. Segmentation alone never makes a
///   script error (一種 as one token for 一 + 種 is right).
pub fn score_words(gold: &[GoldWord], output: &Conversion) -> WordSentence {
    let mut offset = 0;
    let gold_spans: Vec<(usize, usize, &GoldWord)> = gold
        .iter()
        .filter(|w| w.letters > 0)
        .map(|w| {
            let start = offset;
            offset += w.letters;
            (start, offset, w)
        })
        .collect();
    let gold_total = offset;
    let mut offset = 0;
    let output_spans: Vec<(usize, usize, &Token)> = output
        .tokens
        .iter()
        .filter(|t| matches!(t.kind, TokenKind::Word | TokenKind::Roman))
        .filter_map(|t| {
            let n = letters(&t.surface);
            (n > 0).then(|| {
                let start = offset;
                offset += n;
                (start, offset, t)
            })
        })
        .collect();

    let gold_hanji: Vec<char> = gold
        .iter()
        .filter_map(|w| w.hanji.as_deref())
        .flat_map(str::chars)
        .filter(|&c| is_han(c))
        .collect();
    // Neighbouring romanized gold words merged into stretches, so an output
    // word straddling two of them is left out too.
    let mut stretches: Vec<(usize, usize)> = Vec::new();
    for &(s, e, w) in &gold_spans {
        if w.hanji.is_some() {
            continue;
        }
        match stretches.last_mut() {
            Some(last) if last.1 == s => last.1 = e,
            _ => stretches.push((s, e)),
        }
    }
    let inside_romanized =
        |start: usize, end: usize| stretches.iter().any(|&(s, e)| s <= start && end <= e);
    let output_hanji: Vec<char> = output_spans
        .iter()
        .filter(|&&(s, e, _)| !inside_romanized(s, e))
        .filter_map(|(_, _, t)| t.candidates.first())
        .flat_map(|c| c.hanzi.chars())
        .filter(|&c| is_han(c))
        .collect();
    let (hanji_errors, substitutions) = edit_distance(&output_hanji, &gold_hanji);

    // Word ends between words: each side's last end is the text's end.
    let gold_ends: BTreeSet<usize> = gold_spans
        .iter()
        .map(|s| s.1)
        .filter(|&e| e != gold_total)
        .collect();
    let output_ends: BTreeSet<usize> = output_spans
        .iter()
        .map(|s| s.1)
        .filter(|&e| e != offset)
        .collect();
    let both = gold_ends.intersection(&output_ends).count();

    let mut script = ScriptCounts::default();
    for &(s, e, w) in &gold_spans {
        let romanized = w.hanji.is_none();
        let mut overlapping = output_spans
            .iter()
            .filter(|&&(os, oe, _)| os < e && s < oe)
            .peekable();
        let right = overlapping.peek().is_some()
            && overlapping
                .all(|(_, _, t)| (t.kind == TokenKind::Roman || t.romanized) == romanized);
        let add = |slot: &mut (usize, usize)| {
            slot.0 += usize::from(right);
            slot.1 += 1;
        };
        add(&mut script.all);
        if romanized {
            add(&mut script.romanized);
        } else if w.single_reading {
            add(&mut script.single_reading);
        }
    }
    WordSentence {
        sentence: Sentence {
            counts: Counts {
                hanji: gold_hanji.len(),
                hanji_errors,
                boundaries_both: both,
                boundaries_extra: output_ends.len() - both,
                boundaries_missed: gold_ends.len() - both,
            },
            substitutions,
        },
        script,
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
    /// Expected Han characters and errors.
    pub fn hanji(&self) -> (usize, usize) {
        (self.counts.hanji, self.counts.hanji_errors)
    }

    pub fn hanji_exact(&self) -> bool {
        self.counts.hanji_errors == 0
    }

    pub fn boundaries_exact(&self) -> bool {
        self.counts.boundaries_extra == 0 && self.counts.boundaries_missed == 0
    }
}

pub fn score(gold_hanji: &str, gold_tailo: &str, output: &Conversion) -> Sentence {
    let gold: Vec<char> = gold_hanji.chars().filter(|&c| is_han(c)).collect();
    let output_hanji: Vec<char> = output.text().chars().filter(|&c| is_han(c)).collect();
    let (hanji_errors, substitutions) = edit_distance(&output_hanji, &gold);

    let gold_boundaries = boundaries(gold_tailo.split_whitespace());
    let output_boundaries = boundaries(
        output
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
pub fn letters(word: &str) -> usize {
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
fn edit_distance<T: Clone + PartialEq>(output: &[T], gold: &[T]) -> (usize, Vec<(T, T)>) {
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
                substitutions.push((output[i - 1].clone(), gold[j - 1].clone()));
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

    fn convert(index: &Index, text: &str) -> Conversion {
        segmenter::n_best(index, None, text, 1).remove(0)
    }

    #[test]
    fn forms_strip_tones_then_separators() {
        let tailo = "Lí bô tsò m̄-tio̍h, bián kiann!";
        assert_eq!(Form::Written.input(tailo), tailo);
        assert_eq!(Form::Toneless.input(tailo), "Li bo tso m-tioh, bian kiann!");
        assert_eq!(Form::Continuous.input(tailo), "Libotsomtioh,biankiann!");
    }

    #[test]
    fn forms_strip_tone_digits_but_keep_numbers() {
        let tl = "tsit4-ma2 2008 ni5";
        assert_eq!(Form::Written.input(tl), tl);
        assert_eq!(Form::Toneless.input(tl), "tsit-ma 2008 ni");
        assert_eq!(Form::Continuous.input(tl), "tsitma2008ni");
    }

    #[test]
    fn word_scores_leave_gold_romanized_words_out_of_hanji() {
        let index = Index::from_tsv("我\tguá\t10\n欲\tbeh\t10\n去\tkhì\t10\n").unwrap();
        let word = |letters, hanji: Option<&str>| GoldWord {
            letters,
            reading: String::new(),
            hanji: hanji.map(str::to_owned),
            single_reading: true,
        };
        // The author wrote 我 beh 去.
        let gold = [word(3, Some("我")), word(3, None), word(3, Some("去"))];
        let analysis = convert(&index, "guabehkhi");
        let scored = score_words(&gold, &analysis);
        // trace: output 我|欲|去 at letters [0,3) [3,6) [6,9); 欲 lies inside
        // the gold romanized beh → Hanji 我去 vs 我去, no error. Script: beh
        // came out as Hanji (no script choice ran) → 2 of 3 right, the
        // romanized word wrong; boundaries {3, 6} both sides.
        assert_eq!(scored.sentence.counts.hanji, 2);
        assert_eq!(scored.sentence.counts.hanji_errors, 0);
        assert_eq!(scored.sentence.counts.boundaries_both, 2);
        assert_eq!(scored.script.all, (2, 3));
        assert_eq!(scored.script.romanized, (0, 1));
        assert_eq!(scored.script.single_reading, (2, 2));
        assert!(!scored.han_lo_exact());
    }

    fn gold(letters: usize, hanji: Option<&str>) -> GoldWord {
        GoldWord {
            letters,
            reading: String::new(),
            hanji: hanji.map(str::to_owned),
            single_reading: false,
        }
    }

    #[test]
    fn segmentation_alone_is_no_script_error() {
        let index = Index::from_tsv("一種\ttsi̍t-tsióng\t10\n一\ttsi̍t\t1\n種\ttsióng\t1\n").unwrap();
        // trace: gold 一 [0,4) + 種 [4,10); output one token 一種 [0,10),
        // Hanji like both gold words → script 2 of 2, Han-Lo exact.
        let analysis = convert(&index, "tsittsiong");
        let scored = score_words(&[gold(4, Some("一")), gold(6, Some("種"))], &analysis);
        assert_eq!(scored.script.all, (2, 2));
        assert!(scored.han_lo_exact());
    }

    #[test]
    fn a_word_straddling_two_romanized_words_has_no_hanji_to_score() {
        let index = Index::from_tsv("較輸\tkhah-su\t10\n").unwrap();
        // trace: gold khah [0,4) + su [4,6), both romanized → one stretch
        // [0,6); output 較輸 [0,6) lies inside it → no Hanji on either side.
        // Its script (Hanji) is wrong for both words.
        let analysis = convert(&index, "khahsu");
        let scored = score_words(&[gold(4, None), gold(2, None)], &analysis);
        assert_eq!(scored.sentence.counts.hanji, 0);
        assert_eq!(scored.sentence.counts.hanji_errors, 0);
        assert_eq!(scored.script.romanized, (0, 2));
    }

    #[test]
    fn shown_errors_compare_the_script_and_the_reading() {
        let index = Index::from_tsv("的\tê\t900\n會\tē\t90\n食飯\ttsia̍h-pn̄g\t10\n").unwrap();
        let scripts = segmenter::ScriptModel::from_tsv("e5\t900\t10\t0\n").unwrap();
        let output = segmenter::n_best(&index, Some(&scripts), "e tsiahpng", 1).remove(0);
        let word = |reading: &str, hanji: Option<&str>| GoldWord {
            reading: reading.to_owned(),
            ..gold(letters(reading), hanji)
        };
        let rest = word("tsiah8-png7", Some("食飯"));
        // trace: the output is `ê食飯`, three units.
        for (first, errors) in [
            (word("e5", None), 0),
            (word("e7", None), 1),
            (word("e5", Some("的")), 1),
        ] {
            assert_eq!(shown_errors(&[first, rest.clone()], &output), (3, errors));
        }
    }

    #[test]
    fn edit_distance_counts_and_pairs_substitutions() {
        let chars = |s: &str| s.chars().collect::<Vec<_>>();
        assert_eq!(
            edit_distance(&chars("我卜去"), &chars("我欲去")),
            (1, vec![('卜', '欲')])
        );
        assert_eq!(edit_distance(&chars("我去"), &chars("我欲去")), (1, vec![]));
        assert_eq!(edit_distance::<char>(&[], &[]), (0, vec![]));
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
        let analysis = convert(&index, &Form::Continuous.input(tailo));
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
