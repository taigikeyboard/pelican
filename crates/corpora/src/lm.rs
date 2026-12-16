//! Text as the language model reads it (roadmap phase 8): one token per Han
//! character, one per toned romanized syllable, and one each for letters no
//! dictionary word covers and for a stretch of punctuation or digits.
//!
//! Training text and converter output go through this module alike, so the
//! model is scored on the tokens it was trained on.

use std::collections::BTreeSet;
use std::fmt;

use segmenter::{
    Conversion, Index, TokenKind, is_attached_mark, is_han, is_hyphen, is_roman_letter,
    parse_reading, reading_key,
};

use crate::hanji::HanjiReader;
use crate::icorpus;
use crate::tsbp::{self, Piece, Word};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unit {
    Han(char),
    /// A toned TL syllable, as `reading_key` writes it (`tsit4`).
    Syllable(String),
    /// Letters no dictionary word covers.
    Roman,
    /// Punctuation, digits, a line end.
    Boundary,
    /// A character Unicode does not have, spelled as an ideographic
    /// description sequence (`⿰下昏`).
    Unknown,
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unit::Han(c) => write!(f, "{c}"),
            Unit::Syllable(key) => f.write_str(key),
            Unit::Roman => f.write_str("<roman>"),
            Unit::Boundary => f.write_str("<sep>"),
            Unit::Unknown => f.write_str("<unk>"),
        }
    }
}

/// Units separated by spaces.
pub fn line(units: &[Unit]) -> String {
    let units: Vec<String> = units.iter().map(Unit::to_string).collect();
    units.join(" ")
}

/// Appends a boundary unless one is there already or the text starts here.
pub fn push_boundary(units: &mut Vec<Unit>) {
    if !matches!(units.last(), None | Some(Unit::Boundary)) {
        units.push(Unit::Boundary);
    }
}

fn push_key(units: &mut Vec<Unit>, key: &str) {
    units.extend(key.split('-').map(|s| Unit::Syllable(s.to_owned())));
}

/// Written text: its Han characters, letters as `Roman`, the rest a
/// boundary. A hyphen is dropped, so it is no boundary, and letters on both
/// sides of it are two `Roman` (`Coca-Cola`).
fn push_written(units: &mut Vec<Unit>, text: &str) {
    let mut letters = false;
    for c in text.chars() {
        if is_roman_letter(c) {
            if !letters {
                units.push(Unit::Roman);
            }
        } else if is_han(c) {
            units.push(Unit::Han(c));
        } else if !is_attached_mark(c) && !is_hyphen(c) {
            push_boundary(units);
        }
        letters = is_roman_letter(c);
    }
}

/// A tsbp article (`tsbp::Article::text`).
pub fn from_tsbp(text: &str, index: &Index, reader: &HanjiReader) -> Vec<Unit> {
    let mut units = Vec::new();
    for line in tsbp::body(text).lines() {
        for piece in tsbp::pieces(line, index, reader) {
            match piece {
                Piece::Word(Word {
                    readings,
                    romanized: true,
                    ..
                }) => push_key(&mut units, &readings[0].0),
                Piece::Word(word) => push_written(&mut units, &word.surface),
                Piece::Hanji(hanji) => push_written(&mut units, &hanji),
                Piece::Roman => units.push(Unit::Roman),
                Piece::Hyphen => {}
                Piece::Other => push_boundary(&mut units),
            }
        }
        push_boundary(&mut units);
    }
    units
}

/// An iCorpus line. A word the author kept romanized (`kinn1`) is its
/// syllables when all of them are in `syllables`, the toned syllables of the
/// dictionary; else it is a foreign word (`Obama`).
pub fn from_icorpus(line: &[icorpus::Word], syllables: &BTreeSet<String>) -> Vec<Unit> {
    let mut units = Vec::new();
    for word in line {
        if word
            .surface
            .chars()
            .any(|c| ('\u{2FF0}'..='\u{2FFF}').contains(&c))
        {
            units.push(Unit::Unknown);
            continue;
        }
        let key = parse_reading(&word.surface)
            .map(|s| reading_key(&s))
            .filter(|key| key.split('-').all(|s| syllables.contains(s)));
        match key {
            Some(key) => push_key(&mut units, &key),
            None => push_written(&mut units, &word.surface),
        }
    }
    units
}

/// One of the converter's candidates.
pub fn from_conversion(conversion: &Conversion) -> Vec<Unit> {
    let mut units = Vec::new();
    for token in &conversion.tokens {
        match (token.kind, token.candidates.first()) {
            (TokenKind::Space, _) if token.surface.contains('\n') => push_boundary(&mut units),
            (TokenKind::Space, _) => {}
            (TokenKind::Roman, _) => units.push(Unit::Roman),
            (TokenKind::Word, Some(c)) if token.romanized => {
                // The index holds only readings that parse.
                let key = parse_reading(&c.tl).map(|s| reading_key(&s));
                push_key(&mut units, &key.unwrap_or_default());
            }
            (TokenKind::Word | TokenKind::Other, _) => push_written(&mut units, token.text()),
        }
    }
    units
}

#[cfg(test)]
mod tests {
    use super::*;
    use segmenter::{ScriptModel, n_best};

    const INDEX: &str = "我\tguá\t100\n電影\ttiān-iánn\t50\n愛\tài\t30\n\
                         去\tkhì\t30\n啊\tah\t20\n的\tê\t90\n";

    #[test]
    fn an_article_and_the_converter_give_the_same_units() {
        let index = Index::from_tsv(INDEX).unwrap();
        let reader = HanjiReader::from_index_tsv(INDEX);
        // trace: 看 is in no dictionary word but stays a character; `happy`
        // is letters; 「，」 and the final 「。」 are boundaries.
        let article = from_tsbp("我ài看電影，，我 happy。", &index, &reader);
        assert_eq!(line(&article), "我 ai3 看 電 影 <sep> 我 <roman> <sep>");

        let scripts = ScriptModel::from_tsv("ai3\t90\t0\t0\n").unwrap();
        let converted = n_best(&index, Some(&scripts), "gua2 ai3看tian7-iann2，，gua2。", 1);
        assert_eq!(
            line(&from_conversion(&converted[0])),
            "我 ai3 看 電 影 <sep> 我 <sep>"
        );
    }

    #[test]
    fn hyphens_join_and_line_ends_part_on_both_sides() {
        let index = Index::from_tsv(INDEX).unwrap();
        let reader = HanjiReader::from_index_tsv(INDEX);
        let expected = "我 去 ah4 <sep> 看 e5 我 <sep>";
        let article = from_tsbp("我去--ah\n看--ê我\n歡迎捐款贊助\n我", &index, &reader);
        assert_eq!(line(&article), expected);

        let scripts = ScriptModel::from_tsv("ah4\t90\t0\t0\ne5\t90\t0\t0\n").unwrap();
        let converted = n_best(&index, Some(&scripts), "gua2 khi3--ah4\n看--e5 gua2\n", 1);
        assert_eq!(line(&from_conversion(&converted[0])), expected);
    }

    #[test]
    fn icorpus_words_keep_dictionary_syllables_only() {
        let syllables = BTreeSet::from(["kinn1".to_owned()]);
        let words: Vec<icorpus::Word> = ["票", "kinn1", "Obama", "（", "⿰下昏暗", "Ａ型"]
            .map(|surface| icorpus::Word {
                surface: surface.to_owned(),
                tl: String::new(),
            })
            .to_vec();
        // trace: full-width Ａ is no romanized letter here → boundary.
        assert_eq!(
            line(&from_icorpus(&words, &syllables)),
            "票 kinn1 <roman> <sep> <unk> <sep> 型"
        );
    }
}
