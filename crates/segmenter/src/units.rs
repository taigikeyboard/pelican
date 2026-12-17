//! Text as the language model reads it (roadmap phase 8): one token per Han
//! character, one per toned romanized syllable, and one each for letters no
//! dictionary word covers and for a stretch of punctuation or digits.
//!
//! Training text (`corpora::lm`), finished conversions and the search
//! (`beam`) all go through this module.

use std::fmt;

use crate::{
    Candidate, Conversion, Token, TokenKind, is_attached_mark, is_han, is_hyphen, is_roman_letter,
    parse_reading, reading_key,
};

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

/// The syllables of a reading key.
pub fn push_key(units: &mut Vec<Unit>, key: &str) {
    units.extend(key.split('-').map(|s| Unit::Syllable(s.to_owned())));
}

/// Written text: its Han characters, letters as `Roman`, the rest a
/// boundary. A hyphen is dropped, so it is no boundary, and letters on both
/// sides of it are two `Roman` (`Coca-Cola`).
pub fn push_written(units: &mut Vec<Unit>, text: &str) {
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

/// A word as it is written: its Hanji, or the syllables of its TL.
pub(crate) fn push_word(units: &mut Vec<Unit>, word: &Candidate, romanized: bool) {
    if romanized {
        // The index holds only readings that parse.
        let key = parse_reading(&word.tl).map(|s| reading_key(&s));
        push_key(units, &key.unwrap_or_default());
    } else {
        push_written(units, &word.hanzi);
    }
}

/// One token of a conversion. A space is none, unless it holds a line end.
pub(crate) fn push_token(units: &mut Vec<Unit>, token: &Token) {
    match (token.kind, token.candidates.first()) {
        (TokenKind::Space, _) if token.surface.contains('\n') => push_boundary(units),
        (TokenKind::Space, _) => {}
        (TokenKind::Roman, _) => units.push(Unit::Roman),
        (TokenKind::Word, Some(word)) => push_word(units, word, token.romanized),
        (TokenKind::Word | TokenKind::Other, _) => push_written(units, &token.surface),
    }
}

/// One of the converter's candidates.
pub fn from_conversion(conversion: &Conversion) -> Vec<Unit> {
    let mut units = Vec::new();
    for token in &conversion.tokens {
        push_token(&mut units, token);
    }
    units
}
