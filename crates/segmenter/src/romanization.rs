//! One romanized syllable → its toneless TL base and its tone.
//!
//! Typed input and dictionary readings go through the same function, so a
//! typed `chhiⁿ`, `tshinn7` or `tshīnn` and the dictionary's `tshīnn` meet on
//! the base `tshinn`. POJ spellings are rewritten to TL
//! (`docs/phonetics` of TaigiKeyboard; the table below covers the spellings
//! that differ letter by letter).

use unicode_normalization::UnicodeNormalization;

/// A syllable's toneless TL spelling and, when known, its tone (1–9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Syllable {
    pub base: String,
    pub tone: Option<u8>,
}

/// Parses one syllable written with tone marks, a trailing tone digit, or no
/// tone. Returns `None` for anything that is not letters (plus marks and one
/// final digit). `with_default_tone` fills in tone 1 or 4 when no tone is
/// written — right for a dictionary reading, wrong for typed input, where
/// "no tone" means "any tone".
pub fn parse_syllable(text: &str, with_default_tone: bool) -> Option<Syllable> {
    let mut base = String::new();
    let mut tone = None;
    let mut chars = text.nfd().flat_map(char::to_lowercase).peekable();
    while let Some(c) = chars.next() {
        match c {
            'a'..='z' => base.push(c),
            // POJ o͘ (dot above right) and nasal ⁿ / ᴺ.
            '\u{0358}' if base.ends_with('o') => base.push('o'),
            'ⁿ' | 'ᴺ' => base.push_str("nn"),
            '1'..='9' if chars.peek().is_none() && !base.is_empty() && tone.is_none() => {
                tone = Some(c as u8 - b'0');
            }
            _ => match tone_of_mark(c) {
                Some(t) if tone.is_none() => tone = Some(t),
                _ => return None,
            },
        }
    }
    if base.is_empty() {
        return None;
    }
    let base = poj_to_tl(&base);
    if tone.is_none() && with_default_tone {
        tone = Some(if base.ends_with(['p', 't', 'k', 'h']) {
            4
        } else {
            1
        });
    }
    Some(Syllable { base, tone })
}

/// Whether `c` is a combining tone mark (TL and POJ write the same ones).
pub fn is_tone_mark(c: char) -> bool {
    tone_of_mark(c).is_some()
}

/// The tone a combining mark writes, in TL and POJ alike.
fn tone_of_mark(c: char) -> Option<u8> {
    Some(match c {
        '\u{0301}' => 2, // á
        '\u{0300}' => 3, // à
        '\u{0302}' => 5, // â
        '\u{030C}' => 6, // ǎ
        '\u{0304}' => 7, // ā
        '\u{030D}' => 8, // a̍
        '\u{030B}' => 9, // a̋
        _ => return None,
    })
}

/// Rewrites the POJ spellings that differ from TL. TL never uses `ch`, `oa`,
/// `oe`, `ou` or a final `ek` / `eng`, so the rewrite is safe on TL input.
fn poj_to_tl(base: &str) -> String {
    let mut tl = base
        .replace("chh", "tsh")
        .replace("ch", "ts")
        .replace("oa", "ua")
        .replace("oe", "ue")
        .replace("ou", "oo");
    for (poj, replacement) in [("eng", "ing"), ("ek", "ik")] {
        if let Some(stem) = tl.strip_suffix(poj) {
            tl = format!("{stem}{replacement}");
            break;
        }
    }
    tl
}

/// Splits a dictionary reading into syllables at spaces and hyphens
/// (`tsi̍t kò-guā-gue̍h`, `gín--á`); `None` when any syllable does not parse.
pub fn parse_reading(tl: &str) -> Option<Vec<Syllable>> {
    let syllables: Option<Vec<_>> = tl
        .split(|c: char| c.is_whitespace() || c == '-')
        .filter(|s| !s.is_empty())
        .map(|s| parse_syllable(s, true))
        .collect();
    syllables.filter(|s| !s.is_empty())
}

/// A reading as one key with its tones, `tsit4-ma2`: the identity of a word
/// whichever script it is written in (a romanized `tsit-má` and the Hanji
/// 這馬 share it). A syllable without a tone writes none.
pub fn reading_key(syllables: &[Syllable]) -> String {
    syllables
        .iter()
        .map(|s| match s.tone {
            Some(tone) => format!("{}{tone}", s.base),
            None => s.base.clone(),
        })
        .collect::<Vec<_>>()
        .join("-")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syllable(base: &str, tone: Option<u8>) -> Option<Syllable> {
        Some(Syllable {
            base: base.to_owned(),
            tone,
        })
    }

    #[test]
    fn tone_from_mark_digit_or_none() {
        assert_eq!(parse_syllable("tsia̍h", false), syllable("tsiah", Some(8)));
        assert_eq!(parse_syllable("tsiah8", false), syllable("tsiah", Some(8)));
        assert_eq!(parse_syllable("tsiah", false), syllable("tsiah", None));
        assert_eq!(parse_syllable("Guá", false), syllable("gua", Some(2)));
    }

    #[test]
    fn dictionary_readings_default_to_tone_1_or_4() {
        assert_eq!(parse_syllable("khi", true), syllable("khi", Some(1)));
        assert_eq!(parse_syllable("tsit", true), syllable("tsit", Some(4)));
    }

    #[test]
    fn poj_spellings_meet_tl() {
        assert_eq!(parse_syllable("chhiⁿ", false), syllable("tshinn", None));
        assert_eq!(parse_syllable("o͘", false), syllable("oo", None));
        assert_eq!(parse_syllable("hoa", false), syllable("hua", None));
        assert_eq!(parse_syllable("tek", false), syllable("tik", None));
        assert_eq!(parse_syllable("lêng", false), syllable("ling", Some(5)));
        assert_eq!(parse_syllable("chit8", false), syllable("tsit", Some(8)));
    }

    #[test]
    fn rejects_non_syllables() {
        assert_eq!(parse_syllable("", false), None);
        assert_eq!(parse_syllable("8", false), None);
        assert_eq!(parse_syllable("ts8i", false), None);
        assert_eq!(parse_syllable("á́", false), None);
        // A mark and a digit are two tones, like two marks.
        assert_eq!(parse_syllable("à2", false), None);
        assert_eq!(parse_syllable("我", false), None);
    }

    #[test]
    fn reading_keys_carry_tones_in_either_system() {
        let key = |tl| reading_key(&parse_reading(tl).unwrap());
        assert_eq!(key("tsit-má"), "tsit4-ma2");
        assert_eq!(key("chit-má"), "tsit4-ma2");
        assert_eq!(key("gín--á"), "gin2-a2");
    }

    #[test]
    fn readings_split_at_spaces_and_hyphens() {
        let reading = parse_reading("tsi̍t kò-guā-gue̍h").unwrap();
        let bases: Vec<_> = reading.iter().map(|s| s.base.as_str()).collect();
        assert_eq!(bases, ["tsit", "ko", "gua", "gueh"]);
        assert_eq!(parse_reading("gín--á").unwrap().len(), 2);
        assert_eq!(parse_reading("原住民"), None);
    }
}
