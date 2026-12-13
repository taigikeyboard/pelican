//! Character classes that decide where the lattice runs.
//!
//! Han-Lo text mixes Hanji with romanized words (TL or POJ). Only Hanji runs
//! go through the dictionary lattice; a romanized run is one token as written.

/// A Han ideograph, including the extension blocks Taigi Hanji use (𪜶, 𫝛).
pub fn is_han(c: char) -> bool {
    matches!(c,
        '\u{3007}'                  // 〇
        | '\u{3400}'..='\u{4DBF}'   // Extension A
        | '\u{4E00}'..='\u{9FFF}'   // Unified Ideographs
        | '\u{F900}'..='\u{FAFF}'   // Compatibility Ideographs
        | '\u{20000}'..='\u{3347F}' // Extensions B–J
    )
}

/// A character that can start or continue a romanized syllable: a Latin
/// letter (with precomposed tone marks), a combining mark (NFD tone marks,
/// POJ dot above right U+0358) or the POJ nasal ⁿ / ᴺ.
pub fn is_roman_letter(c: char) -> bool {
    matches!(c,
        'a'..='z' | 'A'..='Z'
        | '\u{00C0}'..='\u{00D6}' | '\u{00D8}'..='\u{00F6}' | '\u{00F8}'..='\u{024F}'
        | '\u{1E00}'..='\u{1EFF}'   // Latin Extended Additional
        | '\u{0300}'..='\u{036F}'   // Combining Diacritical Marks (incl. U+0358)
        | '\u{207F}' | '\u{1D3A}'   // ⁿ ᴺ
    )
}

/// A mark that belongs to the character before it and never starts a token:
/// a combining diacritic, or a variation selector (`葛︀`, IVS U+E0100…).
pub fn is_attached_mark(c: char) -> bool {
    matches!(c,
        '\u{0300}'..='\u{036F}'
        | '\u{FE00}'..='\u{FE0F}'
        | '\u{E0100}'..='\u{E01EF}'
    )
}

/// A hyphen joining romanized syllables: ASCII `-`, U+2010, or the
/// non-breaking U+2011.
pub fn is_hyphen(c: char) -> bool {
    matches!(c, '-' | '\u{2010}' | '\u{2011}')
}

/// An ASCII or full-width digit.
pub fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || ('\u{FF10}'..='\u{FF19}').contains(&c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn han_covers_extension_b_hanji() {
        assert!(is_han('我'));
        assert!(is_han('𪜶'));
        assert!(!is_han('a'));
        assert!(!is_han('，'));
    }

    #[test]
    fn roman_covers_tl_and_poj_marks() {
        for c in "tsia̍hpn̄gâóo͘ⁿ".chars() {
            assert!(is_roman_letter(c), "{c:?}");
        }
        assert!(!is_roman_letter('-'));
        assert!(!is_roman_letter('1'));
        assert!(!is_roman_letter('我'));
    }

    #[test]
    fn attached_marks_hyphens_and_digits() {
        assert!(is_attached_mark('\u{0301}'));
        assert!(is_attached_mark('\u{FE00}'));
        assert!(is_attached_mark('\u{E0100}'));
        assert!(!is_attached_mark('a'));
        assert!(is_hyphen('\u{2011}'));
        assert!(!is_hyphen('—'));
        assert!(is_digit('７'));
        assert!(!is_digit('七'));
    }
}
