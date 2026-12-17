//! The older Han-Lo collections of taigi-corpus (文獻館, 台文館, 楊允言's and
//! the like), written the way tsbp is: their romanization typed as `hou7` and
//! `chiaN5`, and characters no font of the time had, as private-use code
//! points or compositions (`[人+因]`).
//!
//! Only the language model reads them (`lm-data`); the converter's script
//! counts stay tsbp's, the spelling the page follows.

use segmenter::{is_han, parse_syllable};

/// One line as a tsbp article would write it; `None` when a character of it
/// cannot be told.
pub fn clean_line(line: &str) -> Option<String> {
    let mut text = line.replace('\u{F020}', " ");
    for (from, to) in CHARACTERS {
        text = text.replace(from, to);
    }
    let lost = |c: char| {
        matches!(c,
            '\u{E000}'..='\u{F8FF}' | '\u{FFFD}' | '□'
            | '\u{3040}'..='\u{30FF}' | '\u{FF66}'..='\u{FF9F}' // Japanese
        )
    };
    if text.contains(lost) || has_composition(&text) {
        return None;
    }
    Some(marks(&text))
}

/// What the collections write for characters Unicode had not, or fonts had
/// not, when they were typed; each read off its contexts (`官廳袂食`,
/// `𪜶爹`, `你毋合伊計較`, `𨑨迌`).
const CHARACTERS: [(&str, &str); 14] = [
    ("\u{E000}", "袂"),
    ("\u{E001}", "𪜶"),
    ("\u{E002}", "毋"),
    ("\u{E003}", "𨑨"),
    ("\u{E004}", "迌"),
    ("\u{E029}", "𬦰"),
    ("[會+勿]", "袂"),
    ("[勿+會]", "袂"),
    ("[走@百]", "𬦰"),
    ("[立+店]", "踮"),
    ("[人+因]", "𪜶"),
    ("[毛^火]", "𤆬"),
    ("[敖^力]", "𠢕"),
    ("[禾+黑]", "䆀"),
];

/// `[口+留]`: one character spelled by its parts.
fn has_composition(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    chars.windows(5).any(|w| {
        w[0] == '['
            && w[4] == ']'
            && matches!(w[2], '+' | '^' | '@')
            && (is_han(w[1]) || is_han(w[3]))
    })
}

/// Tone digits as combining marks and the nasal `N` as `nn`: `chiaN5` →
/// `chiann` + U+0302. `parse_syllable` takes the mark after the last letter.
/// A digit that is no tone of the letters before it (`MP3`, `Covid19`)
/// stays.
fn marks(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_alphabetic() {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let end = i + chars[i..]
            .iter()
            .take_while(|c| c.is_ascii_alphabetic())
            .count();
        let syllable = nasal(chars[i..end].iter().collect());
        out.push_str(&syllable);
        i = end;
        if let Some(&digit) = chars.get(end)
            && !chars.get(end + 1).is_some_and(char::is_ascii_digit)
            && let Some(mark) = tone(&syllable, digit)
        {
            out.push_str(mark);
            i += 1;
        }
    }
    out
}

/// `chiaN` → `chiann`, `hiahN` and `hiaNh` → `hiannh`, `houN` → `honn`: the
/// dictionary writes a nasal o with one letter.
fn nasal(syllable: String) -> String {
    let (stem, stop) = if let Some(stem) = syllable.strip_suffix('N') {
        match stem.strip_suffix('h') {
            Some(stem) => (stem, "h"),
            None => (stem, ""),
        }
    } else if let Some(stem) = syllable.strip_suffix("Nh") {
        (stem, "h")
    } else {
        return syllable;
    };
    if !stem.ends_with(['a', 'e', 'i', 'o', 'u']) {
        return syllable;
    }
    let stem = match stem.strip_suffix("ou") {
        Some(start) => format!("{start}o"),
        None => stem.to_owned(),
    };
    format!("{stem}nn{stop}")
}

/// The mark of a tone digit after `syllable` (tones 1 and 4 write none);
/// `None` when the two do not go together.
fn tone(syllable: &str, digit: char) -> Option<&'static str> {
    // `M7`, `U7` and `A2` start sentences; `MP3` and `H2` do not.
    let taigi = syllable.contains(char::is_lowercase)
        || matches!(syllable, "A" | "E" | "I" | "O" | "U" | "M");
    if !taigi || parse_syllable(syllable, false).is_none() {
        return None;
    }
    let stop = syllable.to_lowercase().ends_with(['p', 't', 'k', 'h']);
    match (digit, stop) {
        ('1', false) | ('4', true) => Some(""),
        ('2', false) => Some("\u{0301}"),
        ('3', false) => Some("\u{0300}"),
        ('5', false) => Some("\u{0302}"),
        ('7', false) => Some("\u{0304}"),
        ('8', true) => Some("\u{030D}"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{hanji::HanjiReader, lm};
    use segmenter::Index;

    #[test]
    fn numeric_romanization_reads_as_tsbp_does() {
        let tsv =
            "予\thōo\t30\n正\ttsiànn\t20\n人\tlâng\t90\n的\tê\t90\n食\ttsia̍h\t50\n毋\tm̄\t40\n";
        let index = Index::from_tsv(tsv).unwrap();
        let reader = HanjiReader::from_index_tsv(tsv);
        let units = |text: &str| lm::line(&lm::from_tsbp(text, &index, &reader));
        let numeric = clean_line("M7 hou7人chiah8 chiaN3 lang5--e5食").unwrap();
        assert_eq!(
            units(&numeric),
            "m7 hoo7 人 tsiah8 tsiann3 lang5 e5 食 <sep>"
        );
        assert_eq!(units(&numeric), units("M̄ hō͘人chia̍h chiàⁿ lâng--ê食"));
    }

    #[test]
    fn nasals_in_every_spelling() {
        for (written, read) in [
            ("siN", "sinn"),
            ("HouN7", "Honn\u{0304}"),
            ("houNh", "honnh"),
            ("sihN8", "sinnh\u{030D}"),
            ("hiaNh4", "hiannh"),
            ("JAN", "JAN"),
            ("hN", "hN"),
        ] {
            assert_eq!(clean_line(written).as_deref(), Some(read));
        }
    }

    #[test]
    fn digits_that_are_no_tone_stay() {
        for text in ["MP3", "Covid19", "lang8", "chiah5", "第3個", "happy"] {
            assert_eq!(clean_line(text).as_deref(), Some(text));
        }
        assert_eq!(clean_line("hit4个").as_deref(), Some("hit个"));
    }

    #[test]
    fn characters_are_restored_or_the_line_is_left_out() {
        assert_eq!(
            clean_line("\u{E001}爹\u{E000}來，[人+因]真[敖^力]").as_deref(),
            Some("𪜶爹袂來，𪜶真𠢕")
        );
        for text in ["透早\u{E04F}暗", "啦[口+留]", "□□", "捷克(チェッコ)"] {
            assert_eq!(clean_line(text), None);
        }
        assert_eq!(clean_line("[kap]我[註]").as_deref(), Some("[kap]我[註]"));
    }
}
