//! Reads Kautian example sentences from taigi_typing's `exampleSentences.js`
//! (taigikeyboard's `corpus/taigi-typing` submodule) and splits them into the
//! dev and holdout sets.
//!
//! The file is a JavaScript array literal (trailing commas, so not JSON) with
//! one `"key": "value",` field per line. Only `hanji`, `tailo` and `dic_url`
//! are read; each value is decoded as a JSON string.

/// One example sentence of a Kautian headword.
#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    /// The headword id from `dic_url` (`…/su/<id>`): every example of one
    /// headword lands in the same set.
    pub headword: u32,
    pub hanji: String,
    pub tailo: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Set {
    Dev,
    Holdout,
}

/// One headword in five goes to the holdout set. The hash spreads ids that
/// are numbered by dictionary order; the salt fixes the split for good.
pub fn set_of(headword: u32) -> Set {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a
    for byte in format!("taigi-segmenter-eval-2026-12-13:{headword}").bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    if hash.is_multiple_of(5) {
        Set::Holdout
    } else {
        Set::Dev
    }
}

/// Parses every example: `hanji` and `tailo`, closed by `dic_url`. A field
/// that repeats before `dic_url`, a `dic_url` without both, and a value that
/// is not a JSON string are errors; a trailing `hanji` / `tailo` without
/// `dic_url` is ignored.
pub fn parse(text: &str) -> Result<Vec<Example>, String> {
    let mut examples = Vec::new();
    let (mut hanji, mut tailo) = (None, None);
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        let Some((key, value)) = field(line) else {
            continue;
        };
        let value = || -> Result<String, String> {
            serde_json::from_str(value).map_err(|e| format!("line {}: {e}", number + 1))
        };
        let set_once = |slot: &mut Option<String>| -> Result<(), String> {
            if slot.replace(value()?).is_some() {
                return Err(format!("line {}: {key} repeats before dic_url", number + 1));
            }
            Ok(())
        };
        match key {
            "hanji" => set_once(&mut hanji)?,
            "tailo" => set_once(&mut tailo)?,
            "dic_url" => {
                let url = value()?;
                let headword = url
                    .rsplit('/')
                    .next()
                    .and_then(|id| id.parse().ok())
                    .ok_or_else(|| format!("line {}: no headword id in {url}", number + 1))?;
                let (Some(hanji), Some(tailo)) = (hanji.take(), tailo.take()) else {
                    return Err(format!(
                        "line {}: dic_url without hanji and tailo",
                        number + 1
                    ));
                };
                examples.push(Example {
                    headword,
                    hanji,
                    tailo,
                });
            }
            _ => {}
        }
    }
    Ok(examples)
}

/// `"key": <value>,` → (`key`, `<value>`), the value still JSON-encoded.
fn field(line: &str) -> Option<(&str, &str)> {
    let rest = line.strip_prefix('"')?;
    let (key, rest) = rest.split_once("\":")?;
    Some((key, rest.trim().trim_end_matches(',')))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"const exampleSentences = [
  [
    {
      "hanji": "紅嬰仔哭甲一身軀汗。",
      "tailo": "Âng-enn-á khàu kah tsi̍t sin-khu kuānn.",
      "huagi": "小嬰兒哭得滿身大汗。",
      "audio_url": "https://static.kiantiong.com/1-2-1.mp3",
      "dic_url": "https://sutian.moe.edu.tw/und-hani/su/1"
    },
    {
      "hanji": "伊講\"好\"。",
      "tailo": "I kóng \"hó\".",
      "dic_url": "https://sutian.moe.edu.tw/und-hani/su/22"
    },
  ],
];
"#;

    #[test]
    fn reads_hanji_tailo_and_headword() {
        let examples = parse(SAMPLE).unwrap();
        assert_eq!(examples.len(), 2);
        assert_eq!(examples[0].headword, 1);
        assert_eq!(examples[0].hanji, "紅嬰仔哭甲一身軀汗。");
        assert_eq!(examples[1].tailo, "I kóng \"hó\".");
        assert_eq!(examples[1].headword, 22);
    }

    #[test]
    fn dic_url_without_sentence_is_an_error() {
        let error = parse(r#""dic_url": "https://x/su/3","#).unwrap_err();
        assert!(error.contains("without hanji"), "{error}");
    }

    #[test]
    fn repeated_field_before_dic_url_is_an_error() {
        let error = parse("\"hanji\": \"我\",\n\"hanji\": \"你\",\n").unwrap_err();
        assert!(error.contains("hanji repeats"), "{error}");
    }

    #[test]
    fn split_is_fixed_and_about_one_in_five() {
        let holdout = (1..=10_000).filter(|&h| set_of(h) == Set::Holdout).count();
        assert!((1_800..2_200).contains(&holdout), "{holdout}");
        assert_eq!(set_of(1), set_of(1));
    }
}
