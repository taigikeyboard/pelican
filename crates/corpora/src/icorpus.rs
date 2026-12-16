//! `icorpus_hanji` of taigikeyboard/taigi-corpus: iCorpus news in Hanji,
//! segmented into words, each word aligned with its Tâi-lô (numeric tones)
//! in `metadata.parallel_poj` (the field name is the corpus's; the text is
//! TL). CC BY 4.0, Han / Tâi-lô edition by 薛丞宏.
//!
//! The TL is what the author meant, so typing it gives the converter the
//! exact readings (會 `e7` stays `e7`): a test of word choice alone.

/// Salt of the article split (`crate::split_of`); fixed for good.
pub const SPLIT_SALT: &str = "taigi-segmenter-icorpus-2026-12-13";

/// One word: its written form (Hanji, or romanization the author kept, such
/// as `kinn1` or `Obama`) and its TL.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub surface: String,
    pub tl: String,
}

/// One article: its id and its lines, each a sequence of aligned words.
#[derive(Debug, Clone, PartialEq)]
pub struct Article {
    pub id: String,
    pub lines: Vec<Vec<Word>>,
    /// Lines left out because their Hanji and TL word counts differ.
    pub misaligned: usize,
}

/// Reads `icorpus_hanji.jsonl`.
pub fn parse(jsonl: &str) -> Result<Vec<Article>, String> {
    jsonl
        .lines()
        .filter(|l| !l.is_empty())
        .enumerate()
        .map(|(number, line)| {
            let value: serde_json::Value =
                serde_json::from_str(line).map_err(|e| format!("line {}: {e}", number + 1))?;
            let text = |v: &serde_json::Value, name: &str| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("line {}: no `{name}`", number + 1))
            };
            let id = text(&value["id"], "id")?;
            let hanji = text(&value["text"], "text")?;
            let tl = text(&value["metadata"]["parallel_poj"], "metadata.parallel_poj")?;
            Ok(article(id, &hanji, &tl))
        })
        .collect()
}

fn article(id: String, hanji: &str, tl: &str) -> Article {
    let mut lines = Vec::new();
    let mut misaligned = 0;
    let (hanji_lines, tl_lines): (Vec<&str>, Vec<&str>) =
        (hanji.lines().collect(), tl.lines().collect());
    if hanji_lines.len() != tl_lines.len() {
        return Article {
            id,
            lines,
            misaligned: hanji_lines.len().max(tl_lines.len()),
        };
    }
    for (h, t) in hanji_lines.iter().zip(&tl_lines) {
        let (h, t): (Vec<&str>, Vec<&str>) = (
            h.split_whitespace().collect(),
            t.split_whitespace().collect(),
        );
        if h.is_empty() {
            continue;
        }
        if h.len() != t.len() {
            misaligned += 1;
            continue;
        }
        lines.push(
            h.iter()
                .zip(&t)
                .map(|(s, t)| Word {
                    surface: (*s).to_owned(),
                    tl: (*t).to_owned(),
                })
                .collect(),
        );
    }
    Article {
        id,
        lines,
        misaligned,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_words_and_skips_misaligned_lines() {
        let line = r#"{"id": "icorpus_hanji:1", "text": "伊 佇 Chicago\n選舉人 票 kinn1\n壞 行", "metadata": {"parallel_poj": "i1 ti7 Chicago\nsuan2-ki2-jin5 phio3 kinn1\npháinn"}}"#;
        let articles = parse(line).unwrap();
        assert_eq!(articles[0].id, "icorpus_hanji:1");
        assert_eq!(articles[0].lines.len(), 2);
        assert_eq!(articles[0].misaligned, 1);
        assert_eq!(
            articles[0].lines[1][2],
            Word {
                surface: "kinn1".into(),
                tl: "kinn1".into()
            }
        );
    }
}
