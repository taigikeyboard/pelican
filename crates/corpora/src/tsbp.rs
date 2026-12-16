//! 台文通訊BONG報 articles → sequences of words, each with its reading keys and
//! the script the author wrote it in.
//!
//! Both scripts are cut into words by the same dictionary the converter
//! uses: a romanized stretch goes through `segmenter::convert` (so `khì--ah`
//! becomes 去 + `ah`, as typing it would), a Hanji run through the Hanji
//! lattice. Every key is therefore a reading the converter can produce.

use segmenter::{
    Index, TokenKind, convert, is_attached_mark, is_han, is_hyphen, is_roman_letter, parse_reading,
    reading_key,
};

use crate::hanji::HanjiReader;

/// Salt of the article split (`crate::split_of`): the script counts learn
/// from train, evaluation scores dev or holdout.
pub const SPLIT_SALT: &str = "taigi-segmenter-script-2026-12-13";

/// Where the donation footer starts; the text after it is not the article.
const FOOTER: &str = "歡迎捐款贊助";

/// A dictionary word as written (Hanji, or the romanized text it was read
/// from), the readings it may have with their shares (one reading with share
/// 1 for a romanized word), and whether the author romanized it.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub surface: String,
    pub readings: Vec<(String, f64)>,
    pub romanized: bool,
}

/// A stretch of an article.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Word(Word),
    /// Hanji no dictionary word with a readable TL covers.
    Hanji(String),
    /// Letters that are no Taigi word: an all-capitals name, or romanization
    /// no dictionary word covers.
    Roman,
    /// A hyphen that joins no two romanized words (`看--ê`).
    Hyphen,
    /// Punctuation, digits, a URL.
    Other,
}

/// One word of an article, or a break in the word sequence: one or more
/// neighbouring pieces that are no word.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Word(Word),
    Break,
}

/// One article: its id and its JSONL `text`.
pub struct Article {
    pub id: String,
    pub text: String,
}

/// Reads `tsbp.jsonl`: one JSON object per line with `id` and `text`.
pub fn parse(jsonl: &str) -> Result<Vec<Article>, String> {
    jsonl
        .lines()
        .filter(|l| !l.is_empty())
        .enumerate()
        .map(|(number, line)| {
            let value: serde_json::Value =
                serde_json::from_str(line).map_err(|e| format!("line {}: {e}", number + 1))?;
            let field = |name: &str| {
                value[name]
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("line {}: no `{name}`", number + 1))
            };
            Ok(Article {
                id: field("id")?,
                text: field("text")?,
            })
        })
        .collect()
}

/// The article's words in order, with breaks where the sequence is cut.
pub fn items(text: &str, index: &Index, reader: &HanjiReader) -> Vec<Item> {
    let mut items = Vec::new();
    for piece in pieces(text, index, reader) {
        match piece {
            Piece::Word(word) => items.push(Item::Word(word)),
            _ if matches!(items.last(), Some(Item::Break)) => {}
            _ => items.push(Item::Break),
        }
    }
    items
}

/// The article without the donation footer.
pub fn body(text: &str) -> &str {
    text.split(FOOTER).next().unwrap_or("")
}

/// The article cut into words and everything between them, whitespace left
/// out.
pub fn pieces(text: &str, index: &Index, reader: &HanjiReader) -> Vec<Piece> {
    let text = body(text);
    let chars: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    // Romanized words waiting to be read together, joined by spaces.
    let mut roman = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if is_roman_letter(c) && !is_attached_mark(c) {
            let mut end = roman_word_end(&chars, i);
            let word: String = chars[i..end].iter().collect();
            // A URL or an e-mail address runs on past the letters: skip its
            // ASCII to the next space or non-ASCII character.
            let url = matches!(chars.get(end), Some(':' | '.' | '/' | '@'))
                && chars
                    .get(end + 1)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '/');
            if url {
                end = run_end(&chars, end, |c| c.is_ascii() && !c.is_whitespace());
            }
            // All capitals (`BONG`, `FB`) is a name or an acronym, not Taigi.
            let capitals = word.chars().filter(|c| c.is_alphabetic()).count() > 1
                && !word.chars().any(char::is_lowercase);
            if url || capitals {
                flush_roman(&mut roman, index, &mut pieces);
                pieces.push(if url { Piece::Other } else { Piece::Roman });
            } else {
                if !roman.is_empty() {
                    roman.push(' ');
                }
                roman.push_str(&word);
            }
            i = end;
        } else if c.is_whitespace() {
            i += 1;
        } else {
            flush_roman(&mut roman, index, &mut pieces);
            if is_han(c) {
                let end = run_end(&chars, i, |c| is_han(c) || is_attached_mark(c));
                let run: Vec<char> = chars[i..end]
                    .iter()
                    .copied()
                    .filter(|&c| is_han(c))
                    .collect();
                let mut at = 0;
                for (len, word) in reader.read(&run) {
                    let surface: String = run[at..at + len].iter().collect();
                    at += len;
                    let readings: Vec<(String, f64)> = word
                        .into_iter()
                        .flatten()
                        .filter_map(|(tl, share)| {
                            parse_reading(tl).map(|s| (reading_key(&s), *share))
                        })
                        .collect();
                    pieces.push(if readings.is_empty() {
                        Piece::Hanji(surface)
                    } else {
                        Piece::Word(Word {
                            surface,
                            readings,
                            romanized: false,
                        })
                    });
                }
                i = end;
            } else {
                pieces.push(if is_hyphen(c) {
                    Piece::Hyphen
                } else {
                    Piece::Other
                });
                i += 1;
            }
        }
    }
    flush_roman(&mut roman, index, &mut pieces);
    pieces
}

/// Reads the pending romanized words as the converter would and appends
/// them.
fn flush_roman(roman: &mut String, index: &Index, pieces: &mut Vec<Piece>) {
    if roman.is_empty() {
        return;
    }
    for token in convert(index, None, roman).tokens {
        match token.kind {
            TokenKind::Space => {}
            TokenKind::Word => {
                // The reading as the author spelled it when the dictionary
                // has it (`sionn` is sionn1, though Khiin counts sionn1 and
                // sionn7 alike); else the converter's first.
                let keys: Vec<String> = token
                    .candidates
                    .iter()
                    .filter_map(|c| parse_reading(&c.tl))
                    .map(|s| reading_key(&s))
                    .collect();
                let written = parse_reading(&token.surface).map(|s| reading_key(&s));
                let key = keys
                    .iter()
                    .find(|k| Some(*k) == written.as_ref())
                    .or(keys.first())
                    .cloned();
                pieces.push(match key {
                    Some(key) => Piece::Word(Word {
                        surface: token.surface.clone(),
                        readings: vec![(key, 1.0)],
                        romanized: true,
                    }),
                    None => Piece::Roman,
                });
            }
            TokenKind::Roman => pieces.push(Piece::Roman),
            TokenKind::Other => pieces.push(Piece::Other),
        }
    }
    roman.clear();
}

fn run_end(chars: &[char], start: usize, class: impl Fn(char) -> bool) -> usize {
    start + chars[start..].iter().take_while(|&&c| class(c)).count()
}

/// End of a romanized word: letters and marks, joined by hyphens (`--` for
/// the neutral tone) when a letter follows.
fn roman_word_end(chars: &[char], start: usize) -> usize {
    let mut end = run_end(chars, start, is_roman_letter);
    loop {
        let after = run_end(chars, end, is_hyphen);
        if after > end
            && chars
                .get(after)
                .is_some_and(|&c| is_roman_letter(c) && !is_attached_mark(c))
        {
            end = run_end(chars, after, is_roman_letter);
        } else {
            return end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: &str = "我\tguá\t100\n電影\ttiān-iánn\t50\n愛\tài\t30\n去\tkhì\t30\n\
                         啊\tah\t20\n摸\tbong\t5\n毋過\tm̄-koh\t10\n";

    fn index() -> Index {
        Index::from_tsv(INDEX).unwrap()
    }

    fn reader() -> HanjiReader {
        HanjiReader::from_index_tsv(INDEX)
    }

    fn word(surface: &str, key: &str, romanized: bool) -> Item {
        Item::Word(Word {
            surface: surface.to_owned(),
            readings: vec![(key.to_owned(), 1.0)],
            romanized,
        })
    }

    #[test]
    fn both_scripts_are_cut_by_the_dictionary() {
        assert_eq!(
            items("我ài看電影，m̄-koh guá khì--ah", &index(), &reader()),
            [
                word("我", "gua2", false),
                word("ài", "ai3", true),
                Item::Break, // 看 is not in this dictionary
                word("電影", "tian7-iann2", false),
                Item::Break,
                word("m̄-koh", "m7-koh4", true),
                word("guá", "gua2", true),
                word("khì", "khi3", true), // `khì--ah` reads as two words
                word("ah", "ah4", true),
            ]
        );
    }

    #[test]
    fn capitals_urls_footer_and_foreign_words_break_the_sequence() {
        assert_eq!(
            items(
                "guá BONG https://x.org我 happy 我歡迎捐款贊助 guá",
                &index(),
                &reader()
            ),
            [
                word("guá", "gua2", true),
                Item::Break,
                word("我", "gua2", false), // the URL skip stops at 我
                Item::Break,               // `happy` is no dictionary reading
                word("我", "gua2", false),
            ]
        );
    }

    #[test]
    fn a_romanized_word_keeps_the_reading_its_author_spelled() {
        // 尚 siōnn listed first: the converter's first candidate for the
        // toneless `sionn` would be sionn7.
        let tsv = "尚\tsiōnn\t10\n箱\tsionn\t10\n";
        let index = Index::from_tsv(tsv).unwrap();
        let reader = HanjiReader::from_index_tsv(tsv);
        assert_eq!(
            convert(&index, None, "sionn").tokens[0].candidates[0].hanzi,
            "尚"
        );
        // Each alone: a stretch with any tone mark is read tone for tone by
        // the converter already; only a toneless stretch needs the spelling.
        // trace: `sionn` parses to sionn1 (unmarked = tone 1) → 箱's reading;
        // `siōnn` to sionn7.
        assert_eq!(
            items("sionn", &index, &reader),
            [word("sionn", "sionn1", true)]
        );
        assert_eq!(
            items("siōnn", &index, &reader),
            [word("siōnn", "sionn7", true)]
        );
    }
}
