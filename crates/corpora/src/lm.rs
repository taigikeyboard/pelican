//! Training text as the language model reads it (roadmap phase 8). The
//! tokens themselves are `segmenter::units`, which the converter's output
//! goes through too, so the model is scored on the tokens it was trained on.

use std::collections::BTreeSet;

pub use segmenter::units::{Unit, from_conversion, line, push_boundary};
use segmenter::units::{push_key, push_written};
use segmenter::{Index, parse_reading, reading_key};

use crate::hanji::HanjiReader;
use crate::icorpus;
use crate::tsbp::{self, Piece, Word};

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
