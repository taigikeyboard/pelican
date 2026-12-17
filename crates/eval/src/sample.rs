//! A fixed sample of dev sentences per set, with what scores a conversion of
//! each: what language models and search settings are compared on.
//!
//! Kautian and iCorpus run without scripts and count Han characters; tsbp
//! runs with scripts and counts what is shown (`score::shown_errors`).

use std::error::Error;

use corpora::hanji::HanjiReader;
use corpora::{Split, fnv1a, icorpus as news, tsbp as articles};
use segmenter::{Conversion, Index, ScriptModel};

use crate::score::{self, GoldWord};
use crate::{corpus, icorpus, kautian, tsbp};

/// Paths of the index, the script counts and the three corpora.
pub struct Sources<'a> {
    pub index: &'a str,
    pub script: &'a str,
    pub examples: &'a str,
    pub icorpus: &'a str,
    pub tsbp: &'a str,
}

pub struct Data {
    pub index: Index,
    scripts: ScriptModel,
    examples: Vec<corpus::Example>,
    news: Vec<news::Article>,
    tsbp: Vec<(String, Vec<GoldWord>)>,
}

pub struct Set<'a> {
    pub name: &'static str,
    pub scripts: Option<&'a ScriptModel>,
    pub sentences: Vec<Sentence<'a>>,
}

/// Characters expected, and errors of a conversion.
type Score<'a> = Box<dyn Fn(&Conversion) -> (usize, usize) + Sync + 'a>;

pub struct Sentence<'a> {
    pub id: String,
    /// As typed in the written form.
    pub written: String,
    pub score: Score<'a>,
}

impl Data {
    pub fn read(sources: &Sources) -> Result<Data, Box<dyn Error>> {
        let index_tsv = std::fs::read_to_string(sources.index)?;
        let index = Index::from_tsv(&index_tsv)?;
        let reader = HanjiReader::from_index_tsv(&index_tsv);
        let articles = articles::parse(&std::fs::read_to_string(sources.tsbp)?)?;
        Ok(Data {
            tsbp: tsbp::sentences(&articles, Split::Dev, &index, &reader),
            index,
            scripts: ScriptModel::from_tsv(&std::fs::read_to_string(sources.script)?)?,
            examples: corpus::parse(&std::fs::read_to_string(sources.examples)?)?,
            news: news::parse(&std::fs::read_to_string(sources.icorpus)?)?,
        })
    }

    /// At most `sentences` of each set.
    pub fn sets(&self, sentences: usize) -> [Set<'_>; 3] {
        let kautian = kautian::sentences(&self.examples, Split::Dev)
            .into_iter()
            .map(|(id, e)| Sentence {
                id,
                written: e.tailo.clone(),
                score: Box::new(|c| score::score(&e.hanji, &e.tailo, c).hanji()),
            })
            .collect();
        let icorpus = icorpus::lines(&self.news, Split::Dev)
            .into_iter()
            .map(|(id, line)| {
                let gold = icorpus::gold_words(line);
                Sentence {
                    id,
                    written: icorpus::written(line),
                    score: Box::new(move |c| score::score_words(&gold, c).sentence.hanji()),
                }
            })
            .collect();
        let tsbp = self
            .tsbp
            .iter()
            .map(|(id, words)| Sentence {
                id: id.clone(),
                written: tsbp::written(words),
                score: Box::new(|c| score::shown_errors(words, c)),
            })
            .collect();
        [
            ("kautian", None, kautian),
            ("icorpus", None, icorpus),
            ("tsbp", Some(&self.scripts), tsbp),
        ]
        .map(|(name, scripts, mut all): (_, _, Vec<Sentence>)| {
            // The same sample whatever the corpus order, spread over the
            // articles.
            all.sort_by_key(|s| mix(fnv1a(&s.id)));
            all.truncate(sentences);
            Set {
                name,
                scripts,
                sentences: all,
            }
        })
    }
}

/// MurmurHash3's 64-bit finalizer. FNV-1a leaves the high bits of ids that
/// differ only at the end nearly equal, so its order keeps an article's
/// sentences together.
fn mix(mut hash: u64) -> u64 {
    for factor in [0xff51_afd7_ed55_8ccd, 0xc4ce_b9fe_1a85_ec53] {
        hash = (hash ^ (hash >> 33)).wrapping_mul(factor);
    }
    hash ^ (hash >> 33)
}
