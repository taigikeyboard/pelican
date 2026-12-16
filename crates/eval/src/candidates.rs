//! Scored dev candidates for the language model (roadmap phase 8): what a
//! re-ranker chooses among, as the tokens the model reads.
//!
//! Columns: `set form id cost characters errors units`, candidates of one
//! sentence on neighbouring rows, cheapest first. Kautian and iCorpus run
//! without scripts and count Han characters; tsbp runs with scripts and
//! counts what is shown (`score::shown_errors`).

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};

use corpora::hanji::HanjiReader;
use corpora::{Split, fnv1a, icorpus as news, lm, tsbp as articles};
use segmenter::{Conversion, Index, ScriptModel};

use crate::score::{self, Form};
use crate::{corpus, icorpus, kautian, tsbp};

/// Sentence id, its written form, and what scores a candidate: characters
/// and errors.
type Sentence<'a> = (
    String,
    String,
    Box<dyn Fn(&Conversion) -> (usize, usize) + 'a>,
);

pub fn run(
    index: &str,
    script: &str,
    [examples, icorpus_path, tsbp_path]: [&str; 3],
    sentences: &str,
    n: &str,
    out: &str,
) -> Result<(), Box<dyn Error>> {
    let (sentences, n): (usize, usize) = (sentences.parse()?, n.parse()?);
    let index_tsv = std::fs::read_to_string(index)?;
    let index = Index::from_tsv(&index_tsv)?;
    let reader = HanjiReader::from_index_tsv(&index_tsv);
    let scripts = ScriptModel::from_tsv(&std::fs::read_to_string(script)?)?;

    let examples = corpus::parse(&std::fs::read_to_string(examples)?)?;
    let kautian: Vec<Sentence> = kautian::sentences(&examples, Split::Dev)
        .into_iter()
        .map(|(id, e)| -> Sentence {
            let scored = |c: &Conversion| score::score(&e.hanji, &e.tailo, c).hanji();
            (id, e.tailo.clone(), Box::new(scored))
        })
        .collect();

    let news = news::parse(&std::fs::read_to_string(icorpus_path)?)?;
    let icorpus: Vec<Sentence> = icorpus::lines(&news, Split::Dev)
        .into_iter()
        .map(|(id, line)| -> Sentence {
            let typed: Vec<&str> = line.iter().map(|w| w.tl.as_str()).collect();
            let gold = icorpus::gold_words(line);
            let scored = move |c: &Conversion| score::score_words(&gold, c).sentence.hanji();
            (id, typed.join(" "), Box::new(scored))
        })
        .collect();

    let articles = articles::parse(&std::fs::read_to_string(tsbp_path)?)?;
    let tsbp: Vec<Sentence> = tsbp::sentences(&articles, Split::Dev, &index, &reader)
        .into_iter()
        .map(|(id, words)| -> Sentence {
            let written = tsbp::written(&words);
            (
                id,
                written,
                Box::new(move |c| score::shown_errors(&words, c)),
            )
        })
        .collect();

    let mut out = BufWriter::new(File::create(out)?);
    writeln!(out, "set\tform\tid\tcost\tcharacters\terrors\tunits")?;
    for (set, scripts, mut all) in [
        ("kautian", None, kautian),
        ("icorpus", None, icorpus),
        ("tsbp", Some(&scripts), tsbp),
    ] {
        // The same sample whatever the corpus order, spread over the
        // articles.
        all.sort_by_key(|(id, ..)| mix(fnv1a(id)));
        all.truncate(sentences);
        for (id, written, score) in &all {
            for form in Form::ALL {
                for c in segmenter::n_best(&index, scripts, &form.input(written), n) {
                    let (characters, errors) = score(&c);
                    writeln!(
                        out,
                        "{set}\t{}\t{id}\t{:.4}\t{characters}\t{errors}\t{}",
                        form.name(),
                        c.cost,
                        lm::line(&lm::from_conversion(&c)),
                    )?;
                }
            }
        }
        println!("{set}: {} sentences", all.len());
    }
    out.flush()?;
    Ok(())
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
