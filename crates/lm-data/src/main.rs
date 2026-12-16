//! `lm-data <index.tsv> <tsbp.jsonl> <icorpus_hanji.jsonl> <out dir>`
//!
//! The text `train/` trains the language model on (roadmap phase 8):
//!
//! - `train.tsv`, `dev.tsv`: `source\tarticle\tunits`, one article per line,
//!   units as `corpora::lm` writes them. The splits are the evaluation's;
//!   holdout articles are never written, and a train article that shares a
//!   fifth of its long clauses with dev or holdout is left out.
//! - `readings.tsv`: `character\tsyllable\tfrequency`, every Hanji of the
//!   dictionary with its toned readings: what a new token's embedding starts
//!   from.
//! - `syllables.txt`: every toned syllable of the dictionary, each a token.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::error::Error;
use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

use corpora::hanji::HanjiReader;
use corpora::{Split, icorpus, lm, split_of, tsbp};
use segmenter::{Index, is_han, parse_reading, reading_key};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [index, tsbp, icorpus, out] = args.as_slice() else {
        eprintln!("usage: lm-data <index.tsv> <tsbp.jsonl> <icorpus_hanji.jsonl> <out dir>");
        return ExitCode::from(2);
    };
    match run(index, tsbp, icorpus, Path::new(out)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("lm-data: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(index: &str, tsbp: &str, icorpus: &str, out: &Path) -> Result<(), Box<dyn Error>> {
    let index_tsv = std::fs::read_to_string(index)?;
    let index = Index::from_tsv(&index_tsv)?;
    let reader = HanjiReader::from_index_tsv(&index_tsv);
    let (readings, syllables) = readings(&index_tsv);

    // Source, article id, split and units.
    let mut articles: Vec<(&str, String, Split, Vec<lm::Unit>)> = Vec::new();
    for article in tsbp::parse(&std::fs::read_to_string(tsbp)?)? {
        let split = split_of(tsbp::SPLIT_SALT, &article.id);
        let units = lm::from_tsbp(&article.text, &index, &reader);
        articles.push(("tsbp", article.id, split, units));
    }
    for article in icorpus::parse(&std::fs::read_to_string(icorpus)?)? {
        let split = split_of(icorpus::SPLIT_SALT, &article.id);
        let mut units = Vec::new();
        for line in &article.lines {
            units.extend(lm::from_icorpus(line, &syllables));
            lm::push_boundary(&mut units);
        }
        articles.push(("icorpus", article.id, split, units));
    }

    // A reprint of a dev or holdout article would train on what is scored.
    let scored: HashSet<String> = articles
        .iter()
        .filter(|(_, _, split, _)| *split != Split::Train)
        .flat_map(|(_, _, _, units)| long_clauses(units))
        .collect();
    let before = articles.len();
    articles.retain(|(_, _, split, units)| {
        let clauses = long_clauses(units);
        let shared = clauses.iter().filter(|c| scored.contains(*c)).count();
        *split != Split::Train || shared == 0 || shared * 5 < clauses.len()
    });
    println!(
        "{} train articles left out: they share text with dev or holdout",
        before - articles.len()
    );

    std::fs::create_dir_all(out)?;
    for split in [Split::Train, Split::Dev] {
        let mut tsv = String::new();
        for source in ["tsbp", "icorpus"] {
            let (mut count, mut total) = (0, 0);
            for (_, id, _, units) in articles
                .iter()
                .filter(|(s, _, sp, units)| *s == source && *sp == split && !units.is_empty())
            {
                writeln!(tsv, "{source}\t{id}\t{}", lm::line(units))?;
                count += 1;
                total += units.len();
            }
            println!("{} {source}: {count} articles, {total} units", split.name());
        }
        std::fs::write(out.join(format!("{}.tsv", split.name())), tsv)?;
    }
    let mut tsv = String::new();
    for ((character, syllable), frequency) in &readings {
        writeln!(tsv, "{character}\t{syllable}\t{frequency}")?;
    }
    std::fs::write(out.join("readings.tsv"), tsv)?;
    let lines: String = syllables.iter().map(|s| format!("{s}\n")).collect();
    std::fs::write(out.join("syllables.txt"), lines)?;
    println!(
        "{} character readings, {} toned syllables",
        readings.len(),
        syllables.len()
    );
    Ok(())
}

/// The clauses of at least eight units: shorter ones are set phrases any two
/// articles share.
fn long_clauses(units: &[lm::Unit]) -> Vec<String> {
    units
        .split(|u| *u == lm::Unit::Boundary)
        .filter(|clause| clause.len() >= 8)
        .map(lm::line)
        .collect()
}

type Readings = BTreeMap<(char, String), u64>;
type Syllables = BTreeSet<String>;

/// Character readings with the summed frequency of the words showing them,
/// and every toned syllable of the dictionary. A word whose characters and
/// syllables do not pair up one to one gives syllables only.
fn readings(index_tsv: &str) -> (Readings, Syllables) {
    let mut readings = Readings::new();
    let mut all = Syllables::new();
    for line in index_tsv.lines() {
        let mut fields = line.split('\t');
        let (Some(hanzi), Some(tl), Some(frequency)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let Some(syllables) = parse_reading(tl) else {
            continue;
        };
        // Frequency + 1, so a reading only unseen words show still counts.
        let weight = frequency.parse::<u64>().unwrap_or(0) + 1;
        let keys: Vec<String> = syllables.chunks(1).map(reading_key).collect();
        let characters: Vec<char> = hanzi.chars().collect();
        if characters.len() == keys.len() && characters.iter().all(|&c| is_han(c)) {
            for (&character, key) in characters.iter().zip(&keys) {
                *readings.entry((character, key.clone())).or_default() += weight;
            }
        }
        all.extend(keys);
    }
    (readings, all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_pair_characters_with_syllables() {
        let (readings, syllables) =
            readings("食飯\ttsia̍h-pn̄g\t40\n食\ttsia̍h\t9\n囡仔\tgín-á\t0\nA菜\te-á-tshài\t5\n");
        // trace: 食 tsiah8 = (40 + 1) + (9 + 1) = 51; A菜 pairs nothing but
        // its syllables count.
        assert_eq!(readings[&('食', "tsiah8".to_owned())], 51);
        assert_eq!(readings[&('仔', "a2".to_owned())], 1);
        assert_eq!(readings.len(), 4);
        assert!(syllables.contains("tshai3"));
    }
}
