//! `train-script <index.tsv> <dictionary.csv> <tsbp.jsonl> <script.tsv> <dev|holdout>`
//!
//! Learns which words Han-Lo text writes in romanization (Hàn-Lô lām) from
//! 台文通訊BONG報 (tsbp) articles. Every word is neutralized to its reading
//! key — a romanized word by parsing it, a Hanji word by reading it with the
//! dictionary — so the label is the script the author chose, not the script
//! of the input. Writes `script.tsv` (`key\tromanized\thanji\tlkk`) from the
//! train articles, then scores the shipped decision on the dev or holdout
//! articles against two baselines.
//!
//! Articles are split by id: 70 % train, 10 % dev, 20 % holdout. Tune on dev;
//! holdout is for milestone checks.

mod hanji;
mod tsbp;

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt::Write as _;
use std::process::ExitCode;

use segmenter::{ScriptModel, parse_reading, reading_key};
use tsbp::Item;

const SPLIT_SALT: &str = "taigi-segmenter-script-2026-12-13";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Split {
    Train,
    Dev,
    Holdout,
}

fn split_of(id: &str) -> Split {
    // FNV-1a: stable across platforms and Rust versions.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in format!("{SPLIT_SALT}:{id}").bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    match hash % 10 {
        0 | 1 => Split::Holdout,
        2 => Split::Dev,
        _ => Split::Train,
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [index, dictionary, tsbp, output, set] = args.as_slice() else {
        eprintln!(
            "usage: train-script <index.tsv> <dictionary.csv> <tsbp.jsonl> <script.tsv> <dev|holdout>"
        );
        return ExitCode::from(2);
    };
    let set = match set.as_str() {
        "dev" => Split::Dev,
        "holdout" => Split::Holdout,
        other => {
            eprintln!("train-script: set must be dev or holdout, not {other}");
            return ExitCode::from(2);
        }
    };
    match run(index, dictionary, tsbp, output, set) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("train-script: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(
    index: &str,
    dictionary: &str,
    tsbp: &str,
    output: &str,
    set: Split,
) -> Result<(), Box<dyn Error>> {
    let index_tsv = std::fs::read_to_string(index)?;
    let index = segmenter::Index::from_tsv(&index_tsv)?;
    let reader = hanji::HanjiReader::from_index_tsv(&index_tsv);
    let lkk = lkk_keys(dictionary)?;
    let articles = tsbp::parse(&std::fs::read_to_string(tsbp)?)?;

    // Reading key → (romanized, Hanji) counts; a Hanji word's count is shared
    // among its readings.
    let mut counts: HashMap<String, (f64, f64)> = HashMap::new();
    let mut scored: Vec<Vec<Item>> = Vec::new();
    for article in &articles {
        let split = split_of(&article.id);
        if split == Split::Train {
            for item in tsbp::items(&article.text, &index, &reader) {
                if let Item::Word {
                    readings,
                    romanized,
                } = item
                {
                    for (key, share) in readings {
                        let entry = counts.entry(key).or_default();
                        if romanized {
                            entry.0 += share;
                        } else {
                            entry.1 += share;
                        }
                    }
                }
            }
        } else if split == set {
            scored.push(tsbp::items(&article.text, &index, &reader));
        }
    }

    // A reading never seen romanized decides like an unseen one unless it is
    // on the LKK list, so it is left out. The rest keep their counts, which
    // the context model (roadmap 4b) builds on.
    let mut keys: Vec<&String> = counts
        .iter()
        .filter(|(key, (romanized, _))| *romanized > 0.0 || lkk.contains(*key))
        .map(|(key, _)| key)
        .chain(lkk.iter().filter(|key| !counts.contains_key(*key)))
        .collect();
    keys.sort();
    let mut tsv = String::new();
    for key in keys {
        let (romanized, hanji) = counts.get(key).copied().unwrap_or_default();
        writeln!(
            tsv,
            "{key}\t{}\t{}\t{}",
            round(romanized),
            round(hanji),
            u8::from(lkk.contains(key))
        )?;
    }
    std::fs::write(output, &tsv)?;
    let model = ScriptModel::from_tsv(&tsv)?;
    eprintln!(
        "train-script: {} articles, {} readings written to {output}",
        articles.len(),
        model.len()
    );

    let lkk_only: String = lkk.iter().map(|key| format!("{key}\t0\t0\t1\n")).collect();
    let lkk_only = ScriptModel::from_tsv(&lkk_only)?;
    let words: Vec<(&[(String, f64)], bool)> = scored
        .iter()
        .flatten()
        .filter_map(|item| match item {
            Item::Word {
                readings,
                romanized,
            } => Some((readings.as_slice(), *romanized)),
            Item::Break => None,
        })
        .collect();
    let set_name = if set == Split::Dev { "dev" } else { "holdout" };
    println!("{set_name} articles  {}", scored.len());
    println!("words          {}", words.len());
    report("all Hanji", &words, |_| false);
    report("LKK list", &words, |key| lkk_only.romanize(key));
    report("tsbp model", &words, |key| model.romanize(key));
    Ok(())
}

/// Two decimals: enough for shared counts, and a stable file.
fn round(count: f64) -> String {
    let text = format!("{count:.2}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// Accuracy and romanized precision / recall of one decision rule. A Hanji
/// word counts once, split over its readings by their shares — the decision
/// is scored for every reading the author may have meant.
fn report(name: &str, words: &[(&[(String, f64)], bool)], romanize: impl Fn(&str) -> bool) {
    let (mut right, mut both, mut predicted, mut gold) = (0.0, 0.0, 0.0, 0.0);
    for &(readings, romanized) in words {
        for (key, share) in readings {
            let guess = romanize(key);
            if guess == romanized {
                right += share;
            }
            if guess && romanized {
                both += share;
            }
            if guess {
                predicted += share;
            }
            if romanized {
                gold += share;
            }
        }
    }
    let percent = |n: f64, d: f64| if d == 0.0 { 0.0 } else { 100.0 * n / d };
    println!(
        "{name:<14} accuracy {:.1}%  romanized P {:.1}%  R {:.1}%",
        percent(right, words.len() as f64),
        percent(both, predicted),
        percent(both, gold)
    );
}

/// Reading keys of the dictionary's LKK recommended-romanization words.
fn lkk_keys(path: &str) -> Result<HashSet<String>, Box<dyn Error>> {
    let mut reader = csv::Reader::from_path(path)?;
    let headers = reader.headers()?.clone();
    let column = |name: &str| {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("{path}: no `{name}` column"))
    };
    let (tl_at, lkk_at) = (column("tl")?, column("lkk")?);
    let mut keys = HashSet::new();
    for record in reader.records() {
        let record = record?;
        if &record[lkk_at] == "True"
            && let Some(syllables) = parse_reading(&record[tl_at])
        {
            keys.insert(reading_key(&syllables));
        }
    }
    Ok(keys)
}
