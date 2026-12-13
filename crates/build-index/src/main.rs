//! `build-index <dictionary.csv> <index.tsv>`
//!
//! Reads taigikeyboard's merged dictionary (`dictionary/output/dictionary.csv`,
//! one row per `(hanzi, tl)` word) and writes the segmenter index: one
//! `hanzi\ttl\tfrequency` line per row whose hanzi is all Hanji. Rows with
//! romanized or mixed surfaces are dropped — the segmenter passes romanized
//! text through without a lookup.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use segmenter::is_han;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        eprintln!("usage: build-index <dictionary.csv> <index.tsv>");
        return ExitCode::from(2);
    };
    match build(input, output) {
        Ok((kept, dropped)) => {
            eprintln!(
                "build-index: wrote {kept} words to {output}, dropped {dropped} non-Hanji rows"
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("build-index: {error}");
            ExitCode::FAILURE
        }
    }
}

fn build(input: &str, output: &str) -> Result<(usize, usize), Box<dyn Error>> {
    let mut reader = csv::Reader::from_path(input)?;
    let headers = reader.headers()?.clone();
    let column = |name: &str| {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("{input}: no `{name}` column"))
    };
    let (hanzi_at, tl_at, frequency_at) = (column("hanzi")?, column("tl")?, column("frequency")?);
    let (main_at, accent_at) = (column("kautian_main")?, column("kautian_accent_mask")?);
    let variant_at = column("is_variant")?;
    let source_at = SOURCES
        .iter()
        .map(|name| column(name))
        .collect::<Result<Vec<_>, _>>()?;

    let mut rows = Vec::new();
    let mut dropped = 0;
    for record in reader.records() {
        let record = record?;
        let (hanzi, tl) = (&record[hanzi_at], &record[tl_at]);
        if hanzi.is_empty() || !hanzi.chars().all(is_han) {
            dropped += 1;
            continue;
        }
        if tl.is_empty() || tl.contains(['\t', '\n']) {
            return Err(format!("{input}: `{hanzi}` has an empty or multi-line tl").into());
        }
        let number = |at: usize, what: &str| {
            record[at].parse::<u64>().map_err(|_| {
                format!(
                    "{input}: `{hanzi}` {what} `{}` is not an unsigned integer",
                    &record[at]
                )
            })
        };
        rows.push(Row {
            hanzi: hanzi.to_owned(),
            tl: tl.to_owned(),
            frequency: number(frequency_at, "frequency")?,
            variant: &record[variant_at] == "True",
            kautian_main: &record[main_at] == "True",
            accent_regions: number(accent_at, "kautian_accent_mask")?.count_ones(),
            sources: source_at
                .iter()
                .filter(|&&at| &record[at] == "True")
                .count(),
        });
    }
    // Words that read alike often share a frequency: a variant Hanji inherits
    // its standard form's count (擱 / 閣 koh, 吃 / 食 tsia̍h), and Kautian's
    // regional accent variants inherit the base reading's (序細 sī-sè /
    // sī-suè / sī-serè), and Khiin gives every Hanji spelling of a reading
    // that reading's count (台員 / 台灣 tâi-uân). The converter breaks
    // frequency ties by file order, so order the file: frequency, then the
    // standard Hanji before a variant, then Kautian's main reading, then the
    // reading spoken in more accent regions, then the word more dictionaries
    // list; Hanji and TL last, for a stable file.
    rows.sort_by(|a, b| {
        (
            b.frequency,
            a.variant,
            b.kautian_main,
            b.accent_regions,
            b.sources,
            a.hanzi.as_str(),
            a.tl.as_str(),
        )
            .cmp(&(
                a.frequency,
                b.variant,
                a.kautian_main,
                a.accent_regions,
                a.sources,
                b.hanzi.as_str(),
                b.tl.as_str(),
            ))
    });

    let mut writer = BufWriter::new(File::create(output)?);
    for row in &rows {
        writeln!(writer, "{}\t{}\t{}", row.hanzi, row.tl, row.frequency)?;
    }
    writer.flush()?;
    Ok((rows.len(), dropped))
}

struct Row {
    hanzi: String,
    tl: String,
    frequency: u64,
    variant: bool,
    kautian_main: bool,
    accent_regions: u32,
    /// How many of `SOURCES` list the word.
    sources: usize,
}

/// The dictionaries merged into dictionary.csv, one True / False column
/// each. Left out: Khiin (anonymous counts, flagged only on words no
/// dictionary lists), `dev` (developer supplement) and `lkk` (the LKK
/// Han-Lo word-choice list, a style guide rather than a dictionary).
const SOURCES: [&str; 9] = [
    "kautian", "taigitv", "itaigi", "sitbut", "taihoa", "taijit", "kungge", "stti", "khpoo",
];
