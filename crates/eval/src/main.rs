//! `segmenter-eval <index.tsv> <exampleSentences.js> <dev|holdout> <rows.tsv>`
//!
//! Segments every example sentence of one set and compares the result with
//! Kautian's Tâi-lô: reading accuracy per syllable, sentences with every
//! reading right, and word-boundary precision / recall. Prints a summary and
//! writes one row per sentence to <rows.tsv>.
//!
//! The holdout set is for milestone checks only: tune on dev, never on
//! holdout (README § Evaluation).

mod corpus;
mod score;

use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use corpus::Set;

const TOP_CONFUSIONS: usize = 15;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [index, examples, set, rows] = args.as_slice() else {
        eprintln!(
            "usage: segmenter-eval <index.tsv> <exampleSentences.js> <dev|holdout> <rows.tsv>"
        );
        return ExitCode::from(2);
    };
    let set = match set.as_str() {
        "dev" => Set::Dev,
        "holdout" => Set::Holdout,
        other => {
            eprintln!("segmenter-eval: set must be dev or holdout, not {other}");
            return ExitCode::from(2);
        }
    };
    match run(index, examples, set, rows) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("segmenter-eval: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(index: &str, examples: &str, set: Set, rows: &str) -> Result<(), Box<dyn Error>> {
    let index = segmenter::Index::from_tsv(&std::fs::read_to_string(index)?)?;
    let examples = corpus::parse(&std::fs::read_to_string(examples)?)?;
    let examples: Vec<_> = examples
        .into_iter()
        .filter(|e| corpus::set_of(e.headword) == set)
        .collect();

    let mut out = BufWriter::new(File::create(rows)?);
    writeln!(
        out,
        "headword\thanji\tgold\tpredicted\taligned\treadings_exact\tboundaries_exact"
    )?;
    let mut total = Totals::default();
    for example in &examples {
        let analysis = segmenter::segment(&index, &example.hanji);
        let predicted = score::predicted_words(&analysis);
        let sentence = score::score(&score::gold_words(&example.tailo), &predicted);
        let shown: Vec<String> = predicted.iter().map(|w| w.join("-")).collect();
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            example.headword,
            example.hanji,
            example.tailo,
            shown.join(" "),
            sentence.aligned,
            sentence.readings_exact(),
            sentence.boundaries_exact()
        )?;
        total.add(sentence);
    }
    out.flush()?;
    total.print(examples.len());
    Ok(())
}

#[derive(Default)]
struct Totals {
    aligned: usize,
    readings_exact: usize,
    boundaries_exact: usize,
    counts: score::Counts,
    confusions: HashMap<(String, String), usize>,
}

impl Totals {
    fn add(&mut self, sentence: score::Sentence) {
        if !sentence.aligned {
            return;
        }
        self.aligned += 1;
        self.readings_exact += usize::from(sentence.readings_exact());
        self.boundaries_exact += usize::from(sentence.boundaries_exact());
        self.counts += sentence.counts;
        for pair in sentence.confusions {
            *self.confusions.entry(pair).or_default() += 1;
        }
    }

    fn print(&self, sentences: usize) {
        let percent = |n: usize, d: usize| {
            if d == 0 {
                0.0
            } else {
                100.0 * n as f64 / d as f64
            }
        };
        let c = &self.counts;
        let both = c.boundaries_both;
        let precision = percent(both, both + c.boundaries_extra);
        let recall = percent(both, both + c.boundaries_missed);
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        println!("sentences            {sentences}");
        println!(
            "aligned              {} ({:.1}%)",
            self.aligned,
            percent(self.aligned, sentences)
        );
        println!(
            "syllable readings    {:.1}% ({}/{})",
            percent(c.correct_readings, c.syllables),
            c.correct_readings,
            c.syllables
        );
        println!(
            "sentence readings    {:.1}%",
            percent(self.readings_exact, self.aligned)
        );
        println!("word boundaries      P {precision:.1}%  R {recall:.1}%  F1 {f1:.1}%");
        println!(
            "sentence boundaries  {:.1}%",
            percent(self.boundaries_exact, self.aligned)
        );
        let mut confusions: Vec<_> = self.confusions.iter().collect();
        confusions.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        println!("top confusions (predicted → gold):");
        for ((predicted, gold), count) in confusions.into_iter().take(TOP_CONFUSIONS) {
            println!("  {count:>5}  {predicted} → {gold}");
        }
    }
}
