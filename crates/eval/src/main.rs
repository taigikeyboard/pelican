//! `segmenter-eval <index.tsv> <exampleSentences.js> <dev|holdout> <rows.tsv>`
//!
//! Types every example sentence of one set into the converter three ways —
//! Kautian's Tâi-lô as written, without tones, and without tones or spaces —
//! and compares the output with Kautian's Hanji: Han character accuracy,
//! sentences converted exactly, and word-boundary precision / recall. Prints
//! a summary per form and writes one row per sentence and form to
//! <rows.tsv>.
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
use score::Form;

const TOP_SUBSTITUTIONS: usize = 15;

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
        "form\theadword\tgold\tinput\toutput\thanji_errors\tboundaries_exact"
    )?;
    println!("sentences  {}", examples.len());
    for form in Form::ALL {
        let mut total = Totals::default();
        for example in &examples {
            let input = form.input(&example.tailo);
            let analysis = segmenter::convert(&index, &input);
            let sentence = score::score(&example.hanji, &example.tailo, &analysis);
            writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                form.name(),
                example.headword,
                example.hanji,
                input,
                analysis.text(),
                sentence.counts.hanji_errors,
                sentence.boundaries_exact()
            )?;
            total.add(sentence);
        }
        total.print(form, examples.len());
    }
    out.flush()?;
    Ok(())
}

#[derive(Default)]
struct Totals {
    hanji_exact: usize,
    boundaries_exact: usize,
    counts: score::Counts,
    substitutions: HashMap<(char, char), usize>,
}

impl Totals {
    fn add(&mut self, sentence: score::Sentence) {
        self.hanji_exact += usize::from(sentence.hanji_exact());
        self.boundaries_exact += usize::from(sentence.boundaries_exact());
        self.counts += sentence.counts;
        for pair in sentence.substitutions {
            *self.substitutions.entry(pair).or_default() += 1;
        }
    }

    fn print(&self, form: Form, sentences: usize) {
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
        println!("\n[{}]", form.name());
        println!(
            "hanji characters     {:.1}% ({} errors / {})",
            100.0 - percent(c.hanji_errors, c.hanji),
            c.hanji_errors,
            c.hanji
        );
        println!(
            "sentences exact      {:.1}%",
            percent(self.hanji_exact, sentences)
        );
        println!("word boundaries      P {precision:.1}%  R {recall:.1}%  F1 {f1:.1}%");
        println!(
            "sentence boundaries  {:.1}%",
            percent(self.boundaries_exact, sentences)
        );
        let mut substitutions: Vec<_> = self.substitutions.iter().collect();
        substitutions.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let top: Vec<String> = substitutions
            .into_iter()
            .take(TOP_SUBSTITUTIONS)
            .map(|((output, gold), count)| format!("{output}→{gold} {count}"))
            .collect();
        println!("top substitutions    {}", top.join("  "));
    }
}
