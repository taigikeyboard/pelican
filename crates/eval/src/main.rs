//! `segmenter-eval` — scores the converter end to end (roadmap phase 5).
//!
//! ```text
//! segmenter-eval kautian <index.tsv> <exampleSentences.js> <dev|holdout> <rows.tsv>
//! segmenter-eval icorpus <index.tsv> <icorpus_hanji.jsonl> <exampleSentences.js> <dev|holdout> <rows.tsv>
//! segmenter-eval tsbp    <index.tsv> <script.tsv> <tsbp.jsonl> <dev|holdout> <rows.tsv>
//! segmenter-eval compare <base-rows.tsv> <new-rows.tsv>
//! segmenter-eval candidates <index.tsv> <script.tsv> <exampleSentences.js> <icorpus_hanji.jsonl> <tsbp.jsonl> <sentences> <n> <candidates.tsv>
//! ```
//!
//! - `kautian`: Kautian example sentences, Tâi-lô in, Hanji expected.
//! - `icorpus`: iCorpus news lines typed with their word-aligned Tâi-lô, so
//!   the readings are the author's: word choice alone.
//! - `tsbp`: tsbp Han-Lo articles, each Hanji word typed with a reading drawn
//!   by its frequency share (fixed seed): word choice and script choice.
//! - `compare`: two runs' rows, paired by form and id — fixes, breaks, exact
//!   McNemar p and breaks ÷ fixes on sentence exact match.
//! - `candidates`: the `n` cheapest candidates of a fixed sample of
//!   `sentences` dev sentences per set, scored, as the language model's
//!   tokens: `train/` picks its models on them.
//!
//! Every set is typed three ways (as written, toneless, continuous); each
//! run prints a summary per form, with the best of the cheapest N candidates
//! (`oracle`), and writes one row per sentence and form.
//! Holdout is for milestone checks only: tune on dev, never on holdout.

mod candidates;
mod compare;
mod corpus;
mod icorpus;
mod kautian;
mod oracle;
mod report;
mod score;
mod tsbp;

use std::error::Error;
use std::process::ExitCode;

use corpora::Split;

const USAGE: &str = "usage: segmenter-eval kautian <index.tsv> <exampleSentences.js> <dev|holdout> <rows.tsv>
       segmenter-eval icorpus <index.tsv> <icorpus_hanji.jsonl> <exampleSentences.js> <dev|holdout> <rows.tsv>
       segmenter-eval tsbp <index.tsv> <script.tsv> <tsbp.jsonl> <dev|holdout> <rows.tsv>
       segmenter-eval compare <base-rows.tsv> <new-rows.tsv>
       segmenter-eval candidates <index.tsv> <script.tsv> <exampleSentences.js> <icorpus_hanji.jsonl> <tsbp.jsonl> <sentences> <n> <candidates.tsv>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result: Result<(), Box<dyn Error>> = match args.as_slice() {
        ["kautian", index, examples, set, rows] => {
            scored(set).and_then(|set| kautian::run(index, examples, set, rows))
        }
        ["icorpus", index, icorpus, examples, set, rows] => {
            scored(set).and_then(|set| icorpus::run(index, icorpus, examples, set, rows))
        }
        ["tsbp", index, script, tsbp, set, rows] => {
            scored(set).and_then(|set| tsbp::run(index, script, tsbp, set, rows))
        }
        ["compare", base, new] => compare::run(base, new),
        [
            "candidates",
            index,
            script,
            examples,
            icorpus,
            tsbp,
            sentences,
            n,
            out,
        ] => candidates::run(index, script, [examples, icorpus, tsbp], sentences, n, out),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("segmenter-eval: {error}");
            ExitCode::FAILURE
        }
    }
}

fn scored(set: &str) -> Result<Split, Box<dyn Error>> {
    Split::parse_scored(set).ok_or_else(|| format!("set must be dev or holdout, not {set}").into())
}
