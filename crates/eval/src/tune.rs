//! The language model on the dev sample (roadmap phase 9): one setting of the
//! search, or the re-ranker it has to beat.
//!
//! One row per sentence and form: `set form id characters errors cost ln_p
//! tokens base_errors base_cost base_ln_p gap`. `base` is the converter's own
//! choice, `gap` how much dearer its second cheapest candidate is, `tokens`
//! what the model ran for the choice.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};

use corpora::lm;
use segmenter::{Conversion, Index, LanguageModel, ScriptModel, Search};

use crate::parallel::parallel;
use crate::report::percent;
use crate::sample::{Data, Set, Sources};
use crate::score::Form;

#[derive(Debug, Clone, Copy)]
pub enum Method {
    Search(Search),
    Rerank { alpha: f64, n: usize },
}

impl Method {
    /// `<alpha> <width> <score beam> <lattice beam>` or `<alpha> rerank <n>`.
    pub fn parse(settings: &[&str]) -> Option<Method> {
        match settings {
            [alpha, "rerank", n] => Some(Method::Rerank {
                alpha: alpha.parse().ok()?,
                n: n.parse().ok()?,
            }),
            [alpha, width, score_beam, lattice_beam] => Some(Method::Search(Search {
                alpha: alpha.parse().ok()?,
                width: width.parse().ok()?,
                score_beam: score_beam.parse().ok()?,
                lattice_beam: lattice_beam.parse().ok()?,
            })),
            _ => None,
        }
    }

    /// The conversion it picks, its ln P, and the tokens run.
    fn pick(
        self,
        index: &Index,
        scripts: Option<&ScriptModel>,
        model: &LanguageModel,
        input: &str,
    ) -> (Conversion, f64, usize) {
        match self {
            Method::Search(settings) => {
                let found = segmenter::search(index, scripts, model, &settings, input);
                (found.conversion, found.log_likelihood, found.forward_tokens)
            }
            Method::Rerank { alpha, n } => {
                let candidates = segmenter::n_best(index, scripts, input, n);
                let units: Vec<_> = candidates.iter().map(lm::from_conversion).collect();
                let tokens = units.iter().map(Vec::len).sum();
                let ln_p = model.log_likelihoods(scripts.is_some(), &units);
                let (best, ln_p) = candidates
                    .into_iter()
                    .zip(ln_p)
                    .min_by(|(a, p), (b, q)| (a.cost - alpha * p).total_cmp(&(b.cost - alpha * q)))
                    .expect("there is always a candidate");
                (best, ln_p, tokens)
            }
        }
    }
}

struct Row {
    characters: usize,
    errors: usize,
    cost: f64,
    ln_p: f64,
    tokens: usize,
    base_errors: usize,
    base_cost: f64,
    base_ln_p: f64,
    gap: f64,
}

pub fn run(
    sources: &Sources,
    model: &str,
    sentences: &str,
    rows_path: &str,
    method: Method,
) -> Result<(), Box<dyn Error>> {
    let data = Data::read(sources)?;
    let model = LanguageModel::from_bytes(&std::fs::read(model)?)?;
    let mut out = BufWriter::new(File::create(rows_path)?);
    writeln!(
        out,
        "set\tform\tid\tcharacters\terrors\tcost\tln_p\ttokens\tbase_errors\tbase_cost\tbase_ln_p\tgap"
    )?;
    println!("{method:?}");
    let mut exact_sum = 0.0;
    for set in data.sets(sentences.parse()?) {
        for form in Form::ALL {
            let rows = rows(&set, form, &data.index, &model, method);
            for (sentence, r) in set.sentences.iter().zip(&rows) {
                writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}",
                    set.name,
                    form.name(),
                    sentence.id,
                    r.characters,
                    r.errors,
                    r.cost,
                    r.ln_p,
                    r.tokens,
                    r.base_errors,
                    r.base_cost,
                    r.base_ln_p,
                    r.gap
                )?;
            }
            // A sentence with nothing to compare (an all-foreign line) is
            // left out, as `train/rerank.py` does.
            let rows: Vec<&Row> = rows.iter().filter(|r| r.characters > 0).collect();
            let sum = |f: fn(&Row) -> usize| rows.iter().map(|r| f(r)).sum::<usize>();
            let characters = sum(|r| r.characters);
            let exact = percent(sum(|r| usize::from(r.errors == 0)), rows.len());
            exact_sum += exact;
            let mut tokens: Vec<usize> = rows.iter().map(|r| r.tokens).collect();
            tokens.sort_unstable();
            println!(
                "{:<8} {:<10} exact {:5.1} → {exact:5.1}  characters {:5.1} → {:5.1}  tokens p50 {} p95 {}",
                set.name,
                form.name(),
                percent(sum(|r| usize::from(r.base_errors == 0)), rows.len()),
                100.0 - percent(sum(|r| r.base_errors), characters),
                100.0 - percent(sum(|r| r.errors), characters),
                tokens[tokens.len() / 2],
                tokens[tokens.len() * 95 / 100],
            );
        }
    }
    println!("mean exact {:.2}", exact_sum / 9.0);
    out.flush()?;
    Ok(())
}

fn rows(set: &Set, form: Form, index: &Index, model: &LanguageModel, method: Method) -> Vec<Row> {
    parallel(&set.sentences, |sentence| {
        let input = form.input(&sentence.written);
        let cheapest = segmenter::n_best(index, set.scripts, &input, 2);
        let base = &cheapest[0];
        let units = [lm::from_conversion(base)];
        let (picked, ln_p, tokens) = method.pick(index, set.scripts, model, &input);
        let (characters, errors) = (sentence.score)(&picked);
        Row {
            characters,
            errors,
            cost: picked.cost,
            ln_p,
            tokens,
            base_errors: (sentence.score)(base).1,
            base_cost: base.cost,
            base_ln_p: model.log_likelihoods(set.scripts.is_some(), &units)[0],
            gap: cheapest
                .get(1)
                .map_or(f64::INFINITY, |c| c.cost - base.cost),
        }
    })
}
