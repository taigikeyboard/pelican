//! Kautian example sentences: Tâi-lô in, Kautian's Hanji expected. Scored
//! on `text()`, which is the Han characters of the words the converter
//! chose because no script choice runs (every word is written in Hanji).

use std::error::Error;

use corpora::Split;

use crate::converter::Converter;
use crate::corpus;
use crate::oracle::Oracle;
use crate::parallel::parallel;
use crate::report::{Rows, Texts, Totals};
use crate::score::{self, Form, Sentence};

pub fn run(
    index: &str,
    examples: &str,
    set: Split,
    rows: &str,
    model: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let converter = Converter::new(&std::fs::read_to_string(index)?, None, model)?;
    let examples = corpus::parse(&std::fs::read_to_string(examples)?)?;
    let examples = sentences(&examples, set);

    let mut out = Rows::create(rows)?;
    println!("sentences  {}", examples.len());
    for form in Form::ALL {
        let mut total = Totals::default();
        let mut oracle = Oracle::default();
        let converted = parallel(&examples, |(_, example)| {
            let candidates = converter.convert(&form.input(&example.tailo));
            let scored: Vec<_> = candidates
                .iter()
                .map(|c| score::score(&example.hanji, &example.tailo, c))
                .collect();
            (candidates[0].text(), scored)
        });
        for ((id, example), (output, mut scored)) in examples.iter().zip(converted) {
            oracle.add(&example.tailo, scored.iter().map(Sentence::hanji));
            let sentence = scored.swap_remove(0);
            let exact = sentence.hanji_exact();
            out.write(
                form,
                id,
                exact,
                &sentence,
                Texts {
                    input: &form.input(&example.tailo),
                    output: &output,
                    gold: &example.hanji,
                },
            )?;
            total.add(sentence, exact, None);
        }
        total.print(form);
        if converter.ranks_candidates() {
            oracle.print();
        }
    }
    out.finish()?;
    Ok(())
}

/// The set's examples, each with its id: a headword has several examples,
/// its n-th one is `headword:n`.
pub fn sentences(examples: &[corpus::Example], set: Split) -> Vec<(String, &corpus::Example)> {
    let mut seen = std::collections::HashMap::<u32, usize>::new();
    examples
        .iter()
        .filter(|e| corpus::set_of(e.headword) == set)
        .map(|example| {
            let n = seen.entry(example.headword).or_default();
            let id = format!("{}:{n}", example.headword);
            *n += 1;
            (id, example)
        })
        .collect()
}
