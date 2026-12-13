//! Kautian example sentences: Tâi-lô in, Kautian's Hanji expected. Scored
//! on `text()`, which is the Han characters of the words the converter
//! chose because no script choice runs (every word is written in Hanji).

use std::error::Error;

use corpora::Split;

use crate::corpus;
use crate::report::{Rows, Texts, Totals};
use crate::score::{self, Form};

pub fn run(index: &str, examples: &str, set: Split, rows: &str) -> Result<(), Box<dyn Error>> {
    let index = segmenter::Index::from_tsv(&std::fs::read_to_string(index)?)?;
    let examples = corpus::parse(&std::fs::read_to_string(examples)?)?;
    let examples: Vec<_> = examples
        .into_iter()
        .filter(|e| corpus::set_of(e.headword) == set)
        .collect();

    let mut out = Rows::create(rows)?;
    println!("sentences  {}", examples.len());
    for form in Form::ALL {
        let mut total = Totals::default();
        // A headword has several examples: its n-th one is `headword:n`.
        let mut seen = std::collections::HashMap::<u32, usize>::new();
        for example in &examples {
            let n = seen.entry(example.headword).or_default();
            let id = format!("{}:{n}", example.headword);
            *n += 1;
            let input = form.input(&example.tailo);
            let analysis = segmenter::convert(&index, &input);
            let sentence = score::score(&example.hanji, &example.tailo, &analysis);
            let exact = sentence.hanji_exact();
            out.write(
                form,
                &id,
                exact,
                &sentence,
                Texts {
                    input: &input,
                    output: &analysis.text(),
                    gold: &example.hanji,
                },
            )?;
            total.add(sentence, exact, None);
        }
        total.print(form);
    }
    out.finish()?;
    Ok(())
}
