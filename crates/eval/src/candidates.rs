//! Scored dev candidates for the language model (roadmap phase 8): what a
//! re-ranker chooses among, as the tokens the model reads.
//!
//! Columns: `set form id cost characters errors units`, candidates of one
//! sentence on neighbouring rows, cheapest first, for the sentences of
//! `sample`.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};

use corpora::lm;

use crate::sample::{Data, Sources};
use crate::score::Form;

pub fn run(sources: &Sources, sentences: &str, n: &str, out: &str) -> Result<(), Box<dyn Error>> {
    let (sentences, n): (usize, usize) = (sentences.parse()?, n.parse()?);
    let data = Data::read(sources)?;
    let mut out = BufWriter::new(File::create(out)?);
    writeln!(out, "set\tform\tid\tcost\tcharacters\terrors\tunits")?;
    for set in data.sets(sentences) {
        for sentence in &set.sentences {
            for form in Form::ALL {
                let input = form.input(&sentence.written);
                for c in segmenter::n_best(&data.index, set.scripts, &input, n) {
                    let (characters, errors) = (sentence.score)(&c);
                    writeln!(
                        out,
                        "{}\t{}\t{}\t{:.4}\t{characters}\t{errors}\t{}",
                        set.name,
                        form.name(),
                        sentence.id,
                        c.cost,
                        lm::line(&lm::from_conversion(&c)),
                    )?;
                }
            }
        }
        println!("{}: {} sentences", set.name, set.sentences.len());
    }
    out.flush()?;
    Ok(())
}
