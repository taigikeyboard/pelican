//! iCorpus news lines typed with their word-aligned Tâi-lô: the readings
//! are the author's, so errors are word choice (or segmentation) alone. A
//! word the author kept romanized (`kinn1`, `Obama`) has no Hanji to
//! compare and is left out of the Hanji score.

use std::collections::HashSet;
use std::error::Error;

use corpora::{Split, icorpus};
use segmenter::is_han;

use crate::converter::Converter;
use crate::corpus;
use crate::oracle::Oracle;
use crate::parallel::parallel;
use crate::report::{Rows, Texts, Totals};
use crate::score::{self, Form, GoldWord, Sentence};

/// A shared line shorter than this is a set phrase, not a leaked sentence.
const MIN_SHARED_HANJI: usize = 4;

pub fn run(
    index: &str,
    icorpus_path: &str,
    examples: &str,
    set: Split,
    rows: &str,
    model: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let converter = Converter::new(&std::fs::read_to_string(index)?, None, model)?;
    let articles = icorpus::parse(&std::fs::read_to_string(icorpus_path)?)?;
    let misaligned: usize = articles.iter().map(|a| a.misaligned).sum();
    let lines = lines(&articles, set);
    let scored_articles = articles.iter().filter(|a| in_set(a, set)).count();

    // Kautian is CC BY-ND and evaluation only: count lines it shares.
    let kautian: HashSet<String> = corpus::parse(&std::fs::read_to_string(examples)?)?
        .iter()
        .map(|e| han_only(&e.hanji))
        .filter(|h| h.chars().count() >= MIN_SHARED_HANJI)
        .collect();
    let shared = lines
        .iter()
        .filter(|(_, l)| kautian.contains(&han_only(&line_hanji(l))))
        .count();
    println!(
        "{} lines  {} (articles {}; {misaligned} misaligned lines left out of the corpus; {shared} shared with Kautian)",
        set.name(),
        lines.len(),
        scored_articles
    );

    let mut out = Rows::create(rows)?;
    for form in Form::ALL {
        let mut total = Totals::default();
        let mut oracle = Oracle::default();
        let converted = parallel(&lines, |(_, line)| {
            let candidates = converter.convert(&form.input(&written(line)));
            let gold = gold_words(line);
            let scored: Vec<_> = candidates
                .iter()
                .map(|c| score::score_words(&gold, c).sentence)
                .collect();
            (candidates[0].text(), scored)
        });
        for ((id, line), (output, mut scored)) in lines.iter().zip(converted) {
            let written = written(line);
            oracle.add(&written, scored.iter().map(Sentence::hanji));
            let sentence = scored.swap_remove(0);
            let exact = sentence.hanji_exact();
            out.write(
                form,
                id,
                exact,
                &sentence,
                Texts {
                    input: &form.input(&written),
                    output: &output,
                    gold: &line_hanji(line),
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

/// The line as typed in the written form.
pub fn written(line: &[icorpus::Word]) -> String {
    let typed: Vec<&str> = line.iter().map(|w| w.tl.as_str()).collect();
    typed.join(" ")
}

fn in_set(article: &icorpus::Article, set: Split) -> bool {
    corpora::split_of(icorpus::SPLIT_SALT, &article.id) == set
}

/// The set's lines, each with its id (`article:n`).
pub fn lines(articles: &[icorpus::Article], set: Split) -> Vec<(String, &Vec<icorpus::Word>)> {
    articles
        .iter()
        .filter(|a| in_set(a, set))
        .flat_map(|a| {
            a.lines
                .iter()
                .enumerate()
                .map(move |(n, l)| (format!("{}:{n}", a.id), l))
        })
        .collect()
}

pub fn gold_words(line: &[icorpus::Word]) -> Vec<GoldWord> {
    line.iter().map(gold_word).collect()
}

/// A word whose surface holds an ideographic description sequence
/// (`⿰下昏暗`, a character missing from Unicode) has no Hanji a converter
/// could produce: it is left out of the Hanji score like a romanized word.
fn gold_word(w: &icorpus::Word) -> GoldWord {
    let described = w
        .surface
        .chars()
        .any(|c| ('\u{2FF0}'..='\u{2FFF}').contains(&c));
    let hanji = if described {
        String::new()
    } else {
        han_only(&w.surface)
    };
    GoldWord {
        letters: score::letters(&w.tl),
        reading: w.tl.clone(),
        hanji: (!hanji.is_empty()).then_some(hanji),
        single_reading: false,
    }
}

fn line_hanji(line: &[icorpus::Word]) -> String {
    line.iter().map(|w| w.surface.as_str()).collect()
}

fn han_only(text: &str) -> String {
    text.chars().filter(|&c| is_han(c)).collect()
}
