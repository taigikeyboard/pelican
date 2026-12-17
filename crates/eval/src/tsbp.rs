//! tsbp Han-Lo articles end to end: word choice and script choice.
//!
//! The articles are cut into words as `train-script` cuts them (the same
//! split, so dev never trained the script counts). Each run of words between
//! breaks is one sentence. A romanized word is typed as its reading; a
//! Hanji word as one of its readings drawn by its frequency share with a
//! fixed seed — the most frequent reading would hide exactly the errors a
//! context model should fix. Expected: the author's Hanji for Hanji words,
//! and every word in the author's script. A sentence is exact when the text
//! shown is the author's, readings of romanized words included.

use std::error::Error;

use corpora::hanji::HanjiReader;
use corpora::tsbp::{self, Article, Item, Word};
use corpora::{Split, fnv1a};
use segmenter::{Index, ScriptModel, is_han};

use crate::converter::Converter;
use crate::oracle::Oracle;
use crate::parallel::parallel;
use crate::report::{Rows, Texts, Totals};
use crate::score::{self, Form, GoldWord};

pub fn run(
    index: &str,
    script: &str,
    tsbp_path: &str,
    set: Split,
    rows: &str,
    model: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let index_tsv = std::fs::read_to_string(index)?;
    let scripts = ScriptModel::from_tsv(&std::fs::read_to_string(script)?)?;
    let converter = Converter::new(&index_tsv, Some(scripts), model)?;
    let reader = HanjiReader::from_index_tsv(&index_tsv);
    let articles = tsbp::parse(&std::fs::read_to_string(tsbp_path)?)?;

    let sentences = sentences(&articles, set, &converter.index, &reader);
    let scored_articles = articles.iter().filter(|a| in_set(a, set)).count();
    println!(
        "{} articles  {scored_articles}, sentences {}, words {}",
        set.name(),
        sentences.len(),
        sentences.iter().map(|(_, w)| w.len()).sum::<usize>()
    );

    let mut out = Rows::create(rows)?;
    for form in Form::ALL {
        let mut total = Totals::default();
        let mut oracle = Oracle::default();
        let converted = parallel(&sentences, |(_, words)| {
            let candidates = converter.convert(&form.input(&written(words)));
            let shown: Vec<_> = candidates
                .iter()
                .map(|c| score::shown_errors(words, c))
                .collect();
            let scored = score::score_words(words, &candidates[0]);
            (candidates[0].text(), scored, shown)
        });
        for ((id, words), (output, scored, shown)) in sentences.iter().zip(converted) {
            let written = written(words);
            let (_, errors) = shown[0];
            let exact = errors == 0;
            oracle.add(&written, shown.into_iter());
            out.write(
                form,
                id,
                exact,
                &scored.sentence,
                Texts {
                    input: &form.input(&written),
                    output: &output,
                    gold: &gold_text(words),
                },
            )?;
            total.add(scored.sentence, exact, Some(scored.script));
        }
        total.print(form);
        if converter.ranks_candidates() {
            oracle.print();
        }
    }
    out.finish()?;
    Ok(())
}

fn in_set(article: &Article, set: Split) -> bool {
    corpora::split_of(tsbp::SPLIT_SALT, &article.id) == set
}

/// The set's sentences, each with its id (`article:n`).
pub fn sentences(
    articles: &[Article],
    set: Split,
    index: &Index,
    reader: &HanjiReader,
) -> Vec<(String, Vec<GoldWord>)> {
    let mut sentences = Vec::new();
    for article in articles.iter().filter(|a| in_set(a, set)) {
        let items = tsbp::items(&article.text, index, reader);
        for (n, run) in items.split(|i| *i == Item::Break).enumerate() {
            if run.is_empty() {
                continue;
            }
            let id = format!("{}:{n}", article.id);
            let mut draw = Draw::new(&id);
            let words = run
                .iter()
                .filter_map(|item| match item {
                    Item::Word(word) => Some(typed_word(word, &mut draw)),
                    Item::Break => None,
                })
                .collect();
            sentences.push((id, words));
        }
    }
    sentences
}

/// The sentence as typed in the written form.
pub fn written(words: &[GoldWord]) -> String {
    let typed: Vec<&str> = words.iter().map(|w| w.reading.as_str()).collect();
    typed.join(" ")
}

/// A word with the reading to type for it (a reading key, `tsit4-ma2`).
fn typed_word(word: &Word, draw: &mut Draw) -> GoldWord {
    let Word {
        surface,
        readings,
        romanized,
    } = word;
    // Drawn in key order, not index order: reordering the index (a
    // frequency tie broken differently) must not change what is typed, or
    // `compare` could not pair the runs.
    let mut readings: Vec<&(String, f64)> = readings.iter().collect();
    readings.sort_by(|a, b| a.0.cmp(&b.0));
    let total: f64 = readings.iter().map(|(_, s)| s).sum();
    let mut pick = draw.next() * total;
    let key = readings
        .iter()
        .find(|(_, share)| {
            pick -= share;
            pick < 0.0
        })
        .or(readings.last())
        .map(|(k, _)| k.clone())
        .unwrap_or_default();
    GoldWord {
        letters: score::letters(&key),
        reading: key,
        hanji: (!*romanized).then(|| surface.chars().filter(|&c| is_han(c)).collect()),
        single_reading: !*romanized && readings.len() == 1,
    }
}

/// The gold sentence: Hanji words as written, romanized ones as their
/// reading key, one space between romanized neighbours.
fn gold_text(words: &[GoldWord]) -> String {
    let mut text = String::new();
    let mut previous_roman = false;
    for gold in words {
        match &gold.hanji {
            Some(hanji) => {
                text.push_str(hanji);
                previous_roman = false;
            }
            None => {
                if previous_roman {
                    text.push(' ');
                }
                text.push_str(&gold.reading);
                previous_roman = true;
            }
        }
    }
    text
}

/// xorshift64 in [0, 1), seeded by the sentence id: the same draws on every
/// run and platform.
struct Draw(u64);

impl Draw {
    fn new(id: &str) -> Draw {
        Draw(fnv1a(id).max(1))
    }

    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}
