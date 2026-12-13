//! tsbp Han-Lo articles end to end: word choice and script choice.
//!
//! The articles are cut into words as `train-script` cuts them (the same
//! split, so dev never trained the script counts). Each run of words between
//! breaks is one sentence. A romanized word is typed as its reading; a
//! Hanji word as one of its readings drawn by its frequency share with a
//! fixed seed — the most frequent reading would hide exactly the errors a
//! context model should fix. Expected: the author's Hanji for Hanji words,
//! and every word in the author's script.

use std::error::Error;

use corpora::hanji::HanjiReader;
use corpora::tsbp::{self, Item};
use corpora::{Split, fnv1a};
use segmenter::{ScriptModel, choose_scripts, is_han};

use crate::report::{Rows, Texts, Totals};
use crate::score::{self, Form, GoldWord};

pub fn run(
    index: &str,
    script: &str,
    tsbp_path: &str,
    set: Split,
    rows: &str,
) -> Result<(), Box<dyn Error>> {
    let index_tsv = std::fs::read_to_string(index)?;
    let index = segmenter::Index::from_tsv(&index_tsv)?;
    let reader = HanjiReader::from_index_tsv(&index_tsv);
    let model = ScriptModel::from_tsv(&std::fs::read_to_string(script)?)?;
    let articles = tsbp::parse(&std::fs::read_to_string(tsbp_path)?)?;

    let mut sentences: Vec<(String, Vec<(String, GoldWord)>)> = Vec::new();
    let mut scored_articles = 0;
    for article in &articles {
        if corpora::split_of(tsbp::SPLIT_SALT, &article.id) != set {
            continue;
        }
        scored_articles += 1;
        let items = tsbp::items(&article.text, &index, &reader);
        for (n, run) in items.split(|i| *i == Item::Break).enumerate() {
            if run.is_empty() {
                continue;
            }
            let id = format!("{}:{n}", article.id);
            let mut draw = Draw::new(&id);
            let words = run
                .iter()
                .filter_map(|item| match item {
                    Item::Word {
                        surface,
                        readings,
                        romanized,
                    } => Some(typed_word(surface, readings, *romanized, &mut draw)),
                    Item::Break => None,
                })
                .collect();
            sentences.push((id, words));
        }
    }
    println!(
        "{} articles  {scored_articles}, sentences {}, words {}",
        set.name(),
        sentences.len(),
        sentences.iter().map(|(_, w)| w.len()).sum::<usize>()
    );

    let mut out = Rows::create(rows)?;
    for form in Form::ALL {
        let mut total = Totals::default();
        for (id, words) in &sentences {
            let typed: Vec<&str> = words.iter().map(|(t, _)| t.as_str()).collect();
            let input = form.input(&typed.join(" "));
            let gold: Vec<GoldWord> = words.iter().map(|(_, g)| g.clone()).collect();
            let mut analysis = segmenter::convert(&index, &input);
            choose_scripts(&mut analysis, &model);
            let scored = score::score_words(&gold, &analysis);
            let exact = scored.han_lo_exact();
            out.write(
                form,
                id,
                exact,
                &scored.sentence,
                Texts {
                    input: &input,
                    output: &analysis.text(),
                    gold: &gold_text(words),
                },
            )?;
            total.add(scored.sentence, exact, Some(scored.script));
        }
        total.print(form);
    }
    out.finish()?;
    Ok(())
}

/// The reading to type for a word (a reading key, `tsit4-ma2`) and what
/// the converter should give back.
fn typed_word(
    surface: &str,
    readings: &[(String, f64)],
    romanized: bool,
    draw: &mut Draw,
) -> (String, GoldWord) {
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
    let gold = GoldWord {
        letters: score::letters(&key),
        hanji: (!romanized).then(|| surface.chars().filter(|&c| is_han(c)).collect()),
        single_reading: !romanized && readings.len() == 1,
    };
    (key, gold)
}

/// The gold sentence: Hanji words as written, romanized ones as their
/// reading key, one space between romanized neighbours.
fn gold_text(words: &[(String, GoldWord)]) -> String {
    let mut text = String::new();
    let mut previous_roman = false;
    for (key, gold) in words {
        match &gold.hanji {
            Some(hanji) => {
                text.push_str(hanji);
                previous_roman = false;
            }
            None => {
                if previous_roman {
                    text.push(' ');
                }
                text.push_str(key);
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
