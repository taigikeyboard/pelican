//! Romanized Taiwanese → words → Hanji or Hàn-Lô lām.
//!
//! Input is TL or POJ, with tone marks, tone digits or no tones, with spaces
//! and hyphens or none (`guabehkhitsiahpng`). Each romanized run becomes a
//! lattice over its characters, after akaza's kana lattice
//! (`libakaza/src/graph/segmenter.rs`, `graph/graph_resolver.rs`):
//!
//! - every way to read a stretch as syllables of the dictionary's inventory
//!   is tried, and every dictionary word whose toneless reading matches a
//!   chain of those syllables becomes an edge;
//! - a word's cost is its negative log frequency, plus a fixed penalty per
//!   syllable whose typed tone disagrees with the word's (mozc's
//!   key-correction penalty, `converter/key_corrector.cc`);
//! - a syllable or letter no word covers stays romanized, at a cost above
//!   any word;
//! - each word can be written in Hanji or, given a `ScriptModel`, in
//!   romanization (Hàn-Lô lām), the script published text uses less at a
//!   cost;
//! - the cheapest path wins (`convert`), or the `n` cheapest with different
//!   texts (`n_best`), or the one a language model and the costs agree on
//!   (`search`, `analyze`).
//!
//! Everything else in the text (punctuation, Hanji, digits) passes through.

mod beam;
mod index;
mod language_model;
mod n_best;
mod romanization;
mod script;
mod script_choice;
pub mod units;

use std::collections::HashSet;

use unicode_normalization::UnicodeNormalization;

pub use beam::{Found, Search, analyze, search};
pub use index::{Entry, Index, ParseError};
pub use language_model::{LanguageModel, LoadError};
pub use romanization::{Syllable, is_tone_mark, parse_reading, parse_syllable, reading_key};
pub use script::{is_attached_mark, is_digit, is_han, is_hyphen, is_roman_letter};
pub use script_choice::ScriptModel;

/// Per syllable whose typed tone differs from the word's.
const TONE_MISMATCH_COST: f64 = 6.0;
/// A syllable no dictionary word covers, left romanized. Above the dearest
/// one-syllable word with a wrong tone (`ln(total + 1)` ≈ 16.4 for the
/// production index, plus `TONE_MISMATCH_COST`), so a covered path wins.
const ROMAN_SYLLABLE_COST: f64 = 25.0;
/// A letter that starts no syllable, left as it is.
const ROMAN_CHAR_COST: f64 = 35.0;
/// Characters in the longest syllable spelling (`tshiunnh` plus marks).
const MAX_SYLLABLE_CHARS: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize),
    serde(rename_all = "lowercase")
)]
pub enum TokenKind {
    /// A dictionary word on the best path, written in Hanji or, when
    /// `romanized`, in its TL.
    Word,
    /// Romanization no word covers, kept as typed.
    Roman,
    /// Whitespace or a hyphen between words.
    Space,
    /// Anything else (punctuation, Hanji, digits), passed through.
    Other,
}

/// A word that reads as the typed syllables.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Candidate {
    pub hanzi: String,
    pub tl: String,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Token {
    /// The typed text the token covers.
    pub surface: String,
    pub kind: TokenKind,
    /// Every word reading as `surface`: the one on the path, then the
    /// others, cheapest first. Empty unless `kind` is `Word`.
    pub candidates: Vec<Candidate>,
    /// Whether the word is written in romanization (Hàn-Lô lām); its text
    /// is then the first candidate's TL.
    pub romanized: bool,
}

/// One lattice edge: a span of the input read as one word (or kept
/// romanized). Offsets count characters of the whole input.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Edge {
    pub start: usize,
    pub end: usize,
    pub surface: String,
    /// `surface` as a normalized reading (`reading_key`): the toneless key
    /// looked up, with the tones compared. `surface` itself for a single
    /// letter or digit kept as typed.
    pub key: String,
    /// The word for the span: on the best path the one picked there, else
    /// the cheapest; `None` for a romanized edge.
    pub word: Option<Candidate>,
    /// The index's frequency of `word`; `None` for a romanized edge.
    pub frequency: Option<u64>,
    pub cost: f64,
    /// The part of `cost` for syllables typed with another tone than
    /// `word` has. The rest is the word's rarity.
    pub tone_cost: f64,
    /// Whether the edge is on the best path.
    pub best: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Analysis {
    pub tokens: Vec<Token>,
    pub edges: Vec<Edge>,
    /// Total cost of the best path.
    pub cost: f64,
}

/// One way to write the whole text (`n_best`). A word token carries only the
/// word on the path as its candidate: a common syllable has over 200 others.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversion {
    pub tokens: Vec<Token>,
    pub cost: f64,
}

impl Token {
    fn new(surface: String, kind: TokenKind) -> Self {
        Token {
            surface,
            kind,
            candidates: Vec::new(),
            romanized: false,
        }
    }

    /// The token as Han-Lo text: a word in its chosen script, anything else
    /// as typed.
    pub fn text(&self) -> &str {
        match self.candidates.first() {
            Some(c) if self.romanized => &c.tl,
            Some(c) => &c.hanzi,
            None => &self.surface,
        }
    }

    /// Whether the token's text is romanization.
    fn is_roman_text(&self) -> bool {
        self.kind == TokenKind::Roman || self.romanized
    }
}

impl Analysis {
    /// The converted text (`text`).
    pub fn text(&self) -> String {
        text(&self.tokens)
    }
}

impl Conversion {
    /// The converted text (`text`).
    pub fn text(&self) -> String {
        text(&self.tokens)
    }
}

/// The converted text, spaced as Han-Lo text writes it (`tī 台北 kap lí`):
/// Hanji touches its neighbours; two neighbouring romanized words are joined
/// by `roman_joint`; a typed space after half-width punctuation stays before
/// a romanized word (`ê, beh`).
fn text(tokens: &[Token]) -> String {
    let mut text = String::new();
    let mut previous: Option<&Token> = None;
    let mut separator: Option<&str> = None;
    for token in tokens {
        if token.kind == TokenKind::Space {
            separator = Some(&token.surface);
            continue;
        }
        if token.is_roman_text() {
            match previous {
                Some(p) if p.is_roman_text() => {
                    text.push_str(&roman_joint(separator.unwrap_or("").chars()));
                }
                Some(p)
                    if p.kind == TokenKind::Other
                        && p.surface.ends_with(|c: char| c.is_ascii_punctuation())
                        && separator.is_some_and(|s| s.contains(char::is_whitespace)) =>
                {
                    text.push(' ');
                }
                _ => {}
            }
        }
        text.push_str(token.text());
        previous = Some(token);
        separator = None;
    }
    text
}

/// What joins two neighbouring romanized words: the hyphens typed between
/// them (`khì--ah`, `xyz-qqq`), else one space, typed or not.
fn roman_joint(separator: impl Iterator<Item = char>) -> String {
    let hyphens: String = separator.filter(|&c| is_hyphen(c)).collect();
    if hyphens.is_empty() {
        " ".to_owned()
    } else {
        hyphens
    }
}

fn is_separator(c: char) -> bool {
    c.is_whitespace() || is_hyphen(c)
}

/// Whether `c` can begin a syllable: a letter that is not a combining mark.
fn starts_syllable(c: char) -> bool {
    is_roman_letter(c) && !is_attached_mark(c)
}

/// Converts `text`: the cheapest path, and the lattice it was picked from.
/// With `scripts` each word is written in the script the model finds likelier
/// for its reading; without, in Hanji. Never fails: whatever no word covers
/// comes back as typed.
pub fn convert(index: &Index, scripts: Option<&ScriptModel>, text: &str) -> Analysis {
    let chars: Vec<char> = text.chars().collect();
    let segments = segments(index, scripts, &chars, |run, start, edges| {
        n_best::n_best(run, start, edges, 1)
    });
    analysis(&chars, segments)
}

/// The analysis of a text whose runs each have one path, the chosen one.
fn analysis(chars: &[char], mut segments: Vec<Segment>) -> Analysis {
    let picks = vec![0; segments.len()];
    let tokens = tokens(chars, &segments, &picks, true);
    let mut analysis = Analysis {
        tokens,
        ..Analysis::default()
    };
    for segment in &mut segments {
        if let Segment::Run { edges, paths } = segment {
            analysis.cost += paths[0].cost;
            for step in &paths[0].steps {
                edges[step.edge].pick(step.choice);
            }
            analysis.edges.extend(edges.drain(..).map(|e| e.edge));
        }
    }
    analysis
}

/// The cheapest conversions of `text` whose texts differ, at most `n`,
/// cheapest first; the first is `convert`'s. A word costs its frequency and,
/// with `scripts`, how much rarer its script is than the reading's likelier
/// one. A text may be missed where passed-through Hanji, or a Hanji column
/// in Latin letters, lets two different picks of a run look alike.
pub fn n_best(
    index: &Index,
    scripts: Option<&ScriptModel>,
    text: &str,
    n: usize,
) -> Vec<Conversion> {
    let chars: Vec<char> = text.chars().collect();
    let segments = segments(index, scripts, &chars, |run, start, edges| {
        n_best::n_best(run, start, edges, n)
    });
    // Per segment which path is taken, over all segments so far.
    let mut picks: Vec<(f64, Vec<usize>)> = vec![(0.0, Vec::new())];
    for segment in &segments {
        let costs: Vec<f64> = match segment {
            Segment::Fixed(_) => vec![0.0],
            Segment::Run { paths, .. } => paths.iter().map(|p| p.cost).collect(),
        };
        let mut longer: Vec<(f64, usize, usize)> = Vec::new();
        for (i, (cost, _)) in picks.iter().enumerate() {
            longer.extend(costs.iter().enumerate().map(|(j, c)| (cost + c, i, j)));
        }
        longer.sort_by(|a, b| a.0.total_cmp(&b.0));
        longer.truncate(n);
        picks = longer
            .into_iter()
            .map(|(cost, i, j)| {
                let mut path = picks[i].1.clone();
                path.push(j);
                (cost, path)
            })
            .collect();
    }
    let mut texts = HashSet::new();
    picks
        .into_iter()
        .map(|(cost, picks)| Conversion {
            tokens: tokens(&chars, &segments, &picks, false),
            cost,
        })
        .filter(|c| texts.insert(c.text()))
        .take(n)
        .collect()
}

/// How a path writes an edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Written {
    /// The edge's n-th word, in Hanji.
    Hanji(usize),
    /// The edge's n-th word, in its TL.
    Romanized(usize),
    /// Romanization no word covers.
    AsTyped,
}

impl Written {
    fn is_roman_text(self) -> bool {
        !matches!(self, Written::Hanji(_))
    }
}

#[derive(Debug, Clone, Copy)]
struct Choice {
    cost: f64,
    written: Written,
}

/// A lattice edge with every word for its span and every way to write it,
/// both cheapest first.
struct LatticeEdge {
    edge: Edge,
    /// Where each of its syllables ends, counted like the edge's offsets.
    syllable_ends: Vec<usize>,
    words: Vec<Word>,
    choices: Vec<Choice>,
}

/// A word of the lattice, with the fields of its `Edge`.
struct Word {
    candidate: Candidate,
    frequency: u64,
    cost: f64,
    tone_cost: f64,
}

impl LatticeEdge {
    fn as_typed(edge: Edge) -> Self {
        LatticeEdge {
            choices: vec![Choice {
                cost: edge.cost,
                written: Written::AsTyped,
            }],
            syllable_ends: vec![edge.end],
            edge,
            words: Vec::new(),
        }
    }

    fn text(&self, written: Written) -> &str {
        match written {
            Written::Hanji(i) => &self.words[i].candidate.hanzi,
            Written::Romanized(i) => &self.words[i].candidate.tl,
            Written::AsTyped => &self.edge.surface,
        }
    }

    /// Puts the edge on the best path, with the word the choice writes.
    fn pick(&mut self, choice: usize) {
        self.edge.best = true;
        if let Written::Hanji(word) | Written::Romanized(word) = self.choices[choice].written {
            self.show(word);
        }
    }

    /// Makes the n-th word the edge's.
    fn show(&mut self, word: usize) {
        let word = &self.words[word];
        self.edge.word = Some(word.candidate.clone());
        self.edge.frequency = Some(word.frequency);
        self.edge.cost = word.cost;
        self.edge.tone_cost = word.tone_cost;
    }
}

/// A stretch of the text: passed through, or a romanized run with its
/// cheapest paths.
enum Segment {
    Fixed(Token),
    Run {
        edges: Vec<LatticeEdge>,
        paths: Vec<n_best::Path>,
    },
}

/// Cuts the text into segments; `paths(run, run_start, edges)` picks the
/// paths of each run.
fn segments(
    index: &Index,
    scripts: Option<&ScriptModel>,
    chars: &[char],
    mut paths: impl FnMut(&[char], usize, &[LatticeEdge]) -> Vec<n_best::Path>,
) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let c = chars[start];
        let end = if starts_syllable(c) {
            let end = roman_run_end(chars, start);
            let run = &chars[start..end];
            let edges = lattice(index, scripts, run, start);
            segments.push(Segment::Run {
                paths: paths(run, start, &edges),
                edges,
            });
            end
        } else {
            let (end, kind) = if is_separator(c) {
                (run_end(chars, start, is_separator), TokenKind::Space)
            } else if is_digit(c) {
                (run_end(chars, start, is_digit), TokenKind::Other)
            } else {
                (
                    run_end(chars, start + 1, is_attached_mark),
                    TokenKind::Other,
                )
            };
            let surface = chars[start..end].iter().collect();
            segments.push(Segment::Fixed(Token::new(surface, kind)));
            end
        };
        start = end;
    }
    segments
}

/// The text's tokens with each segment on its path `picks` names; `others`
/// adds each word's other candidates.
fn tokens(chars: &[char], segments: &[Segment], picks: &[usize], others: bool) -> Vec<Token> {
    let mut tokens: Vec<Token> = Vec::new();
    for (segment, &pick) in segments.iter().zip(picks) {
        match segment {
            Segment::Fixed(token) => tokens.push(token.clone()),
            Segment::Run { edges, paths } => {
                let mut previous_end = None;
                for step in &paths[pick].steps {
                    let e = &edges[step.edge];
                    if let Some(end) = previous_end.filter(|&end| end < e.edge.start) {
                        let separators = chars[end..e.edge.start].iter().collect();
                        tokens.push(Token::new(separators, TokenKind::Space));
                    }
                    previous_end = Some(e.edge.end);
                    push_edge(&mut tokens, e, e.choices[step.choice].written, others);
                }
            }
        }
    }
    tokens
}

fn push_edge(tokens: &mut Vec<Token>, e: &LatticeEdge, written: Written, others: bool) {
    match (written, tokens.last_mut()) {
        (Written::AsTyped, Some(t)) if t.kind == TokenKind::Roman => {
            t.surface.push_str(&e.edge.surface);
        }
        (Written::AsTyped, _) => {
            tokens.push(Token::new(e.edge.surface.clone(), TokenKind::Roman));
        }
        (Written::Hanji(word) | Written::Romanized(word), _) => {
            let mut candidates = vec![e.words[word].candidate.clone()];
            if others {
                let others = e.words[..word].iter().chain(&e.words[word + 1..]);
                candidates.extend(others.map(|w| w.candidate.clone()));
            }
            tokens.push(Token {
                surface: e.edge.surface.clone(),
                kind: TokenKind::Word,
                candidates,
                romanized: written.is_roman_text(),
            });
        }
    }
}

fn run_end(chars: &[char], start: usize, class: impl Fn(char) -> bool) -> usize {
    start + chars[start..].iter().take_while(|&&c| class(c)).count()
}

/// End of a romanized run: letters, marks and tone digits, and separators
/// that are followed by another letter (a trailing space or a space before
/// punctuation is not part of the run).
fn roman_run_end(chars: &[char], start: usize) -> usize {
    let mut end = start;
    while end < chars.len() {
        let c = chars[end];
        if is_roman_letter(c) || c.is_ascii_digit() {
            end += 1;
        } else if is_separator(c) {
            let after = run_end(chars, end, is_separator);
            if after < chars.len() && starts_syllable(chars[after]) {
                end = after;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    end
}

/// A span of the run that parses as one syllable.
struct SyllableSpan {
    end: usize,
    syllable: Syllable,
    known: bool,
}

/// Known syllables in a row: their joined toneless key, typed tones and ends.
struct Chain {
    key: String,
    tones: Vec<Option<u8>>,
    ends: Vec<usize>,
}

/// Every edge of the run's lattice: dictionary words over chains of known
/// syllables, and romanized edges that keep every position reachable.
fn lattice(
    index: &Index,
    scripts: Option<&ScriptModel>,
    run: &[char],
    run_start: usize,
) -> Vec<LatticeEdge> {
    // In a run that writes tones anywhere, an unmarked syllable is tone 1 or
    // 4, as in a dictionary reading; in a toneless run it matches any tone.
    // Tone marks are looked for after NFD: `á` is usually one precomposed
    // character.
    let toned = run
        .iter()
        .any(|&c| c.is_ascii_digit() || std::iter::once(c).nfd().any(is_tone_mark));
    let syllables = syllable_spans(index, run, toned);
    let word_base_cost = ((index.total_frequency() + 1) as f64).ln();
    let mut edges: Vec<LatticeEdge> = Vec::new();

    for (start, spans) in syllables.iter().enumerate() {
        // Words: chains of known syllables whose joined key is in the index.
        let mut frontier: Vec<Chain> = spans
            .iter()
            .filter(|s| s.known)
            .map(|s| Chain {
                key: s.syllable.base.clone(),
                tones: vec![s.syllable.tone],
                ends: vec![s.end],
            })
            .collect();
        while let Some(Chain { key, tones, ends }) = frontier.pop() {
            let end = ends[ends.len() - 1];
            let entries = index.entries(&key);
            if !entries.is_empty() {
                let mut scored: Vec<(f64, &Entry)> = entries
                    .iter()
                    .map(|e| {
                        let cost = word_base_cost - ((e.frequency + 1) as f64).ln()
                            + tone_cost(&tones, &e.tones);
                        (cost, e)
                    })
                    .collect();
                // Stable: equal costs keep the index's frequency order.
                scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                let words = scored
                    .iter()
                    .map(|&(cost, e)| Word {
                        candidate: Candidate {
                            hanzi: e.hanzi.clone(),
                            tl: e.tl.clone(),
                        },
                        frequency: e.frequency,
                        cost,
                        tone_cost: tone_cost(&tones, &e.tones),
                    })
                    .collect();
                let typed: Vec<Syllable> = key
                    .split('-')
                    .zip(&tones)
                    .map(|(base, &tone)| Syllable {
                        base: base.to_owned(),
                        tone,
                    })
                    .collect();
                let mut word_edge = LatticeEdge {
                    edge: edge(run, run_start, start..end, reading_key(&typed), 0.0),
                    syllable_ends: ends.iter().map(|end| run_start + end).collect(),
                    words,
                    choices: choices(scripts, &scored),
                };
                word_edge.show(0);
                edges.push(word_edge);
            }
            if index.is_prefix(&key) && tones.len() < index.max_syllables() {
                let next = run_end(run, end, is_separator);
                for span in syllables
                    .get(next)
                    .into_iter()
                    .flatten()
                    .filter(|s| s.known)
                {
                    frontier.push(Chain {
                        key: format!("{key}-{}", span.syllable.base),
                        tones: [&tones[..], &[span.syllable.tone]].concat(),
                        ends: [&ends[..], &[span.end]].concat(),
                    });
                }
            }
        }
        // Romanized edges: a known syllable no word covers, else a single
        // letter. Any letter string parses as a syllable, so an unknown one
        // would swallow covered words.
        for span in spans.iter().filter(|s| s.known) {
            edges.push(LatticeEdge::as_typed(edge(
                run,
                run_start,
                start..span.end,
                reading_key(std::slice::from_ref(&span.syllable)),
                ROMAN_SYLLABLE_COST,
            )));
        }
        if starts_syllable(run[start]) || run[start].is_ascii_digit() {
            let end = run_end(run, start + 1, is_attached_mark);
            edges.push(LatticeEdge::as_typed(edge(
                run,
                run_start,
                start..end,
                run[start..end].iter().collect(),
                ROMAN_CHAR_COST,
            )));
        }
    }
    edges
}

/// The cost of every syllable typed with another tone than the word's.
fn tone_cost(typed: &[Option<u8>], word: &[u8]) -> f64 {
    let mismatches = typed
        .iter()
        .zip(word)
        .filter(|(typed, tone)| typed.is_some_and(|t| t != **tone))
        .count();
    mismatches as f64 * TONE_MISMATCH_COST
}

/// Every way to write a span's words, cheapest first. The likelier script of
/// a reading costs nothing on top of the word, the other the log of how much
/// rarer it is, so scripts never change which word or split is cheapest.
fn choices(scripts: Option<&ScriptModel>, scored: &[(f64, &Entry)]) -> Vec<Choice> {
    let mut choices = Vec::new();
    for (word, (cost, entry)) in scored.iter().enumerate() {
        let Some(scripts) = scripts else {
            choices.push(Choice {
                cost: *cost,
                written: Written::Hanji(word),
            });
            continue;
        };
        let romanized = scripts.romanized_share(&entry.reading_key);
        let likelier = romanized.max(1.0 - romanized);
        for (share, written) in [
            (1.0 - romanized, Written::Hanji(word)),
            (romanized, Written::Romanized(word)),
        ] {
            choices.push(Choice {
                cost: cost + (likelier / share).ln(),
                written,
            });
        }
    }
    // Stable: equal costs keep word order, and Hanji before romanization.
    choices.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    choices
}

/// An edge without a word.
fn edge(
    run: &[char],
    run_start: usize,
    span: std::ops::Range<usize>,
    key: String,
    cost: f64,
) -> Edge {
    Edge {
        start: run_start + span.start,
        end: run_start + span.end,
        surface: run[span].iter().collect(),
        key,
        word: None,
        frequency: None,
        cost,
        tone_cost: 0.0,
        best: false,
    }
}

/// For every position of the run, the spans starting there that parse as a
/// syllable. A span never ends right before a combining mark or a digit —
/// both belong to the syllable before them — and never crosses a separator.
fn syllable_spans(index: &Index, run: &[char], toned: bool) -> Vec<Vec<SyllableSpan>> {
    let n = run.len();
    (0..n)
        .map(|start| {
            if !starts_syllable(run[start]) {
                return Vec::new();
            }
            let mut spans = Vec::new();
            let mut text = String::new();
            for end in start + 1..=n.min(start + MAX_SYLLABLE_CHARS) {
                let c = run[end - 1];
                if is_separator(c) {
                    break;
                }
                text.push(c);
                if run
                    .get(end)
                    .is_some_and(|&next| is_attached_mark(next) || next.is_ascii_digit())
                {
                    continue;
                }
                if let Some(syllable) = parse_syllable(&text, toned) {
                    let known = index.has_syllable(&syllable.base);
                    spans.push(SyllableSpan {
                        end,
                        syllable,
                        known,
                    });
                }
            }
            spans
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Frequencies follow the production dictionary's ratio: one filler word
    // lifts the total so a word's cost sits where it would in production.
    fn index() -> Index {
        Index::from_tsv(
            "我\tguá\t300000\n\
             欲\tbeh\t200000\n\
             去\tkhì\t150000\n\
             食\ttsia̍h\t90000\n\
             飯\tpn̄g\t50000\n\
             食飯\ttsia̍h-pn̄g\t40000\n\
             氣\tkhì\t20000\n\
             欺\tkhi\t10000\n\
             起\tkhí\t80000\n\
             臺灣\tTâi-uân\t60000\n\
             電\ttiān\t30000\n\
             的\tê\t12000000\n",
        )
        .unwrap()
    }

    fn hanzi(text: &str) -> String {
        convert(&index(), None, text).text()
    }

    fn surfaces(analysis: &Analysis) -> Vec<(&str, TokenKind)> {
        analysis
            .tokens
            .iter()
            .map(|t| (t.surface.as_str(), t.kind))
            .collect()
    }

    #[test]
    fn toned_spaced_tl() {
        assert_eq!(hanzi("Guá beh khì tsia̍h-pn̄g."), "我欲去食飯.");
    }

    #[test]
    fn toneless_and_spaceless_input_reads_the_same() {
        assert_eq!(hanzi("gua beh khi tsiah png"), "我欲去食飯");
        assert_eq!(hanzi("guabehkhitsiahpng"), "我欲去食飯");
    }

    #[test]
    fn edges_tell_the_normalized_reading() {
        let keys = |text| -> Vec<String> {
            let mut best: Vec<Edge> = convert(&index(), None, text).edges;
            best.retain(|e| e.best);
            best.sort_by_key(|e| e.start);
            best.into_iter().map(|e| e.key).collect()
        };
        // No tones typed: none compared.
        assert_eq!(keys("Goa khi"), ["gua", "khi"]);
        // Tones typed somewhere: an unmarked syllable is tone 1 or 4.
        assert_eq!(keys("Goá khi"), ["gua2", "khi1"]);
    }

    #[test]
    fn edges_tell_what_they_cost() {
        let edge = |text| {
            convert(&index(), None, text)
                .edges
                .into_iter()
                .find(|e| e.word.is_some())
        };
        let right = edge("beh4").unwrap();
        let wrong = edge("beh8").unwrap();
        assert_eq!((right.frequency, right.tone_cost), (Some(200_000), 0.0));
        assert_eq!(wrong.tone_cost, TONE_MISMATCH_COST);
        assert!((wrong.cost - right.cost - wrong.tone_cost).abs() < 1e-9);
    }

    #[test]
    fn tone_digits_and_poj_spellings() {
        assert_eq!(hanzi("goa2 beh4 khi3 chiah8-png7"), "我欲去食飯");
        assert_eq!(hanzi("Tâi-oân"), "臺灣");
    }

    #[test]
    fn a_typed_tone_picks_the_matching_word() {
        // trace: key "khi" → 去 khì (150000, tone 3), 起 khí (80000, tone 2),
        // 氣 khì (20000). Toneless: 去 by frequency. "khí" typed tone 2:
        // 去 and 氣 each pay TONE_MISMATCH_COST, 起 does not → 起.
        assert_eq!(hanzi("khi"), "去");
        assert_eq!(hanzi("khí"), "起");
        assert_eq!(hanzi("khi2"), "起");
    }

    #[test]
    fn in_a_toned_run_an_unmarked_syllable_is_tone_1_or_4() {
        // trace: "guá" writes a tone, so the unmarked "khi" is tone 1. 去 khì
        // (150000) pays one TONE_MISMATCH_COST: ln(T/150001) + 6 ≈ 10.4;
        // 欺 khi (10000, tone 1) pays none: ln(T/10001) ≈ 7.2 → 欺. Without
        // the tone in "guá" (toneless run) 去 wins on frequency.
        // Precomposed (NFC) and decomposed (NFD) marks behave alike.
        let nfc = "gu\u{e1} khi";
        let nfd = "gua\u{301} khi";
        assert_eq!(convert(&index(), None, nfc).text(), "我欺");
        assert_eq!(convert(&index(), None, nfd).text(), "我欺");
        assert_eq!(convert(&index(), None, "gua khi").text(), "我去");
    }

    #[test]
    fn the_word_is_preferred_to_its_characters() {
        // trace: total = 13,040,000; 食飯 cost ln(13040001/40001) ≈ 5.79;
        // 食 + 飯 ≈ ln(13040001/90001) + ln(13040001/50001) ≈ 4.98 + 5.56.
        let analysis = convert(&index(), None, "tsiahpng");
        assert_eq!(surfaces(&analysis), [("tsiahpng", TokenKind::Word)]);
        let candidates = &analysis.tokens[0].candidates;
        assert_eq!(candidates[0].hanzi, "食飯");
        assert_eq!(candidates[0].tl, "tsia̍h-pn̄g");
    }

    #[test]
    fn uncovered_romanization_stays_as_typed() {
        let analysis = convert(&index(), None, "guá xyz khì");
        assert_eq!(
            surfaces(&analysis),
            [
                ("guá", TokenKind::Word),
                (" ", TokenKind::Space),
                ("xyz", TokenKind::Roman),
                (" ", TokenKind::Space),
                ("khì", TokenKind::Word),
            ]
        );
        assert_eq!(analysis.text(), "我xyz去");
    }

    #[test]
    fn an_unknown_letter_string_does_not_swallow_words() {
        // trace: "guabeh" parses as one (unknown) syllable spelling; it must
        // not become one romanized edge cheaper than 我 + 欲.
        assert_eq!(hanzi("guabeh"), "我欲");
    }

    #[test]
    fn spaces_between_romanized_tokens_survive() {
        assert_eq!(hanzi("xyz qqq"), "xyz qqq");
    }

    #[test]
    fn punctuation_hanji_and_digits_pass_through() {
        let analysis = convert(&index(), None, "guá，2026 nî 我");
        assert_eq!(
            surfaces(&analysis),
            [
                ("guá", TokenKind::Word),
                ("，", TokenKind::Other),
                ("2026", TokenKind::Other),
                (" ", TokenKind::Space),
                ("nî", TokenKind::Roman),
                (" ", TokenKind::Space),
                ("我", TokenKind::Other),
            ]
        );
    }

    #[test]
    fn edges_mark_the_best_path_with_whole_text_offsets() {
        let analysis = convert(&index(), None, "，tsiahpng");
        let best: Vec<_> = analysis
            .edges
            .iter()
            .filter(|e| e.best)
            .map(|e| (e.start, e.end, e.word.as_ref().map(|w| w.hanzi.as_str())))
            .collect();
        assert_eq!(best, [(1, 9, Some("食飯"))]);
        assert!(
            analysis
                .edges
                .iter()
                .any(|e| e.surface == "tsiah" && e.word.is_some())
        );
    }

    #[test]
    fn han_lo_lam_writes_each_word_in_its_script() {
        // trace: ê → romanized (counts), beh → romanized (LKK prior),
        // 食飯 / 我 unseen → Hanji. Neighbouring romanized words take a
        // space; the romanized form is the dictionary TL with tones.
        let model = ScriptModel::from_tsv("e5\t900\t10\t0\nbeh4\t0\t0\t1\n").unwrap();
        let analysis = convert(&index(), Some(&model), "guabehtsiahpng e");
        assert_eq!(analysis.text(), "我beh食飯ê");
        let analysis = convert(&index(), Some(&model), "e beh");
        assert_eq!(analysis.text(), "ê beh");
    }

    #[test]
    fn romanized_neighbours_keep_typed_hyphens_and_spaces_after_punctuation() {
        let model = ScriptModel::from_tsv("e5\t900\t10\t0\nbeh4\t0\t0\t1\n").unwrap();
        let lam = |text| convert(&index(), Some(&model), text).text();
        assert_eq!(lam("xyz-qqq"), "xyz-qqq");
        assert_eq!(lam("e--beh"), "ê--beh");
        assert_eq!(lam("e, beh"), "ê, beh");
        assert_eq!(lam("gua, beh"), "我, beh");
        assert_eq!(lam("e，beh"), "ê，beh");
    }

    /// Every path through a run's lattice, dead ends left out. Edge offsets
    /// count from `run_start`.
    pub(crate) fn every_path(
        run: &[char],
        run_start: usize,
        edges: &[LatticeEdge],
    ) -> Vec<n_best::Path> {
        let mut open = vec![(
            0,
            n_best::Path {
                cost: 0.0,
                steps: Vec::new(),
            },
        )];
        let mut complete = Vec::new();
        while let Some((end, path)) = open.pop() {
            if end == run.len() {
                complete.push(path);
                continue;
            }
            let start = run_end(run, end, is_separator);
            for (edge, e) in edges.iter().enumerate() {
                if e.edge.start - run_start != start {
                    continue;
                }
                for (choice, c) in e.choices.iter().enumerate() {
                    let mut path = path.clone();
                    path.cost += c.cost;
                    path.steps.push(n_best::Step { edge, choice });
                    open.push((e.edge.end - run_start, path));
                }
            }
        }
        complete
    }

    #[test]
    fn n_best_is_the_cheapest_distinct_texts_of_every_path() {
        // A model with an even reading (khi3), and words whose Hanji or
        // romanized texts coincide: two readings of 去, 的 / 个 both `ê`, a
        // word spelled in letters, and `khì--ah` against `khì` + `ah`.
        let index = Index::from_tsv(
            "去\tkhì\t150\n去\tkhù\t9\n氣\tkhì\t20\n起\tkhí\t80\n的\tê\t900\n个\tê\t300\n\
             ê\tê\t5\n去矣\tkhì--ah\t40\n矣\tah\t30\n鞋\tê\t10\n去的\tkhì-ê\t3\n",
        )
        .unwrap();
        let model =
            ScriptModel::from_tsv("khi3\t1.9\t0.1\t0\ne5\t900\t10\t0\nah4\t3\t5\t0\n").unwrap();
        for text in ["khi--ah", "khìe", "e khi-e", "khixe", "ke-khi", "ê"] {
            for scripts in [None, Some(&model)] {
                let chars: Vec<char> = text.chars().collect();
                let paths = every_path(&chars, 0, &lattice(&index, scripts, &chars, 0));
                let mut expected: Vec<(String, f64)> = Vec::new();
                for path in paths {
                    let cost = path.cost;
                    let segment = Segment::Run {
                        edges: lattice(&index, scripts, &chars, 0),
                        paths: vec![path],
                    };
                    let converted = super::text(&tokens(&chars, &[segment], &[0], false));
                    match expected.iter_mut().find(|(t, _)| *t == converted) {
                        Some((_, c)) => *c = c.min(cost),
                        None => expected.push((converted, cost)),
                    }
                }
                expected.sort_by(|a, b| a.1.total_cmp(&b.1));
                for n in [1, 3, 16, 10_000] {
                    let found = n_best(&index, scripts, text, n);
                    assert_eq!(found.len(), n.min(expected.len()), "{text} {n}");
                    for (c, (_, cost)) in found.iter().zip(&expected) {
                        // Equal costs may come in another order: each text
                        // must have its own cheapest cost, at this rank.
                        let own = expected.iter().find(|(t, _)| *t == c.text()).unwrap().1;
                        assert!((c.cost - cost).abs() < 1e-9, "{text} {n} {}", c.text());
                        assert!((c.cost - own).abs() < 1e-9, "{text} {n} {}", c.text());
                    }
                }
            }
        }
    }

    #[test]
    fn n_texts_are_held_where_one_text_ends_two_ways() {
        // trace: at `e` the cheapest are ê (Hanji word), ê (romanized 的)
        // and 的: two texts among three. Holding two hypotheses instead of
        // two texts would lose 的去, whose only rival is the far dearer
        // `êkhì`.
        let index = Index::from_tsv("ê\tê\t900\n的\tê\t800\n去\tkhì\t1000000\n").unwrap();
        let model = ScriptModel::from_tsv("e5\t1.9\t0.1\t0\n").unwrap();
        let texts: Vec<String> = n_best(&index, Some(&model), "e khi", 2)
            .iter()
            .map(Conversion::text)
            .collect();
        assert_eq!(texts, ["ê去", "的去"]);
        assert!(n_best(&index, Some(&model), "", 0).is_empty());
    }

    #[test]
    fn n_best_crosses_runs_and_starts_with_the_conversion() {
        // trace: 去 / 起 / 氣 / 欺 in each run; the first is `convert`'s, the
        // second swaps one run's 去 (150000) for 起 (80000), the same cost
        // in either run: the earlier pick list keeps 去 first → 去，起.
        let texts: Vec<String> = n_best(&index(), None, "khi，khi", 3)
            .iter()
            .map(Conversion::text)
            .collect();
        assert_eq!(texts, ["去，去", "去，起", "起，去"]);
        assert_eq!(convert(&index(), None, "khi，khi").text(), texts[0]);
    }

    #[test]
    fn empty_text_has_no_tokens() {
        assert_eq!(convert(&index(), None, ""), Analysis::default());
    }
}
