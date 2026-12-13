//! Romanized Taiwanese Hokkien → words → Hanji or Hàn-Lô lām.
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
//! - Viterbi picks the cheapest path.
//!
//! Everything else in the text (punctuation, Hanji, digits) passes through.
//! `choose_scripts` then writes each word in Hanji or romanization.

mod index;
mod romanization;
mod script;
mod script_choice;

use unicode_normalization::UnicodeNormalization;

pub use index::{Entry, Index, ParseError};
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
    /// Every word reading as `surface`, cheapest first; the first is the
    /// one on the best path. Empty unless `kind` is `Word`.
    pub candidates: Vec<Candidate>,
    /// Whether the word is written in romanization (Hàn-Lô lām,
    /// `choose_scripts`); its text is then the first candidate's TL.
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
    /// The cheapest word for the span; `None` for a romanized edge.
    pub word: Option<Candidate>,
    pub cost: f64,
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
    /// The converted text, spaced as Han-Lo text writes it (`tī 台北 kap lí`):
    /// Hanji touches its neighbours; two neighbouring romanized words keep a
    /// typed hyphen run (`khì--ah`, `xyz-qqq`) and are otherwise joined by
    /// one space, typed or not; a typed space after half-width punctuation
    /// stays before a romanized word (`ê, beh`).
    pub fn text(&self) -> String {
        let mut text = String::new();
        let mut previous: Option<&Token> = None;
        let mut separator: Option<&str> = None;
        for token in &self.tokens {
            if token.kind == TokenKind::Space {
                separator = Some(&token.surface);
                continue;
            }
            if token.is_roman_text() {
                match previous {
                    Some(p) if p.is_roman_text() => {
                        let hyphens: String = separator
                            .unwrap_or("")
                            .chars()
                            .filter(|&c| is_hyphen(c))
                            .collect();
                        text.push_str(if hyphens.is_empty() { " " } else { &hyphens });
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
}

/// Writes each word of `analysis` in the script `model` picks for its
/// reading. Word choice and segmentation stay as `convert` left them.
pub fn choose_scripts(analysis: &mut Analysis, model: &ScriptModel) {
    for token in &mut analysis.tokens {
        if let Some(syllables) = token.candidates.first().and_then(|c| parse_reading(&c.tl)) {
            token.romanized = model.romanize(&reading_key(&syllables));
        }
    }
}

fn is_separator(c: char) -> bool {
    c.is_whitespace() || is_hyphen(c)
}

/// Whether `c` can begin a syllable: a letter that is not a combining mark.
fn starts_syllable(c: char) -> bool {
    is_roman_letter(c) && !is_attached_mark(c)
}

/// Converts `text`. Never fails: whatever no word covers comes back as typed.
pub fn convert(index: &Index, text: &str) -> Analysis {
    let chars: Vec<char> = text.chars().collect();
    let mut analysis = Analysis::default();
    let mut start = 0;
    while start < chars.len() {
        let c = chars[start];
        let end = if starts_syllable(c) {
            let end = roman_run_end(&chars, start);
            convert_run(index, &chars, start, end, &mut analysis);
            end
        } else {
            let (end, kind) = if is_separator(c) {
                (run_end(&chars, start, is_separator), TokenKind::Space)
            } else if is_digit(c) {
                (run_end(&chars, start, is_digit), TokenKind::Other)
            } else {
                (
                    run_end(&chars, start + 1, is_attached_mark),
                    TokenKind::Other,
                )
            };
            let surface = chars[start..end].iter().collect();
            analysis.tokens.push(Token::new(surface, kind));
            end
        };
        start = end;
    }
    analysis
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

/// A lattice edge with every word for its span, cheapest first.
type ScoredEdge = (Edge, Vec<Candidate>);

/// Converts one romanized run `chars[run_start..run_end]`, appending its
/// tokens and edges.
fn convert_run(
    index: &Index,
    chars: &[char],
    run_start: usize,
    run_end: usize,
    analysis: &mut Analysis,
) {
    let run = &chars[run_start..run_end];
    let mut edges = lattice(index, run, run_start);
    let (cost, path) = best_path(run, run_start, &edges);
    analysis.cost += cost;

    let mut p = run_start;
    for step in path {
        match step {
            None => {
                let separator = chars[p];
                match analysis.tokens.last_mut() {
                    Some(t) if t.kind == TokenKind::Space => t.surface.push(separator),
                    _ => analysis
                        .tokens
                        .push(Token::new(separator.to_string(), TokenKind::Space)),
                }
                p += 1;
            }
            Some(i) => {
                let (e, candidates) = &mut edges[i];
                e.best = true;
                p = e.end;
                match (e.word.is_some(), analysis.tokens.last_mut()) {
                    (false, Some(t)) if t.kind == TokenKind::Roman => {
                        t.surface.push_str(&e.surface);
                    }
                    (false, _) => analysis
                        .tokens
                        .push(Token::new(e.surface.clone(), TokenKind::Roman)),
                    (true, _) => analysis.tokens.push(Token {
                        surface: e.surface.clone(),
                        kind: TokenKind::Word,
                        candidates: std::mem::take(candidates),
                        romanized: false,
                    }),
                }
            }
        }
    }
    analysis.edges.extend(edges.into_iter().map(|(e, _)| e));
}

/// Every edge of the run's lattice: dictionary words over chains of known
/// syllables, and romanized edges that keep every position reachable.
fn lattice(index: &Index, run: &[char], run_start: usize) -> Vec<ScoredEdge> {
    // In a run that writes tones anywhere, an unmarked syllable is tone 1 or
    // 4, as in a dictionary reading; in a toneless run it matches any tone.
    // Tone marks are looked for after NFD: `á` is usually one precomposed
    // character.
    let toned = run
        .iter()
        .any(|&c| c.is_ascii_digit() || std::iter::once(c).nfd().any(is_tone_mark));
    let syllables = syllable_spans(index, run, toned);
    let word_base_cost = ((index.total_frequency() + 1) as f64).ln();
    let mut edges: Vec<ScoredEdge> = Vec::new();

    for (start, spans) in syllables.iter().enumerate() {
        // Words: chains of known syllables whose joined key is in the index.
        let mut frontier: Vec<(usize, String, Vec<Option<u8>>)> = spans
            .iter()
            .filter(|s| s.known)
            .map(|s| (s.end, s.syllable.base.clone(), vec![s.syllable.tone]))
            .collect();
        while let Some((end, key, tones)) = frontier.pop() {
            let entries = index.entries(&key);
            if !entries.is_empty() {
                let mut scored: Vec<(f64, &Entry)> = entries
                    .iter()
                    .map(|e| {
                        let mismatches = tones
                            .iter()
                            .zip(&e.tones)
                            .filter(|(typed, tone)| typed.is_some_and(|t| t != **tone))
                            .count();
                        let cost = word_base_cost - ((e.frequency + 1) as f64).ln()
                            + mismatches as f64 * TONE_MISMATCH_COST;
                        (cost, e)
                    })
                    .collect();
                // Stable: equal costs keep the index's frequency order.
                scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                let candidates: Vec<Candidate> = scored
                    .iter()
                    .map(|(_, e)| Candidate {
                        hanzi: e.hanzi.clone(),
                        tl: e.tl.clone(),
                    })
                    .collect();
                let word = Some(candidates[0].clone());
                edges.push((
                    edge(run, run_start, start, end, word, scored[0].0),
                    candidates,
                ));
            }
            if index.is_prefix(&key) && tones.len() < index.max_syllables() {
                let next = run_end(run, end, is_separator);
                for span in syllables
                    .get(next)
                    .into_iter()
                    .flatten()
                    .filter(|s| s.known)
                {
                    let mut tones = tones.clone();
                    tones.push(span.syllable.tone);
                    frontier.push((span.end, format!("{key}-{}", span.syllable.base), tones));
                }
            }
        }
        // Romanized edges: a known syllable no word covers, else a single
        // letter. Any letter string parses as a syllable, so an unknown one
        // would swallow covered words.
        for span in spans.iter().filter(|s| s.known) {
            edges.push((
                edge(run, run_start, start, span.end, None, ROMAN_SYLLABLE_COST),
                Vec::new(),
            ));
        }
        if starts_syllable(run[start]) || run[start].is_ascii_digit() {
            let end = run_end(run, start + 1, is_attached_mark);
            edges.push((
                edge(run, run_start, start, end, None, ROMAN_CHAR_COST),
                Vec::new(),
            ));
        }
    }
    edges
}

enum Step {
    Edge(usize),
    Skip,
}

/// Viterbi over the run's character positions; a separator is skipped for
/// free. Returns the path's cost and its steps: an edge index, or `None` for
/// a skipped separator.
fn best_path(run: &[char], run_start: usize, edges: &[ScoredEdge]) -> (f64, Vec<Option<usize>>) {
    let n = run.len();
    let mut by_start: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, (e, _)) in edges.iter().enumerate() {
        by_start[e.start - run_start].push(i);
    }
    let mut best: Vec<Option<(f64, Step)>> = (0..=n).map(|_| None).collect();
    best[0] = Some((0.0, Step::Skip));
    for p in 0..n {
        let Some((cost, _)) = best[p] else { continue };
        let mut relax = |to: usize, total: f64, step: Step| {
            if best[to].as_ref().is_none_or(|(c, _)| total < *c) {
                best[to] = Some((total, step));
            }
        };
        if is_separator(run[p]) {
            relax(p + 1, cost, Step::Skip);
        }
        for &i in &by_start[p] {
            let e = &edges[i].0;
            relax(e.end - run_start, cost + e.cost, Step::Edge(i));
        }
    }

    let mut path = Vec::new();
    let mut p = n;
    while p > 0 {
        let (_, step) = best[p].as_ref().expect("every position is reachable");
        match step {
            Step::Edge(i) => {
                path.push(Some(*i));
                p = edges[*i].0.start - run_start;
            }
            Step::Skip => {
                path.push(None);
                p -= 1;
            }
        }
    }
    path.reverse();
    (best[n].as_ref().map_or(0.0, |(c, _)| *c), path)
}

fn edge(
    run: &[char],
    run_start: usize,
    start: usize,
    end: usize,
    word: Option<Candidate>,
    cost: f64,
) -> Edge {
    Edge {
        start: run_start + start,
        end: run_start + end,
        surface: run[start..end].iter().collect(),
        word,
        cost,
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
        convert(&index(), text).text()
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
        assert_eq!(convert(&index(), nfc).text(), "我欺");
        assert_eq!(convert(&index(), nfd).text(), "我欺");
        assert_eq!(convert(&index(), "gua khi").text(), "我去");
    }

    #[test]
    fn the_word_is_preferred_to_its_characters() {
        // trace: total = 13,040,000; 食飯 cost ln(13040001/40001) ≈ 5.79;
        // 食 + 飯 ≈ ln(13040001/90001) + ln(13040001/50001) ≈ 4.98 + 5.56.
        let analysis = convert(&index(), "tsiahpng");
        assert_eq!(surfaces(&analysis), [("tsiahpng", TokenKind::Word)]);
        let candidates = &analysis.tokens[0].candidates;
        assert_eq!(candidates[0].hanzi, "食飯");
        assert_eq!(candidates[0].tl, "tsia̍h-pn̄g");
    }

    #[test]
    fn uncovered_romanization_stays_as_typed() {
        let analysis = convert(&index(), "guá xyz khì");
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
        let analysis = convert(&index(), "guá，2026 nî 我");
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
        let analysis = convert(&index(), "，tsiahpng");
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
        let mut analysis = convert(&index(), "guabehtsiahpng e");
        choose_scripts(&mut analysis, &model);
        assert_eq!(analysis.text(), "我beh食飯ê");
        let mut analysis = convert(&index(), "e beh");
        choose_scripts(&mut analysis, &model);
        assert_eq!(analysis.text(), "ê beh");
    }

    #[test]
    fn romanized_neighbours_keep_typed_hyphens_and_spaces_after_punctuation() {
        let model = ScriptModel::from_tsv("e5\t900\t10\t0\nbeh4\t0\t0\t1\n").unwrap();
        let lam = |text| {
            let mut analysis = convert(&index(), text);
            choose_scripts(&mut analysis, &model);
            analysis.text()
        };
        assert_eq!(lam("xyz-qqq"), "xyz-qqq");
        assert_eq!(lam("e--beh"), "ê--beh");
        assert_eq!(lam("e, beh"), "ê, beh");
        assert_eq!(lam("gua, beh"), "我, beh");
        assert_eq!(lam("e，beh"), "ê，beh");
    }

    #[test]
    fn empty_text_has_no_tokens() {
        assert_eq!(convert(&index(), ""), Analysis::default());
    }
}
