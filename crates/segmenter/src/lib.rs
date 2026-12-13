//! Dictionary-lattice segmenter for Taiwanese Hokkien Han-Lo text.
//!
//! Input text is split into runs by character class (`script`). Each Hanji
//! run becomes a lattice: one edge per `(hanzi, tl)` dictionary word that
//! matches at a position, plus a penalized single-character edge where no
//! word does. Viterbi picks the path with the lowest total cost, where a
//! word's cost is its negative log frequency — the unigram model of a
//! lexicon-driven analyzer, without the trained feature weights of a
//! structured perceptron. Romanized runs pass through as one token each.

mod index;
mod script;

pub use index::{Index, ParseError, Reading};
pub use script::{is_attached_mark, is_digit, is_han, is_hyphen, is_roman_letter};

/// Cost added on top of an unseen word's cost (`ln(total + 1)`) for a Hanji
/// that no dictionary word covers. Large enough that any covered path wins.
const UNKNOWN_PENALTY: f64 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize),
    serde(rename_all = "lowercase")
)]
pub enum TokenKind {
    /// A dictionary word on the best path.
    Word,
    /// A Hanji no dictionary word covers.
    Unknown,
    /// A romanized word, kept as written.
    Roman,
    /// A run of digits.
    Number,
    /// Whitespace, punctuation, symbols.
    Other,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Token {
    pub surface: String,
    pub kind: TokenKind,
    /// The chosen TL reading (`Word`), the text as written (`Roman`), or
    /// none.
    pub tl: Option<String>,
    /// The surface's other readings, highest frequency first.
    pub alternatives: Vec<String>,
}

/// One lattice edge of a Hanji run. Offsets count chars of the whole input.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Edge {
    pub start: usize,
    pub end: usize,
    pub surface: String,
    /// None for the unknown-character edge.
    pub tl: Option<String>,
    pub cost: f64,
    pub best: bool,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Analysis {
    pub tokens: Vec<Token>,
    pub edges: Vec<Edge>,
    /// Sum of the best path's edge costs over every Hanji run.
    pub cost: f64,
}

/// Segments `text` and assigns each Hanji word its TL reading.
pub fn segment(index: &Index, text: &str) -> Analysis {
    let chars: Vec<char> = text.chars().collect();
    let mut analysis = Analysis {
        tokens: Vec::new(),
        edges: Vec::new(),
        cost: 0.0,
    };
    let mut start = 0;
    while start < chars.len() {
        let c = chars[start];
        if is_han(c) {
            // Variation selectors stay inside the run, attached to their Hanji.
            let end = run_end(&chars, start, |c| is_han(c) || is_attached_mark(c));
            segment_han_run(index, &chars, start, end, &mut analysis);
            start = end;
            continue;
        }
        let (end, kind) = if is_roman_letter(c) && !is_attached_mark(c) {
            (roman_run_end(&chars, start), TokenKind::Roman)
        } else if is_digit(c) {
            (run_end(&chars, start, is_digit), TokenKind::Number)
        } else if c.is_whitespace() {
            (
                run_end(&chars, start, char::is_whitespace),
                TokenKind::Other,
            )
        } else {
            // A symbol keeps the marks that follow it (❤︎); a stray mark is
            // a symbol of its own.
            (
                run_end(&chars, start + 1, is_attached_mark),
                TokenKind::Other,
            )
        };
        let surface: String = chars[start..end].iter().collect();
        analysis.tokens.push(Token {
            tl: (kind == TokenKind::Roman).then(|| surface.clone()),
            surface,
            kind,
            alternatives: Vec::new(),
        });
        start = end;
    }
    analysis
}

fn run_end(chars: &[char], start: usize, class: impl Fn(char) -> bool) -> usize {
    chars[start..]
        .iter()
        .position(|&c| !class(c))
        .map_or(chars.len(), |n| start + n)
}

/// A romanized word: letters, tone digits after a letter (`tsiah8`), and
/// hyphens that join two syllables (`tsit-má`, `khì--ah`, `Tâi‑oân`).
fn roman_run_end(chars: &[char], start: usize) -> usize {
    let mut end = start + 1;
    while end < chars.len() {
        let c = chars[end];
        if is_roman_letter(c) || c.is_ascii_digit() {
            end += 1;
        } else if is_hyphen(c) {
            let after = run_end(chars, end, is_hyphen);
            if after < chars.len() && is_roman_letter(chars[after]) {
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

/// Builds the lattice of `chars[start..end]` (Hanji, each optionally followed
/// by variation selectors), runs Viterbi and appends the best path's tokens
/// and every edge to `analysis`.
fn segment_han_run(
    index: &Index,
    chars: &[char],
    start: usize,
    end: usize,
    analysis: &mut Analysis,
) {
    let unseen_cost = ((index.total_frequency() + 1) as f64).ln();
    let first_edge = analysis.edges.len();

    // The lattice runs over Hanji ("units"); a unit's surface also carries
    // its variation selectors, which dictionary lookup ignores.
    let mut unit_starts: Vec<usize> = (start..end).filter(|&i| is_han(chars[i])).collect();
    let units = unit_starts.len();
    unit_starts.push(end);
    // Lookup key of each edge, for the alternatives of best-path edges.
    let mut keys: Vec<String> = Vec::new();

    for from in 0..units {
        let longest = index.max_chars().min(units - from);
        let mut covered = false;
        let mut key = String::new();
        for to in from + 1..=from + longest {
            key.push(chars[unit_starts[to - 1]]);
            let readings = index.readings(&key);
            if readings.is_empty() {
                continue;
            }
            covered |= to == from + 1;
            let surface: String = chars[unit_starts[from]..unit_starts[to]].iter().collect();
            for reading in readings {
                analysis.edges.push(Edge {
                    start: unit_starts[from],
                    end: unit_starts[to],
                    surface: surface.clone(),
                    tl: Some(reading.tl.clone()),
                    cost: unseen_cost - ((reading.frequency + 1) as f64).ln(),
                    best: false,
                });
                keys.push(key.clone());
            }
        }
        if !covered {
            analysis.edges.push(Edge {
                start: unit_starts[from],
                end: unit_starts[from + 1],
                surface: chars[unit_starts[from]..unit_starts[from + 1]]
                    .iter()
                    .collect(),
                tl: None,
                cost: unseen_cost + UNKNOWN_PENALTY,
                best: false,
            });
            keys.push(String::new());
        }
    }

    // best[u]: lowest cost of a path over the first `u` units, and the edge
    // that ends it. Every unit has a one-unit edge, so every position is
    // reachable. A later edge replaces an earlier one only when strictly
    // cheaper, so on equal cost the edge that starts earliest wins — the
    // longer final word — and among edges with the same span the
    // higher-frequency reading, which is pushed first.
    let unit_of = |offset: usize| unit_starts.partition_point(|&s| s < offset);
    let mut best: Vec<(f64, Option<usize>)> = vec![(f64::INFINITY, None); units + 1];
    best[0].0 = 0.0;
    let mut edges_by_start: Vec<Vec<usize>> = vec![Vec::new(); units];
    for (i, edge) in analysis.edges.iter().enumerate().skip(first_edge) {
        edges_by_start[unit_of(edge.start)].push(i);
    }
    for from in 0..units {
        let base = best[from].0;
        for &i in &edges_by_start[from] {
            let to = unit_of(analysis.edges[i].end);
            let cost = base + analysis.edges[i].cost;
            if cost < best[to].0 {
                best[to] = (cost, Some(i));
            }
        }
    }
    analysis.cost += best[units].0;

    let mut path = Vec::new();
    let mut at = units;
    while at > 0 {
        let i = best[at].1.expect("every unit has a one-unit edge");
        path.push(i);
        at = unit_of(analysis.edges[i].start);
    }
    for &i in path.iter().rev() {
        let key = &keys[i - first_edge];
        let edge = &mut analysis.edges[i];
        edge.best = true;
        let alternatives = match &edge.tl {
            Some(tl) => index
                .readings(key)
                .iter()
                .filter(|r| &r.tl != tl)
                .map(|r| r.tl.clone())
                .collect(),
            None => Vec::new(),
        };
        analysis.tokens.push(Token {
            surface: edge.surface.clone(),
            kind: if edge.tl.is_some() {
                TokenKind::Word
            } else {
                TokenKind::Unknown
            },
            tl: edge.tl.clone(),
            alternatives,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Frequencies copied from taigikeyboard dictionary/output/dictionary.csv
    // (2026-12-12). The `的` row stands in for the rest of the dictionary:
    // it lifts the total to the production total, 13_096_653, which sets
    // the per-word cost ln(total + 1).
    const FIXTURE: &str = "\
的\tê\t12914311
去\tkhì\t38728
我\tguá\t36961
台\ttâi\t31281
學\tha̍k\t18199
食\ttsia̍h\t15378
欲\tbueh\t14669
灣\tuan\t9981
飯\tpn̄g\t3685
校\thāu\t3610
台灣\ttâi-uân\t1379
學校\tha̍k-hāu\t302
食飯\ttsia̍h-pn̄g\t144
重\ttāng\t3234
重\ttiōng\t3114
重\ttîng\t1677
";

    fn index() -> Index {
        Index::from_tsv(FIXTURE).unwrap()
    }

    fn words(analysis: &Analysis) -> Vec<(&str, Option<&str>)> {
        analysis
            .tokens
            .iter()
            .map(|t| (t.surface.as_str(), t.tl.as_deref()))
            .collect()
    }

    #[test]
    fn dictionary_words_beat_their_characters() {
        // trace: T = 13_096_653. 食飯 = ln(T+1) - ln(145) = 11.41;
        // 食 + 飯 = 2 ln(T+1) - ln(15379) - ln(3686) = 6.75 + 8.18 = 14.93.
        // 學校 = 10.67; 學 + 校 = 6.58 + 8.20 = 14.78.
        let analysis = segment(&index(), "我欲去學校食飯");
        assert_eq!(
            words(&analysis),
            [
                ("我", Some("guá")),
                ("欲", Some("bueh")),
                ("去", Some("khì")),
                ("學校", Some("ha̍k-hāu")),
                ("食飯", Some("tsia̍h-pn̄g")),
            ]
        );
    }

    #[test]
    fn polyphone_takes_most_frequent_reading_and_lists_the_rest() {
        let analysis = segment(&index(), "重");
        let token = &analysis.tokens[0];
        assert_eq!(token.tl.as_deref(), Some("tāng"));
        assert_eq!(token.alternatives, ["tiōng", "tîng"]);
    }

    #[test]
    fn roman_words_pass_through_with_hyphens_and_tone_digits() {
        let analysis = segment(&index(), "我tsit-má欲去 khì--ah，tsiah8");
        assert_eq!(
            words(&analysis),
            [
                ("我", Some("guá")),
                ("tsit-má", Some("tsit-má")),
                ("欲", Some("bueh")),
                ("去", Some("khì")),
                (" ", None),
                ("khì--ah", Some("khì--ah")),
                ("，", None),
                ("tsiah8", Some("tsiah8")),
            ]
        );
        assert_eq!(analysis.tokens[1].kind, TokenKind::Roman);
    }

    #[test]
    fn trailing_hyphen_is_not_part_of_the_roman_word() {
        let analysis = segment(&index(), "tsit- 我");
        assert_eq!(analysis.tokens[0].surface, "tsit");
        assert_eq!(analysis.tokens[1].surface, "-");
    }

    #[test]
    fn uncovered_hanji_is_an_unknown_token() {
        let analysis = segment(&index(), "我𪜶");
        assert_eq!(analysis.tokens[1].kind, TokenKind::Unknown);
        assert_eq!(analysis.tokens[1].tl, None);
    }

    #[test]
    fn edges_mark_the_best_path_with_whole_text_offsets() {
        let analysis = segment(&index(), "a台灣");
        let best: Vec<_> = analysis
            .edges
            .iter()
            .filter(|e| e.best)
            .map(|e| (e.start, e.end, e.surface.as_str()))
            .collect();
        assert_eq!(best, [(1, 3, "台灣")]);
        // 台, 台灣, 灣 — every dictionary match is in the lattice.
        assert_eq!(analysis.edges.len(), 3);
    }

    #[test]
    fn variation_selector_stays_on_its_hanji_and_words_match_across_it() {
        let analysis = segment(&index(), "台\u{FE00}灣\u{E0100}");
        assert_eq!(analysis.tokens.len(), 1);
        let token = &analysis.tokens[0];
        assert_eq!(token.surface, "台\u{FE00}灣\u{E0100}");
        assert_eq!(token.tl.as_deref(), Some("tâi-uân"));
        let edge = analysis.edges.iter().find(|e| e.best).unwrap();
        assert_eq!((edge.start, edge.end), (0, 4));
    }

    #[test]
    fn variation_selector_keeps_the_alternatives_lookup() {
        let analysis = segment(&index(), "重\u{FE00}");
        assert_eq!(analysis.tokens[0].alternatives, ["tiōng", "tîng"]);
    }

    #[test]
    fn non_breaking_hyphens_join_roman_syllables() {
        let analysis = segment(&index(), "Tâi\u{2011}oân\u{2010}lâng");
        assert_eq!(analysis.tokens.len(), 1);
        assert_eq!(analysis.tokens[0].kind, TokenKind::Roman);
    }

    #[test]
    fn digits_are_one_number_token() {
        let analysis = segment(&index(), "我2026去１２");
        let kinds: Vec<_> = analysis
            .tokens
            .iter()
            .map(|t| (t.surface.as_str(), t.kind))
            .collect();
        assert_eq!(
            kinds,
            [
                ("我", TokenKind::Word),
                ("2026", TokenKind::Number),
                ("去", TokenKind::Word),
                ("１２", TokenKind::Number),
            ]
        );
    }

    #[test]
    fn stray_combining_mark_is_a_symbol_not_a_roman_word() {
        let analysis = segment(&index(), "\u{0300}我");
        assert_eq!(analysis.tokens[0].kind, TokenKind::Other);
        assert_eq!(analysis.tokens[0].tl, None);
    }

    #[test]
    fn empty_text_has_no_tokens() {
        let analysis = segment(&index(), "");
        assert!(analysis.tokens.is_empty());
        assert_eq!(analysis.cost, 0.0);
    }
}
