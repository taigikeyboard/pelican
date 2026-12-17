//! The reading the word costs and the language model agree on: a
//! left-to-right beam over the whole text's lattice, hypotheses pruned by
//! `word cost − alpha · ln P`.
//!
//! The model never proposes anything: it only scores words the lattice
//! holds, one token at a time. Hypotheses meet at positions of the typed
//! text; a word of several syllables stops at the end of each, so it competes
//! there with what else was typed up to that point. Hypotheses with the same
//! written text share the model's work, however their words are cut.

use std::collections::{HashMap, HashSet};

use tinylm::State;

use crate::units::{self, Unit};
use crate::{
    Analysis, Conversion, Index, LanguageModel, LatticeEdge, ScriptModel, Segment, Written,
    analysis, is_separator, n_best, segments, tokens,
};
use n_best::Step;

/// How `search` weighs the model and how much it tries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Search {
    /// Weight of the model's ln P against the word costs, which are negative
    /// natural logs too.
    pub alpha: f64,
    /// Different texts kept per position: the forward passes one position
    /// may cost.
    pub width: usize,
    /// A hypothesis this much worse than the best at its position is dropped.
    pub score_beam: f64,
    /// A word is tried when the cheapest path through it costs at most this
    /// much more than the cheapest path.
    pub lattice_beam: f64,
}

/// Tuned on dev for the model in `models/` (docs/roadmap.md § 9).
impl Default for Search {
    fn default() -> Self {
        Search {
            alpha: 1.25,
            width: 10,
            score_beam: 9.0,
            lattice_beam: 8.0,
        }
    }
}

/// What `search` found.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    pub conversion: Conversion,
    /// The model's ln P of its text.
    pub log_likelihood: f64,
    /// Tokens run through the model.
    pub forward_tokens: usize,
}

/// One way to write one edge of the lattice, or a passed-through token.
struct Arc {
    /// Where the word before it ended: before the separators typed in front.
    from: usize,
    end: usize,
    cost: f64,
    /// Its tokens, each with the position it is scored at.
    tokens: Vec<(u32, usize)>,
    /// Letters kept as typed; right after others they continue one word.
    as_typed: bool,
    /// Whether separators stand in front of it.
    separated: bool,
    /// The run it belongs to and its place there; `None` when passed through.
    step: Option<(usize, Step)>,
}

struct Hypothesis {
    word_cost: f64,
    log_likelihood: f64,
    /// The text up to the last token scored.
    state: State,
    /// The arc it is on, and how many of its tokens are scored.
    arc: usize,
    scored: usize,
    /// The finished arcs before, as an entry of the trail.
    previous: Option<usize>,
}

/// Converts `text` to the path with the lowest `cost − alpha · ln P` the beam
/// finds. With `scripts` it is read as Han-Lo text, without as Hanji alone.
pub fn search(
    index: &Index,
    scripts: Option<&ScriptModel>,
    model: &LanguageModel,
    settings: &Search,
    text: &str,
) -> Found {
    let chars: Vec<char> = text.chars().collect();
    let chosen = chosen_path(index, scripts, model, settings, &chars);
    let picks = vec![0; chosen.segments.len()];
    Found {
        conversion: Conversion {
            tokens: tokens(&chars, &chosen.segments, &picks, false),
            cost: chosen.cost,
        },
        log_likelihood: chosen.log_likelihood,
        forward_tokens: chosen.forward_tokens,
    }
}

/// `search`'s conversion with every word's other candidates and the lattice
/// it was picked from, as `convert` gives them.
pub fn analyze(
    index: &Index,
    scripts: Option<&ScriptModel>,
    model: &LanguageModel,
    settings: &Search,
    text: &str,
) -> Analysis {
    let chars: Vec<char> = text.chars().collect();
    let chosen = chosen_path(index, scripts, model, settings, &chars);
    analysis(&chars, chosen.segments)
}

struct Chosen {
    /// Each run with the best path as its only one.
    segments: Vec<Segment>,
    cost: f64,
    log_likelihood: f64,
    forward_tokens: usize,
}

fn chosen_path(
    index: &Index,
    scripts: Option<&ScriptModel>,
    model: &LanguageModel,
    settings: &Search,
    chars: &[char],
) -> Chosen {
    let mut segments = segments(index, scripts, chars, |_, _, _| Vec::new());
    let (arcs, costs_to_end) = arcs(chars, &segments, model, settings.lattice_beam);
    let beam = Beam {
        model,
        settings,
        first: model.first(scripts.is_some()),
        arcs: &arcs,
        costs_to_end: &costs_to_end,
    };
    let (path, log_likelihood, forward_tokens) = beam.run(chars.len());

    let mut steps: HashMap<usize, n_best::Path> = HashMap::new();
    let mut cost = 0.0;
    for arc in path {
        cost += arcs[arc].cost;
        if let Some((segment, step)) = arcs[arc].step {
            let path = steps.entry(segment).or_insert(n_best::Path {
                cost: 0.0,
                steps: Vec::new(),
            });
            path.cost += arcs[arc].cost;
            path.steps.push(step);
        }
    }
    for (i, segment) in segments.iter_mut().enumerate() {
        if let Segment::Run { paths, .. } = segment {
            paths.extend(steps.remove(&i));
        }
    }
    Chosen {
        segments,
        cost,
        log_likelihood,
        forward_tokens,
    }
}

/// The arcs worth trying, ordered by `from`, and per position the cost of
/// the cheapest way from there to the end of the text.
fn arcs(
    chars: &[char],
    segments: &[Segment],
    model: &LanguageModel,
    lattice_beam: f64,
) -> (Vec<Arc>, Vec<f64>) {
    // (from, end, cost, segment, edge); a passed-through token is free.
    let mut spans: Vec<(usize, usize, f64, usize, Option<usize>)> = Vec::new();
    let mut position = 0;
    for (i, segment) in segments.iter().enumerate() {
        match segment {
            Segment::Fixed(token) => {
                let end = position + token.surface.chars().count();
                spans.push((position, end, 0.0, i, None));
                position = end;
            }
            Segment::Run { edges, .. } => {
                // Where each word start is reached from: the end before its
                // separators.
                let run_start = position;
                for (n, e) in edges.iter().enumerate() {
                    let separators = chars[run_start..e.edge.start]
                        .iter()
                        .rev()
                        .take_while(|&&c| is_separator(c))
                        .count();
                    let from = e.edge.start - separators;
                    spans.push((from, e.edge.end, e.choices[0].cost, i, Some(n)));
                    position = position.max(e.edge.end);
                }
            }
        }
    }
    spans.sort_by_key(|&(from, ..)| from);

    let mut from_start = vec![f64::INFINITY; chars.len() + 1];
    from_start[0] = 0.0;
    for &(from, end, cost, ..) in &spans {
        from_start[end] = from_start[end].min(from_start[from] + cost);
    }
    let mut to_end = vec![f64::INFINITY; chars.len() + 1];
    to_end[chars.len()] = 0.0;
    for &(from, end, cost, ..) in spans.iter().rev() {
        to_end[from] = to_end[from].min(to_end[end] + cost);
    }
    // The sums along one path round differently from each end.
    let limit = to_end[0] + lattice_beam + 1e-6;

    let mut arcs = Vec::new();
    for &(from, end, _, segment, edge) in &spans {
        let others = from_start[from] + to_end[end];
        match (&segments[segment], edge) {
            (Segment::Run { edges, .. }, Some(edge)) => {
                let e = &edges[edge];
                let line_end = chars[from..e.edge.start].contains(&'\n');
                for (choice, c) in e.choices.iter().enumerate() {
                    if others + c.cost > limit {
                        break;
                    }
                    let mut tokens = Vec::new();
                    if line_end {
                        tokens.push((model.boundary, e.edge.start));
                    }
                    tokens.extend(word_tokens(e, c.written, model));
                    arcs.push(Arc {
                        from,
                        end,
                        cost: c.cost,
                        tokens,
                        as_typed: c.written == Written::AsTyped,
                        separated: from < e.edge.start,
                        step: Some((segment, Step { edge, choice })),
                    });
                }
            }
            (Segment::Fixed(token), _) => {
                let tokens = token_ids(model, |units| units::push_token(units, token));
                arcs.push(Arc {
                    from,
                    end,
                    cost: 0.0,
                    tokens: tokens.into_iter().map(|t| (t, end)).collect(),
                    as_typed: false,
                    separated: false,
                    step: None,
                });
            }
            (Segment::Run { .. }, None) => unreachable!("a run's span has its edge"),
        }
    }
    (arcs, to_end)
}

/// The tokens `push` writes in the middle of a text, where a boundary is one
/// (`units::push_boundary` starts no text with it). `Beam::advance` drops
/// those that turn out to start the text or to follow another.
fn token_ids(model: &LanguageModel, push: impl FnOnce(&mut Vec<Unit>)) -> Vec<u32> {
    let mut units = vec![Unit::Roman];
    push(&mut units);
    units[1..].iter().map(|u| model.token(u)).collect()
}

/// A word's tokens, each scored where its syllable ends and the last where
/// the word does. A word with more characters than syllables (今仔日 `kin`)
/// has several at its end.
fn word_tokens(e: &LatticeEdge, written: Written, model: &LanguageModel) -> Vec<(u32, usize)> {
    let tokens = token_ids(model, |units| match written {
        Written::Hanji(i) => units::push_word(units, &e.words[i].candidate, false),
        Written::Romanized(i) => units::push_word(units, &e.words[i].candidate, true),
        Written::AsTyped => units.push(Unit::Roman),
    });
    let last = tokens.len().saturating_sub(1);
    let position = |i| match e.syllable_ends.get(i) {
        Some(&end) if i < last => end,
        _ => e.edge.end,
    };
    (0..).zip(tokens).map(|(i, t)| (t, position(i))).collect()
}

struct Beam<'a> {
    model: &'a LanguageModel,
    settings: &'a Search,
    first: u32,
    arcs: &'a [Arc],
    costs_to_end: &'a [f64],
}

/// No arc yet: the hypothesis at the text's start.
const START: usize = usize::MAX;

impl Beam<'_> {
    /// The arcs of the best path, its ln P, and the tokens run.
    fn run(&self, length: usize) -> (Vec<usize>, f64, usize) {
        let mut waiting: Vec<Vec<Hypothesis>> = (0..=length).map(|_| Vec::new()).collect();
        waiting[0].push(Hypothesis {
            word_cost: 0.0,
            log_likelihood: 0.0,
            state: State::start(self.first),
            arc: START,
            scored: 0,
            previous: None,
        });
        // Finished arcs, each with the entry before it.
        let mut trail: Vec<(usize, Option<usize>)> = Vec::new();
        let mut forward_tokens = 0;
        for position in 0..length {
            let arrived = std::mem::take(&mut waiting[position]);
            let held = self.select(arrived, position, &mut forward_tokens);
            let first_arc = self.arcs.partition_point(|a| a.from < position);
            for h in &held {
                if !self.is_complete(h) {
                    let (at, h) = self.advance(h);
                    waiting[at].push(h);
                    continue;
                }
                let mut previous = None;
                if h.arc != START {
                    trail.push((h.arc, h.previous));
                    previous = Some(trail.len() - 1);
                }
                let after_letters = h.arc != START && self.arcs[h.arc].as_typed;
                for (arc, a) in (first_arc..).zip(&self.arcs[first_arc..]) {
                    if a.from != position {
                        break;
                    }
                    let continues = a.as_typed && after_letters && !a.separated;
                    let (at, h) = self.advance(&Hypothesis {
                        word_cost: h.word_cost + a.cost,
                        log_likelihood: h.log_likelihood,
                        state: h.state.clone(),
                        arc,
                        scored: if continues { a.tokens.len() } else { 0 },
                        previous,
                    });
                    waiting[at].push(h);
                }
            }
            held.iter().for_each(|h| h.state.forget_next());
        }

        let arrived = std::mem::take(&mut waiting[length]);
        let mut finished = self.select(arrived, length, &mut forward_tokens);
        for h in &mut finished {
            self.score(h, self.model.boundary);
        }
        let best = finished
            .iter()
            .min_by(|a, b| self.rank(a).total_cmp(&self.rank(b)))
            .expect("the cheapest path reaches the end");
        let mut path = Vec::new();
        if best.arc != START {
            path.push(best.arc);
        }
        let mut previous = best.previous;
        while let Some(entry) = previous {
            path.push(trail[entry].0);
            previous = trail[entry].1;
        }
        path.reverse();
        (path, best.log_likelihood, forward_tokens)
    }

    /// Whether every token of its arc is scored.
    fn is_complete(&self, h: &Hypothesis) -> bool {
        h.arc == START || h.scored == self.arcs[h.arc].tokens.len()
    }

    /// Lower is better. A word is paid in full where it starts, so what is
    /// compared is the whole text: the cheapest way to finish it is added.
    fn rank(&self, h: &Hypothesis) -> f64 {
        let end = if h.arc == START {
            0
        } else {
            self.arcs[h.arc].end
        };
        h.word_cost + self.costs_to_end[end] - self.settings.alpha * h.log_likelihood
    }

    /// Scores the next token of the hypothesis's arc, if one is left, and
    /// says where it waits next.
    fn advance(&self, h: &Hypothesis) -> (usize, Hypothesis) {
        let arc = &self.arcs[h.arc];
        let mut next = Hypothesis {
            state: h.state.clone(),
            ..*h
        };
        let Some(&(token, at)) = arc.tokens.get(h.scored) else {
            return (arc.end, next);
        };
        self.score(&mut next, token);
        next.scored += 1;
        (at, next)
    }

    /// Adds `token` to the text; a boundary neither starts a text nor
    /// follows another.
    fn score(&self, h: &mut Hypothesis, token: u32) {
        let boundary = self.model.boundary;
        if token == boundary && [boundary, self.first].contains(&h.state.token()) {
            return;
        }
        h.log_likelihood += self.model.model.log_probability(&h.state, token);
        h.state = self.model.model.then(&h.state, token);
    }

    /// The hypotheses to go on with from `position`, their texts read.
    fn select(
        &self,
        arrived: Vec<Hypothesis>,
        position: usize,
        forward_tokens: &mut usize,
    ) -> Vec<Hypothesis> {
        let mut arrived = arrived;
        loop {
            let held = self.prune(arrived, position);
            let states: Vec<State> = held.kept.iter().map(|h| h.state.clone()).collect();
            *forward_tokens += self.model.model.read(&states);
            let (unscored, scored): (Vec<_>, Vec<_>) = held
                .kept
                .into_iter()
                .partition(|h| self.waits_here(h, position));
            if unscored.is_empty() {
                return scored;
            }
            // Those with a token left at this position rank too well until it
            // is scored; whoever they pushed out stays in the running.
            arrived = scored;
            arrived.extend(held.dropped);
            arrived.extend(unscored.iter().map(|h| self.advance(h).1));
        }
    }

    /// Whether another token of its arc is scored at `position`.
    fn waits_here(&self, h: &Hypothesis, position: usize) -> bool {
        !self.is_complete(h) && self.arcs[h.arc].tokens[h.scored].1 == position
    }

    fn prune(&self, mut arrived: Vec<Hypothesis>, position: usize) -> Pruned {
        arrived.sort_by(|a, b| self.rank(a).total_cmp(&self.rank(b)));
        let best = arrived
            .iter()
            .find(|h| !self.waits_here(h, position))
            .map_or(f64::INFINITY, |h| self.rank(h));
        let limit = best + self.settings.score_beam;
        let mut texts: HashSet<usize> = HashSet::new();
        // One text whose next word may be joined to it the same way: the
        // first has the cheapest words, and the model cannot tell them apart.
        let mut seen: HashSet<(usize, usize, usize, bool)> = HashSet::new();
        let (mut kept, mut dropped) = (Vec::new(), Vec::new());
        for h in arrived {
            if self.rank(&h) > limit {
                break;
            }
            let complete = self.is_complete(&h);
            let (arc, scored) = if complete {
                (START, 0)
            } else {
                (h.arc, h.scored)
            };
            let letters = complete && h.arc != START && self.arcs[h.arc].as_typed;
            if !texts.contains(&h.state.id()) && texts.len() == self.settings.width {
                dropped.push(h);
            } else if seen.insert((h.state.id(), arc, scored, letters)) {
                texts.insert(h.state.id());
                kept.push(h);
            }
        }
        Pruned { kept, dropped }
    }
}

struct Pruned {
    kept: Vec<Hypothesis>,
    /// Within the score beam, past the width.
    dropped: Vec<Hypothesis>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::every_path;
    use crate::{TokenKind, convert};
    use units::from_conversion;

    /// The small random model of `crates/tinylm/tests`: it prefers texts for
    /// no reason, which is what a search is tested with.
    fn model() -> LanguageModel {
        LanguageModel::from_bytes(include_bytes!("../../tinylm/tests/tiny.tslm")).unwrap()
    }

    // Two words for one reading, one text for two words, words with more
    // characters than syllables and with fewer.
    fn index() -> Index {
        Index::from_tsv(
            "我\tguá\t300\n愛\tài\t200\n去\tkhì\t150\n大\tkhì\t100\n啊\tah\t30\n的\tê\t900\n影\tê\t300\n\
             看電影\tkhí\t80\n去啊\tkhì--ah\t40\n台灣\tTâi-uân\t60\n台\ttâi\t50\n灣\tuân\t20\n大\tguá-ài\t90\n",
        )
        .unwrap()
    }

    fn scripts() -> ScriptModel {
        ScriptModel::from_tsv("khi3\t1.9\t0.1\t0\ne5\t900\t10\t0\nah4\t3\t5\t0\n").unwrap()
    }

    const EVERYTHING: Search = Search {
        alpha: 1.0,
        width: usize::MAX,
        score_beam: f64::INFINITY,
        lattice_beam: f64::INFINITY,
    };

    const TEXTS: [&str; 16] = [
        "",
        "gua khi",
        "guaai",
        "khi--ah",
        "khixe",
        "xy khi x",
        "xy-x",
        "khi\nkhi e",
        "gua2 看",
        "看 gua2",
        "gua，， e",
        "，e 20 e。",
        "tai-uan e",
        "khi3khi2",
        "\ne",
        "Xe",
    ];

    /// The lowest `cost − alpha · ln P` over every path of the lattice.
    fn lowest(scripts: Option<&ScriptModel>, model: &LanguageModel, text: &str) -> f64 {
        let chars: Vec<char> = text.chars().collect();
        let segments = segments(&index(), scripts, &chars, |run, start, edges| {
            assert!(edges.iter().all(|e| e.edge.start >= start));
            every_path(run, start, edges)
        });
        let mut picks: Vec<(f64, Vec<usize>)> = vec![(0.0, Vec::new())];
        for segment in &segments {
            let costs: Vec<f64> = match segment {
                Segment::Fixed(_) => vec![0.0],
                Segment::Run { paths, .. } => paths.iter().map(|p| p.cost).collect(),
            };
            picks = picks
                .iter()
                .flat_map(|(cost, path)| {
                    costs
                        .iter()
                        .enumerate()
                        .map(move |(i, c)| (cost + c, [&path[..], &[i]].concat()))
                })
                .collect();
        }
        let written: Vec<Vec<Unit>> = picks
            .iter()
            .map(|(cost, picks)| {
                from_conversion(&Conversion {
                    tokens: tokens(&chars, &segments, picks, false),
                    cost: *cost,
                })
            })
            .collect();
        picks
            .iter()
            .zip(model.log_likelihoods(scripts.is_some(), &written))
            .map(|((cost, _), ln_p)| cost - EVERYTHING.alpha * ln_p)
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn an_unlimited_search_finds_the_best_of_every_path() {
        let (model, scripts) = (model(), scripts());
        for text in TEXTS {
            for scripts in [None, Some(&scripts)] {
                let found = search(&index(), scripts, &model, &EVERYTHING, text);
                let rank = found.conversion.cost - found.log_likelihood;
                let lowest = lowest(scripts, &model, text);
                assert!((rank - lowest).abs() < 1e-6, "{text:?} {rank} {lowest}");
            }
        }
    }

    #[test]
    fn the_reported_likelihood_is_the_texts() {
        let (model, scripts) = (model(), scripts());
        let narrow = Search {
            width: 2,
            score_beam: 5.0,
            lattice_beam: 8.0,
            ..EVERYTHING
        };
        // Past the model's context of 8 tokens too.
        let long = "gua khi--ah e tai-uan e， khi e gua ai";
        for text in TEXTS.into_iter().chain([long]) {
            let found = search(&index(), Some(&scripts), &model, &narrow, text);
            let units = from_conversion(&found.conversion);
            let ln_p = model.log_likelihoods(true, &[units])[0];
            assert!((found.log_likelihood - ln_p).abs() < 1e-6, "{text:?}");
            let typed: String = found
                .conversion
                .tokens
                .iter()
                .map(|t| t.surface.as_str())
                .collect();
            assert_eq!(typed, text);
        }
    }

    #[test]
    fn without_the_model_it_is_the_converters_choice() {
        let (model, scripts) = (model(), scripts());
        let costs_only = Search {
            alpha: 0.0,
            width: 1,
            score_beam: 0.0,
            lattice_beam: 0.0,
        };
        for text in TEXTS {
            let found = search(&index(), Some(&scripts), &model, &costs_only, text);
            let converted = convert(&index(), Some(&scripts), text);
            assert!(
                (found.conversion.cost - converted.cost).abs() < 1e-9,
                "{text:?}"
            );
        }
    }

    #[test]
    fn the_analysis_is_of_the_searched_path() {
        let (index, model, scripts) = (index(), model(), scripts());
        // The model alone decides: words that are not the cheapest win.
        let settings = Search {
            alpha: 100.0,
            ..EVERYTHING
        };
        let mut dearer = 0;
        for text in TEXTS {
            let found = search(&index, Some(&scripts), &model, &settings, text);
            let analysis = analyze(&index, Some(&scripts), &model, &settings, text);
            assert_eq!(analysis.text(), found.conversion.text(), "{text:?}");
            assert!((analysis.cost - found.conversion.cost).abs() < 1e-9);

            let lattice = convert(&index, Some(&scripts), text);
            assert_eq!(analysis.edges.len(), lattice.edges.len());
            let on_path = analysis.edges.iter().filter(|e| e.best && e.word.is_some());
            let words = analysis.tokens.iter().filter(|t| t.kind == TokenKind::Word);
            let mut path: Vec<&crate::Edge> = on_path.collect();
            path.sort_by_key(|e| e.start);
            let words: Vec<_> = words.map(|t| t.candidates.first()).collect();
            assert_eq!(
                path.iter().map(|e| e.word.as_ref()).collect::<Vec<_>>(),
                words,
                "{text:?}"
            );
            for (edge, cheapest) in analysis.edges.iter().zip(&lattice.edges) {
                assert!(edge.cost >= cheapest.cost);
                assert!(edge.best || edge.word == cheapest.word);
                dearer += usize::from(edge.cost > cheapest.cost);
            }
        }
        assert!(dearer > 0, "no text tests a word that is not the cheapest");
    }

    #[test]
    fn a_position_costs_at_most_the_width() {
        let model = model();
        let narrow = Search {
            width: 3,
            ..EVERYTHING
        };
        // trace: no word of `gua ai` has more tokens than syllables, so no
        // position scores twice: 6 letters end a hypothesis at most, plus
        // the start, 1 + 5 × 3 before the end and 3 there.
        let found = search(&index(), None, &model, &narrow, "gua ai");
        assert!(
            found.forward_tokens <= 1 + 6 * 3,
            "{}",
            found.forward_tokens
        );
    }
}
