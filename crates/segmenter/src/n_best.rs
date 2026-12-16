//! The cheapest readings of one romanized run, as distinct texts.
//!
//! Forward k-best search over the run's lattice, after akaza's k-best paths
//! over word nodes (`libakaza/src/graph/graph_resolver.rs`): every position
//! keeps its cheapest hypotheses, each made of an edge, one way of writing
//! it, and a hypothesis where the edge starts.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use crate::{LatticeEdge, Written, is_separator, roman_joint};

/// One edge of a path and which of its `choices` writes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Step {
    pub edge: usize,
    pub choice: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Path {
    pub cost: f64,
    pub steps: Vec<Step>,
}

/// A text known by its FNV-1a hash: hypotheses are only compared, and whole
/// texts would take memory quadratic in the run's length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TextHash(u64);

impl TextHash {
    const EMPTY: TextHash = TextHash(0xcbf2_9ce4_8422_2325);

    fn then(self, text: &str) -> TextHash {
        TextHash(text.bytes().fold(self.0, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        }))
    }
}

struct Hypothesis {
    cost: f64,
    /// The run's converted text up to here.
    text: TextHash,
    /// The last step, and its predecessor's rank; `None` at the run's start.
    last: Option<(Step, usize)>,
    written: Option<Written>,
}

/// An unexpanded hypothesis: `step` after the predecessor ranked `previous`.
struct Pending {
    cost: f64,
    step: Step,
    previous: usize,
}

impl Pending {
    /// Cheapest first; equal costs keep lattice order, so the result is the
    /// same on every run.
    fn rank(&self, other: &Self) -> Ordering {
        self.cost
            .total_cmp(&other.cost)
            .then(self.step.edge.cmp(&other.step.edge))
            .then(self.step.choice.cmp(&other.step.choice))
            .then(self.previous.cmp(&other.previous))
    }
}

// `BinaryHeap` pops the greatest, so the order is reversed.
impl Ord for Pending {
    fn cmp(&self, other: &Self) -> Ordering {
        other.rank(self)
    }
}
impl PartialOrd for Pending {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Pending {}

/// The `n` cheapest paths through `run` whose texts differ, cheapest first.
/// Edge offsets count from `run_start`.
pub(crate) fn n_best(run: &[char], run_start: usize, edges: &[LatticeEdge], n: usize) -> Vec<Path> {
    let mut ending: Vec<Vec<usize>> = vec![Vec::new(); run.len() + 1];
    for (i, e) in edges.iter().enumerate() {
        ending[e.edge.end - run_start].push(i);
    }
    let mut best: Vec<Vec<Hypothesis>> = (0..=run.len()).map(|_| Vec::new()).collect();
    best[0].push(Hypothesis {
        cost: 0.0,
        text: TextHash::EMPTY,
        last: None,
        written: None,
    });
    for end in 1..=run.len() {
        best[end] = hypotheses(
            run,
            run_start,
            edges,
            &ending[end],
            &best,
            n,
            end == run.len(),
        );
    }

    (0..best[run.len()].len())
        .map(|rank| {
            let cost = best[run.len()][rank].cost;
            let mut steps = Vec::new();
            let (mut position, mut rank) = (run.len(), rank);
            while let Some((step, previous)) = best[position][rank].last {
                steps.push(step);
                position = word_end_before(run, edges[step.edge].edge.start - run_start);
                rank = previous;
            }
            steps.reverse();
            Path { cost, steps }
        })
        .collect()
}

/// Where the path stood before an edge starting at `start`: past the
/// separators typed in front of it.
fn word_end_before(run: &[char], start: usize) -> usize {
    start
        - run[..start]
            .iter()
            .rev()
            .take_while(|&&c| is_separator(c))
            .count()
}

/// The cheapest hypotheses over the edges `ending` at one position, until
/// `n` texts are held.
///
/// Two hypotheses with one text are one candidate, but their ends may join
/// the next word differently (a kept `gua` takes a letter directly, a word
/// romanized `gua` takes a space), so before the run's end both stay.
fn hypotheses(
    run: &[char],
    run_start: usize,
    edges: &[LatticeEdge],
    ending: &[usize],
    best: &[Vec<Hypothesis>],
    n: usize,
    at_run_end: bool,
) -> Vec<Hypothesis> {
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<Pending>, step: Step, previous: usize| {
        let e = &edges[step.edge];
        let before = word_end_before(run, e.edge.start - run_start);
        if let (Some(choice), Some(p)) = (e.choices.get(step.choice), best[before].get(previous)) {
            heap.push(Pending {
                cost: p.cost + choice.cost,
                step,
                previous,
            });
        }
    };
    for &edge in ending {
        push(&mut heap, Step { edge, choice: 0 }, 0);
    }

    let mut held: Vec<Hypothesis> = Vec::new();
    let mut texts: HashSet<TextHash> = HashSet::new();
    while texts.len() < n
        && let Some(Pending {
            cost,
            step,
            previous,
        }) = heap.pop()
    {
        // Every (choice, predecessor) pair is reached once: along the first
        // predecessor over the choices, then over the predecessors.
        push(&mut heap, step, previous + 1);
        if previous == 0 {
            let next = Step {
                choice: step.choice + 1,
                ..step
            };
            push(&mut heap, next, 0);
        }

        let e = &edges[step.edge];
        let start = e.edge.start - run_start;
        let before = word_end_before(run, start);
        let p = &best[before][previous];
        let written = e.choices[step.choice].written;
        let mut text = p.text;
        if written.is_roman_text() && p.written.is_some_and(Written::is_roman_text) {
            let one_token = before == start
                && written == Written::AsTyped
                && p.written == Some(Written::AsTyped);
            if !one_token {
                text = text.then(&roman_joint(run[before..start].iter().copied()));
            }
        }
        text = text.then(e.text(written));

        let seen = if at_run_end {
            texts.contains(&text)
        } else {
            held.iter().any(|h| {
                h.text == text
                    && h.written.map(|w| std::mem::discriminant(&w))
                        == Some(std::mem::discriminant(&written))
            })
        };
        if !seen {
            texts.insert(text);
            held.push(Hypothesis {
                cost,
                text,
                last: Some((step, previous)),
                written: Some(written),
            });
        }
    }
    held
}
