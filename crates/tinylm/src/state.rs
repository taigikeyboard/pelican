//! Reading one token at a time: a `State` is the text read so far, and what
//! the model expects next.
//!
//! States form a tree: a state's children continue its text, so texts that
//! share a beginning share the work. Text past the model's context starts
//! over with its last token as the only context (one token of overlap,
//! `train/rerank.py` `log_likelihoods`); earlier keys and values are freed
//! with the last state that needs them.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::rc::{Rc, Weak};

use crate::{Model, log_sum_exp};

/// A text read by one [`Model`]; cloning shares it.
#[derive(Clone)]
pub struct State(Rc<Node>);

struct Node {
    token: u32,
    /// Tokens before this one in its piece of the text.
    position: usize,
    /// The state before, in the same piece.
    parent: Option<State>,
    children: RefCell<HashMap<u32, Weak<Node>>>,
    read: OnceCell<Read>,
    next: RefCell<Option<Next>>,
}

/// What the forward pass leaves of a token.
struct Read {
    /// Per layer, a row of keys and one of values.
    kv: Vec<f32>,
    /// After the final LayerNorm.
    hidden: Vec<f32>,
}

/// The distribution of the next token.
struct Next {
    logits: Vec<f32>,
    log_sum: f64,
}

impl fmt::Debug for State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "State({} at {})", self.0.token, self.0.position)
    }
}

impl State {
    /// The text of one token, the sequence's first.
    pub fn start(token: u32) -> State {
        State::new(token, 0, None)
    }

    fn new(token: u32, position: usize, parent: Option<State>) -> State {
        State(Rc::new(Node {
            token,
            position,
            parent,
            children: RefCell::default(),
            read: OnceCell::new(),
            next: RefCell::default(),
        }))
    }

    /// The last token read.
    pub fn token(&self) -> u32 {
        self.0.token
    }

    /// Two states held at once with one id are one text. One text has one id,
    /// except after a context starts over: a state there does not hold the one
    /// before, so the same text reached again later can get another.
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    /// Whether [`Model::read`] has run on it.
    pub fn is_read(&self) -> bool {
        self.0.read.get().is_some()
    }

    /// Frees the next-token distribution (4 bytes per vocabulary entry);
    /// [`Model::log_probability`] computes it again when asked.
    pub fn forget_next(&self) {
        self.0.next.take();
    }
}

impl Model {
    /// The text of `state` and one more token.
    pub fn then(&self, state: &State, token: u32) -> State {
        let mut children = state.0.children.borrow_mut();
        if let Some(child) = children.get(&token).and_then(Weak::upgrade) {
            return State(child);
        }
        let position = (state.0.position + 1) % self.ctx;
        let parent = (position > 0).then(|| state.clone());
        let child = State::new(token, position, parent);
        children.insert(token, Rc::downgrade(&child.0));
        child
    }

    /// Runs the forward pass on the last token of every state not read yet,
    /// in one batch, and returns how many there were. The states they
    /// continue must have been read.
    pub fn read(&self, states: &[State]) -> usize {
        let mut unread: Vec<&State> = states.iter().filter(|s| !s.is_read()).collect();
        unread.sort_by_key(|s| s.id());
        unread.dedup_by_key(|s| s.id());
        if unread.is_empty() {
            return 0;
        }
        let d = self.d;
        let mut x = vec![0f32; unread.len() * d];
        for (state, row) in unread.iter().zip(x.chunks_exact_mut(d)) {
            self.embed(state.token(), state.0.position, row);
        }
        // Keys and values of the tokens before, the first one first.
        let before: Vec<Vec<&[f32]>> = unread
            .iter()
            .map(|state| {
                let mut rows = Vec::with_capacity(state.0.position);
                let mut at = &state.0.parent;
                while let Some(State(node)) = at {
                    let read = node.read.get().expect("the state before was not read");
                    rows.push(&read.kv[..]);
                    at = &node.parent;
                }
                rows.reverse();
                rows
            })
            .collect();
        let mut kv: Vec<Vec<f32>> = unread
            .iter()
            .map(|_| Vec::with_capacity(2 * d * self.n_layer))
            .collect();
        let hidden = self.run_layers(x, |layer, qkv, out| {
            let at = 2 * d * layer;
            for (i, qkv) in qkv.chunks_exact(3 * d).enumerate() {
                let rows = &before[i];
                let key = |j: usize| rows.get(j).map_or(&qkv[d..2 * d], |r| &r[at..at + d]);
                let value = |j: usize| {
                    rows.get(j)
                        .map_or(&qkv[2 * d..], |r| &r[at + d..at + 2 * d])
                };
                let out = &mut out[i * d..(i + 1) * d];
                self.attend_row(&qkv[..d], rows.len() + 1, key, value, out);
                kv[i].extend_from_slice(&qkv[d..]);
            }
        });
        let logits = self.logits(&hidden);
        let rows = hidden
            .chunks_exact(d)
            .zip(logits.chunks_exact(self.vocab_size));
        for ((state, kv), (hidden, logits)) in unread.iter().zip(kv).zip(rows) {
            let hidden = hidden.to_vec();
            let _ = state.0.read.set(Read { kv, hidden });
            state.0.next.replace(Some(Next::new(logits.to_vec())));
        }
        unread.len()
    }

    /// ln P(`token` | the text of `state`), which must have been read.
    pub fn log_probability(&self, state: &State, token: u32) -> f64 {
        let mut next = state.0.next.borrow_mut();
        let next = next.get_or_insert_with(|| {
            let read = state.0.read.get().expect("the state was not read");
            Next::new(self.logits(&read.hidden))
        });
        next.logits[token as usize] as f64 - next.log_sum
    }
}

impl Next {
    fn new(logits: Vec<f32>) -> Next {
        Next {
            log_sum: log_sum_exp(&logits),
            logits,
        }
    }
}
