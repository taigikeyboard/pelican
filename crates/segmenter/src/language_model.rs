//! The Han-Lo language model: `tinylm` with the tokens `units` writes.

use std::fmt;

use tinylm::{Model, State, UNK};

use crate::units::Unit;

/// Why a weight file could not be used.
#[derive(Debug)]
pub enum LoadError {
    File(tinylm::Error),
    /// A token the converter needs is not in the file's vocabulary.
    MissingToken(&'static str),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::File(e) => e.fmt(f),
            LoadError::MissingToken(token) => {
                write!(f, "language model file: no {token} in its vocabulary")
            }
        }
    }
}

impl std::error::Error for LoadError {}

pub struct LanguageModel {
    pub(crate) model: Model,
    han_lo: u32,
    hanji: u32,
    pub(crate) boundary: u32,
}

impl LanguageModel {
    /// Reads the file `train/export.py` writes.
    pub fn from_bytes(bytes: &[u8]) -> Result<LanguageModel, LoadError> {
        let model = Model::from_bytes(bytes).map_err(LoadError::File)?;
        let token = |token| model.token(token).ok_or(LoadError::MissingToken(token));
        token("<roman>")?;
        Ok(LanguageModel {
            han_lo: token("<bos>")?,
            hanji: token("<han>")?,
            boundary: token("<sep>")?,
            model,
        })
    }

    /// The token a text starts with: the model learned Han-Lo text and text
    /// in Hanji alone apart (`train/data.py` `SCORED`).
    pub(crate) fn first(&self, han_lo: bool) -> u32 {
        if han_lo { self.han_lo } else { self.hanji }
    }

    pub(crate) fn token(&self, unit: &Unit) -> u32 {
        self.model.token(&unit.to_string()).unwrap_or(UNK)
    }

    /// ln P of finished texts and of each ending there, in Han-Lo or in Hanji
    /// alone. Texts share the work of a common beginning.
    pub fn log_likelihoods(&self, han_lo: bool, texts: &[Vec<Unit>]) -> Vec<f64> {
        let first = self.first(han_lo);
        let start = State::start(first);
        let mut open: Vec<(usize, State, Vec<u32>)> = texts
            .iter()
            .enumerate()
            .map(|(i, units)| {
                let mut tokens: Vec<u32> = units.iter().map(|u| self.token(u)).collect();
                if tokens.last().is_some_and(|&t| t != self.boundary) {
                    tokens.push(self.boundary);
                }
                tokens.reverse();
                (i, start.clone(), tokens)
            })
            .collect();
        let mut sums = vec![0.0; texts.len()];
        loop {
            open.retain(|(.., tokens)| !tokens.is_empty());
            if open.is_empty() {
                return sums;
            }
            let states: Vec<State> = open.iter().map(|(_, state, _)| state.clone()).collect();
            self.model.read(&states);
            for (i, state, tokens) in &mut open {
                let token = tokens
                    .pop()
                    .expect("texts without tokens left were removed");
                sums[*i] += self.model.log_probability(state, token);
                *state = self.model.then(state, token);
            }
            states.iter().for_each(State::forget_next);
        }
    }
}
