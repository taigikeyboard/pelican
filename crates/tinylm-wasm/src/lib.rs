//! Browser bindings for the phase 6 spike: load 會意, score candidates,
//! and run timed synthetic batches (`web/bench/`).

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Lm {
    model: tinylm::Model,
}

#[wasm_bindgen]
impl Lm {
    /// Parses an int8 SJTL file.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<Lm, JsError> {
        Ok(Lm {
            model: tinylm::Model::from_bytes(bytes)?,
        })
    }

    /// log10 P of each newline-separated candidate after `context`.
    pub fn ll(&self, context: &str, cands: &str) -> Result<Vec<f64>, JsError> {
        let ctx = self.model.encode(context);
        let enc: Vec<Vec<u32>> = cands.split('\n').map(|c| self.model.encode(c)).collect();
        let refs: Vec<&[u32]> = enc.iter().map(|c| &c[..]).collect();
        Ok(self.model.ll(&ctx, &refs)?)
    }

    /// Scores `n` candidates of `cand_len` tokens after a shared context of
    /// `context_len` tokens (plus [BOS]); token ids are pseudo-random from
    /// `seed`. Returns the summed LL so the work cannot be optimized away.
    pub fn synthetic(
        &self,
        context_len: usize,
        n: usize,
        cand_len: usize,
        seed: u32,
    ) -> Result<f64, JsError> {
        Ok(synthetic(&self.model, context_len, n, cand_len, seed)?)
    }
}

/// See [`Lm::synthetic`]; shared with the native benchmark.
pub fn synthetic(
    model: &tinylm::Model,
    context_len: usize,
    n: usize,
    cand_len: usize,
    seed: u32,
) -> Result<f64, tinylm::Error> {
    let mut state = seed.wrapping_mul(2_654_435_761).max(1);
    let v = model.vocab_size as u32 - 4;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        3 + state % v
    };
    let ctx: Vec<u32> = (0..context_len).map(|_| next()).collect();
    let cands: Vec<Vec<u32>> = (0..n)
        .map(|_| (0..cand_len).map(|_| next()).collect())
        .collect();
    let refs: Vec<&[u32]> = cands.iter().map(|c| &c[..]).collect();
    Ok(model.ll(&ctx, &refs)?.iter().sum())
}
