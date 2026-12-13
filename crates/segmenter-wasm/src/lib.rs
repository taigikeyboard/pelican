//! Browser bindings: load the TSV index once, then segment text to JSON.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Segmenter {
    index: segmenter::Index,
}

#[wasm_bindgen]
impl Segmenter {
    /// Parses the index TSV that `build-index` wrote.
    #[wasm_bindgen(constructor)]
    pub fn new(index_tsv: &str) -> Result<Segmenter, JsError> {
        Ok(Segmenter {
            index: segmenter::Index::from_tsv(index_tsv)?,
        })
    }

    /// Number of `(hanzi, tl)` words in the index.
    #[wasm_bindgen(js_name = wordCount)]
    pub fn word_count(&self) -> usize {
        self.index.word_count()
    }

    /// `segmenter::Analysis` as JSON: `{ tokens, edges, cost }`.
    pub fn segment(&self, text: &str) -> Result<String, JsError> {
        Ok(serde_json::to_string(&segmenter::segment(
            &self.index,
            text,
        ))?)
    }
}
