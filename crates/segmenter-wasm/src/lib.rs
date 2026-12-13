//! Browser bindings: load the word index and the script counts once, then
//! convert text to JSON.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Converter {
    index: segmenter::Index,
    scripts: segmenter::ScriptModel,
}

/// What `convert` returns: the converted text beside the analysis.
#[derive(serde::Serialize)]
struct Output<'a> {
    text: String,
    #[serde(flatten)]
    analysis: &'a segmenter::Analysis,
}

#[wasm_bindgen]
impl Converter {
    /// Parses the index TSV that `build-index` wrote and the script TSV
    /// that `train-script` wrote.
    #[wasm_bindgen(constructor)]
    pub fn new(index_tsv: &str, script_tsv: &str) -> Result<Converter, JsError> {
        Ok(Converter {
            index: segmenter::Index::from_tsv(index_tsv)?,
            scripts: segmenter::ScriptModel::from_tsv(script_tsv)?,
        })
    }

    /// Number of `(hanzi, tl)` words in the index.
    #[wasm_bindgen(js_name = wordCount)]
    pub fn word_count(&self) -> usize {
        self.index.word_count()
    }

    /// The text in Hàn-Lô lām as `{ text, tokens, edges, cost }` JSON
    /// (`segmenter::Analysis`).
    pub fn convert(&self, text: &str) -> Result<String, JsError> {
        let mut analysis = segmenter::convert(&self.index, text);
        segmenter::choose_scripts(&mut analysis, &self.scripts);
        Ok(serde_json::to_string(&Output {
            text: analysis.text(),
            analysis: &analysis,
        })?)
    }
}
