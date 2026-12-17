//! Browser bindings: load the word index, the script counts and the language
//! model once, then convert text to JSON.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Converter {
    index: segmenter::Index,
    scripts: segmenter::ScriptModel,
    model: segmenter::LanguageModel,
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
    /// Parses the index TSV that `build-index` wrote, the script TSV that
    /// `train-script` wrote and the weights `train/export.py` wrote.
    #[wasm_bindgen(constructor)]
    pub fn new(index_tsv: &str, script_tsv: &str, model: &[u8]) -> Result<Converter, JsError> {
        Ok(Converter {
            index: segmenter::Index::from_tsv(index_tsv)?,
            scripts: segmenter::ScriptModel::from_tsv(script_tsv)?,
            model: segmenter::LanguageModel::from_bytes(model)?,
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
        let settings = segmenter::Search::default();
        let scripts = Some(&self.scripts);
        let analysis = segmenter::analyze(&self.index, scripts, &self.model, &settings, text);
        Ok(serde_json::to_string(&Output {
            text: analysis.text(),
            analysis: &analysis,
        })?)
    }
}
