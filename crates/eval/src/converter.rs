//! What a run scores: the converter by word costs alone, or with the
//! language model.

use std::error::Error;

use segmenter::{Conversion, Index, LanguageModel, ScriptModel, Search};

use crate::oracle;

pub struct Converter {
    pub index: Index,
    pub scripts: Option<ScriptModel>,
    model: Option<LanguageModel>,
}

impl Converter {
    pub fn new(
        index_tsv: &str,
        scripts: Option<ScriptModel>,
        model: Option<&str>,
    ) -> Result<Converter, Box<dyn Error>> {
        let model = match model {
            Some(path) => Some(LanguageModel::from_bytes(&std::fs::read(path)?)?),
            None => None,
        };
        Ok(Converter {
            index: Index::from_tsv(index_tsv)?,
            scripts,
            model,
        })
    }

    /// Whether `convert` gives the candidates `oracle` counts.
    pub fn ranks_candidates(&self) -> bool {
        self.model.is_none()
    }

    /// The conversion to score, then, by word costs alone, the next cheapest.
    pub fn convert(&self, input: &str) -> Vec<Conversion> {
        let scripts = self.scripts.as_ref();
        match &self.model {
            Some(model) => {
                let settings = Search::default();
                vec![segmenter::search(&self.index, scripts, model, &settings, input).conversion]
            }
            None => segmenter::n_best(&self.index, scripts, input, oracle::CANDIDATES),
        }
    }
}
