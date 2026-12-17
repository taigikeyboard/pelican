# Training the Han-Lo language model

Roadmap phase 8 (`docs/roadmap.md`). Needs [uv](https://docs.astral.sh/uv/) and 16 GB of memory; an Apple M4 takes about 5 minutes per
epoch at full size. The text is in a private repository (`make lm-data` fetches it with an authenticated `gh`).

```sh
make huiyi lm-data                                                 # the base model, the text, the dev candidates
uv run --project train python train/train.py full --base huiyi     # build/lm/runs/full/{model.pt,log.json}
uv run --project train python train/train.py tuned --base full --sources tsbp icorpus --lr 5e-5   # a second stage on newer text
uv run --project train python train/rerank.py full                 # build/lm/runs/full/rerank.json
uv run --project train python train/export.py wide-tuned models/hanlo.tslm crates/tinylm/tests/parity-hanlo.json   # the int8 file for Rust
make train-check                                                   # tests and lint
```

| File | What |
|---|---|
| `sjtl.py` | Reads 會意 (SJTL int8, SHA-256 pinned) |
| `model.py` | The decoder in PyTorch; LoRA; the int8 round trip |
| `data.py` | Vocabulary extension, the new tokens' first embeddings, sequences and batches |
| `train.py` | One run: AdamW, warm-up and cosine, early stopping on dev loss |
| `rerank.py` | Runs compared on the converter's dev candidates |
| `tslm.py` | The int8 weight file `crates/tinylm` reads (TSLM), and its rounding |
| `export.py` | Writes a run as a TSLM file, with the log-likelihoods the Rust forward pass must reproduce |

Tokens: one per Han character, one per toned syllable of the dictionary, `<roman>` for letters no dictionary word covers, `<sep>` for a
stretch of punctuation, digits or a line end (`crates/segmenter/src/units.rs` writes them, for training text and converter output alike). A
sequence starts with `<bos>` when the text is Han-Lo (tsbp), with `<han>` when it is Hanji only (iCorpus), and
with a token of its own for each older collection (`data.py` `PROSE`, `crates/corpora/src/prose.rs`).

Weights trained from 會意 are a derivative of it: CC BY-SA 4.0 with its attribution, not the code's Apache-2.0. `build/` is not
committed.
