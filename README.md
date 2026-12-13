# Taigi Segmenter

Segments Taiwanese Hokkien (Taigi) Han-Lo text into words and gives each word
its Tâi-lô reading, entirely in the browser.

**Page**: <https://taigikeyboard.tw/taigi-segmenter/>

```
紅嬰仔哭甲一身軀汗。  →  紅嬰仔/âng-inn-á 哭/khàu 甲/kàu 一/tsi̍t 身軀/sin-khu 汗/kuānn 。
```

## How it works

The approach follows [Mecari](https://github.com/google/mecari)'s lattice
analyzer and its client-side WebAssembly demo, reduced to what a dictionary
alone supports:

1. Text is split into runs by character class. Romanized words (TL or POJ,
   with tone marks, tone digits and hyphens) pass through as written.
2. Each Hanji run becomes a lattice: one edge per `(hanzi, tl)` dictionary word
   that matches at a position, plus a penalized single-character edge where
   no word does.
3. Viterbi picks the path with the lowest total cost. A word's cost is its
   negative log frequency, so segmentation and the reading of a polyphone
   (`重` tāng / tiōng / tîng) are chosen together.

There is no trained model yet: no context features, so a polyphone always
takes its most frequent reading for that word. Mecari's structured-perceptron
scoring is the natural next step once annotated text is available.

The page fetches the wasm module (≈60 KB) and the gzipped index (≈1.2 MB) from
the same origin; there is no server-side code.

## Layout

| Path | What |
|---|---|
| `crates/segmenter` | The segmenter: index, character classes, lattice + Viterbi |
| `crates/segmenter-wasm` | wasm-bindgen bindings for the page |
| `crates/build-index` | `dictionary.csv` → `index.tsv` |
| `crates/eval` | `make eval`: scores against Kautian example sentences |
| `web/` | The page (HTML, CSS, TypeScript) |

## Building

Tools: Rust (pinned by `rust-toolchain.toml`, with the `wasm32-unknown-unknown`
target), `wasm-bindgen` CLI and Node (pinned by `mise.toml`; `mise install`).

```sh
make build   # dist/ — downloads taigikeyboard's dictionary.csv
make serve   # http://localhost:8000
make test    # cargo test
make lint    # rustfmt, clippy, tsc
```

Every `make build` downloads `dictionary.csv` and `dictionary/LICENSE` from
one commit of taigikeyboard `main` (`scripts/fetch-dictionary.sh`).
`make build DICT_CSV=../taigikeyboard/dictionary/output/dictionary.csv` uses a
local checkout instead.

Try the segmenter from the command line:

```sh
cargo run -p segmenter --example segment -- build/index.tsv 我欲去食飯
```

## Evaluation

`make eval` scores the segmenter against the example sentences of the MOE
Taiwanese Hokkien dictionary (教育部臺灣台語常用詞辭典): 7,787 sentences in Hanji
with Kautian's Tâi-lô, from [taigi_typing](https://github.com/luke871016/taigi_typing)'s
`exampleSentences.js` at the commit taigikeyboard pins as
`corpus/taigi-typing`, downloaded at run time. Kautian writes one word
per space-separated item with its syllables hyphenated, so each sentence gives
both the word boundaries and the reading of every syllable.

| Metric | Meaning |
|---|---|
| aligned | Sentences where both sides have the same number of syllables; only these are scored |
| syllable readings | Syllables read as Kautian reads them |
| sentence readings | Sentences with every syllable right |
| word boundaries | Precision / recall / F1 of word ends against Kautian's word items. Every word end counts, including the sentence's last and the ones punctuation forces, which both sides always share — so it reads higher than a word-span F1 |
| sentence boundaries | Sentences with every word end right |

The sentences are split by headword (every example of one headword lands in
the same set; `crates/eval/src/corpus.rs`): **dev** (about 80%) and
**holdout** (about 20%). Tune on dev only. `make eval EVAL_SET=holdout` is for
milestone checks, and a change chosen by looking at holdout numbers makes
holdout one more dev set. Per-sentence results go to
`build/eval/<set>-rows.tsv`.

Kautian's spelling follows the dictionary's own choices (for example `ē`,
`bē`, `tsò`, `lóng`), so the score measures agreement with Kautian, not with
every accent. The sentences are CC BY-ND 3.0 TW and are used here for
evaluation only: nothing learned from them is in the deployed page.

Current dev score (v1, dictionary unigram):

| aligned | syllable readings | sentence readings | word-boundary F1 | sentence boundaries |
|---|---|---|---|---|
| 96.9% | 88.1% | 19.8% | 92.4% | 23.9% |

## Data and licences

The code is Apache-2.0 (`LICENSE`).

The dictionary index is built at deploy time from
[TaigiKeyboard's merged dictionary](https://github.com/taigikeyboard/taigikeyboard/tree/main/dictionary)
and is not stored in this repository. It merges several sources, each under its
own terms (CC BY-ND 3.0 TW, CC BY-NC-SA 3.0 TW, CC BY-SA 4.0, CC BY 4.0, CC0
and others). The build copies taigikeyboard's
[`dictionary/LICENSE`](https://github.com/taigikeyboard/taigikeyboard/blob/main/dictionary/LICENSE),
from the same commit as the data, to `DATA-LICENSE.md` on the deployed page,
and the page footer links it.
