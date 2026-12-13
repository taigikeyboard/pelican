# 台語漢羅合用轉換器 (Taigi Segmenter)

Type Taiwanese Hokkien (Taigi) in romanization and get it split into words
and written in Hàn-Lô lām — each word in Hanji or in romanization, the way
published Han-Lo text writes it — entirely in the browser. Input is Tâi-lô or
Pe̍h-ōe-jī, with tone marks, tone digits or no tones, with or without spaces.

**Page**: <https://taigikeyboard.tw/taigi-segmenter/>

```
guabehkhitsiahpng                     →  我beh去食飯
tsit-ma lang long e ai kong tai-gi    →  tsit-má人lóng ê ài講台語
Lí ài khì tī tâi-pak kap guá tsò-hué  →  你ài去tī台北kap我做伙
```

This is an experiment: an approach that tests well here is a reference for
the TaigiKeyboard engine. The plan is in [`docs/roadmap.md`](docs/roadmap.md).

## How it works

The approach follows akaza's kana-kanji lattice (statistical, dictionary
driven) and runs client-side in WebAssembly like
[Mecari](https://github.com/google/mecari)'s demo:

1. Each syllable is reduced to its toneless TL spelling and its tone, whatever
   it was typed in (`chiah8`, `tsia̍h` and `tsiah` all give `tsiah`; POJ
   spellings are rewritten to TL). Dictionary readings go through the same
   step, so the index is keyed by toneless syllables.
2. Each romanized run becomes a lattice over its characters: every way to
   read a stretch as known syllables is tried, and every dictionary word whose
   reading matches a chain of them is an edge. Spaces and hyphens only
   separate syllables; continuous input is cut by the lattice.
3. A word's cost is its negative log frequency, plus a penalty per syllable
   whose typed tone disagrees with the word's. A syllable no word covers stays
   romanized, at a higher cost. Viterbi picks the cheapest path.
4. Each chosen word is written in Hanji or in romanization (its dictionary
   TL, tones restored) by how often published Han-Lo text — 台文通訊BONG報 —
   romanizes its reading, smoothed toward the LKK recommended-romanization
   list for readings that text rarely shows.

There is no context model yet: a reading always takes its most frequent word
and its most frequent script. The roadmap adds context next.

The page fetches the wasm module (≈200 KB), the gzipped index (≈1.3 MB) and
the script counts (≈75 KB) from the same origin; there is no server-side
code.

## Layout

| Path | What |
|---|---|
| `crates/segmenter` | The converter: romanization parsing, reading index, lattice + Viterbi, script choice |
| `crates/segmenter-wasm` | wasm-bindgen bindings for the page |
| `crates/build-index` | `dictionary.csv` → `index.tsv` |
| `crates/train-script` | `make script`: tsbp → `script.tsv` (Hàn-Lô lām counts) and its score |
| `crates/eval` | `make eval`: scores word choice against Kautian example sentences |
| `web/` | The page (HTML, CSS, TypeScript) |
| `docs/roadmap.md` | Phases and the references behind them |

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

Try the converter from the command line:

```sh
cargo run -p segmenter --example convert -- build/index.tsv guabehkhitsiahpng
```

## Evaluation

`make eval` scores the word choice against the example sentences of the MOE
Taiwanese Hokkien dictionary (教育部臺灣台語常用詞辭典): 7,787 sentences in Hanji
with Kautian's Tâi-lô, from [taigi_typing](https://github.com/luke871016/taigi_typing)'s
`exampleSentences.js` at the commit taigikeyboard pins as
`corpus/taigi-typing`, downloaded at run time.

Each sentence's Tâi-lô is typed three ways — **written** (as Kautian writes
it), **toneless** (tone marks removed) and **continuous** (tone marks, spaces
and hyphens removed) — and the output is compared with Kautian's Hanji.

| Metric | Meaning |
|---|---|
| hanji characters | Han characters right, by edit distance against Kautian's Hanji (punctuation and romanized words left out on both sides). A variant character (台 / 臺, 囝 / 囡) counts as an error |
| sentences exact | Sentences whose Han characters all match |
| word boundaries | Precision / recall / F1 of the positions between words, in letters of the typed text, against Kautian's word items |
| sentence boundaries | Sentences with every boundary right |

The sentences are split by headword (every example of one headword lands in
the same set; `crates/eval/src/corpus.rs`): **dev** (about 80%) and
**holdout** (about 20%). Tune on dev only. `make eval EVAL_SET=holdout` is for
milestone checks, and a change chosen by looking at holdout numbers makes
holdout one more dev set. Per-sentence results go to
`build/eval/<set>-rows.tsv`.

The score measures agreement with Kautian's Hanji choices, which the
dictionary's frequencies do not always follow (`的` / `个`, `不` / `毋`). The
sentences are CC BY-ND 3.0 TW and are used here for evaluation only: nothing
learned from them is in the deployed page.

Word choice, current dev score (6,159 sentences; v1, dictionary unigram;
scored before the script step):

| Input | hanji characters | sentences exact | word-boundary F1 | sentence boundaries |
|---|---|---|---|---|
| written | 86.9% | 20.1% | 90.4% | 20.4% |
| toneless | 75.4% | 7.0% | 88.0% | 15.2% |
| continuous | 71.6% | 5.3% | 85.7% | 12.4% |


### Script choice (Hàn-Lô lām)

`make script` trains the script counts on 台文通訊BONG報 (tsbp) articles and
scores them on EVAL_SET. Each word of an article is neutralized to its
reading, so the input never shows the answer and the label is the script its
author chose. Both scripts are cut into words by the converter's own
dictionary: a romanized stretch is read by the converter (`khì--ah` → 去 +
`ah`), a Hanji run by a Hanji lattice. Hanji does not show which reading was
meant (會 huē / ē), so a Hanji word counts for each of its readings, split by
dictionary frequency — in training and in scoring. Articles are split by id:
70 % train, 10 % dev, 20 % holdout (`crates/train-script/src/main.rs`).

The score is the script decision on tsbp's own words, not on converter
output: a word the converter would pick differently is not tested.

Current dev score (200 articles, 132,688 words):

| Rule | accuracy | romanized precision | romanized recall |
|---|---|---|---|
| all Hanji | 71.8% | — | 0.0% |
| LKK list only | 87.5% | 80.9% | 73.0% |
| tsbp counts + LKK prior | 91.7% | 89.9% | 79.5% |

## Data and licences

The code is Apache-2.0 (`LICENSE`).

The dictionary index is built at deploy time from
[TaigiKeyboard's merged dictionary](https://github.com/taigikeyboard/taigikeyboard/tree/main/dictionary)
and is not stored in this repository. It merges several sources, each under its
own terms (CC BY-ND 3.0 TW, CC BY-NC-SA 3.0 TW, CC BY-SA 4.0, CC BY 4.0, CC0
and others). The build copies taigikeyboard's
[`dictionary/LICENSE`](https://github.com/taigikeyboard/taigikeyboard/blob/main/dictionary/LICENSE),
from the same commit as the data, to `DATA-LICENSE.md` on the
deployed page.

The script counts are learned at deploy time from 台文通訊BONG報
(<https://tsbp.tgb.org.tw>) as collected in
[taigikeyboard/taigi-corpus](https://github.com/taigikeyboard/taigi-corpus)
(`data/normalized/tsbp.jsonl`); only per-reading counts ship, not the text.
The articles belong to their authors and the editors; the corpus records the
licence as unknown, with reuse to be confirmed with the editors.
