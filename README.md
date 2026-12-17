# Pelican — 台語羅馬字斷詞、漢羅合用轉換預測

Taigi Han-Lo converter: romanized Taiwanese in, Hàn-Lô lām out.

Type Taiwanese (Taigi) in romanization and get it split into words
and written in Hàn-Lô lām — each word in Hanji or in romanization, the way
published Han-Lo text writes it — entirely in the browser. Input is Tâi-lô or
Pe̍h-ōe-jī, with tone marks, tone digits or no tones, with or without spaces.

**Page**: <https://taigikeyboard.tw/pelican/>

```
guabehkhitsiahpng                     →  我beh去食飯
tsit-ma lang long e ai kong tai-gi    →  tsit-má人lóng ē ài講台語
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
   romanized, at a higher cost.
4. Each word can be written in Hanji or in romanization (its dictionary TL,
   tones restored); the less usual script costs more, by how often published Han-Lo text — 台文通訊BONG報 —
   romanizes its reading, smoothed toward the LKK recommended-romanization
   list for readings that text rarely shows.
5. A small language model of Han-Lo text (`models/hanlo.tslm`, 34.6 M
   parameters, int8) reads the sentence from left to right, and a beam search
   picks the path that costs and model together find likeliest
   (`segmenter::search`). The model only scores words the dictionary gives
   for what was typed.

The page runs the converter in a Web Worker, which fetches the wasm module
(≈320 KB), the gzipped index (≈1.3 MB), the script counts (≈63 KB) and the
model (≈35 MB) from the same origin; there is no server-side code.

## Layout

| Path | What |
|---|---|
| `crates/segmenter` | The converter: romanization parsing, reading index, lattice + Viterbi, script choice, search with the language model |
| `crates/tinylm` | The language model's forward pass (int8, SIMD, no dependencies) |
| `crates/tinylm-wasm` | Bindings to time it in a browser (`make bench`) |
| `data/script.tsv` | Hàn-Lô lām script counts, written by `make script` |
| `models/` | The language model's weights, under their own licence (`models/LICENSE.md`) |
| `crates/segmenter-wasm` | wasm-bindgen bindings for the page |
| `crates/build-index` | `dictionary.csv` → `index.tsv` |
| `crates/train-script` | `make script`: tsbp → `script.tsv` (Hàn-Lô lām counts) and its score |
| `crates/eval` | `make eval`: scores word and script choice on three sets; `tune` tries search settings |
| `crates/lm-data` | `make lm-data`: tsbp, iCorpus and older Han-Lo collections as the language model's training text, and the converter's dev candidates |
| `train/` | PyTorch training and comparison of the language model (`train/README.md`) |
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

`make eval` scores the converter end to end on three sets
(`crates/eval`), all downloaded at run time from pinned commits. iCorpus and
tsbp come from a private repository; without access to it,
`make eval EVAL_SETS=kautian` scores the first set alone:

| Set | Input | Expected | Tests |
|---|---|---|---|
| Kautian | example sentences of the MOE Taiwanese dictionary (教育部臺灣台語常用詞辭典), Kautian's Tâi-lô, from [taigi_typing](https://github.com/luke871016/taigi_typing)'s `exampleSentences.js` at the commit taigikeyboard pins as `corpus/taigi-typing` | Kautian's Hanji | word choice |
| iCorpus | news lines of `icorpus_hanji` (taigi-corpus, a private repository; CC BY 4.0, Han / Tâi-lô edition by 薛丞宏), typed with their word-aligned Tâi-lô — the author's readings (會 `e7` stays `e7`) | the line's Hanji; words the author kept romanized are left out | word choice |
| tsbp | 台文通訊BONG報 Han-Lo articles cut into words as `make script` cuts them; each Hanji word typed with one of its readings, drawn by its frequency share with a fixed seed | the author's Hanji, and each word in the author's script | word and script choice |

Each sentence is typed three ways — **written** (tone marks or digits as
given), **toneless** (tones removed) and **continuous** (tones, spaces and
hyphens removed). Per-sentence results go to
`build/eval/<set>-<dev|holdout>-rows.tsv`; `make compare BASE=<dir> NEW=<dir>`
pairs two runs' rows on sentence exact match and prints fixes, breaks, the
exact McNemar p and breaks ÷ fixes per form (the paired test of BopoMola's
release notes) — the ship gate of a change to the converter.

| Metric | Meaning |
|---|---|
| hanji characters | Han characters right, by edit distance against the expected Hanji (punctuation and romanized words left out on both sides). A variant character (台 / 臺, 囝 / 囡) counts as an error |
| sentences exact | Sentences with expected Hanji whose Han characters all match (tsbp also: Han-Lo — the text shown is the author's, readings of romanized words included, over all sentences) |
| script | tsbp: words written in the author's script, all / romanized by the author / Hanji with one reading; a word is right when every output word overlapping it is in that script |
| word boundaries | Precision / recall / F1 of the positions between words, in letters of the typed text, against the set's word cut (Kautian's word items, iCorpus's spaces, tsbp's dictionary cut) |
| sentence boundaries | Sentences with every boundary right |
| best of N | The ceiling of a re-ranker: share of sentences with an errorless text among the converter's N cheapest, and characters right in the best of them, by sentence length in syllables. tsbp compares the shown text, a Han character or a toned syllable. Not printed for a run with the language model, which gives one answer |

Kautian is split by headword (every example of one headword lands in the
same set; `crates/eval/src/corpus.rs`): **dev** (about 80%) and **holdout**
(about 20%). iCorpus and tsbp are split by article (`crates/corpora`): 70 %
train, 10 % dev, 20 % holdout; tsbp's split is the one `make script` trains
on. Tune on dev only. `make eval EVAL_SET=holdout` is for milestone checks,
and a change chosen by looking at holdout numbers makes holdout one more dev
set.

The score measures agreement with Kautian's Hanji choices, which the
dictionary's frequencies do not always follow (`的` / `个`, `不` / `毋`). The
sentences are CC BY-ND 3.0 TW and are used here for evaluation only: no
model or count is trained on them, and the search's four settings were tuned
on the dev part of all three sets. The page opens with two of
them, quoted unchanged: [3058](https://sutian.moe.edu.tw/und-hani/su/3058) and
[5336](https://sutian.moe.edu.tw/und-hani/su/5336).

The sets do not compare on "sentences exact": tsbp sentences are clauses cut
at every break (4.5 words on average, Kautian 10.3), and tsbp's word cut comes
from the same dictionary, so its boundary F1 is partly circular. iCorpus
words spelled with an ideographic description sequence (`⿰下昏暗`) are left
out of the Hanji score.

Dev scores by word costs alone (v1 dictionary unigram + 4a script counts),
the page's converter before phase 10:

| Set | Input | hanji characters | sentences exact | word-boundary F1 |
|---|---|---|---|---|
| Kautian (6,159 sentences) | written | 87.0% | 20.4% | 90.4% |
| | toneless | 75.6% | 7.2% | 88.0% |
| | continuous | 71.8% | 5.5% | 85.7% |
| iCorpus (6,614 lines) | written | 85.8% | 25.8% | 76.5% |
| | toneless | 70.1% | 7.7% | 73.6% |
| | continuous | 66.9% | 6.8% | 71.6% |
| tsbp (29,310 sentences) | written | 84.3% | 51.0% (Han-Lo 47.6%) | 95.2% |
| | toneless | 69.0% | 31.5% (Han-Lo 28.9%) | 90.8% |
| | continuous | 66.5% | 30.2% (Han-Lo 28.1%) | 88.1% |

tsbp script, written input: all words 88.0%, romanized by the author 79.2%,
Hanji with one reading 96.7%. iCorpus segments more coarsely than the
dictionary (觀察員 one word there), hence its low boundary precision (62.7%,
recall 98.1%); no dev line is shared with a Kautian sentence.

With the language model, as the page converts (`make eval
MODEL=models/hanlo.tslm EVAL_DIR=build/eval-model`):

| Set | Input | hanji characters | sentences exact | word-boundary F1 |
|---|---|---|---|---|
| Kautian | written | 96.5% | 65.2% | 90.8% |
| | toneless | 92.5% | 45.8% | 90.0% |
| | continuous | 90.7% | 42.1% | 89.2% |
| iCorpus | written | 95.9% | 70.4% | 77.4% |
| | toneless | 92.5% | 57.0% | 77.1% |
| | continuous | 91.4% | 55.1% | 76.6% |
| tsbp | written | 95.1% | 80.7% (Han-Lo 73.7%) | 97.5% |
| | toneless | 90.7% | 68.9% (Han-Lo 61.4%) | 96.5% |
| | continuous | 89.7% | 67.5% (Han-Lo 60.3%) | 95.8% |

Kautian and iCorpus are converted to Hanji alone, so tsbp's Han-Lo numbers
are the nearest to what the page shows. Word choice on iCorpus in
Han-Lo mode is lower: 59.0% / 46.0% / 44.1% of sentences. Kautian's sentences and the dev
and holdout articles were left out of the model's training; of 2,000 dev
sentences per set, 11 / 21 / 33 (Kautian / iCorpus / tsbp) still share a
stretch of 8 tokens with it.

### Script choice (Hàn-Lô lām)

`make script` trains the script counts on 台文通訊BONG報 (tsbp) articles and
scores them on EVAL_SET. Each word of an article is neutralized to its
reading, so the input never shows the answer and the label is the script its
author chose. Both scripts are cut into words by the converter's own
dictionary: a romanized stretch is read by the converter (`khì--ah` → 去 +
`ah`), a Hanji run by a Hanji lattice. Hanji does not show which reading was
meant (會 huē / ē), so a Hanji word counts for each of its readings, split by
dictionary frequency — in training and in scoring. Articles are split by id:
70 % train, 10 % dev, 20 % holdout (`crates/corpora`).

The score is the script decision on tsbp's own words, not on converter
output: a word the converter would pick differently is not tested.

Current dev score (200 articles, 132,688 words):

| Rule | accuracy | romanized precision | romanized recall |
|---|---|---|---|
| all Hanji | 71.8% | — | 0.0% |
| LKK list only | 88.3% | 81.4% | 75.7% |
| tsbp counts + LKK prior | 93.1% | 89.5% | 85.8% |

## Data and licences

The code is Apache-2.0 (`LICENSE`).

The language model's weights in `models/` are not: they are adapted from 會意
SJ-SR-10-31M (BopoMola, Nanako0129) and licensed under CC BY-SA 4.0, with the
attribution in [`models/LICENSE.md`](models/LICENSE.md), which the build copies
to `MODEL-LICENSE.md` beside the weights on the deployed page.

The dictionary index is built at deploy time from
[TaigiKeyboard's merged dictionary](https://github.com/taigikeyboard/taigikeyboard/tree/main/dictionary)
and is not stored in this repository. It merges several sources, each under its
own terms (CC BY-ND 3.0 TW, CC BY-NC-SA 3.0 TW, CC BY-SA 4.0, CC BY 4.0, CC0
and others). The build copies taigikeyboard's
[`dictionary/LICENSE`](https://github.com/taigikeyboard/taigikeyboard/blob/main/dictionary/LICENSE),
from the same commit as the data, to `DATA-LICENSE.md` on the
deployed page.

The script counts (`data/script.tsv`) are learned from 台文通訊BONG報
(<https://tsbp.tgb.org.tw>) as collected in
taigikeyboard/taigi-corpus (`data/normalized/tsbp.jsonl`, a private
repository), and the language model from them and the collections named in
`models/LICENSE.md`; counts and weights ship, not the text. The articles belong to their authors and the editors, and are used here
with authorization.
