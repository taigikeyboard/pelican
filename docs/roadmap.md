# Roadmap: romanization → words → Hàn-Lô lām

The page changes direction: the reader types romanization only (TL or POJ;
tone marks, tone digits or no tones; spaces or none, e.g. `guabehkhitsiahpng`),
and the converter segments it into words and writes each word in Hanji or,
from phase 4, in Hàn-Lô lām — each word in the script published Han-Lo text
uses for it. The Han-Lo → Tâi-lô mode is removed (USER 2026-12-13: keep
romanization → Hanji only).

This repository is an experiment: an approach that tests well here is a
reference for the TaigiKeyboard engine, which keeps its own implementation
(USER 2026-12-13).

## Phases

| # | Phase | Status |
|---|---|---|
| 0 | Roadmap (this file) | Merged |
| 1 | Evaluation harness, Han-Lo → TL (PR #1; replaced by phase 2) | Merged |
| 2 | Evaluation for romanization → Hanji: Kautian Tâi-lô in (toned and toneless), Kautian Hanji expected | Done |
| 3 | Converter v1: input normalization (TL / POJ, marks / digits / none), syllabification of spaceless input, reading-keyed word lattice, unigram Viterbi; page switched to the new direction | Done |
| 4 | Hàn-Lô lām: per-word script choice trained on tsbp — 4a script prior (`4d290dd`); 4b context table superseded by phases 5–10. 4a stays as the script cost inside the lattice | 4a Done |
| 5 | End-to-end evaluation: iCorpus split with exact readings (word choice) and tsbp with share-sampled readings (word + script); paired fixes / breaks test | Done |
| 6 | Spike: stock 會意 forward pass in Rust → wasm (SIMD128), timed in desktop and phone browsers; sets the time budget, go / no-go for phases 7–10 | Done: fits on desktop, phases 7–10 go |
| 7 | Word-level lattice: nodes are (span, hanzi, tl, script); k-best over them, candidates deduplicated by output text; oracle rate by sentence length | Done: ranking is the limit, not candidate recall |
| 8 | Neural re-ranker training: 會意 continued on Taigi Han-Lo text, vocabulary extended with toned romanized syllables; full fine-tune vs LoRA vs a from-scratch small model | Done: full fine-tune on all collections, then on tsbp and iCorpus (`wide-tuned`), goes to phase 9 |
| 9 | Rust inference in `segmenter` (int8), parity with PyTorch on the int8 export, fusion tuned on dev, ship gate on dev then holdout | Done: gate passed on dev and holdout; `models/hanlo.tslm` |
| 10 | Page: model loaded with the dictionary, Web Worker, CC BY-SA attribution | Done |
| — | `(hanzi, tl)` word bigram (iCorpus) and character n-gram rescoring — the previous phases 5–6; phase 7 found ranking to be the limit; re-decided after the phase 9 beam, which ranks with context itself | Re-decide |

Every phase reports the Phase 2 dev numbers before and after; holdout only at
milestones.

## Phase notes

### 2. Evaluation for romanization → Hanji

- Input: each Kautian sentence's Tâi-lô, in three forms — as written, tone
  marks removed, and tone marks and spaces removed (continuous typing).
- Expected: the sentence's Hanji. Metrics: Han character accuracy by edit
  distance, sentence exact match, word-boundary P / R / F1 in letter offsets
  against Kautian's word items (`crates/eval/src/score.rs`).
- Same dev / holdout split as phase 1 (by headword). Kautian sentences stay
  evaluation-only (CC BY-ND; USER 2026-12-13).
- Hanji variants (台 / 臺) count as errors; a variant-aware score is a later
  option.

### 3. Converter v1

Shape follows akaza's lattice: every dictionary reading that matches at a
position becomes a node, unigram cost, Viterbi
(`references/akaza/libakaza/src/graph/segmenter.rs:61-110`,
`graph/graph_resolver.rs:121-200`, cost `libakaza/src/cost.rs:2-16`).

- Input normalization (`crates/segmenter/src/romanization.rs`): lowercase,
  NFD, tone from a mark or a final digit 1–9 (a mark and a digit together are
  rejected, like two marks), POJ spellings mapped to TL (`chh`→`tsh`,
  `ch`→`ts`, `o͘`→`oo`, `ⁿ`→`nn`, `oa`→`ua`, `oe`→`ue`, `ou`→`oo`, final
  `ek`→`ik` and `eng`→`ing`). The neutral-tone digit `0` is not accepted yet.
- Syllabification: the inventory is every syllable of the index's readings;
  every span that parses as an inventory syllable is a lattice candidate, and
  Viterbi — not a greedy cut — decides. Spaces and hyphens only separate
  syllables.
- Index: keyed by toneless syllable sequence. A syllable typed without a tone
  matches any tone; in a run that writes a tone anywhere, an unmarked syllable
  is tone 1 or 4, as in a dictionary reading.
- Cost: `-ln((freq+1)/(total+1))` plus 6.0 per syllable whose typed tone
  differs from the word's (mozc's key-correction penalty,
  `references/mozc/src/converter/key_corrector.cc:510-518`); dev plateaus
  from 6 up. A known syllable no word covers stays romanized (25.0), an
  unparsable letter too (35.0).
- `build-index` orders equal frequencies standard Hanji first (`is_variant`
  last): +5.5 points written. Discounting variant frequencies further gave
  under 1.1 points and was not kept.
- Known limit: accepting POJ makes spaceless TL readable across syllable
  boundaries (`khoan` = kho+an also reads 款 khuán).

Dev results (6,159 sentences), Han characters / sentences exact /
word-boundary F1:

| Input | v1 |
|---|---|
| written | 86.9% / 20.1% / 90.4% |
| toneless | 75.4% / 7.0% / 88.0% |
| continuous | 71.6% / 5.3% / 85.7% |

Top remaining errors: context (的 / 會 ê, 一 / 這 tsit, 是 / 時) for phase 4;
orthography the dictionary frequencies disagree with Kautian on (不 / 毋,
的 / 个, 着 / 著, 囝 / 囡).

### 4. Hàn-Lô lām: per-word script choice

The output becomes Hàn-Lô lām (USER 2026-12-13: focus on Hàn-Lô lām; output
Hàn-Lô lām only): each word is written in Hanji or in romanization, as
published Han-Lo text writes it. A romanized word shows the dictionary TL
with tone marks (toneless `ai` → `ài`).

Evidence (TaigiKeyboard `docs/reports/2026-12-07-hanlo-usage-tsbp.md`): the
300 most frequent romanized words cover 80 % of romanized tokens (function
words, particles: `ê`, `tī`, `kap`, `mā`, `koh`); a middle band (`ài` / 愛,
`ē` / 會) follows the neighbouring words — 95.3 % per-word default → 97.3 %
with previous and next token on eleven such words. The earlier
`taigi-hanlo-converter` model only learned to spot Latin script (every Hanji
labelled HAN); the correct setup neutralizes the script of the input and keeps
the written script as the label.

- Data: 台文通訊BONG報 (tsbp) from taigikeyboard/taigi-corpus
  `data/normalized/tsbp.jsonl` (2,265 articles, 2012–2026), fetched by
  `make script` at a pinned commit. Use authorized (USER 2026-12-13). Split by article: 70 % train, 10 % dev, 20 %
  holdout.
- Neutralization (`crates/train-script`): both scripts are cut by the
  converter's dictionary — a romanized stretch through `convert` (so
  `khì--ah` counts as 去 + `ah`, as typing it would), a Hanji run through the
  old Hanji lattice (unigram, `d38a591`). All-capitals words (`BONG`), URLs
  and text no word covers are breaks. Every word becomes `(reading key,
  script)`; a romanized `ê` and a Hanji 的 / 个 read `ê` count for the same
  key. Hanji hides the reading (會 huē / ē), so a Hanji word's count is
  split over its readings by dictionary frequency; giving it all to the most
  frequent reading made secondary readings (ē, tsiânn, leh) look always
  romanized.
- 4a. Script prior: P(romanized | reading) from tsbp counts, smoothed toward
  the LKK recommended-romanization list (dictionary column `lkk`) for readings
  tsbp rarely shows (prior 0.9 LKK / 0.05 other, weight 2; dev flat across
  0.5–8). The converter picks words as now, then writes each chosen word in
  its likelier script — segmentation is untouched, as in the report's
  twin-within-span design. Dev: all Hanji 71.8 %, LKK only 87.5 %, tsbp
  91.7 % (romanized P 89.9 % / R 79.5 %).
- Known limit: the key is the reading alone, so homophones share a decision
  (鞋 ê would follow 的 ê). Harmless while the unigram converter always picks
  a reading's top word; phase 5 (bigram) can pick 鞋, and then the key needs
  the Hanji too.
- 4b (context table) is superseded: the phase 8–9 language model reads the
  whole sentence (USER 2026-12-13).
- Evaluation: (1) script accuracy on tsbp dev words, with romanized
  precision / recall, against all-Hanji and LKK-only baselines; (2) the
  Kautian Hanji score stays, computed on the chosen words before the script
  step, so word choice and script choice are measured apart.

### Neural direction (phases 5–10)

USER 2026-12-13: a neural network for both word choice and script choice,
trained with an LLM and with methods for small datasets; inference written in
Rust inside the existing wasm; training in local PyTorch with the weights
committed; base model 會意 SJ-SR-10-31M; the model replaces the 4a decision
only if it wins on dev (confirmed on holdout), never both side by side.

Design (one model for both decisions): the lattice proposes, the language
model disposes. The lattice's nodes become words in a script — (span, hanzi,
tl, script), costed as word cost − ln P(script | reading) from 4a — so its
k-best paths already carry word and script alternatives (的 / 个 / 會, `ê` /
的). A character language model scores each candidate chunk, and the score
is fused with the lattice cost. The model never generates text, so it cannot
invent a word or drop a syllable, and it needs no reading–text pairs: the
lattice guarantees the reading. It trains on plain Han-Lo text — the
small-data route. Pre-implementation review 2026-12-13 (findings H1–H4,
M1–M6, L1–L5) is folded in below.

Small-data methods, and why:

- Data: tsbp train split ≈ 1 M words of Han-Lo text, plus iCorpus Hanji
  (64,110 lines, CC BY 4.0). 會意 was trained from scratch on 1.18 × 10⁹
  tokens (BopoMola `docs/releases/sj-sr-10-31m.md`); our text is three orders
  of magnitude smaller. ainuKey's word LSTM overfit a 1.09 M-token corpus by
  epoch ≈ 7 yet beat its n-gram (`references/ainuKey/tools/neural/README.md:36`).
- Transfer: 會意 already reads Traditional Chinese. Its 10,374 characters
  cover 99.28 % of tsbp's 1,472,962 Han characters (111 types missing, led by
  个 8,801, 囥 585, 攑 400; measured 2026-12-13).
- Re-rank only: discriminating among candidates needs less data than
  generating (BopoMola re-ranks the top 8, `docs/spec/models.md:342`).
- Parameter-efficient tuning: LoRA on attention / MLP against full
  fine-tuning. Embeddings are tied, so new token rows train in full in both.
- Vocabulary extension with informed initialization: one token per toned
  romanized syllable (the form the page shows; it keeps ē apart from ê; one
  syllable ≈ one Hanji, so log-likelihoods compare across scripts). Its
  embedding starts as the frequency-weighted mean of the Hanji embeddings with
  that exact toned reading, toneless readings only when none exist; the 111
  missing Taigi characters start the same way. No reference in `references/`
  covers this initialization. Letters as tokens (3–5× longer sequences) and
  one `[SEP]` per romanized word (loses which word) are rejected.
- Early stopping on dev; training sequences tokenized exactly as the
  converter reads text (romanized words through `convert`, as
  `crates/corpora/src/tsbp.rs` does). Kautian stays evaluation-only
  (CC BY-ND) and measures out-of-domain transfer.

#### 5. End-to-end evaluation

- Word choice: iCorpus split into train / dev / holdout by line hash; its
  Tâi-lô is exact, so the input carries the readings the author meant (會 ē
  stays ē). Checked for sentences shared with Kautian.
- Word + script: tsbp dev articles, each Hanji word's reading drawn from its
  frequency share with a fixed seed (the most frequent reading would hide
  exactly the errors the model should fix). Script accuracy reported on
  romanized words and on Hanji words with one reading separately.
- Three input forms (written, toneless, continuous). Metrics: character
  accuracy over Hanji and romanized words, sentence exact match; ship
  comparisons paired — fixes, breaks, exact McNemar p, breaks ÷ fixes (as in
  BopoMola's release notes). Kautian is scored on the chosen words' hanzi,
  not on `text()`.

Results 2026-12-13 (`segmenter-eval kautian | icorpus | tsbp | compare`,
`make eval`, `make compare`; numbers in the README § Evaluation):

- iCorpus is split by article, not by line (`crates/corpora`, 70 / 10 / 20):
  a news article repeats its headline in the body, so a line split would put
  copies on both sides. 17 misaligned lines (Hanji and TL word counts differ)
  are left out; no dev line equals a Kautian sentence.
- Gold and output words are aligned by letter offsets of the typed reading,
  so Hanji (word choice: each token's first candidate, whatever its script)
  and script (every token overlapping a gold word in the author's script, so
  segmentation alone is no script error) are scored apart. Stretches of
  words the author kept romanized carry no Hanji and are left out of the
  Hanji score, as are iCorpus words spelled with an ideographic description
  sequence (`⿰下昏暗`, 52 dev lines). Character accuracy over romanized
  words (the spec above) is not measured: the script rate stands in.
- Kautian is still scored on `text()`, which equals the chosen words' hanzi
  while no script choice runs on it.
- Sentence exact on Hanji counts only sentences with gold Hanji (tsbp: 3,422
  of 29,310 are all romanized). tsbp sentences are clauses cut at every
  break (4.5 words on average, against 10.3 for Kautian), so "sentences
  exact" does not compare across sets.
- tsbp word boundaries are partly circular: the gold cut comes from the same
  index (Hanji lattice; `convert` for romanized stretches).
- tsbp reuses `make script`'s article split and word cutting (moved to
  `crates/corpora`; `script.tsv` byte-identical after the move), so dev never
  trained the script counts. Sentences are the word runs between breaks.
- `compare` pairs rows by form and id on sentence exact match (Hanji for
  Kautian / iCorpus, Han-Lo for tsbp); a run against itself gives 0 / 0.
- `compare` refuses pairs whose typed input differs (tsbp ids and drawn
  readings follow the index), so a gate compares runs of one index.
- Dev baseline (written / toneless / continuous), Hanji characters: Kautian
  86.9 / 75.4 / 71.6 %, iCorpus 85.3 / 69.4 / 66.2 %, tsbp 83.9 / 68.4 /
  65.8 %; tsbp Han-Lo sentences exact 45.4 / 29.5 / 28.7 %, script on all
  words 87.2 / 84.2 / 83.2 %, on words the author romanized 74.8 / 65.1 /
  61.8 %. Top tsbp error: 的 for 个 (ê, 742).
- Found on the way: 台員 and 台灣 share `tâi-uân` with equal frequency (1,379)
  in the index, and the tie went to 台員 (員→灣 558 in tsbp, 188 in
  iCorpus). Khiin gives every Hanji spelling of a reading that reading's
  count, and `build-index` broke what its tie chain left by code point.

Tie fix 2026-12-13:

- `build-index` breaks a frequency tie, after variant / Kautian main /
  accent regions, by the number of the nine source dictionaries that list
  the word (台灣 3, 台員 Khiin only). 1,499 of 109,853 toneless keys change
  their first word (親像, 應該, 一點, 國民黨). Left as is: 甲 / 鴿 / 洽 share
  `kap` 4,927 while 佮 has 2,668, so the conjunction stays wrong either
  way (now 鴿).
- A romanized tsbp word takes the reading its author spelled when the
  dictionary has it (`sionn` = sionn1) instead of the converter's first;
  tsbp readings are drawn in key order. Both make the typed tsbp input
  independent of index order (2 of 29,310 sentences still move: toneless
  `liang-liang`, tied, no exact reading). `compare` leaves such pairs out
  and refuses only above 1 % (a different dictionary or corpus).
- Script dev (`make script`) 91.7 → 93.1 %, romanized recall 79.5 → 85.8 %:
  the author's reading makes train and dev keys agree; the tie fix does
  not move it.
- Paired, same corpus code, tie fix only (written / toneless /
  continuous): Kautian fixes 19 / 17 / 14, breaks 2 / 2 / 0; iCorpus 70 /
  37 / 32 against 8 / 5 / 4; tsbp Han-Lo 324 / 216 / 202 against 14 / 35 /
  31; every p < 1e-3, breaks ÷ fixes ≤ 0.17.

#### 6. Spike: inference cost in the browser

- ≈ 65 MFLOP per token → ≈ 4 GFLOP per 64-token candidate; BopoMola needs
  139 ms p95 for 8 × 64 natively on an M1 (`docs/releases/sj-sr-10-31m.md`).
  The page converts the whole text on the main thread after each debounce
  (`web/src/main.ts`), built with `opt-level = "s"`.
- Load the stock `tinylm.sjtl` in a Rust forward pass compiled to wasm with
  SIMD128, check its log-likelihoods against BopoMola's numpy reference
  (`references/BopoMola/tools/lib/tinylm.py:97-131`), time N × 64 tokens in a
  desktop and a phone browser, with shared prefixes reused (KV cache).
- Output: a time budget per sentence, the N it allows, Web Worker and
  per-sentence cache design. Phases 7–10 go ahead only if it fits.

Results 2026-12-13 (`crates/tinylm`, `crates/tinylm-wasm`, page
`/bench/`):

- Forward pass: int8 weights kept in memory (31 MB), repacked into
  16-column panels; the per-row scale is folded into the activations, so the
  inner loop widens int8 → f32 and multiplies; explicit wasm SIMD128 / NEON
  (the vectorizer left the generic loop scalar: 3.7× slower). The shared
  context runs once, its keys and values are reused by every candidate, and
  all candidates go through each matrix in one batch.
- Parity with BopoMola's numpy reference (float64, `scripts/
  tinylm_reference.py`, 29 candidates in `crates/tinylm/tests/parity.json`):
  max |ΔLL| 8.2 × 10⁻⁶ native, 5.6 × 10⁻⁶ in wasm (log10), against
  BopoMola's 10⁻⁴ tolerance.
- Speed is linear in tokens run (1 + context + N × (tokens − 1)): ≈ 630–650
  forward tokens/s in wasm on an Apple
  Silicon desktop (Chrome 156; same as native NEON), ≈ 600 in Safari's
  JavaScriptCore (iOS simulator on the same Mac, so engine only, not phone
  CPU). Model fetch + parse ≈ 70–90 ms from localhost.

  | Context + N × tokens | Chrome desktop | Safari (sim) min |
  |---|---|---|
  | 0 + 8 × 20 | 247 ms | 255 ms |
  | 0 + 8 × 63 | 788 ms | 930 ms |
  | 0 + 16 × 63 | 1,589 ms | 1,795 ms |
  | 31 + 8 × 32 | 444 ms | 604 ms |
  | 47 + 16 × 16 | 462 ms | 495 ms |

- Kautian dev sentences: median 15 Han characters, p90 28, p99 57; a chunk of
  ≤ 64 tokens covers p99.
- Phone: not a gate. USER 2026-12-13: the page is mainly for desktop; phones
  keep working, only slower (the `/bench/` page measures any device).
- Budget (desktop): a typical sentence, 8 candidates × 20 tokens, ≈ 0.25 s;
  a full 64-token chunk with 8 candidates ≈ 0.8 s; both in a Web Worker after
  the input debounce, so typing never waits. It fits: phases 7–10 go ahead,
  N = 8 per chunk as the starting point, tuned in phase 9.
- Headroom not taken in the spike: separate multiply and add (wasm SIMD128
  has no fused multiply-add; relaxed SIMD has one, browser support not
  checked); an int16 dot-product kernel (≈ 2–4× fewer instructions per weight, but it
  quantizes activations and so loosens parity); a candidate trie so k-best
  paths that share a prefix score it once.

#### 7. Word-level lattice and candidates

- Today each edge keeps only its cheapest word (`crates/segmenter/src/lib.rs`
  `edge`, `best_path`); k-best over it would vary only the split. Nodes become
  (span, hanzi, tl, script) as in akaza, whose nodes are words
  (`references/akaza/libakaza/src/graph/graph_resolver.rs:121-200`).
- Candidates are deduplicated by output text (romanized 的 and 个 both print
  `ê`). Long input is cut into chunks of ≤ 64 tokens with a 1-token overlap
  (BopoMola `docs/training.md` §7.2) and re-ranked per chunk, or decoded
  left to right with a beam the LM scores incrementally — chosen by the
  phase 6 numbers.
- Report the oracle (is the reference among the top N) for N ∈ {1, 4, 8,
  16} by sentence-length bucket, and the best-in-N character accuracy.

Results 2026-12-16 (`crates/segmenter/src/n_best.rs`, `crates/eval/src/
oracle.rs`, printed by `make eval`):

- One decoder: `convert` is the cheapest path with its lattice, `n_best` the
  `n` cheapest with different texts. They replace the Viterbi and the
  separate script step; on 126,252 dev inputs, with and without scripts, the
  1-best analysis is identical to the old one (0.27 ms per sentence natively,
  0.15 ms before).
- Script cost: −ln(P / max(P, 1 − P)), not −ln P as planned above: the
  likelier script is free, so adding scripts never changes the cheapest
  words or split.
- Two hypotheses with one text but different ends (a kept `gua`, a word
  romanized `gua`) both stay until the run ends, because the next letter
  joins them differently.
- Oracle, dev, exact sentences / characters. Kautian and iCorpus run without
  scripts and compare Hanji; tsbp runs with scripts and compares what is
  shown, a Han character or a toned syllable (`ê` for `ē` is an error, which
  "sentences exact" lets pass):

  | Set | Input | 1 | 8 | 16 | 64 |
  |---|---|---|---|---|---|
  | Kautian | written | 20.4 / 87.0 | 28.7 / 88.9 | 33.3 / 89.8 | 44.9 / 91.7 |
  | | toneless | 7.2 / 75.6 | 11.1 / 78.3 | 13.5 / 79.7 | 19.7 / 82.4 |
  | | continuous | 5.5 / 71.8 | 9.0 / 74.8 | 11.1 / 76.2 | 16.7 / 79.3 |
  | iCorpus | written | 25.8 / 85.8 | 43.0 / 90.7 | 49.7 / 92.2 | 61.8 / 94.7 |
  | | toneless | 7.7 / 70.1 | 15.2 / 76.9 | 19.2 / 79.4 | 27.3 / 83.9 |
  | | continuous | 6.8 / 66.9 | 13.5 / 73.9 | 17.2 / 76.5 | 24.5 / 81.3 |
  | tsbp | written | 47.6 / 82.7 | 68.2 / 90.0 | 72.8 / 91.7 | 80.6 / 94.2 |
  | | toneless | 28.9 / 68.5 | 47.3 / 78.3 | 52.9 / 81.2 | 61.3 / 85.6 |
  | | continuous | 28.1 / 66.0 | 45.7 / 75.9 | 51.2 / 79.0 | 59.5 / 83.8 |

- By length, tsbp written, exact in the top 8: 79.6 % up to 8 syllables,
  40.5 % for 9–16, 18.8 % for 17–32, 1.3 % above.
- Candidate recall is not the limit: the expected Hanji is spelled by some
  path of the lattice in 100 % of Kautian and tsbp sentences and 97–98 % of
  iCorpus lines (one-off check, any tone, all-Hanji sentences only). Kautian
  words are in the dictionary and tsbp is cut by it, so iCorpus is the
  independent number.
- Splitting at punctuation and taking the top 8 of each clause helps but does
  not close the gap: Kautian 37.8 % written, 15.3 % toneless (one-off check,
  5,870 sentences).
- Consequence for phase 9: re-ranking the top 8 of a whole sentence caps
  toneless input near 11–15 % exact (Kautian, iCorpus) however good the model
  is. The model has to score inside the search: a left-to-right beam over
  this lattice, pruned by the fused score.

#### 8. Training

- `train/` (Python, PyTorch, pinned with `uv`): load 會意 int8
  (`tinylm.sjtl`, release `sj-sr-10-31m` of Nanako0129/shanjie, SHA-256
  `ee109fb2…70d4`), dequantize, rebuild the architecture after
  `references/BopoMola/tools/lib/tinylm.py:97-131` (pre-LN decoder, 8 layers,
  width 512, 8 heads, context 64, tied embeddings).
- Training text: tsbp train split and iCorpus train split; sequences
  `[BOS]` + Han-Lo text, romanized words as toned syllable tokens, romanized
  text no dictionary word covers as one extra token.
- Runs: (a) full fine-tune, (b) LoRA, (c) from-scratch small model (a few M
  parameters) as the control. Fixed seeds; each run records data hashes, dev
  perplexity, and dev conversion accuracy through the phase 9 fusion.
- Licence: weights derived from 會意 ship under CC BY-SA 4.0 with its full
  attribution (Wikipedia contributors, Tatoeba contributors, the OPUS
  OpenSubtitles citation, from its release notes); code stays Apache-2.0, as
  BopoMola splits them. Use of tsbp (USER 2026-12-13) and of the other
  taigi-corpus collections (USER 2026-12-17) is authorized; a model
  trained for many epochs can still memorize passages, so early stopping
  on dev stays.

Results 2026-12-17, first round: tsbp and iCorpus only (`crates/corpora/src/lm.rs`, `crates/lm-data`,
`crates/eval/src/candidates.rs`, `train/`; how to run: `train/README.md`):

- Text: tsbp train 1,374 articles / 1.50 M tokens, iCorpus train 1,795 /
  0.53 M; dev 200 / 212 k and 260 / 79 k. Vocabulary 18,289, of which 7,911
  are new. 216 train articles are left out because at least a fifth of their
  long clauses (8 tokens or more) also stand in dev or holdout; 0.8 % of the
  distinct long dev clauses remain in train.
- Seed 1, AdamW, 4,096 tokens per step, on an Apple M4 with 16 GB. Dev loss
  in nats per token (perplexity), lowest of each run:

  | Run | Trained parameters | Both | tsbp | iCorpus | Minutes |
  |---|---|---|---|---|---|
  | `full-1e-4`: full fine-tune | 34.6 M | 3.62 (37) | 3.61 | 3.66 | 51 |
  | `full-3e-4`: same, higher rate | 34.6 M | 3.65 (38) | 3.62 | 3.71 | 33 |
  | `lora16`: LoRA rank 16 | 5.2 M | 3.99 (54) | 3.94 | 4.10 | 51 |
  | `scratch-4x256`: 4 layers, width 256 | 7.9 M | 4.02 (56) | 3.96 | 4.19 | 16 |
  | `scratch-4x256-30`: same, up to 30 epochs | 7.9 M | 3.97 (53) | 3.91 | 4.16 | 39 |
  | `full-1e-4-tsbp`: full, tsbp only | 34.6 M | — | 3.60 | 5.15 | 38 |

- Conversion, dev, exact sentences: the converter's 64 cheapest candidates
  ranked by `cost − α·LL`, weights through int8, 2,000 sentences per set
  (tsbp compares the shown text, script included):

  | Set | Input | Converter | `full-1e-4`, top 8 | `full-1e-4`, top 64 | `scratch-4x256-30`, top 64 |
  |---|---|---|---|---|---|
  | Kautian | written | 20.9 | 26.4 | 37.8 | 35.6 |
  | | toneless | 8.3 | 10.7 | 16.1 | 15.2 |
  | | continuous | 6.2 | 8.0 | 13.5 | 12.6 |
  | iCorpus | written | 25.9 | 41.8 | 57.2 | 54.0 |
  | | toneless | 8.1 | 15.2 | 25.6 | 23.1 |
  | | continuous | 7.2 | 13.8 | 23.3 | 21.1 |
  | tsbp | written | 47.8 | 59.9 | 67.4 | 67.3 |
  | | toneless | 30.2 | 40.0 | 47.2 | 47.4 |
  | | continuous | 29.1 | 38.6 | 45.4 | 45.8 |

- Best of this round: `full-1e-4`, α ≈ 1 (flat from 0.7 to 2). `full-3e-4` does not
  differ from it in any set (paired p ≥ 0.11).
- The small model is close. On tsbp it is level; on Kautian and iCorpus it
  loses (top 64, every form p < 0.04). Three times the epochs barely helped,
  so this size is at its limit on this text. At under a quarter of the
  parameters it is the fallback if the phase 9 beam does not fit the time
  budget. Sizes in between were not tried.
- LoRA loses even to the small model in conversion (mean over sets and forms
  33.4 % against 36.4 %, 500 sentences per set, top 64).
- iCorpus stays in training: without it the mean falls from 37.9 % to 31.5 %
  (same 500), Kautian hardly gains, and tsbp does not improve.
- Limits: one seed; α was tuned on the sentences tested, so the p-values
  describe and are no ship evidence; holdout was not scored.

Results 2026-12-17, second round: older collections added
(`crates/corpora/src/prose.rs`):

- Text: seven more taigi-corpus collections, 11.85 M tokens, 13.88 M with
  tsbp and iCorpus: `ungian_guliau_supin` 6.18 M, `khinhoan_pojbh` 2.15 M,
  `kipsupin_2009` 1.65 M, `nmtl_dadwt` 0.79 M, `taigi_bible_nt` 0.71 M,
  `tgb_tongsin` 0.36 M, `kok4hau7` 0.01 M. Vocabulary 18,296. Dev and the
  first round's training text are unchanged.
- Cleaning: private-use and composed characters mapped to Unicode, older
  nasal and tone spellings to TL; lines with any other such character are
  dropped. Left out: lines with a clause of 8 tokens or more that the
  training text, dev or holdout of tsbp and iCorpus already has, articles
  made mostly of such lines, and articles mostly in romanization.
- Not used: Kautian's example sentences (CC BY-ND, and the out-of-domain
  test), and `sinpak_900leku`, which repeats them (295 long clauses shared).
- Each collection starts with a token of its own, so its spelling habits stay
  apart from tsbp's. A second stage then tunes on tsbp and iCorpus alone.
- Dev loss on tsbp and iCorpus, and exact sentences with the top 64, same
  2,000 sentences per set as above:

  | Run | Both | Minutes | Kautian written / toneless / continuous | iCorpus | tsbp | Mean |
  |---|---|---|---|---|---|---|
  | `full-1e-4` (first round) | 3.62 | 51 | 37.8 / 16.1 / 13.5 | 57.2 / 25.6 / 23.3 | 67.4 / 47.2 / 45.4 | 37.06 |
  | `wide`: 會意 on all text, 3 epochs | 3.70 | 98 | 37.1 / 16.7 / 14.2 | 55.1 / 24.7 / 22.4 | 66.7 / 46.6 / 45.0 | 36.51 |
  | `wide-tuned`: then tsbp and iCorpus | 3.58 | +26 | 39.1 / 17.6 / 14.8 | 56.4 / 25.2 / 22.9 | 68.0 / 47.9 / 46.1 | 37.56 |
  | `wide-4x256`: 7.9 M from scratch, all text | 3.98 | 61 | 36.5 / 16.9 / 14.1 | 53.0 / 22.2 / 20.1 | 67.0 / 47.0 / 45.5 | 35.79 |
  | `wide-4x256-tuned`: then tsbp and iCorpus | 3.85 | +13 | 38.7 / 16.8 / 14.1 | 54.8 / 23.6 / 21.5 | 67.2 / 47.5 / 46.0 | 36.68 |

- Picked: `wide-tuned`, α ≈ 1. The gain over `full-1e-4` is small, +0.5
  points on the mean: Kautian improves in every form (p ≤ 0.01), tsbp leans
  up without being clear (p 0.06 to 0.19), iCorpus written drops 0.9
  (p 0.03).
- Not from seeing test sentences: 35 of the 2,000 Kautian sentences, 16 of
  tsbp and 2 of iCorpus have a clause of 5 tokens or more that only the new
  collections hold. Without them the mean still gains 0.5 (36.82 to 37.30)
  and Kautian's p stays at or below 0.011; the same holds down to 3 tokens.
- The second stage is needed: `wide` alone is below `full-1e-4`.
- The small model gains more (35.76 to 36.68) and is now level with
  `full-1e-4` on Kautian and tsbp, still behind on iCorpus (p < 0.001). The
  fallback for phase 9 is `wide-4x256-tuned`.
- Limits: as in the first round. The first round's text was not given a
  second stage, so more text and the lower second rate are not told apart.

Changes to the plan above:

- iCorpus sequences start with a new `<han>` token, tsbp's with `[BOS]`, so
  Hanji-only news does not teach the model to write every word in Hanji.
  Kautian and iCorpus are scored with `<han>`.
- Punctuation, digits and line ends are one `<sep>` token. Hyphens are
  dropped, in training text and converter output alike.
- Runs are compared by re-ranking finished candidates, since the phase 9
  search does not exist yet. These numbers are the baseline it has to beat.
- No int8 file is exported; phase 9 defines it together with its reader.

#### 9. Rust inference, fusion, ship gate

- Forward pass in `segmenter` from phase 6, int8 rows with a float32 scale
  per row as SJTL stores them.
- Parity against PyTorch on the same dequantized int8 export, max |ΔLL| ≤
  1e-4 (BopoMola's tolerance); dev tuning and the ship gate use that int8
  file, never the fp32 checkpoint.
- Search: a left-to-right beam over the phase 7 lattice, hypotheses pruned by
  the fused score, instead of re-ranking a finished top 8 (phase 7 results);
  one forward step scores every next token of a hypothesis. The re-ranker is
  the baseline it has to beat within the phase 6 time budget.
- Text over 64 tokens (Kautian 0.55 %, tsbp 0.08 % of dev) is cut into chunks
  here, with a 1-token overlap.
- The ship gate for tsbp compares the shown text (reading included), not the
  looser "sentences exact".
- Fusion in one log base: `s'(c) = −cost(c) + α·LL(c)`; re-rank only when the
  top two are within τ, switch only when the winner leads by δ
  (`references/BopoMola/docs/training.md:142`); α, τ, δ tuned on dev.
- Ship gate: on phase 5 dev, net fixes > 0, McNemar p < 0.05, breaks ÷ fixes
  ≤ 0.65 (BopoMola's rule), and the Kautian dev character accuracy within
  0.5 points of 4a; then one holdout run.

Results (beam over the lattice with `wide-tuned` int8, `Search::default()`:
α 1.25, width 10, score beam 9, lattice beam 8):

- Text shown right on all of dev, the page's converter → with the model. Every
  cell passes the gate with p ≈ 0:

| Set | Form | Before | After | Fixes | Breaks | Breaks ÷ fixes |
|---|---|---|---|---|---|---|
| Kautian | written | 20.4 % | 65.2 % | 2,983 | 222 | 0.07 |
| | toneless | 7.2 % | 45.8 % | 2,467 | 94 | 0.04 |
| | continuous | 5.5 % | 42.1 % | 2,323 | 70 | 0.03 |
| iCorpus | written | 25.8 % | 70.4 % | 3,110 | 161 | 0.05 |
| | toneless | 7.7 % | 57.0 % | 3,297 | 33 | 0.01 |
| | continuous | 6.8 % | 55.1 % | 3,221 | 27 | 0.01 |
| tsbp | written | 47.6 % | 73.7 % | 8,453 | 815 | 0.10 |
| | toneless | 28.9 % | 61.4 % | 10,231 | 716 | 0.07 |
| | continuous | 28.1 % | 60.3 % | 10,143 | 698 | 0.07 |

- Kautian dev Hanji characters 87.0 → 96.5 %, 75.6 → 92.5 %, 71.8 → 90.7 %.
- Holdout, run once with the settings, model and binary frozen; every cell
  passes with p ≈ 0:

| Set | Form | Before | After | Fixes | Breaks | Breaks ÷ fixes |
|---|---|---|---|---|---|---|
| Kautian | written | 23.4 % | 68.2 % | 799 | 69 | 0.09 |
| | toneless | 7.8 % | 49.6 % | 710 | 29 | 0.04 |
| | continuous | 6.0 % | 44.1 % | 640 | 20 | 0.03 |
| iCorpus | written | 26.3 % | 71.5 % | 5,928 | 253 | 0.04 |
| | toneless | 8.1 % | 58.3 % | 6,383 | 78 | 0.01 |
| | continuous | 7.2 % | 56.4 % | 6,249 | 67 | 0.01 |
| tsbp | written | 46.8 % | 74.6 % | 17,711 | 1,359 | 0.08 |
| | toneless | 29.0 % | 62.5 % | 21,151 | 1,375 | 0.07 |
| | continuous | 28.1 % | 61.4 % | 20,948 | 1,356 | 0.06 |

- Kautian and iCorpus are converted to Hanji alone (`<han>`); only tsbp is the
  page's Han-Lo mode. A one-off dev run of iCorpus in Han-Lo mode, scoring the
  Hanji of every word: 25.8 → 59.0 %, 7.7 → 46.0 %, 6.8 → 44.1 % of
  sentences, breaks ÷ fixes ≤ 0.08. So the page gains less on news than the
  table says (11 points fewer exact sentences), and still far more than it
  loses.
- The beam against re-ranking the top 64 (the baseline it had to beat), mean
  of the nine cells on 2,000 sentences per set: 37.6 → 60.2 %, better in all
  nine (p ≤ 1e-17).
- Tuning, 500 then 2,000 sentences per set: α 1.25 beats 0.7, 1 and 1.5; width
  10 beats 8 in five of the nine cells; a score beam of 9 loses nothing to 12,
  and a lattice beam of 8 nothing to 16.
- τ and δ were measured and not adopted: the best of each adds at most 0.1
  points to the mean.
- Parity: max |ΔLL| 5.4e-5 over the fixture, tolerance 1e-4. The unit is log10
  of the whole text's likelihood, BopoMola's (`crates/tinylm/tests/state.rs`).
- Browser (Web Worker, Apple Silicon, 320 toneless dev sentences): 222 ms at
  the median, 572 ms at p95; up to 20 characters 215 / 339 ms, over 40
  characters 589 / 921 ms. The longest sentences go past the 0.8 s budget;
  accepted, so `wide-4x256-tuned` is not needed. Loading takes 277 ms. Not
  timed on a phone.
- Contamination: 11 / 21 / 33 of 2,000 sentences share an 8-token stretch with
  the training text; without them no cell moves more than 0.4 points.

Changes to the plan above:

- The reader and forward pass stay in `crates/tinylm`; `segmenter` holds the
  units and the search. The page's wasm got them in phase 10.
- Weights are a file format of our own (TSLM, `train/tslm.py`): SJTL has no
  place for the vocabulary of toned syllables.
- No text is cut into chunks: the context starts over with the last token
  when it is full.
- taigi-corpus became a private repository (2026-12-18). The script counts are
  committed (`data/script.tsv`) so that the deploy needs no private data, and
  CI scores Kautian only.

#### 10. Page

- The model file (≈ 35 MB int8; LoRA merged into the weights is the same
  size) is fetched in the same `Promise.all` as the dictionary; a failure
  shows the existing load error. No interim lattice-only output.
- Inference in a Web Worker so typing stays responsive.
- Word tokens, candidate lists and the lattice picture are rebuilt from the
  chosen candidate, not from the 1-best path.
- Commit only shipping weight files (each retrain adds ≈ 35 MB to git
  history; GitHub rejects files over 100 MB).
- CC BY-SA attribution for 會意 and its sources beside the data notes.

Results:

- `segmenter::analyze` gives the searched path as `convert` gives the cheapest
  one; a box on the path shows the word picked, with that word's cost. On 587
  tsbp dev inputs the page's wasm writes what the dev gate scored.
- Desktop Chromium, Apple Silicon: a sentence of 36 letters shows 0.24 s after
  the last key, 0.12 s of it the typing delay; the page's own thread never
  waits over 12 ms while a sentence is typed. Not timed on a phone.
- The live site sends the model compressed, 27.7 MB, and does not announce the
  full length; the progress bar takes it from `web/index.html`, which
  `make page` checks against the model file.
- The converter is never interrupted: what is typed meanwhile waits for the
  answer under way, and only the newest text is converted next. The whole text
  is read again on every edit, so 1,000 letters take 4.8 s each time.

Changes to the plan above:

- The page needs wasm SIMD128 and module workers: Chrome 91, Firefox 114,
  Safari 16.4.
- The page itself carries no credit line: the credit is in `models/LICENSE.md`,
  deployed as `MODEL-LICENSE.md`, and in the README.
- `make beam-speed` times the page's own wasm; the binding it had is gone.

### Word bigram (re-decide)


- Data: `icorpus_hanji` in taigikeyboard/taigi-corpus — 64,110 lines,
  365,790 Hanji words, each aligned with its Tâi-lô (numeric tones), CC BY 4.0,
  news genre. Attribution ships with the page.
- Model: akaza's unigram + bigram costs with an unknown-bigram fallback
  (`references/akaza/libakaza/src/graph/lattice_graph.rs:165-188`); word
  identity is the `(hanzi, tl)` pair.
- Evaluated on Kautian (a different source and genre), so the number is an
  out-of-domain one.

### Character n-gram rescoring (re-decide)

- The n-best paths from phase 5 are rescored with a Hanji character 1–3-gram
  or pair-PMI table; only candidates that match the input reading are scored
  (setsuna `references/setsuna-ime/crates/engine/src/pipeline/rescore.rs:1-30`,
  `crates/ime-core/src/char_ngram.rs:1-12`; Asteria
  `references/Asteria-Japanese-IME/training/initial_ranker/README.md:1-5`).
- Data: plain Hanji text from permissive / share-alike sources only.

## Best practices alignment

| Mainstream practice | Source | This plan |
|---|---|---|
| Reading-keyed prefix lattice, Viterbi | akaza `graph/segmenter.rs:61`, mozc `converter/immutable_converter.cc:667` | Phase 3 |
| Unigram + bigram word costs with unknown-bigram fallback | akaza `graph/lattice_graph.rs:165` | Word bigram (re-decide) |
| A second script form of the same reading as its own candidate (hiragana / katakana nodes beside the kanji words) | akaza `graph/graph_builder.rs:104-175` | Phase 4 (romanized form of each word) |
| Script choice from context | TaigiKeyboard `docs/reports/2026-12-07-hanlo-usage-tsbp.md` § Context dependence | Phases 8–9 (the language model reads the sentence) |
| Fixed penalty for a corrected / fuzzy key | mozc `converter/key_corrector.cc:510` | Phase 3 (toneless) |
| Model only rescores candidates that match the reading | setsuna `pipeline/rescore.rs`, Zenzai `ZenzCandidateEvaluator.swift:369`, BopoMola `docs/spec/models.md:342` | Phases 7–9 |
| Small character LM re-ranks the decoder's top N, fused with a gap / margin gate | BopoMola `docs/training.md:142` | Phase 9 |
| Word nodes, k-best paths over them | akaza `graph/graph_resolver.rs:121-200` | Phase 7 |
| Paired ship test: fixes / breaks, McNemar, breaks ÷ fixes | BopoMola `docs/releases/sj-sr-10-31m.md` | Phases 5, 9 |
| int8 rows with a per-row scale, parity tolerance against the reference | BopoMola `docs/releases/sj-sr-10-31m.md` | Phases 6, 9 |
| Dev / holdout discipline | BopoMola `eval/README.md` | Phases 1–2 |

Deliberately not adopted:

- POS connection matrix (mozc): needs POS-tagged Taigi text that does not
  exist.
- Generative LM conversion (Zenzai, jinen, Asteria; mozkey's free greedy
  generation then reading check, `references/mozkey/src/session/zenz_output_validator.cc:913-973`):
  needs on the order of 10^8 reading–text pairs and a GGUF runtime in the
  browser; re-ranking lattice candidates gets the reading guarantee for free.
- LLM APIs (Sumibi, hatoko, rakukan's external model): the page stays
  offline and static.
- A separate neural HAN / LO token classifier (`taigi-hanlo-converter`): its
  labels leak the script, and one sentence-level language model covers word
  and script choice together.
