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
| 4 | Hàn-Lô lām: per-word script choice trained on tsbp — 4a script prior, 4b context | In progress |
| 5 | `(hanzi, tl)` word bigram with backoff, trained on iCorpus Hanji–Tâi-lô (CC BY 4.0) | Pending |
| 6 | Reading-constrained rescoring with a character n-gram trained on plain Hanji text (permissive / share-alike sources) | Pending |
| 7 | Candidate: small non-autoregressive model (CTC), only once phases 5–6 show where a dictionary model stops | Not planned |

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
  `data/normalized/tsbp.jsonl` (2,265 articles, 2012–2026), fetched at build
  time at a pinned commit. Licence unknown; the corpus notes say a formal
  release needs the editors' permission. Trained on and shipped by USER
  decision (2026-12-13). Split by article: 70 % train, 10 % dev, 20 %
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
- 4b. Context: `(previous reading, reading, next reading) → script` with
  backoff to `(previous, reading)`, `(reading, next)`, then 4a.
- Evaluation: (1) script accuracy on tsbp dev words, with romanized
  precision / recall, against all-Hanji and LKK-only baselines; (2) the
  Kautian Hanji score stays, computed on the chosen words before the script
  step, so word choice and script choice are measured apart.

### 5. Word bigram

- Data: `icorpus_hanji` in taigikeyboard/taigi-corpus — 64,110 lines,
  365,790 Hanji words, each aligned with its Tâi-lô (numeric tones), CC BY 4.0,
  news genre. Attribution ships with the page.
- Model: akaza's unigram + bigram costs with an unknown-bigram fallback
  (`references/akaza/libakaza/src/graph/lattice_graph.rs:165-188`); word
  identity is the `(hanzi, tl)` pair.
- Evaluated on Kautian (a different source and genre), so the number is an
  out-of-domain one.

### 6. Character n-gram rescoring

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
| Unigram + bigram word costs with unknown-bigram fallback | akaza `graph/lattice_graph.rs:165` | Phase 5 |
| A second script form of the same reading as its own candidate (hiragana / katakana nodes beside the kanji words) | akaza `graph/graph_builder.rs:104-175` | Phase 4 (romanized form of each word) |
| Script choice from context, backoff table | TaigiKeyboard `docs/reports/2026-12-07-hanlo-usage-tsbp.md` § Context dependence | Phase 4b |
| Fixed penalty for a corrected / fuzzy key | mozc `converter/key_corrector.cc:510` | Phase 3 (toneless) |
| Model only rescores candidates that match the reading | setsuna `pipeline/rescore.rs`, Zenzai `ZenzCandidateEvaluator.swift:369` | Phase 6 |
| Dev / holdout discipline | BopoMola `eval/README.md` | Phases 1–2 |

Deliberately not adopted:

- POS connection matrix (mozc): needs POS-tagged Taigi text that does not
  exist.
- Generative LM conversion (Zenzai, jinen, Asteria): needs on the order of
  10^8 reading–text pairs and a GGUF runtime in the browser.
- LLM APIs (Sumibi, hatoko, rakukan's external model): the page stays
  offline and static.
- A neural HAN / LO token classifier (`taigi-hanlo-converter`): its labels leak the script; a context table captures the measured gain at a fraction of the size, and a neural model is worth trying only if evaluation shows a gap the table leaves.
