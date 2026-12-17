# Build the static page into dist/:
#   dist/index.html, style.css, main.js, lattice.js, normalization.js, node-detail.js  — the page
#   dist/pkg/                            — wasm-bindgen output
#   dist/index.tsv.gz                    — dictionary index
#   dist/script.tsv.gz                   — Hàn-Lô lām script counts (tsbp)
#   dist/DATA-LICENSE.md                 — the dictionary sources' licences
#   dist/bench/                          — phase 6 spike: 會意 in wasm (SIMD128)
#
# Unset DICT_CSV: every `make index` downloads dictionary.csv and its licence
# from one commit of taigikeyboard main (scripts/fetch-dictionary.sh).
# DICT_CSV=<taigikeyboard>/dictionary/output/dictionary.csv: a local checkout;
# its licence defaults to the checkout's dictionary/LICENSE.
#
# `make eval` scores the converter end to end (README § Evaluation, roadmap
# phase 5) on three sets — Kautian example sentences, iCorpus news lines
# with their word-aligned Tâi-lô (word choice), tsbp Han-Lo articles (word
# and script choice) — and writes build/eval/<set>-<EVAL_SET>-rows.tsv:
# EVAL_SET=dev (default) or holdout; EXAMPLES=<taigikeyboard>/corpus/
# taigi-typing/exampleSentences.js and ICORPUS=<taigi-corpus>/data/
# normalized/icorpus_hanji.jsonl use local checkouts. It builds the index
# and the script counts only when build/index.tsv / build/script.tsv are
# missing: after changing DICT_CSV or the dictionary, run `make index script`
# first. Pinned files are downloaded once per pinned commit.
# `make compare BASE=<dir> NEW=<dir>` pairs two runs' rows (EVAL_DIR=<dir>
# makes `make eval` write a run elsewhere); pairs that typed different
# input are left out, and runs where over 1 % did (another dictionary or
# corpus) are refused.
#
# `make script` learns the Hàn-Lô lām script choice from 台文通訊BONG報
# (tsbp) in taigikeyboard/taigi-corpus at TSBP_COMMIT, downloaded once per
# pin (TSBP=<taigi-corpus>/data/normalized/tsbp.jsonl: a local checkout),
# and prints its score on EVAL_SET.

WASM := target/wasm32-unknown-unknown/release/segmenter_wasm.wasm
PORT ?= 8000
TSC := node_modules/.bin/tsc
EVAL_SET ?= dev

ifdef DICT_CSV
DICT_LICENSE ?= $(dir $(DICT_CSV))../LICENSE
DICT_SNAPSHOT := local dictionary.csv (not a published build)
else
DICT_CSV := build/dict/dictionary.csv
DICT_LICENSE := build/dict/LICENSE.md
DICT_SNAPSHOT = taigikeyboard commit $$(cat build/dict/REF)
INDEX_DEPS := fetch-dictionary
endif

# taigikeyboard pins its corpus/taigi-typing submodule (luke871016/taigi_typing)
# at this commit; move the pin with taigikeyboard's.
EXAMPLES_COMMIT := 3bd508ee013c8172afb6e0f50de829859da84d06
EXAMPLES_CACHE := build/eval/exampleSentences-$(EXAMPLES_COMMIT).js

# taigikeyboard/taigi-corpus commit that last changed tsbp.jsonl.
TSBP_COMMIT := d76ee3aed7dd787a2136ffc444776b7d18979d9c
TSBP_CACHE := build/tsbp-$(TSBP_COMMIT).jsonl

ifndef TSBP
TSBP := $(TSBP_CACHE)
SCRIPT_DEPS := $(TSBP_CACHE)
endif

ifndef EXAMPLES
EXAMPLES := $(EXAMPLES_CACHE)
EVAL_DEPS := $(EXAMPLES_CACHE)
endif

# taigikeyboard/taigi-corpus commit that last changed icorpus_hanji.jsonl
# (CC BY 4.0).
ICORPUS_COMMIT := 7119fcc988cb6f9f5875d43cc8dc71c89e64b74a
ICORPUS_CACHE := build/icorpus_hanji-$(ICORPUS_COMMIT).jsonl

ifndef ICORPUS
ICORPUS := $(ICORPUS_CACHE)
EVAL_DEPS += $(ICORPUS_CACHE)
endif

.PHONY: build index script fetch-dictionary eval compare lm-data train-check wasm page bench huiyi serve test lint check-wasm-bindgen clean

build: index script wasm page bench

fetch-dictionary:
	scripts/fetch-dictionary.sh build/dict

# Downloaded to a temporary name first, so an interrupted download never
# leaves a truncated cache behind.
$(EXAMPLES_CACHE):
	mkdir -p build/eval
	curl -fsSL --retry 3 -o $@.part https://raw.githubusercontent.com/luke871016/taigi_typing/$(EXAMPLES_COMMIT)/exampleSentences.js
	mv $@.part $@

$(TSBP_CACHE):
	mkdir -p build
	curl -fsSL --retry 3 -o $@.part https://raw.githubusercontent.com/taigikeyboard/taigi-corpus/$(TSBP_COMMIT)/data/normalized/tsbp.jsonl
	mv $@.part $@

# Order-only: a missing index is built, an existing one is used as is.
build/index.tsv:
	$(MAKE) index

$(ICORPUS_CACHE):
	mkdir -p build
	curl -fsSL --retry 3 -o $@.part https://raw.githubusercontent.com/taigikeyboard/taigi-corpus/$(ICORPUS_COMMIT)/data/normalized/icorpus_hanji.jsonl
	mv $@.part $@

EVAL := cargo run --release -q -p eval --
EVAL_DIR ?= build/eval

# tsbp is scored with the script counts `make script` learned from the
# train articles; build them first when missing.
eval: $(EVAL_DEPS) | build/index.tsv build/script.tsv
	mkdir -p $(EVAL_DIR)
	@echo "== kautian"
	$(EVAL) kautian build/index.tsv $(EXAMPLES) $(EVAL_SET) $(EVAL_DIR)/kautian-$(EVAL_SET)-rows.tsv
	@echo "== icorpus"
	$(EVAL) icorpus build/index.tsv $(ICORPUS) $(EXAMPLES) $(EVAL_SET) $(EVAL_DIR)/icorpus-$(EVAL_SET)-rows.tsv
	@echo "== tsbp"
	$(EVAL) tsbp build/index.tsv build/script.tsv $(TSBP) $(EVAL_SET) $(EVAL_DIR)/tsbp-$(EVAL_SET)-rows.tsv

# Always scored on dev, whatever EVAL_SET the eval run asked for.
build/script.tsv:
	$(MAKE) script EVAL_SET=dev

compare:
	@test -n "$(BASE)" -a -n "$(NEW)" || { echo "usage: make compare BASE=<dir> NEW=<dir>"; exit 2; }
	@for set in kautian icorpus tsbp; do \
		echo "== $$set"; \
		$(EVAL) compare $(BASE)/$$set-$(EVAL_SET)-rows.tsv $(NEW)/$$set-$(EVAL_SET)-rows.tsv || exit 1; \
	done

# Language model training (roadmap phase 8, train/README.md): its text, the
# readings new tokens start from, and the scored dev candidates runs are
# compared on (2,000 sentences per set, 64 candidates each).
LM_DATA := build/lm/data

# Older Han-Lo text of taigi-corpus, the fullest collection first: a later
# one adds only what the earlier ones lack. PROSE_DIR=<taigi-corpus>/data/
# normalized: a local checkout. Not sinpak_900leku: a third of it is Kautian's
# example sentences, which are only scored.
PROSE_COMMIT := 3fbb7bb03a726cd4fbc4ed3602114ebb6f7d198d
PROSE_NAMES := ungian_guliau_supin nmtl_dadwt khinhoan_pojbh kipsupin_2009 tgb_tongsin taigi_bible_nt kok4hau7
PROSE_CACHE := build/prose-$(PROSE_COMMIT)
PROSE_DIR ?= $(PROSE_CACHE)
PROSE := $(PROSE_NAMES:%=$(PROSE_DIR)/%.jsonl)

$(PROSE_CACHE)/%.jsonl:
	mkdir -p $(PROSE_CACHE)
	curl -fsSL --retry 3 -o $@.part https://raw.githubusercontent.com/taigikeyboard/taigi-corpus/$(PROSE_COMMIT)/data/normalized/$*.jsonl
	mv $@.part $@

lm-data: $(EVAL_DEPS) $(SCRIPT_DEPS) $(PROSE) | build/index.tsv build/script.tsv
	mkdir -p $(LM_DATA)
	cargo run --release -q -p lm-data -- build/index.tsv $(TSBP) $(ICORPUS) $(LM_DATA) $(PROSE)
	$(EVAL) candidates build/index.tsv build/script.tsv $(EXAMPLES) $(ICORPUS) $(TSBP) 2000 64 $(LM_DATA)/candidates.tsv

script: $(SCRIPT_DEPS) | build/index.tsv
	mkdir -p dist
	cargo run --release -q -p train-script -- build/index.tsv $(DICT_CSV) $(TSBP) build/script.tsv $(EVAL_SET)
	gzip -9 -n -c build/script.tsv > dist/script.tsv.gz

index: $(INDEX_DEPS)
	mkdir -p build dist
	cargo run --release -p build-index -- $(DICT_CSV) build/index.tsv
	gzip -9 -n -c build/index.tsv > dist/index.tsv.gz
	{ echo "Dictionary snapshot: $(DICT_SNAPSHOT)"; echo; cat $(DICT_LICENSE); } > dist/DATA-LICENSE.md

# The CLI refuses a crate of another version: both pins move together.
check-wasm-bindgen:
	@crate=$$(grep -A1 '^name = "wasm-bindgen"$$' Cargo.lock | sed -n 's/^version = "\(.*\)"$$/\1/p'); \
	cli=$$(wasm-bindgen --version | cut -d' ' -f2); \
	if [ "$$crate" != "$$cli" ]; then \
		echo "wasm-bindgen crate $$crate (Cargo.toml) != CLI $$cli (mise.toml): move both in one change" >&2; \
		exit 1; \
	fi

wasm: check-wasm-bindgen
	cargo build --release --target wasm32-unknown-unknown -p segmenter-wasm
	wasm-bindgen --target web --out-dir build/pkg $(WASM)
	mkdir -p dist/pkg
	cp build/pkg/segmenter_wasm.js build/pkg/segmenter_wasm_bg.wasm dist/pkg/

$(TSC): package.json package-lock.json
	npm ci --no-audit --no-fund
	touch $@

page: $(TSC) wasm
	$(TSC) -p web
	cp web/index.html web/style.css dist/

serve: build
	python3 -m http.server --directory dist $(PORT)

test: huiyi
	cargo test --workspace

lint: $(TSC) wasm
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings
	$(TSC) -p web --noEmit

clean:
	rm -rf build dist

# The training code's own tests and lint (Python; not on CI, which trains
# nothing).
train-check: $(HUIYI)
	uv run --project train pytest -q train
	uv run --project train ruff check train

# 會意 SJ-SR-10-31M (BopoMola release sj-sr-10-31m, CC BY-SA 4.0): the stock
# model of the neural phases (docs/roadmap.md). Not committed; downloaded
# once and checked against its SHA-256.
HUIYI := build/huiyi/tinylm.sjtl
HUIYI_URL := https://github.com/Nanako0129/BopoMola/releases/download/sj-sr-10-31m/tinylm.sjtl
HUIYI_SHA256 := ee109fb284cbd5fea8db825752fec5b8a08deb6541d772dc682091e2c99c70d4

huiyi: $(HUIYI)

$(HUIYI):
	mkdir -p $(dir $@)
	curl -fsSL --retry 3 -o $@.part $(HUIYI_URL)
	echo "$(HUIYI_SHA256)  $@.part" | shasum -a 256 -c -
	mv $@.part $@

# Phase 6 spike page (dist/bench/): SIMD128 and its own target directory, so
# the main page's wasm keeps running in browsers without SIMD.
BENCH_WASM := target/simd/wasm32-unknown-unknown/release/tinylm_wasm.wasm

bench: check-wasm-bindgen $(HUIYI)
	RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown --target-dir target/simd -p tinylm-wasm
	wasm-bindgen --target web --out-dir build/bench-pkg $(BENCH_WASM)
	mkdir -p dist/bench/pkg
	cp build/bench-pkg/tinylm_wasm.js build/bench-pkg/tinylm_wasm_bg.wasm dist/bench/pkg/
	cp web/bench/index.html web/bench/bench.js web/bench/worker.js crates/tinylm/tests/parity.json $(HUIYI) dist/bench/
