# Build the static page into dist/:
#   dist/index.html, style.css, main.js  — the page
#   dist/pkg/                            — wasm-bindgen output
#   dist/index.tsv.gz                    — dictionary index
#   dist/DATA-LICENSE.md                 — the dictionary sources' licences
#
# Unset DICT_CSV: every `make index` downloads dictionary.csv and its licence
# from one commit of taigikeyboard main (scripts/fetch-dictionary.sh).
# DICT_CSV=<taigikeyboard>/dictionary/output/dictionary.csv: a local checkout;
# its licence defaults to the checkout's dictionary/LICENSE.

WASM := target/wasm32-unknown-unknown/release/segmenter_wasm.wasm
PORT ?= 8000
TSC := node_modules/.bin/tsc

ifdef DICT_CSV
DICT_LICENSE ?= $(dir $(DICT_CSV))../LICENSE
DICT_SNAPSHOT := local dictionary.csv (not a published build)
else
DICT_CSV := build/dict/dictionary.csv
DICT_LICENSE := build/dict/LICENSE.md
DICT_SNAPSHOT = taigikeyboard commit $$(cat build/dict/REF)
INDEX_DEPS := fetch-dictionary
endif

.PHONY: build index fetch-dictionary wasm page serve test lint check-wasm-bindgen clean

build: index wasm page

fetch-dictionary:
	scripts/fetch-dictionary.sh build/dict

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

test:
	cargo test --workspace

lint: $(TSC) wasm
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings
	$(TSC) -p web --noEmit

clean:
	rm -rf build dist
