// Loads the wasm converter, the gzipped dictionary index and the script
// counts, then converts the textarea to Hàn-Lô lām on every edit.

import init, { Converter } from "./pkg/segmenter_wasm.js";

type TokenKind = "word" | "roman" | "space" | "other";

interface Candidate {
  hanzi: string;
  tl: string;
}

interface Token {
  surface: string;
  kind: TokenKind;
  candidates: Candidate[];
  romanized: boolean;
}

interface Edge {
  start: number;
  end: number;
  surface: string;
  word: Candidate | null;
  cost: number;
  best: boolean;
}

interface Output {
  text: string;
  tokens: Token[];
  edges: Edge[];
  cost: number;
}

const INDEX_URL = "index.tsv.gz";
const SCRIPT_URL = "script.tsv.gz";
const INPUT_DELAY_MS = 120;
const SHOWN_CANDIDATES = 12;

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`missing #${id}`);
  return found as T;
}

const input = element<HTMLTextAreaElement>("input");
const status = element<HTMLParagraphElement>("status");
const hanji = element<HTMLParagraphElement>("hanji");
const words = element<HTMLDivElement>("words");
const candidates = element<HTMLParagraphElement>("candidates");
const latticeDetails = element<HTMLDetailsElement>("lattice-details");
const lattice = element<HTMLDivElement>("lattice");

async function loadGzipText(url: string): Promise<string> {
  const response = await fetch(url);
  if (!response.ok || !response.body) {
    throw new Error(`${url}: HTTP ${response.status}`);
  }
  const text = response.body.pipeThrough(new DecompressionStream("gzip"));
  return new Response(text).text();
}

function showCandidates(token: Token): void {
  const shown = token.candidates
    .slice(0, SHOWN_CANDIDATES)
    .map((c) => `${c.hanzi} ${c.tl}`)
    .join(" · ");
  const more = token.candidates.length - SHOWN_CANDIDATES;
  candidates.textContent = `${token.surface}: ${shown}${more > 0 ? ` (+${more})` : ""}`;
}

function renderWords(tokens: Token[]): void {
  candidates.textContent = "";
  words.replaceChildren(
    ...tokens.map((token) => {
      if (token.kind === "space" || token.kind === "other") {
        return document.createTextNode(token.surface);
      }
      if (token.kind === "roman") {
        // No word reads so: kept as typed.
        const span = document.createElement("span");
        span.className = "token roman";
        span.textContent = token.surface;
        return span;
      }
      const [chosen] = token.candidates;
      const ruby = document.createElement("ruby");
      ruby.className = "token word";
      ruby.tabIndex = 0;
      // A romanized word is its TL; a Hanji word shows its TL above it.
      ruby.append((token.romanized ? chosen?.tl : chosen?.hanzi) ?? token.surface);
      const rt = document.createElement("rt");
      rt.textContent = token.romanized ? "" : (chosen?.tl ?? "");
      ruby.append(rt);
      ruby.addEventListener("click", () => showCandidates(token));
      ruby.addEventListener("focus", () => showCandidates(token));
      return ruby;
    }),
  );
}

function renderLattice(edges: Edge[]): void {
  if (edges.length === 0) {
    lattice.replaceChildren();
    return;
  }
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of ["Start", "Typed", "Word", "Tâi-lô", "Cost"]) {
    const th = document.createElement("th");
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  const sorted = [...edges].sort((a, b) => a.start - b.start || a.end - b.end || a.cost - b.cost);
  for (const edge of sorted) {
    const row = body.insertRow();
    if (edge.best) row.className = "best";
    const cells = [
      String(edge.start),
      edge.surface,
      edge.word?.hanzi ?? "—",
      edge.word?.tl ?? "—",
      edge.cost.toFixed(2),
    ];
    for (const value of cells) {
      row.insertCell().textContent = value;
    }
  }
  lattice.replaceChildren(table);
}

function render(converter: Converter): void {
  const output = JSON.parse(converter.convert(input.value)) as Output;
  hanji.textContent = output.text;
  renderWords(output.tokens);
  if (latticeDetails.open) renderLattice(output.edges);
  latticeDetails.ontoggle = () => {
    if (latticeDetails.open) renderLattice(output.edges);
  };
}

async function main(): Promise<void> {
  const [, indexText, scriptText] = await Promise.all([
    init(),
    loadGzipText(INDEX_URL),
    loadGzipText(SCRIPT_URL),
  ]);
  const converter = new Converter(indexText, scriptText);
  status.textContent = `${converter.wordCount().toLocaleString()} words loaded.`;
  render(converter);
  let timer: number | undefined;
  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = window.setTimeout(() => render(converter), INPUT_DELAY_MS);
  });
}

main().catch((error: unknown) => {
  status.textContent = `Could not load the converter: ${String(error)}`;
  status.classList.add("error");
});
