// Loads the wasm segmenter and the gzipped dictionary index, then segments
// the textarea on every edit.

import init, { Segmenter } from "./pkg/segmenter_wasm.js";

type TokenKind = "word" | "unknown" | "roman" | "number" | "other";

interface Token {
  surface: string;
  kind: TokenKind;
  tl: string | null;
  alternatives: string[];
}

interface Edge {
  start: number;
  end: number;
  surface: string;
  tl: string | null;
  cost: number;
  best: boolean;
}

interface Analysis {
  tokens: Token[];
  edges: Edge[];
  cost: number;
}

const INDEX_URL = "index.tsv.gz";
const INPUT_DELAY_MS = 120;

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`missing #${id}`);
  return found as T;
}

const input = element<HTMLTextAreaElement>("input");
const status = element<HTMLParagraphElement>("status");
const words = element<HTMLDivElement>("words");
const readings = element<HTMLParagraphElement>("readings");
const tl = element<HTMLParagraphElement>("tl");
const latticeDetails = element<HTMLDetailsElement>("lattice-details");
const lattice = element<HTMLDivElement>("lattice");

async function loadIndex(): Promise<string> {
  const response = await fetch(INDEX_URL);
  if (!response.ok || !response.body) {
    throw new Error(`${INDEX_URL}: HTTP ${response.status}`);
  }
  const text = response.body.pipeThrough(new DecompressionStream("gzip"));
  return new Response(text).text();
}

function showReadings(token: Token): void {
  readings.textContent =
    token.alternatives.length > 0
      ? `${token.surface} ${token.tl}. Other readings: ${token.alternatives.join(", ")}`
      : `${token.surface} ${token.tl ?? "?"}. No other readings.`;
}

function renderWords(tokens: Token[]): void {
  readings.textContent = "";
  words.replaceChildren(
    ...tokens.map((token) => {
      if (token.kind === "other" || token.kind === "number") {
        return document.createTextNode(token.surface);
      }
      if (token.kind === "roman") {
        // Already romanized: no reading above it.
        const span = document.createElement("span");
        span.className = "token roman";
        span.textContent = token.surface;
        return span;
      }
      const ruby = document.createElement("ruby");
      ruby.className = `token ${token.kind}`;
      ruby.tabIndex = 0;
      ruby.append(token.surface);
      const rt = document.createElement("rt");
      rt.textContent = token.kind === "unknown" ? "?" : (token.tl ?? "");
      ruby.append(rt);
      ruby.addEventListener("click", () => showReadings(token));
      ruby.addEventListener("focus", () => showReadings(token));
      return ruby;
    }),
  );
}

/** The sentence in TL: each word's reading, everything else as written. */
function tlText(tokens: Token[]): string {
  let text = "";
  let previousWasWord = false;
  for (const token of tokens) {
    const isWord = token.kind !== "other";
    if (isWord && previousWasWord) text += " ";
    text += isWord ? (token.tl ?? token.surface) : token.surface;
    previousWasWord = isWord;
  }
  return text;
}

function renderLattice(edges: Edge[]): void {
  if (edges.length === 0) {
    lattice.replaceChildren();
    return;
  }
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of ["Start", "Word", "Tâi-lô", "Cost"]) {
    const th = document.createElement("th");
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  const sorted = [...edges].sort((a, b) => a.start - b.start || a.end - b.end || a.cost - b.cost);
  for (const edge of sorted) {
    const row = body.insertRow();
    if (edge.best) row.className = "best";
    for (const value of [String(edge.start), edge.surface, edge.tl ?? "?", edge.cost.toFixed(2)]) {
      row.insertCell().textContent = value;
    }
  }
  lattice.replaceChildren(table);
}

function render(segmenter: Segmenter): void {
  const analysis = JSON.parse(segmenter.segment(input.value)) as Analysis;
  renderWords(analysis.tokens);
  tl.textContent = tlText(analysis.tokens);
  if (latticeDetails.open) renderLattice(analysis.edges);
  latticeDetails.ontoggle = () => {
    if (latticeDetails.open) renderLattice(analysis.edges);
  };
}

async function main(): Promise<void> {
  const [, indexText] = await Promise.all([init(), loadIndex()]);
  const segmenter = new Segmenter(indexText);
  status.textContent = `${segmenter.wordCount().toLocaleString()} words loaded.`;
  render(segmenter);
  let timer: number | undefined;
  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = window.setTimeout(() => render(segmenter), INPUT_DELAY_MS);
  });
}

main().catch((error: unknown) => {
  status.textContent = `Could not load the segmenter: ${String(error)}`;
  status.classList.add("error");
});
