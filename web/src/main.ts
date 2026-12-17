// Converts the textarea to Hàn-Lô lām on every edit. The converter runs in a
// Web Worker (worker.ts); this draws what it answers.

import { latticePicture, type LatticeNode } from "./lattice.js";
import { nodeDetail } from "./node-detail.js";
import { normalizationTable } from "./normalization.js";
import { endsFullWidth, fullWidthEllipses, fullWidthPunctuation } from "./punctuation.js";
import type { Reply } from "./worker.js";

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

export interface Edge {
  start: number;
  end: number;
  surface: string;
  /** `surface` as a normalized reading. */
  key: string;
  word: Candidate | null;
  /** The index's frequency of `word`; null when there is none. */
  frequency: number | null;
  cost: number;
  /** The part of `cost` for tones that differ from the word's. */
  tone_cost: number;
  best: boolean;
}

interface Output {
  text: string;
  tokens: Token[];
  edges: Edge[];
  cost: number;
}

const INPUT_DELAY_MS = 120;
const SHOWN_CANDIDATES = 12;
const COPY_FEEDBACK_MS = 1500;

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`missing #${id}`);
  return found as T;
}

const input = element<HTMLTextAreaElement>("input");
const status = element<HTMLParagraphElement>("status");
const copy = element<HTMLButtonElement>("copy");
const copyStatus = element<HTMLSpanElement>("copy-status");
const words = element<HTMLDivElement>("words");
const candidates = element<HTMLParagraphElement>("candidates");
const normalization = element<HTMLDivElement>("normalization");
const lattice = element<HTMLDivElement>("lattice");
const detail = element<HTMLDialogElement>("node-detail");
const detailTitle = element<HTMLHeadingElement>("node-title");
const detailBody = element<HTMLDivElement>("node-body");

function showCandidates(token: Token): void {
  const shown = token.candidates
    .slice(0, SHOWN_CANDIDATES)
    .map((c) => `${c.hanzi} ${c.tl}`)
    .join(" · ");
  const more = token.candidates.length - SHOWN_CANDIDATES;
  candidates.textContent = `${token.surface}: ${shown}${more > 0 ? ` (+${more})` : ""}`;
}

/** `tokens` with neighbouring punctuation marks, a token each, as one. */
function joinPunctuation(tokens: Token[]): Token[] {
  const joined: Token[] = [];
  for (const token of tokens) {
    const last = joined.at(-1);
    if (token.kind === "other" && last?.kind === "other") {
      joined[joined.length - 1] = { ...last, surface: last.surface + token.surface };
    } else {
      joined.push(token);
    }
  }
  return joined;
}

function renderWords(tokens: Token[]): void {
  candidates.textContent = "";
  words.replaceChildren(
    ...tokens.map((token, i) => {
      if (token.kind === "space") {
        const spaced = endsFullWidth(tokens[i - 1]?.surface ?? "");
        return document.createTextNode(spaced ? token.surface.replace(/[ \t]/g, "") : token.surface);
      }
      if (token.kind === "other") {
        return document.createTextNode(fullWidthEllipses(token.surface));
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

function showDetail(node: LatticeNode, box: SVGGElement): void {
  box.classList.add("selected");
  detailTitle.textContent = node.lines.join(" ");
  detailBody.replaceChildren(...nodeDetail(node));
  detail.showModal();
}

detail.addEventListener("close", () => lattice.querySelector(".selected")?.classList.remove("selected"));
// The heading and the body cover the dialog, so an event on the dialog itself
// is on its backdrop. The press counts too: text selected from inside out ends
// in a click on the dialog.
let pressedBackdrop = false;
detail.addEventListener("pointerdown", (event) => {
  pressedBackdrop = event.target === detail;
});
detail.addEventListener("click", (event) => {
  if (pressedBackdrop && event.target === detail) detail.close();
});

function renderAnalysis(text: string, edges: Edge[]): void {
  const table = normalizationTable(text, edges);
  normalization.replaceChildren(...(table ? [table] : []));
  const picture = latticePicture(text, edges, getComputedStyle(lattice).fontFamily, showDetail);
  detail.close();
  lattice.replaceChildren(...(picture ? [picture] : []));
}

let copyTimer: number | undefined;
/** The text on the page, which a slow copy may no longer match. */
let converted = "";

/** Copies the converted text, without the readings shown above the words. */
async function copyText(text: string): Promise<void> {
  let state = "copied";
  let feedback = "khóo-phih 好矣";
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    state = "failed";
    feedback = "khóo-phih 失敗";
  }
  if (text !== converted) return;
  copy.dataset.state = state;
  copyStatus.textContent = feedback;
  clearTimeout(copyTimer);
  copyTimer = window.setTimeout(resetCopy, COPY_FEEDBACK_MS);
}

function resetCopy(): void {
  clearTimeout(copyTimer);
  copy.dataset.state = "ready";
  copyStatus.textContent = "";
}

/** Shows the conversion of `typed`. */
function render(typed: string, output: Output): void {
  const text = fullWidthEllipses(output.text);
  converted = text;
  resetCopy();
  copy.disabled = text === "";
  copy.onclick = () => copyText(text);
  renderWords(joinPunctuation(output.tokens));
  renderAnalysis(typed, output.edges);
}

function showLoading(loaded: number, total: number | null): void {
  const megabytes = (bytes: number) => (bytes / 1e6).toFixed(0);
  // In tenths: a screen reader announces every change.
  const part = total ? `${Math.floor((loaded / total) * 10) * 10}%（共 ${megabytes(total)} MB）` : "";
  const text = `詞典和語言模型載入中… ${part}`;
  if (status.textContent !== text) status.textContent = text;
}

/** Ends in an error: the worker, whose wasm may be broken, is not used again. */
function showError(error: string): void {
  worker.terminate();
  input.removeEventListener("input", convertSoon);
  words.removeAttribute("aria-busy");
  status.hidden = false;
  status.textContent = `轉換器發生錯誤，請重新整理網頁：${error}`;
  status.classList.add("error");
}

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let timer: number | undefined;
/** The text the worker is converting; null when it is idle. */
let converting: string | null = null;

/** Converts the textarea, or leaves it to the answer the worker still owes:
 *  a text typed over meanwhile is never converted. */
function convert(): void {
  clearTimeout(timer);
  if (converting !== null) return;
  converting = input.value;
  words.setAttribute("aria-busy", "true");
  worker.postMessage(fullWidthPunctuation(converting));
}

function convertSoon(): void {
  clearTimeout(timer);
  timer = window.setTimeout(convert, INPUT_DELAY_MS);
}

worker.addEventListener("message", ({ data }: MessageEvent<Reply>) => {
  switch (data.kind) {
    case "loading":
      showLoading(data.loaded, data.total);
      break;
    case "ready":
      status.hidden = true;
      convert();
      input.addEventListener("input", convertSoon);
      break;
    case "converted": {
      const typed = converting ?? "";
      converting = null;
      words.removeAttribute("aria-busy");
      render(typed, JSON.parse(data.output) as Output);
      if (input.value !== typed) convert();
      break;
    }
    case "failed":
      showError(data.error);
  }
});
worker.addEventListener("error", (event) => showError(event.message || "the worker did not start"));
