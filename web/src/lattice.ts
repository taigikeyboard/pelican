// Draws the word lattice: the typed text as columns, every word as a box over
// the columns it reads, the chosen path marked. Layout after the
// lattice of Mecari's demo page (https://google.github.io/mecari/).

import { highlightParts, type Highlight } from "./highlight.js";
import type { Edge } from "./main.js";
import { nodeSummary } from "./node-detail.js";

/** A box: positions count characters of the text, separators skipped. */
export interface LatticeNode {
  start: number;
  end: number;
  lines: string[];
  /** The lattice edges it draws; none for text that passes through. */
  edges: Edge[];
  best: boolean;
  cost: number;
  row: number;
}

const FONT_PX = 15;
const LINE_HEIGHT = 21;
const BOX_PADDING = 12;
/** Room on each side of a box for the curves between boxes. */
const BOX_GAP = 22;
const ROW_GAP = 20;
const HEADER_HEIGHT = 56;
const MIN_COLUMN_WIDTH = 72;

const SVG = "http://www.w3.org/2000/svg";

function svg<K extends keyof SVGElementTagNameMap>(
  name: K,
  attributes: Record<string, string | number>,
): SVGElementTagNameMap[K] {
  const made = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, String(value));
  return made;
}

const isSeparator = (c: string | undefined): boolean => c !== undefined && /[\p{White_Space}\-‐‑]/u.test(c);

/** The first position from `at` on that is no separator. */
function skipSeparators(chars: string[], at: number): number {
  let position = at;
  while (isSeparator(chars[position])) position += 1;
  return position;
}

/** Words, the letters the chosen path keeps as typed, and what passes through. */
function nodes(chars: string[], edges: Edge[]): LatticeNode[] {
  const found: LatticeNode[] = [];
  const add = (start: number, end: number, name: string[], drawn: Edge[], best: boolean) => {
    const cost = drawn.reduce((sum, e) => sum + e.cost, 0);
    const lines = drawn.length > 0 ? [...name, cost.toFixed(2)] : name;
    found.push({ start, end: skipSeparators(chars, end), lines, edges: drawn, best, cost, row: 0 });
  };
  const covered = new Set<number>();
  for (const edge of edges) {
    for (let i = edge.start; i < edge.end; i += 1) covered.add(i);
    if (edge.word) {
      add(edge.start, edge.end, [edge.word.hanzi, edge.word.tl], [edge], edge.best);
    }
  }

  const kept = edges.filter((e) => e.best && !e.word).sort((a, b) => a.start - b.start);
  for (let i = 0; i < kept.length; ) {
    const from = i;
    do i += 1;
    while (i < kept.length && kept[i]!.start === kept[i - 1]!.end);
    const joined = kept.slice(from, i);
    add(joined[0]!.start, joined.at(-1)!.end, [joined.map((e) => e.surface).join("")], joined, true);
  }

  for (let i = 0; i < chars.length; ) {
    const start = i;
    while (i < chars.length && !covered.has(i) && !isSeparator(chars[i])) i += 1;
    if (i > start) add(start, i, [chars.slice(start, i).join("")], [], true);
    else i += 1;
  }
  return found;
}

/** The nodes on some way through the whole text. */
function connected(all: LatticeNode[], first: number, last: number): LatticeNode[] {
  const fromStart = new Set([first]);
  for (const n of [...all].sort((a, b) => a.start - b.start)) {
    if (fromStart.has(n.start)) fromStart.add(n.end);
  }
  const toEnd = new Set([last]);
  for (const n of [...all].sort((a, b) => b.end - a.end)) {
    if (toEnd.has(n.end)) toEnd.add(n.start);
  }
  return all.filter((n) => fromStart.has(n.start) && toEnd.has(n.end));
}

/** Each node on the first row with room for it, cheapest first. The chosen
 *  path gets no row of its own: it dips where a cheaper word was passed over. */
function assignRows(shown: LatticeNode[]): number {
  const rows: LatticeNode[][] = [];
  for (const n of [...shown].sort((a, b) => a.cost - b.cost)) {
    let row = 0;
    while (rows[row]?.some((o) => o.start < n.end && n.start < o.end)) row += 1;
    n.row = row;
    (rows[row] ??= []).push(n);
  }
  return rows.length;
}

/** Left edge of every column, and the right edge of the last. */
function columnEdges(
  positions: number[],
  headers: string[],
  shown: LatticeNode[],
  width: (text: string) => number,
): number[] {
  const widths = headers.map((h) => Math.max(MIN_COLUMN_WIDTH, width(h) + 2 * BOX_GAP));
  const span = (n: LatticeNode) => [positions.indexOf(n.start), positions.indexOf(n.end)] as const;
  const bySpan = [...shown].sort((a, b) => span(a)[1] - span(a)[0] - (span(b)[1] - span(b)[0]));
  for (const n of bySpan) {
    const [from, to] = span(n);
    const needed = Math.max(...n.lines.map(width)) + 2 * (BOX_PADDING + BOX_GAP);
    const missing = needed - widths.slice(from, to).reduce((a, b) => a + b, 0);
    for (let i = from; missing > 0 && i < to; i += 1) widths[i]! += missing / (to - from);
  }
  const edges = [0];
  for (const w of widths) edges.push(edges.at(-1)! + w);
  return edges;
}

/** Makes `elements` one tab stop, the arrow keys moving between them. */
function moveByArrowKeys(container: SVGGElement, elements: SVGGElement[]): void {
  elements.forEach((element, i) => element.setAttribute("tabindex", i === 0 ? "0" : "-1"));
  container.addEventListener("focusin", (event) => {
    for (const element of elements) element.setAttribute("tabindex", element === event.target ? "0" : "-1");
  });
  container.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    const next = step && elements[elements.indexOf(event.target as SVGGElement) + step];
    if (!next) return;
    event.preventDefault();
    next.focus();
  });
}

/** The lattice of `text` as a picture, as wide as it needs to be. A click,
 *  Enter or Space on a box that has a cost calls `select`. Pointing at a
 *  column's head, a box or a curve lights up what belongs to it; a click on a
 *  head keeps its words lit, by the focus. */
export function latticePicture(
  text: string,
  edges: Edge[],
  family: string,
  select: (node: LatticeNode, box: SVGGElement) => void,
): SVGSVGElement | null {
  const chars = [...text];
  const first = skipSeparators(chars, 0);
  const shown = connected(nodes(chars, edges), first, chars.length);
  if (shown.length === 0) return null;
  const rows = assignRows(shown);

  const context = document.createElement("canvas").getContext("2d")!;
  context.font = `600 ${FONT_PX}px ${family}`;
  const width = (s: string) => context.measureText(s).width;
  const positions = [...new Set(shown.flatMap((n) => [n.start, n.end]))].sort((a, b) => a - b);
  const headers = positions
    .slice(0, -1)
    .map((p, i) => chars.slice(p, positions[i + 1]).join("").replace(/[\p{White_Space}\-‐‑]+$/u, ""));
  const x = columnEdges(positions, headers, shown, width);

  const boxHeight = 3 * LINE_HEIGHT + 2 * BOX_PADDING;
  const total = HEADER_HEIGHT + rows * (boxHeight + ROW_GAP);
  const right = x.at(-1)!;
  const picture = svg("svg", {
    width: right,
    height: total,
    viewBox: `0 0 ${right} ${total}`,
    "font-size": FONT_PX,
    "text-anchor": "middle",
  });

  const parts = new Map<Element, () => Highlight>();
  const boxes = new Map<LatticeNode, SVGGElement>();
  const boxesOver = (start: number, end: number) =>
    [...boxes].filter(([n]) => n.start < end && start < n.end).map(([, box]) => box);
  const headGroup = svg("g", {});
  const heads = headers.map((header, i) => {
    const [left, end] = [x[i]!, x[i + 1]!];
    if (i % 2 === 1) {
      picture.append(svg("rect", { class: "stripe", x: left, y: 0, width: end - left, height: total }));
    }
    const label = svg("text", { class: "typed", x: (left + end) / 2, y: HEADER_HEIGHT / 2, "dominant-baseline": "central" });
    label.textContent = header;
    const head = svg("g", { class: "head", role: "img", "aria-label": header });
    head.append(svg("rect", { x: left + 1, y: 2, width: end - left - 2, height: HEADER_HEIGHT - 6, rx: 4 }), label);
    headGroup.append(head);
    parts.set(head, () => ({ lit: [head, ...boxesOver(positions[i]!, positions[i + 1]!)], joined: [] }));
    return head;
  });
  picture.append(headGroup);
  const headsOver = (n: LatticeNode) => heads.slice(positions.indexOf(n.start), positions.indexOf(n.end));

  const left = (n: LatticeNode) => x[positions.indexOf(n.start)]! + BOX_GAP;
  const end = (n: LatticeNode) => x[positions.indexOf(n.end)]! - BOX_GAP;
  const top = (n: LatticeNode) => HEADER_HEIGHT + n.row * (boxHeight + ROW_GAP);
  const middle = (n: LatticeNode) => top(n) + boxHeight / 2;

  const links = shown.flatMap((a) => shown.filter((b) => b.start === a.end).map((b) => ({ a, b, best: a.best && b.best })));
  // The chosen path last, over the others.
  links.sort((p, q) => Number(p.best) - Number(q.best));
  // A curve is too thin to point at: a wide, unseen one over it takes the pointer.
  const targets = svg("g", {});
  const curves = new Map<LatticeNode, Element[]>(shown.map((n) => [n, []]));
  for (const { a, b, best } of links) {
    const bend = (end(a) + left(b)) / 2;
    const d = `M${end(a)} ${middle(a)}C${bend} ${middle(a)} ${bend} ${middle(b)} ${left(b)} ${middle(b)}`;
    const curve = svg("path", { class: best ? "link best" : "link", d });
    picture.append(curve);
    curves.get(a)!.push(curve);
    curves.get(b)!.push(curve);
    const target = svg("path", { class: "link-target", d });
    targets.append(target);
    parts.set(target, () => ({
      lit: [curve, boxes.get(a)!, boxes.get(b)!, ...headsOver(a), ...headsOver(b)],
      joined: [],
    }));
  }
  picture.append(targets);

  const boxGroup = svg("g", {});
  const selectable: SVGGElement[] = [];
  for (const n of shown.sort((a, b) => a.start - b.start || a.row - b.row)) {
    const group = svg("g", { class: n.best ? "node best" : "node" });
    group.append(svg("rect", { x: left(n), y: top(n), width: end(n) - left(n), height: boxHeight, rx: 4 }));
    const firstLine = middle(n) - ((n.lines.length - 1) * LINE_HEIGHT) / 2;
    n.lines.forEach((line, i) => {
      const label = svg("text", {
        x: (left(n) + end(n)) / 2,
        y: firstLine + i * LINE_HEIGHT,
        "dominant-baseline": "central",
      });
      label.textContent = line;
      group.append(label);
    });
    if (n.edges.length > 0) {
      group.classList.add("selectable");
      group.setAttribute("role", "button");
      group.setAttribute("aria-haspopup", "dialog");
      // The title, which shows when the pointer rests, would name the box too.
      group.setAttribute("aria-label", n.lines.join(" "));
      const title = svg("title", {});
      title.textContent = nodeSummary(n);
      group.prepend(title);
      selectable.push(group);
      group.addEventListener("click", () => select(n, group));
      group.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        if (!event.repeat) select(n, group);
      });
    }
    boxGroup.append(group);
    boxes.set(n, group);
    parts.set(group, () => ({ lit: [group, ...headsOver(n)], joined: curves.get(n)! }));
  }
  picture.append(boxGroup);
  moveByArrowKeys(headGroup, heads);
  moveByArrowKeys(boxGroup, selectable);
  highlightParts(picture, parts);
  return picture;
}
