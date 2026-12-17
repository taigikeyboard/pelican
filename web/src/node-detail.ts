// Describes one box of the lattice picture: the span it reads, its normalized
// reading, and what its cost is made of.

import type { LatticeNode } from "./lattice.js";
import type { Edge } from "./main.js";

/** The parts of an edge's cost, dearest first. */
function costParts(edge: Edge): [number, string][] {
  if (edge.frequency === null) {
    return [[edge.cost, `「${edge.surface}」沒有採用詞典的詞，照輸入保留`]];
  }
  const parts: [number, string][] = [
    [edge.cost - edge.tone_cost, `詞頻 ${edge.frequency.toLocaleString("en")}（越常用越低）`],
  ];
  if (edge.tone_cost > 0) parts.push([edge.tone_cost, "聲調和詞不同"]);
  return parts.sort((a, b) => b[0] - a[0]);
}

/** The description of `node`, which has at least one edge. */
export function nodeDetail(node: LatticeNode, close: () => void): HTMLElement[] {
  const title = document.createElement("h3");
  title.textContent = node.lines.join(" ");
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "×";
  button.setAttribute("aria-label", "關閉");
  button.addEventListener("click", close);
  const heading = document.createElement("div");
  heading.className = "heading";
  heading.append(title, button);

  const span = document.createElement("p");
  const typed = node.edges.map((e) => e.surface).join("");
  const key = node.edges.map((e) => e.key).join(" ");
  span.textContent = `begin: ${node.edges[0]!.start} end: ${node.edges.at(-1)!.end} · 輸入 ${typed} · 正規化 ${key}`;

  const table = document.createElement("table");
  const addRow = (cost: number, label: string) => {
    const row = table.insertRow();
    row.insertCell().textContent = cost.toFixed(2);
    row.insertCell().textContent = label;
    return row;
  };
  for (const [cost, label] of node.edges.flatMap(costParts)) addRow(cost, label);
  addRow(node.cost, "總成本（越低越好）").className = "total";
  return [heading, span, table];
}
