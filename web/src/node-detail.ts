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

function spanLine(node: LatticeNode): string {
  const typed = node.edges.map((e) => e.surface).join("");
  const key = node.edges.map((e) => e.key).join(" ");
  return `begin: ${node.edges[0]!.start} end: ${node.edges.at(-1)!.end} · 輸入 ${typed} · 正規化 ${key}`;
}

/** The description of `node`, which has at least one edge, as plain text. */
export function nodeSummary(node: LatticeNode): string {
  const costs = node.edges.flatMap(costParts).map(([cost, label]) => `${cost.toFixed(2)}  ${label}`);
  return [spanLine(node), ...costs].join("\n");
}

/** The description of `node`, which has at least one edge. */
export function nodeDetail(node: LatticeNode): HTMLElement[] {
  const span = document.createElement("p");
  span.textContent = spanLine(node);

  const table = document.createElement("table");
  const addRow = (cost: number, label: string) => {
    const row = table.insertRow();
    row.insertCell().textContent = cost.toFixed(2);
    row.insertCell().textContent = label;
    return row;
  };
  for (const [cost, label] of node.edges.flatMap(costParts)) addRow(cost, label);
  addRow(node.cost, "總成本（越低越好）").className = "total";
  return [span, table];
}
