// Shows how the converter reads the typed text: the words of the chosen path
// over their normalized readings. Layout after
// "Input Normalization" of Mecari's demo page (https://google.github.io/mecari/).

import type { Edge } from "./main.js";

interface Span {
  typed: string;
  /** The normalized reading, when it differs from the typed text. */
  rewritten: string | null;
}

/** The text cut at the words of the chosen path, unchanged spans joined. */
function spans(text: string, edges: Edge[]): Span[] {
  const chars = [...text];
  const found: Span[] = [];
  const addUnchanged = (typed: string) => {
    const last = found.at(-1);
    if (last && last.rewritten === null) last.typed += typed;
    else if (typed !== "") found.push({ typed, rewritten: null });
  };
  let end = 0;
  for (const edge of edges.filter((e) => e.best).sort((a, b) => a.start - b.start)) {
    addUnchanged(chars.slice(end, edge.start).join(""));
    if (edge.key === edge.surface) addUnchanged(edge.surface);
    else found.push({ typed: edge.surface, rewritten: edge.key });
    end = edge.end;
  }
  addUnchanged(chars.slice(end).join(""));
  return found;
}

/** A table of two rows, typed over normalized; null for an empty text. */
export function normalizationTable(text: string, edges: Edge[]): HTMLTableElement | null {
  if (text.trim() === "") return null;
  const table = document.createElement("table");
  const rows = ["Input", "Normalized"].map((label) => {
    const row = table.insertRow();
    const head = document.createElement("th");
    head.scope = "row";
    head.lang = "en";
    head.textContent = label;
    row.append(head);
    return row;
  });
  const [typedRow, rewrittenRow] = rows as [HTMLTableRowElement, HTMLTableRowElement];
  for (const { typed, rewritten } of spans(text, edges)) {
    const cell = typedRow.insertCell();
    cell.textContent = typed;
    if (rewritten === null) {
      cell.rowSpan = 2;
    } else {
      cell.className = "before";
      const after = rewrittenRow.insertCell();
      after.className = "after";
      after.textContent = rewritten;
    }
  }
  return table;
}
