// Writes the punctuation of the typed text full-width, as Hàn-Lô text has it.

const FULL_WIDTH: Record<string, string> = {
  ".": "。",
  ",": "，",
  ":": "：",
  ";": "；",
  "!": "！",
  "?": "？",
  "(": "（",
  ")": "）",
};

// A URL matches up to the punctuation after it, so that its own stays. A period
// stays in `3.5`, `example.com`, `...` and the number of a list item; a comma
// or a colon between digits stays (`1,000`, `12:30`).
const HALF_WIDTH =
  /https?:\/\/[^\s"“”]*[^\s"“”.,:;!?)]|(?<!\.|^\s*\d+)\.(?![\p{Script=Latin}\p{Nd}.])|(?<!\d)[,:]|[,:](?!\d)|[;!?()]/gimu;

/** `text` with its double quotes as `「」`. Straight ones open and close in
 *  turn, starting over on every line. */
function cornerBrackets(text: string): string {
  let open = false;
  return text.replace(/["“”\n]/g, (found) => {
    if (found === "\n") {
      open = false;
      return found;
    }
    open = found === '"' ? !open : found === "“";
    return open ? "「" : "」";
  });
}

/** `text` with full-width punctuation, every character at its old position. */
export function fullWidthPunctuation(text: string): string {
  return cornerBrackets(text.replace(HALF_WIDTH, (found) => FULL_WIDTH[found] ?? found));
}

/** Converted text with its ellipses as `……`. Apart from the rest, because it
 *  moves the characters after it. */
export function fullWidthEllipses(text: string): string {
  return text.replace(/\.{3,}[ \t]*/g, "……");
}

/** Whether `text` ends in punctuation that brings its own space. */
export function endsFullWidth(text: string): boolean {
  return /([。，：；！？（）「」]|\.{3})$/.test(text);
}
