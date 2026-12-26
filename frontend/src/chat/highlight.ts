/** Finds quotes in a passage with the same tolerance as the server's quote check (`quotes.py`). */

export interface Segment {
  text: string;
  isQuote: boolean;
}

const DASHES = /[\u2013\u2014]/;
const SINGLE_QUOTES = /[\u2018\u2019]/;
const DOUBLE_QUOTES = /[\u201c\u201d]/;
const EDGES = /^[\s|*_`"'.]+|[\s|*_`"'.]+$/g;
const WORD_BREAK = /-[^\S\n]*\n\s*/y;

export function splitByQuotes(passage: string, quotes: string[]): Segment[] {
  const ranges = quotes
    .map((quote) => findQuote(passage, quote))
    .filter((range) => range !== null)
    .sort((a, b) => a.start - b.start);

  const segments: Segment[] = [];
  let position = 0;
  for (const { start, end } of ranges) {
    if (end <= position) continue; // Lies inside the previous quote.
    if (start > position) {
      segments.push({ text: passage.slice(position, start), isQuote: false });
    }
    segments.push({ text: passage.slice(Math.max(start, position), end), isQuote: true });
    position = end;
  }
  if (position < passage.length) segments.push({ text: passage.slice(position), isQuote: false });
  return segments;
}

function findQuote(passage: string, quote: string): { start: number; end: number } | null {
  const cleaned = quote
    .replaceAll("\\n", "\n")
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(EDGES, "");
  // A PDF breaks words at the end of a line, and a model may or may not repair them.
  for (const joinWords of [false, true]) {
    const needle = simplify(cleaned, joinWords).text;
    const { text, positions } = simplify(passage, joinWords);
    const index = needle ? text.indexOf(needle) : -1;
    const first = positions[index];
    const last = positions[index + needle.length - 1];
    if (first !== undefined && last !== undefined) return { start: first, end: last + 1 };
  }
  return null;
}

/** Drops spaces and unifies characters. `positions` leads each one back to the original text. */
function simplify(source: string, joinWords: boolean): { text: string; positions: number[] } {
  let text = "";
  const positions: number[] = [];
  for (let index = 0; index < source.length; index++) {
    if (joinWords) {
      WORD_BREAK.lastIndex = index;
      const wordBreak = WORD_BREAK.exec(source);
      if (wordBreak) {
        index += wordBreak[0].length - 1;
        continue;
      }
    }
    const simple = source
      .charAt(index)
      .normalize("NFKC")
      .toLowerCase()
      .replace(/\s/g, "")
      .replace(DASHES, "-")
      .replace(SINGLE_QUOTES, "'")
      .replace(DOUBLE_QUOTES, '"');
    text += simple;
    for (let i = 0; i < simple.length; i++) positions.push(index);
  }
  return { text, positions };
}
