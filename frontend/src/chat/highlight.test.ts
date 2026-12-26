import { expect, test } from "vitest";

import { splitByQuotes } from "./highlight";

const marked = (passage: string, ...quotes: string[]) =>
  splitByQuotes(passage, quotes)
    .filter(({ isQuote }) => isQuote)
    .map(({ text }) => text);

test.each([
  ["The pump weighs 14 kg.", "weighs 14 kg", "weighs 14 kg"],
  ["It  WEIGHS\n14 kg", "it weighs 14 kg", "It  WEIGHS\n14 kg"],
  [
    "The pump\u2019s \u201cX\u201d \u2014 new",
    'pump\'s "X" - new',
    "pump\u2019s \u201cX\u201d \u2014 new",
  ],
  ["with pack-\n  aging, 14 kg", "with packaging, 14 kg", "with pack-\n  aging, 14 kg"],
  ["every two\nyears", "every two\\nyears", "every two\nyears"],
  ["a | 14 kg | b", "| 14 kg |", "14 kg"],
  ["the ﬁlter is new", "filter is", "ﬁlter is"],
])("finds a quote in %j", (passage, quote, expected) => {
  expect(marked(passage, quote)).toEqual([expected]);
});

test("nothing is marked when the quote is missing or empty", () => {
  expect(marked("The pump weighs 14 kg.", "weighs 15 kg", "", "||")).toEqual([]);
});

test("no text is lost or doubled when quotes overlap", () => {
  const passage = "one two three four five";
  const segments = splitByQuotes(passage, ["three four", "two three", "two", "five"]);
  expect(segments.map(({ text }) => text).join("")).toBe(passage);
  expect(marked(passage, "three four", "two three", "two", "five").join("|")).toBe(
    "two three| four|five",
  );
});

test("a long passage takes no noticeable time", () => {
  const passage = "- \n ".repeat(20_000);
  const start = performance.now();
  splitByQuotes(passage, ["not in there", "- - x"]);
  expect(performance.now() - start).toBeLessThan(1000);
});
