import { splitByQuotes } from "@/chat/highlight";

/** The text of a passage, with the quoted words marked. */
export function PassageText({ text, quotes = [] }: { text: string; quotes?: string[] }) {
  return (
    <p className="text-sm leading-relaxed whitespace-pre-line [overflow-wrap:anywhere]">
      {splitByQuotes(text, quotes).map((segment, index) =>
        segment.isQuote ? (
          <mark key={index} className="rounded-sm bg-highlight px-0.5 text-inherit">
            {segment.text}
          </mark>
        ) : (
          segment.text
        ),
      )}
    </p>
  );
}

export function sourceLabel(source: {
  filename: string;
  page_number: number | null;
  heading: string | null;
}): string {
  const page = source.page_number === null ? null : `page ${source.page_number}`;
  return [source.filename, page, source.heading].filter(Boolean).join(" · ");
}
