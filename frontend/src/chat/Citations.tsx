import { FileText } from "lucide-react";

import type { Citation } from "@/api/types";
import { PassageText, sourceLabel } from "@/components/PassageText";

export function Citations({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <section aria-label="Sources" className="space-y-2">
      <h3 className="text-xs font-medium text-muted-foreground">Sources</h3>
      <ol className="space-y-2">
        {citations.map((citation, index) => (
          <li key={index} className="rounded-lg border bg-card p-3">
            <CitationCard citation={citation} />
          </li>
        ))}
      </ol>
    </section>
  );
}

function CitationCard({ citation }: { citation: Citation }) {
  return (
    <>
      <p className="flex items-start gap-2 text-xs font-medium">
        <FileText className="mt-px size-3.5 shrink-0 text-primary" aria-hidden />
        <span className="[overflow-wrap:anywhere]">{sourceLabel(citation)}</span>
      </p>
      {citation.content === null ? (
        <p className="mt-2 text-sm text-muted-foreground">
          This document was deleted, so its text is no longer available.
        </p>
      ) : (
        <>
          {citation.quotes.map((quote, index) => (
            <blockquote
              key={index}
              className="mt-2 border-l-2 border-primary/40 pl-3 text-sm [overflow-wrap:anywhere]"
            >
              {quote.replaceAll("\\n", " ").replace(/\s+/g, " ").trim()}
            </blockquote>
          ))}
          <details className="group mt-2">
            <summary className="w-fit cursor-pointer text-xs text-muted-foreground hover:text-foreground">
              Show the whole passage
            </summary>
            <div className="mt-2 max-h-72 overflow-y-auto rounded-md bg-muted/50 p-3">
              <PassageText text={citation.content} quotes={citation.quotes} />
            </div>
          </details>
        </>
      )}
    </>
  );
}
