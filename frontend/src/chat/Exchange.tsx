import { Search, SearchX } from "lucide-react";

import type { Turn } from "@/api/types";
import { ErrorAlert } from "@/components/ErrorAlert";

import type { OpenAnswer } from "./answers";
import { Citations } from "./Citations";

function Question({ text }: { text: string }) {
  return (
    <div className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-primary px-4 py-2 text-sm whitespace-pre-wrap text-primary-foreground [overflow-wrap:anywhere]">
      {text}
    </div>
  );
}

/** Shows how a follow-up was understood, because a wrong rewrite explains a wrong answer. */
function SearchedFor({ question, standalone }: { question: string; standalone?: string }) {
  if (!standalone || standalone === question) return null;
  return (
    <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
      <Search className="mt-px size-3.5 shrink-0" aria-hidden />
      <span>Searched for: {standalone}</span>
    </p>
  );
}

function AnswerText({ text, answerable }: { text: string; answerable?: boolean }) {
  return (
    <div className="flex items-start gap-2">
      {answerable === false && (
        <SearchX className="mt-1 size-4 shrink-0 text-muted-foreground" aria-hidden />
      )}
      <p
        className={`leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere] ${
          answerable === false ? "text-muted-foreground" : ""
        }`}
      >
        {text}
      </p>
    </div>
  );
}

export function StoredExchange({ turn }: { turn: Turn }) {
  return (
    <article className="space-y-3">
      <Question text={turn.question} />
      <SearchedFor question={turn.question} standalone={turn.standalone_question} />
      <AnswerText text={turn.answer} answerable={turn.answerable} />
      <Citations citations={turn.citations} />
    </article>
  );
}

export function OpenExchange({ answer, onRetry }: { answer: OpenAnswer; onRetry: () => void }) {
  return (
    <article className="space-y-3">
      <Question text={answer.question} />
      <SearchedFor question={answer.question} standalone={answer.standaloneQuestion} />
      {/* Screen readers wait until the answer is complete instead of reading every piece. */}
      <div aria-live="polite" aria-busy={answer.status !== "failed"} className="space-y-3">
        {answer.status === "waiting" && (
          <div className="animate-pulse space-y-1 text-sm text-muted-foreground">
            <p>Searching your documents…</p>
            {answer.searches.map((query) => (
              <p key={query} className="[overflow-wrap:anywhere]">
                Also searching for: {query}
              </p>
            ))}
          </div>
        )}
        {answer.text && <AnswerText text={answer.text} answerable={answer.answerable} />}
        <Citations citations={answer.citations} />
        {answer.status === "failed" && (
          <ErrorAlert error={answer.error ?? "Something went wrong."} onRetry={onRetry} />
        )}
      </div>
    </article>
  );
}
