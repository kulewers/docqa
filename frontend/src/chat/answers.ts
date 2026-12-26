import type { QueryClient } from "@tanstack/react-query";

import { ApiError, jsonBody, send } from "@/api/client";
import { keys } from "@/api/queries";
import { readEvents } from "@/api/stream";
import type { Citation, ConversationWithTurns, Turn } from "@/api/types";

/** An answer that is not stored yet: it is being written, or it broke off. */
export interface OpenAnswer {
  question: string;
  status: "waiting" | "writing" | "failed";
  /** Further searches that the model asked for, while it is still searching. */
  searches: string[];
  /** What was searched for. Known once the answer starts. */
  standaloneQuestion?: string;
  answerable?: boolean;
  citations: Citation[];
  text: string;
  error?: string;
}

const CONNECTION_LOST = "The connection was lost before the answer was complete.";
const STOPPED = "Stopped. This answer was not saved.";

/**
 * Holds the open answers outside the pages, one for each conversation. An answer therefore keeps
 * arriving while the user looks at another page.
 */
export class AnswerStore {
  private answers = new Map<string, OpenAnswer>();
  private readonly running = new Map<string, AbortController>();
  private readonly listeners = new Set<() => void>();

  constructor(private readonly cache: QueryClient) {}

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  get = (conversationId: string): OpenAnswer | undefined => this.answers.get(conversationId);

  /** Never throws: a failure becomes part of the answer. */
  async ask(conversationId: string, question: string): Promise<void> {
    if (this.running.has(conversationId)) return;
    const controller = new AbortController();
    this.running.set(conversationId, controller);
    let answer: OpenAnswer = { question, status: "waiting", searches: [], citations: [], text: "" };
    const update = (change: Partial<OpenAnswer>) => {
      // After `clear`, a late event must not bring back what belonged to another user.
      if (this.running.get(conversationId) !== controller) return;
      answer = { ...answer, ...change };
      this.set(conversationId, answer);
    };

    update({});
    try {
      const response = await send(`/conversations/${conversationId}/questions`, {
        ...jsonBody({ question }),
        signal: controller.signal,
      });
      if (!response.body) throw new Error("The response has no body");
      for await (const event of readEvents(response.body)) {
        switch (event.type) {
          case "searching":
            update({ searches: [...answer.searches, ...event.data.queries] });
            break;
          case "start":
            update({
              status: "writing",
              standaloneQuestion: event.data.standalone_question,
              answerable: event.data.answerable,
              citations: event.data.citations,
            });
            break;
          case "text":
            update({ text: answer.text + event.data.text });
            break;
          case "error":
            update({ status: "failed", error: event.data.detail });
            return;
          case "done":
            if (this.running.get(conversationId) === controller) {
              this.finish(conversationId, event.data);
            }
            return;
        }
      }
      update({ status: "failed", error: CONNECTION_LOST });
    } catch (error) {
      if (controller.signal.aborted) {
        update({ status: "failed", error: STOPPED });
      } else {
        if (error instanceof ApiError && error.status === 401) {
          this.cache.setQueryData(keys.me, null);
        }
        update({
          status: "failed",
          error: error instanceof ApiError ? error.message : CONNECTION_LOST,
        });
      }
    } finally {
      if (this.running.get(conversationId) === controller) this.running.delete(conversationId);
    }
  }

  stop(conversationId: string): void {
    this.running.get(conversationId)?.abort();
  }

  /** Stop and forget one answer, for example because its conversation was deleted. */
  discard(conversationId: string): void {
    const controller = this.running.get(conversationId);
    this.running.delete(conversationId);
    controller?.abort();
    this.set(conversationId, undefined);
  }

  /** Forget everything when the user logs out. */
  clear(): void {
    for (const id of [...this.answers.keys()]) this.discard(id);
  }

  private finish(conversationId: string, turn: Turn): void {
    // The stored turn replaces the open answer in one step, so nothing flickers.
    this.cache.setQueryData<ConversationWithTurns>(keys.conversation(conversationId), (old) =>
      old && !old.turns.some(({ id }) => id === turn.id)
        ? { ...old, turns: [...old.turns, turn] }
        : old,
    );
    this.set(conversationId, undefined);
    void this.cache.invalidateQueries({ queryKey: keys.conversations });
  }

  private set(conversationId: string, answer: OpenAnswer | undefined): void {
    if (answer) this.answers.set(conversationId, answer);
    else this.answers.delete(conversationId);
    for (const listener of this.listeners) listener();
  }
}
