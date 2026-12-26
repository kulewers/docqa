import { vi } from "vitest";

import type { AnswerEvent, Turn } from "@/api/types";

type Reply = Response | Promise<Response>;
type Handler = (init: RequestInit) => Reply;

export const json = (body: unknown, status = 200) => Response.json(body, { status });
export const problem = (status: number, detail: string) => json({ detail }, status);

/** Replaces `fetch`. The keys look like `GET /api/documents`. Other requests fail the test. */
export function stubApi(handlers: Record<string, Handler>) {
  const mock = vi.fn(async (path: string, init: RequestInit = {}) => {
    const name = `${init.method ?? "GET"} ${path}`;
    const handler = handlers[name];
    if (!handler) throw new Error(`Unexpected request: ${name}`);
    return handler(init);
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

/** An answer stream that the test controls event by event. */
export function controlledStream(signal?: AbortSignal | null) {
  let controller: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start: (c) => void (controller = c) });
  signal?.addEventListener("abort", () => {
    controller.error(new DOMException("Aborted", "AbortError"));
  });
  return {
    response: new Response(body),
    send: ({ type, data }: AnswerEvent) => {
      const text = `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
      controller.enqueue(new TextEncoder().encode(text));
    },
    close: () => controller.close(),
  };
}

export function turn(change: Partial<Turn> = {}): Turn {
  return {
    id: "turn-1",
    question: "How heavy is it?",
    standalone_question: "How heavy is it?",
    answerable: true,
    answer: "It weighs 14 kg.",
    citations: [],
    created_at: "2026-01-01T00:00:00Z",
    ...change,
  };
}
