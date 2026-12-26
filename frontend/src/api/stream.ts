import type { AnswerEvent } from "./types";

/**
 * Reads server-sent events from a response. The browser's own EventSource can only send GET requests,
 * and asking a question is a POST.
 */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<AnswerEvent> {
  const reader = body.getReader();
  // Keeps the bytes of a character that is split between two chunks.
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        const event = parseEvent(block);
        if (event) yield event;
      }
    }
  } finally {
    // Also runs when the caller stops early. The server then stops the model.
    await reader.cancel().catch(() => undefined);
  }
}

function parseEvent(block: string): AnswerEvent | null {
  let type = "";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event: ")) type = line.slice("event: ".length);
    if (line.startsWith("data: ")) data.push(line.slice("data: ".length));
  }
  // The server sends comments while it waits, to keep the connection open.
  if (!type || data.length === 0) return null;
  return { type, data: JSON.parse(data.join("\n")) as unknown } as AnswerEvent;
}
