import { expect, test } from "vitest";

import { readEvents } from "./stream";

function streamOf(bytes: Uint8Array, size: number, onCancel?: () => void) {
  let position = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (position >= bytes.length) {
        controller.close();
        return;
      }
      controller.enqueue(bytes.slice(position, position + size));
      position += size;
    },
    cancel: onCancel,
  });
}

const encode = (text: string) => new TextEncoder().encode(text);

test.each([1, 3, 1000])("reads events from chunks of %i bytes", async (size) => {
  const source =
    'event: text\ndata: {"text":"größer 重い"}\n\n: ping\n\nevent: text\ndata: {"text":"a\\n\\nb"}\n\n';
  const events = await Array.fromAsync(readEvents(streamOf(encode(source), size)));
  expect(events).toEqual([
    { type: "text", data: { text: "größer 重い" } },
    { type: "text", data: { text: "a\n\nb" } },
  ]);
});

test("ignores an event that was cut off", async () => {
  const events = await Array.fromAsync(readEvents(streamOf(encode('event: text\ndata: {"te'), 5)));
  expect(events).toEqual([]);
});

test("closes the connection when the caller stops early", async () => {
  let isCancelled = false;
  const source = encode('event: text\ndata: {"text":"a"}\n\n'.repeat(50));
  for await (const event of readEvents(streamOf(source, 40, () => (isCancelled = true)))) {
    expect(event.type).toBe("text");
    break;
  }
  expect(isCancelled).toBe(true);
});
