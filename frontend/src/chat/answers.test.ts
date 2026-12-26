import { QueryClient } from "@tanstack/react-query";
import { beforeEach, expect, test, vi } from "vitest";

import { keys } from "@/api/queries";
import type { AnswerEvent, ConversationWithTurns } from "@/api/types";
import { controlledStream, problem, stubApi, turn } from "@/test/api";

import { AnswerStore } from "./answers";

const ASK = "POST /api/conversations/c1/questions";
let cache: QueryClient;
let store: AnswerStore;

beforeEach(() => {
  cache = new QueryClient();
  store = new AnswerStore(cache);
});

function openStream() {
  let stream: ReturnType<typeof controlledStream> | undefined;
  const mock = stubApi({
    [ASK]: (init) => {
      stream = controlledStream(init.signal);
      return stream.response;
    },
  });
  const asked = store.ask("c1", "How heavy?");
  if (!stream) throw new Error("Nothing was asked");
  return { stream, asked, mock };
}

const START: AnswerEvent = {
  type: "start",
  data: { standalone_question: "How heavy is the pump?", answerable: true, citations: [] },
};

test("an answer grows, and the stored turn then replaces it", async () => {
  cache.setQueryData(keys.conversation("c1"), { id: "c1", turns: [] });
  const { stream, asked } = openStream();
  expect(store.get("c1")).toMatchObject({ status: "waiting", question: "How heavy?" });

  stream.send(START);
  stream.send({ type: "text", data: { text: "It weighs " } });
  stream.send({ type: "text", data: { text: "14 kg." } });
  await vi.waitFor(() => expect(store.get("c1")?.text).toBe("It weighs 14 kg."));
  expect(store.get("c1")).toMatchObject({ status: "writing", answerable: true });

  stream.send({ type: "done", data: turn() });
  await asked;
  expect(store.get("c1")).toBeUndefined();
  expect(cache.getQueryData<ConversationWithTurns>(keys.conversation("c1"))?.turns).toEqual([
    turn(),
  ]);
});

test("a stream that ends without `done` is a failure", async () => {
  const { stream, asked } = openStream();
  stream.send(START);
  stream.send({ type: "text", data: { text: "It wei" } });
  stream.close();
  await asked;
  expect(store.get("c1")).toMatchObject({ status: "failed", text: "It wei" });
  expect(store.get("c1")?.error).toMatch(/connection was lost/);
});

test("errors of the server are shown", async () => {
  const { stream, asked } = openStream();
  stream.send(START);
  stream.send({ type: "error", data: { detail: "The model stopped" } });
  await asked;
  expect(store.get("c1")).toMatchObject({ status: "failed", error: "The model stopped" });

  stubApi({ [ASK]: () => problem(503, "The model is not reachable") });
  await store.ask("c1", "Again?");
  expect(store.get("c1")).toMatchObject({
    status: "failed",
    question: "Again?",
    error: "The model is not reachable",
  });
});

test("only one question at a time, and stopping aborts the request", async () => {
  const { asked, mock } = openStream();
  await store.ask("c1", "Another one?");
  expect(mock).toHaveBeenCalledTimes(1);

  store.stop("c1");
  await asked;
  expect(store.get("c1")?.error).toMatch(/Stopped/);
});

test("after logging out, a running answer cannot come back", async () => {
  const { stream, asked, mock } = openStream();
  stream.send(START);
  await vi.waitFor(() => expect(store.get("c1")?.status).toBe("writing"));
  store.clear();
  await asked;
  expect(mock.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
  expect(store.get("c1")).toBeUndefined();
});

test("an ended login leads back to the login page", async () => {
  cache.setQueryData(keys.me, { id: "u1", email: "a@example.com" });
  stubApi({ [ASK]: () => problem(401, "Not logged in") });
  await store.ask("c1", "How heavy?");
  expect(cache.getQueryData(keys.me)).toBeNull();
});
