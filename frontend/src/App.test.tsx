import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test } from "vitest";

import type { Turn } from "@/api/types";
import { controlledStream, json, problem, stubApi, turn } from "@/test/api";

import { App } from "./App";

const USER = { id: "u1", email: "ada@example.com" };
const ME = "GET /api/auth/me";
const PUMP = {
  id: "d1",
  filename: "pump.md",
  status: "ready",
  error: null,
  created_at: "2026-01-01T00:00:00Z",
};
const CITATION = {
  document_id: "d1",
  filename: "pump.md",
  page_number: 3,
  heading: "Weight",
  content: "The pump weighs 14 kg without packaging.",
  quotes: ["weighs 14 kg"],
};

function open(path: string) {
  window.history.replaceState(null, "", path);
  render(<App />);
  return userEvent.setup();
}

test("a visitor logs in, and a wrong password is explained", async () => {
  let attempts = 0;
  stubApi({
    [ME]: () => problem(401, "Not logged in"),
    "POST /api/auth/login": () =>
      attempts++ === 0 ? problem(401, "Wrong email address or password") : json(USER),
    "GET /api/documents": () => json([]),
  });
  const user = open("/documents");
  await user.type(await screen.findByLabelText("Email address"), USER.email);
  await user.type(screen.getByLabelText("Password"), "correct horse{Enter}");
  expect(await screen.findByRole("alert")).toHaveTextContent("Wrong email address or password");

  await user.click(screen.getByRole("button", { name: "Log in" }));
  expect(await screen.findByText("You have no documents yet.")).toBeVisible();
});

test("the first question starts a conversation and shows the answer with its source", async () => {
  let stream: ReturnType<typeof controlledStream> | undefined;
  const conversation = { id: "c1", title: null, created_at: "", updated_at: "" };
  let turns: Turn[] = [];
  stubApi({
    [ME]: () => json(USER),
    "GET /api/documents": () => json([PUMP]),
    "GET /api/conversations": () => json([]),
    "POST /api/conversations": () => json(conversation, 201),
    "GET /api/conversations/c1": () => json({ ...conversation, turns }),
    "POST /api/conversations/c1/questions": (init) => {
      expect(init.body).toBe('{"question":"How heavy?"}');
      stream = controlledStream(init.signal);
      return stream.response;
    },
  });
  const user = open("/");
  await user.type(await screen.findByLabelText("Your question"), "How heavy?{Enter}");
  expect(await screen.findByText("Searching your documents…")).toBeVisible();
  expect(window.location.pathname).toBe("/chat/c1");

  stream?.send({ type: "searching", data: { queries: ["pump weight"] } });
  expect(await screen.findByText("Also searching for: pump weight")).toBeVisible();

  stream?.send({
    type: "start",
    data: { standalone_question: "How heavy?", answerable: true, citations: [CITATION] },
  });
  stream?.send({ type: "text", data: { text: "It weighs 14 kg." } });
  expect(await screen.findByText("It weighs 14 kg.")).toBeVisible();
  const sources = within(screen.getByRole("region", { name: "Sources" }));
  expect(sources.getByText("pump.md · page 3 · Weight")).toBeVisible();
  expect(sources.getByText("weighs 14 kg", { selector: "mark" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Stop" })).toBeVisible();

  const stored = turn({
    question: "How heavy?",
    standalone_question: "How heavy?",
    citations: [CITATION],
  });
  turns = [stored];
  stream?.send({ type: "done", data: stored });
  expect(await screen.findByRole("button", { name: "Ask" })).toBeVisible();
  expect(screen.getAllByText("It weighs 14 kg.")).toHaveLength(1);
});

test("text from a document is never treated as HTML", async () => {
  const attack = '<img src=x onerror="alert(1)">';
  stubApi({
    [ME]: () => json(USER),
    "GET /api/conversations": () => json([]),
    "GET /api/conversations/c1": () =>
      json({
        id: "c1",
        title: attack,
        turns: [turn({ answer: attack, citations: [{ ...CITATION, content: attack }] })],
      }),
  });
  open("/chat/c1");
  expect((await screen.findAllByText(attack)).length).toBeGreaterThan(0);
  expect(document.querySelector("img")).toBeNull();
});

test("a deleted source is explained", async () => {
  stubApi({
    [ME]: () => json(USER),
    "GET /api/conversations": () => json([]),
    "GET /api/conversations/c1": () =>
      json({
        id: "c1",
        turns: [turn({ citations: [{ ...CITATION, content: null, quotes: [] }] })],
      }),
  });
  open("/chat/c1");
  expect(await screen.findByText(/This document was deleted/)).toBeVisible();
});

test("documents show why they failed, and deleting asks first", async () => {
  let documents = [{ ...PUMP, status: "failed", error: "No text found" }];
  const api = stubApi({
    [ME]: () => json(USER),
    "GET /api/documents": () => json(documents),
    "DELETE /api/documents/d1": () => {
      documents = [];
      return new Response(null, { status: 204 });
    },
  });
  const user = open("/documents");
  expect(await screen.findByText("No text found")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Delete pump.md" }));
  expect(api).not.toHaveBeenCalledWith("/api/documents/d1", expect.anything());
  await user.click(await screen.findByRole("button", { name: "Delete" }));
  expect(await screen.findByText("You have no documents yet.")).toBeVisible();
});

test("one refused file does not stop the others", async () => {
  const names: string[] = [];
  stubApi({
    [ME]: () => json(USER),
    "GET /api/documents": () => json([]),
    "POST /api/documents": (init) => {
      const file = (init.body as FormData).get("file") as File;
      names.push(file.name);
      return file.name === "a.md" ? problem(415, "Only PDF and Markdown") : json(PUMP, 202);
    },
  });
  const user = open("/documents");
  await user.upload(await screen.findByLabelText("Files to upload"), [
    new File(["a"], "a.md"),
    new File(["b"], "b.md"),
  ]);
  expect(await screen.findByText("a.md: Only PDF and Markdown.")).toBeVisible();
  expect(names).toEqual(["a.md", "b.md"]);
});

test("logging out removes everything of this user", async () => {
  stubApi({
    [ME]: () => json(USER),
    "GET /api/documents": () => json([PUMP]),
    "POST /api/auth/logout": () => new Response(null, { status: 204 }),
  });
  const user = open("/documents");
  expect(await screen.findByText("pump.md")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Log out" }));
  expect(await screen.findByRole("button", { name: "Log in" })).toBeVisible();
  expect(screen.queryByText("pump.md")).toBeNull();
});

test("an expired login brings back the login page", async () => {
  stubApi({
    [ME]: () => json(USER),
    "GET /api/documents": () => problem(401, "Not logged in"),
  });
  open("/documents");
  expect(await screen.findByRole("button", { name: "Log in" })).toBeVisible();
});

test("the next user never sees the previous one's data", async () => {
  let isExpired = false;
  stubApi({
    [ME]: () => json(USER),
    // After the new login this never answers, so only old data could be shown.
    "GET /api/documents": () => (isExpired ? new Promise(() => undefined) : json([PUMP])),
    "DELETE /api/documents/d1": () => {
      isExpired = true;
      return problem(401, "Not logged in");
    },
    "POST /api/auth/login": () => json({ id: "u2", email: "bob@example.com" }),
  });
  const user = open("/documents");
  await user.click(await screen.findByRole("button", { name: "Delete pump.md" }));
  await user.click(await screen.findByRole("button", { name: "Delete" }));
  await user.type(await screen.findByLabelText("Email address"), "bob@example.com");
  await user.type(screen.getByLabelText("Password"), "correct horse{Enter}");
  expect(await screen.findByText("bob@example.com")).toBeInTheDocument();
  expect(screen.queryByText("pump.md")).toBeNull();
});

test("too many attempts are explained, although the proxy sends plain text", async () => {
  stubApi({
    [ME]: () => problem(401, "Not logged in"),
    "POST /api/auth/login": () => new Response("Too Many Requests", { status: 429 }),
  });
  const user = open("/");
  await user.type(await screen.findByLabelText("Email address"), USER.email);
  await user.type(screen.getByLabelText("Password"), "correct horse{Enter}");
  expect(await screen.findByRole("alert")).toHaveTextContent("Please wait a minute");
});
