/** Names for the generated types. Run `npm run api:types` after a change to the API. */
import type { components } from "./schema";

type Schemas = components["schemas"];

export type User = Schemas["UserOut"];
export type Document = Schemas["DocumentOut"];
export type SearchResult = Schemas["SearchResult"];
export type Conversation = Schemas["ConversationOut"];
export type ConversationWithTurns = Schemas["ConversationWithTurns"];
export type Turn = Schemas["TurnOut"];
export type Citation = Schemas["Citation"];

/** What the answer stream sends. OpenAPI cannot describe these events, so they are written by hand. */
export type AnswerEvent =
  | { type: "searching"; data: { queries: string[] } }
  | {
      type: "start";
      data: Pick<Turn, "standalone_question" | "answerable" | "citations">;
    }
  | { type: "text"; data: { text: string } }
  | { type: "done"; data: Turn }
  | { type: "error"; data: { detail: string } };
