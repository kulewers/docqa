import type { QueryClient } from "@tanstack/react-query";

import { keys } from "@/api/queries";
import type { User } from "@/api/types";

import type { AnswerStore } from "./answers";

/** Logs a user in or out in the interface. Nothing of the previous user may stay behind. */
export function switchUser(cache: QueryClient, answers: AnswerStore, user: User | null): void {
  answers.clear();
  // The pages listen to the entry of the user, so that one is changed and not removed.
  cache.removeQueries({ predicate: ({ queryKey }) => queryKey[0] !== keys.me[0] });
  cache.setQueryData(keys.me, user);
}
