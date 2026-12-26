import { createContext, use, useSyncExternalStore } from "react";

import type { AnswerStore } from "./answers";

export const AnswerStoreContext = createContext<AnswerStore | null>(null);

export function useAnswerStore(): AnswerStore {
  const store = use(AnswerStoreContext);
  if (!store) throw new Error("AnswerStoreContext is missing");
  return store;
}

export function useOpenAnswer(conversationId: string | undefined) {
  const store = useAnswerStore();
  return useSyncExternalStore(store.subscribe, () =>
    conversationId === undefined ? undefined : store.get(conversationId),
  );
}
