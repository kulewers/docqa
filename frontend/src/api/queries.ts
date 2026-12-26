/** Everything the pages load or change, with its place in the cache. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError, getJson, jsonBody, send } from "./client";
import type { Conversation, ConversationWithTurns, Document, SearchResult, User } from "./types";

export const keys = {
  me: ["me"],
  documents: ["documents"],
  conversations: ["conversations"],
  conversation: (id: string) => ["conversations", id],
} as const;

/** The logged-in user, or null. */
export function useMe() {
  return useQuery({
    queryKey: keys.me,
    queryFn: async () => {
      try {
        return await getJson<User>("/auth/me");
      } catch (error) {
        if (error instanceof ApiError && error.status === 401) return null;
        throw error;
      }
    },
    staleTime: Infinity,
  });
}

export function useLogin() {
  return useMutation({
    mutationFn: async (account: { email: string; password: string; isNew: boolean }) => {
      const body = jsonBody({ email: account.email, password: account.password });
      if (account.isNew) await send("/auth/register", body);
      return (await (await send("/auth/login", body)).json()) as User;
    },
  });
}

const isWorking = (document: Document) =>
  document.status === "pending" || document.status === "processing";

export function useDocuments() {
  return useQuery({
    queryKey: keys.documents,
    queryFn: () => getJson<Document[]>("/documents"),
    // Ask again while the worker is busy with one of them.
    refetchInterval: (query) => (query.state.data?.some(isWorking) ? 1500 : false),
  });
}

export function useUpload() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (file: File) => {
      const form = new FormData();
      form.append("file", file);
      const response = await send("/documents", { method: "POST", body: form });
      return {
        document: (await response.json()) as Document,
        isNew: response.status === 202,
      };
    },
    onSettled: () => client.invalidateQueries({ queryKey: keys.documents }),
  });
}

export function useDeleteDocument() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => send(`/documents/${id}`, { method: "DELETE" }),
    onSettled: () =>
      Promise.all([
        client.invalidateQueries({ queryKey: keys.documents }),
        // Its quotes are gone from the conversations too.
        client.invalidateQueries({ queryKey: keys.conversations }),
      ]),
  });
}

export function useConversations() {
  return useQuery({
    queryKey: keys.conversations,
    queryFn: () => getJson<Conversation[]>("/conversations"),
  });
}

export function useConversation(id: string | undefined) {
  return useQuery({
    queryKey: keys.conversation(id ?? ""),
    queryFn: () => getJson<ConversationWithTurns>(`/conversations/${id}`),
    enabled: id !== undefined,
  });
}

export function useCreateConversation() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async () =>
      (await (await send("/conversations", { method: "POST" })).json()) as Conversation,
    onSuccess: () => client.invalidateQueries({ queryKey: keys.conversations, exact: true }),
  });
}

export function useDeleteConversation() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => send(`/conversations/${id}`, { method: "DELETE" }),
    onSuccess: (_, id) => client.removeQueries({ queryKey: keys.conversation(id) }),
    onSettled: () => client.invalidateQueries({ queryKey: keys.conversations, exact: true }),
  });
}

export function useSearch() {
  return useMutation({
    mutationFn: async (query: string) =>
      (await (await send("/search", jsonBody({ query, limit: 10 }))).json()) as SearchResult[],
  });
}
