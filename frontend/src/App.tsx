import {
  MutationCache,
  QueryCache,
  QueryClient,
  QueryClientProvider,
  useQueryClient,
} from "@tanstack/react-query";
import { FileText, LogOut, MessagesSquare, Search } from "lucide-react";
import { useState } from "react";
import { BrowserRouter, Navigate, NavLink, Outlet, Route, Routes } from "react-router";

import { ApiError, send } from "@/api/client";
import { keys, useMe } from "@/api/queries";
import { switchUser } from "@/chat/session";
import type { User } from "@/api/types";
import { AnswerStore } from "@/chat/answers";
import { AnswerStoreContext, useAnswerStore } from "@/chat/context";
import { ErrorAlert } from "@/components/ErrorAlert";
import { Button } from "@/components/ui/button";
import { ChatPage } from "@/pages/ChatPage";
import { DocumentsPage } from "@/pages/DocumentsPage";
import { LoginPage } from "@/pages/LoginPage";
import { SearchPage } from "@/pages/SearchPage";

function createQueryClient(): QueryClient {
  // A login can end at any time. Whichever request notices it first brings back the login page.
  const onError = (error: Error) => {
    if (error instanceof ApiError && error.status === 401) client.setQueryData(keys.me, null);
  };
  const client = new QueryClient({
    queryCache: new QueryCache({ onError }),
    mutationCache: new MutationCache({ onError }),
    defaultOptions: {
      queries: {
        // Asking again helps when the server is unavailable, not when it refuses.
        retry: (count, error) =>
          count < 2 && error instanceof ApiError && (error.status === 0 || error.status >= 500),
      },
    },
  });
  return client;
}

export function App() {
  const [client] = useState(createQueryClient);
  const [answers] = useState(() => new AnswerStore(client));
  return (
    <QueryClientProvider client={client}>
      <AnswerStoreContext value={answers}>
        <BrowserRouter>
          <LoginGate />
        </BrowserRouter>
      </AnswerStoreContext>
    </QueryClientProvider>
  );
}

function LoginGate() {
  const me = useMe();
  if (me.error) {
    return (
      <main className="mx-auto max-w-md p-8">
        <ErrorAlert error={me.error} onRetry={() => void me.refetch()} />
      </main>
    );
  }
  if (me.isPending) return null;
  if (me.data === null) return <LoginPage />;
  return (
    // The key starts afresh when another user logs in.
    <Routes key={me.data.id}>
      <Route element={<Layout user={me.data} />}>
        <Route path="/chat/:conversationId?" element={<ChatPage />} />
        <Route path="/documents" element={<DocumentsPage />} />
        <Route path="/search" element={<SearchPage />} />
        <Route path="*" element={<Navigate to="/chat" replace />} />
      </Route>
    </Routes>
  );
}

const PAGES = [
  { to: "/chat", label: "Chat", Icon: MessagesSquare },
  { to: "/documents", label: "Documents", Icon: FileText },
  { to: "/search", label: "Search", Icon: Search },
];

function Layout({ user }: { user: User }) {
  const client = useQueryClient();
  const answers = useAnswerStore();
  const [error, setError] = useState<string>();

  async function logOut() {
    try {
      await send("/auth/logout", { method: "POST" });
    } catch {
      // Hiding the pages now would look like a logout, while the login still works.
      setError("Logging out failed. Please try again.");
      return;
    }
    switchUser(client, answers, null);
  }

  return (
    <div className="flex h-dvh flex-col">
      <header className="flex items-center gap-1 border-b px-2 py-2 sm:gap-2 sm:px-4">
        <span className="mr-2 hidden font-semibold sm:inline">DocQA</span>
        <nav aria-label="Pages" className="flex gap-1">
          {PAGES.map(({ to, label, Icon }) => (
            <Button key={to} asChild variant="ghost" size="sm">
              <NavLink
                to={to}
                className="text-muted-foreground aria-[current=page]:bg-accent aria-[current=page]:text-foreground"
              >
                <Icon aria-hidden /> {label}
              </NavLink>
            </Button>
          ))}
        </nav>
        <span className="ml-auto hidden truncate text-xs text-muted-foreground md:inline">
          {user.email}
        </span>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="Log out"
          title="Log out"
          className="ml-auto md:ml-0"
          onClick={() => void logOut()}
        >
          <LogOut />
        </Button>
      </header>
      {error && <ErrorAlert error={error} />}
      <main className="min-h-0 flex-1 overflow-y-auto">
        <Outlet />
      </main>
    </div>
  );
}
