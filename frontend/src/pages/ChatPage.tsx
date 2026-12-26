import { MessagesSquare } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";

import { ApiError } from "@/api/client";
import { useConversation, useCreateConversation, useDocuments } from "@/api/queries";
import { ConversationList } from "@/chat/ConversationList";
import { useAnswerStore, useOpenAnswer } from "@/chat/context";
import { OpenExchange, StoredExchange } from "@/chat/Exchange";
import { QuestionForm } from "@/chat/QuestionForm";
import { ErrorAlert } from "@/components/ErrorAlert";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

export function ChatPage() {
  const { conversationId } = useParams();
  const [showList, setShowList] = useState(false);
  return (
    <div className="flex h-full min-h-0">
      <aside
        // On a phone the list covers the conversation, and choosing one closes it.
        onClick={(event) => {
          if ((event.target as Element).closest("a")) setShowList(false);
        }}
        className={`${showList ? "block" : "hidden"} w-full shrink-0 border-r bg-sidebar md:block md:w-64`}
      >
        <ConversationList currentId={conversationId} />
      </aside>
      <div className={`${showList ? "hidden" : "flex"} min-w-0 flex-1 flex-col md:flex`}>
        <div className="border-b p-2 md:hidden">
          <Button variant="ghost" size="sm" onClick={() => setShowList(true)}>
            <MessagesSquare /> Conversations
          </Button>
        </div>
        {/* The key gives every conversation its own scroll position and text field. */}
        <ConversationView key={conversationId ?? "new"} conversationId={conversationId} />
      </div>
    </div>
  );
}

function ConversationView({ conversationId }: { conversationId?: string }) {
  const conversation = useConversation(conversationId);
  const create = useCreateConversation();
  const answers = useAnswerStore();
  const openAnswer = useOpenAnswer(conversationId);
  const navigate = useNavigate();
  const isBusy =
    create.isPending || openAnswer?.status === "waiting" || openAnswer?.status === "writing";

  async function ask(question: string) {
    let id = conversationId;
    if (id === undefined) {
      try {
        id = (await create.mutateAsync()).id;
      } catch {
        return; // Shown below through `create.error`.
      }
    }
    void answers.ask(id, question);
    if (id !== conversationId) void navigate(`/chat/${id}`);
  }

  const turns = conversation.data?.turns ?? [];
  const scroller = useStickToBottom([turns.length, openAnswer]);

  if (conversation.error) {
    const isMissing =
      conversation.error instanceof ApiError && [404, 422].includes(conversation.error.status);
    return (
      <div className="mx-auto w-full max-w-3xl p-4">
        <ErrorAlert
          error={isMissing ? "This conversation does not exist." : conversation.error}
          onRetry={isMissing ? undefined : () => void conversation.refetch()}
        />
      </div>
    );
  }

  return (
    <>
      <div {...scroller} className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-8 p-4 md:py-8">
          {conversationId === undefined && <Welcome />}
          {conversationId !== undefined && conversation.isPending && !openAnswer && (
            <Skeleton className="h-24" />
          )}
          {turns.map((turn) => (
            <StoredExchange key={turn.id} turn={turn} />
          ))}
          {openAnswer && (
            <OpenExchange answer={openAnswer} onRetry={() => void ask(openAnswer.question)} />
          )}
          {create.error && <ErrorAlert error={create.error} />}
        </div>
      </div>
      <div className="mx-auto w-full max-w-3xl p-4 pt-2">
        <QuestionForm
          isBusy={isBusy}
          onAsk={(question) => void ask(question)}
          onStop={conversationId === undefined ? undefined : () => answers.stop(conversationId)}
        />
      </div>
    </>
  );
}

function Welcome() {
  const documents = useDocuments();
  const hasDocuments = documents.data?.some(({ status }) => status === "ready");
  return (
    <div className="space-y-2 py-12 text-center">
      <h1 className="text-xl font-semibold">What do you want to know?</h1>
      <p className="text-sm text-balance text-muted-foreground">
        Answers come only from your documents and quote the passages they are based on.
      </p>
      {documents.data && !hasDocuments && (
        <p className="pt-2 text-sm">
          There is nothing to search yet.{" "}
          <Link to="/documents" className="font-medium text-primary underline underline-offset-4">
            Upload a document
          </Link>
        </p>
      )}
    </div>
  );
}

/** Follows new text, unless the user has scrolled up to read something. */
function useStickToBottom(content: unknown[]) {
  const ref = useRef<HTMLDivElement>(null);
  const isAtBottom = useRef(true);
  useEffect(() => {
    if (ref.current && isAtBottom.current) ref.current.scrollTop = ref.current.scrollHeight;
    // eslint-disable-next-line react-hooks/exhaustive-deps -- The caller says what counts as new.
  }, content);
  return {
    ref,
    onScroll: () => {
      const element = ref.current;
      if (element) {
        const distance = element.scrollHeight - element.scrollTop - element.clientHeight;
        isAtBottom.current = distance < 80;
      }
    },
  };
}
