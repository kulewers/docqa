import { Plus } from "lucide-react";
import { NavLink, useNavigate } from "react-router";

import { useConversations, useDeleteConversation } from "@/api/queries";
import { DeleteButton } from "@/components/DeleteButton";
import { ErrorAlert } from "@/components/ErrorAlert";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

import { useAnswerStore } from "./context";

export function ConversationList({ currentId }: { currentId?: string }) {
  const conversations = useConversations();
  const remove = useDeleteConversation();
  const answers = useAnswerStore();
  const navigate = useNavigate();

  function onDelete(id: string) {
    remove.mutate(id, {
      onSuccess: () => {
        answers.discard(id);
        if (id === currentId) void navigate("/chat");
      },
    });
  }

  return (
    <nav aria-label="Conversations" className="flex h-full flex-col gap-3 p-3">
      <Button asChild variant="outline" className="justify-start">
        <NavLink to="/chat" end>
          <Plus /> New conversation
        </NavLink>
      </Button>
      {remove.error && <ErrorAlert error={remove.error} />}
      {conversations.error && (
        <ErrorAlert error={conversations.error} onRetry={() => void conversations.refetch()} />
      )}
      {conversations.isPending && <Skeleton className="h-8" />}
      <ul className="min-h-0 flex-1 space-y-0.5 overflow-y-auto">
        {conversations.data?.map(({ id, title }) => {
          const name = title ?? "New conversation";
          return (
            <li key={id} className="group/item flex items-center gap-1">
              <NavLink
                to={`/chat/${id}`}
                title={name}
                className="min-w-0 flex-1 truncate rounded-md px-2.5 py-1.5 text-sm text-muted-foreground hover:bg-accent hover:text-foreground aria-[current=page]:bg-accent aria-[current=page]:font-medium aria-[current=page]:text-foreground"
              >
                {name}
              </NavLink>
              <DeleteButton
                name={name}
                consequence="All its questions and answers are deleted. This cannot be undone."
                onConfirm={() => onDelete(id)}
                className="text-muted-foreground md:opacity-0 md:group-focus-within/item:opacity-100 md:group-hover/item:opacity-100"
              />
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
