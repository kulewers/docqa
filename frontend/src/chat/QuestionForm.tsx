import { ArrowUp, Square } from "lucide-react";
import { useState, type KeyboardEvent } from "react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";

const MAX_LENGTH = 1000; // The same limit as in the API.

interface Props {
  isBusy: boolean;
  onAsk: (question: string) => void;
  onStop?: () => void;
}

export function QuestionForm({ isBusy, onAsk, onStop }: Props) {
  const [question, setQuestion] = useState("");
  const canSend = !isBusy && question.trim() !== "";

  function submit() {
    if (!canSend) return;
    onAsk(question.trim());
    setQuestion("");
  }

  function onKeyDown(event: KeyboardEvent) {
    // While composing, for example in Japanese, Enter chooses a word and does not send.
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form
      className="flex items-end gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <Textarea
        aria-label="Your question"
        placeholder="Ask your documents…"
        autoFocus
        rows={1}
        maxLength={MAX_LENGTH}
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        onKeyDown={onKeyDown}
        className="max-h-40 min-h-10 resize-none"
      />
      {isBusy && onStop ? (
        <Button type="button" size="icon-lg" variant="outline" aria-label="Stop" onClick={onStop}>
          <Square />
        </Button>
      ) : (
        <Button type="submit" size="icon-lg" aria-label="Ask" disabled={!canSend}>
          <ArrowUp />
        </Button>
      )}
    </form>
  );
}
