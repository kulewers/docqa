import { CircleAlert, CircleCheck, LoaderCircle, Upload } from "lucide-react";
import { useRef, useState } from "react";

import { useDeleteDocument, useDocuments, useUpload } from "@/api/queries";
import type { Document } from "@/api/types";
import { DeleteButton } from "@/components/DeleteButton";
import { ErrorAlert } from "@/components/ErrorAlert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

export function DocumentsPage() {
  const documents = useDocuments();
  const remove = useDeleteDocument();
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-4 md:py-8">
      <h1 className="text-xl font-semibold">Documents</h1>
      <UploadArea />
      {remove.error && <ErrorAlert error={remove.error} />}
      {documents.error && (
        <ErrorAlert error={documents.error} onRetry={() => void documents.refetch()} />
      )}
      {documents.isPending && <Skeleton className="h-16" />}
      {documents.data?.length === 0 && (
        <p className="py-8 text-center text-sm text-muted-foreground">You have no documents yet.</p>
      )}
      <ul className="divide-y rounded-lg border empty:hidden">
        {documents.data?.map((document) => (
          <li key={document.id} className="flex items-center gap-3 p-3">
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium" title={document.filename}>
                {document.filename}
              </p>
              <p className="text-xs text-muted-foreground">
                {new Date(document.created_at).toLocaleString()}
              </p>
              {document.error && <p className="mt-1 text-sm text-destructive">{document.error}</p>}
            </div>
            <Status status={document.status} />
            <DeleteButton
              name={document.filename}
              consequence="It can no longer be searched, and its quotes disappear from your conversations. The answers stay."
              onConfirm={() => remove.mutate(document.id)}
            />
          </li>
        ))}
      </ul>
    </div>
  );
}

function Status({ status }: { status: Document["status"] }) {
  switch (status) {
    case "ready":
      return (
        <Badge variant="secondary">
          <CircleCheck /> Ready
        </Badge>
      );
    case "failed":
      return (
        <Badge variant="destructive">
          <CircleAlert /> Failed
        </Badge>
      );
    default:
      return (
        <Badge variant="outline">
          <LoaderCircle className="animate-spin" /> Processing
        </Badge>
      );
  }
}

function UploadArea() {
  const upload = useUpload();
  const input = useRef<HTMLInputElement>(null);
  const [isDragging, setDragging] = useState(false);
  const [problems, setProblems] = useState<string[]>([]);

  async function uploadAll(files: File[]) {
    setProblems([]);
    // One after the other, so that many large files do not compete for the connection.
    for (const file of files) {
      try {
        const { isNew } = await upload.mutateAsync(file);
        if (!isNew) setProblems((old) => [...old, `${file.name}: you already have this file.`]);
      } catch (error) {
        const reason = error instanceof Error ? error.message : "Upload failed";
        setProblems((old) => [...old, `${file.name}: ${reason}.`.replace(/\.\.$/, ".")]);
      }
    }
  }

  return (
    <div className="space-y-3">
      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          if (!upload.isPending) void uploadAll([...event.dataTransfer.files]);
        }}
        className={`flex flex-col items-center gap-3 rounded-lg border-2 border-dashed p-8 text-center transition-colors ${
          isDragging ? "border-primary bg-primary/5" : ""
        }`}
      >
        <p className="text-sm text-muted-foreground">Drop PDF or Markdown files here, or</p>
        <Button onClick={() => input.current?.click()} disabled={upload.isPending}>
          {upload.isPending ? <LoaderCircle className="animate-spin" /> : <Upload />}
          {upload.isPending ? `Uploading ${upload.variables.name}` : "Choose files"}
        </Button>
        <input
          ref={input}
          type="file"
          multiple
          accept=".pdf,.md,.markdown"
          aria-label="Files to upload"
          className="hidden"
          onChange={(event) => {
            void uploadAll([...(event.target.files ?? [])]);
            event.target.value = ""; // So that the same file can be chosen again.
          }}
        />
      </div>
      {problems.map((problem) => (
        <ErrorAlert key={problem} error={problem} />
      ))}
    </div>
  );
}
