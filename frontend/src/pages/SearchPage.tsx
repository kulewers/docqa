import { Search } from "lucide-react";
import { useState } from "react";

import { useSearch } from "@/api/queries";
import { ErrorAlert } from "@/components/ErrorAlert";
import { PassageText, sourceLabel } from "@/components/PassageText";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

export function SearchPage() {
  const [query, setQuery] = useState("");
  const search = useSearch();
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-4 md:py-8">
      <div className="space-y-1">
        <h1 className="text-xl font-semibold">Search</h1>
        <p className="text-sm text-muted-foreground">
          Shows matching passages directly. It also works when the language model does not.
        </p>
      </div>
      <form
        role="search"
        className="flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          if (query.trim()) search.mutate(query.trim());
        }}
      >
        <Input
          aria-label="Search your documents"
          autoFocus
          maxLength={1000}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <Button type="submit" disabled={search.isPending || !query.trim()}>
          <Search /> Search
        </Button>
      </form>
      {search.error && <ErrorAlert error={search.error} />}
      {search.data?.length === 0 && (
        <p className="py-8 text-center text-sm text-muted-foreground">
          Nothing found. Are your documents ready?
        </p>
      )}
      <ol className="space-y-3">
        {search.data?.map((result) => (
          <li key={result.chunk_id} className="space-y-2 rounded-lg border bg-card p-4">
            <p className="text-xs font-medium [overflow-wrap:anywhere]">{sourceLabel(result)}</p>
            <PassageText text={result.content} />
          </li>
        ))}
      </ol>
    </div>
  );
}
