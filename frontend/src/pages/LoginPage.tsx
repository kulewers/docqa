import { useQueryClient } from "@tanstack/react-query";
import { useState, type SubmitEvent } from "react";

import { useLogin } from "@/api/queries";
import { useAnswerStore } from "@/chat/context";
import { switchUser } from "@/chat/session";
import { ErrorAlert } from "@/components/ErrorAlert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

export function LoginPage() {
  const [isNew, setNew] = useState(false);
  const login = useLogin();
  const client = useQueryClient();
  const answers = useAnswerStore();

  function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    login.mutate(
      {
        email: form.get("email") as string,
        password: form.get("password") as string,
        isNew,
      },
      { onSuccess: (user) => switchUser(client, answers, user) },
    );
  }

  return (
    <main className="grid min-h-dvh place-items-center p-4">
      <Card className="w-full max-w-sm">
        <CardHeader>
          <CardTitle>
            <h1>{isNew ? "Create an account" : "Log in to DocQA"}</h1>
          </CardTitle>
          <CardDescription>
            Ask your documents, and see where the answers come from.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form className="space-y-4" onSubmit={submit}>
            <div className="space-y-2">
              <Label htmlFor="email">Email address</Label>
              <Input id="email" name="email" type="email" autoComplete="email" required />
            </div>
            <div className="space-y-2">
              <Label htmlFor="password">Password</Label>
              <Input
                id="password"
                name="password"
                type="password"
                autoComplete={isNew ? "new-password" : "current-password"}
                minLength={isNew ? 10 : undefined}
                maxLength={128}
                aria-describedby={isNew ? "password-hint" : undefined}
                required
              />
              {isNew && (
                <p id="password-hint" className="text-xs text-muted-foreground">
                  At least 10 characters
                </p>
              )}
            </div>
            {login.error && <ErrorAlert error={login.error} />}
            <Button type="submit" className="w-full" disabled={login.isPending}>
              {isNew ? "Create account" : "Log in"}
            </Button>
          </form>
          <Button
            variant="link"
            className="mt-2 w-full"
            onClick={() => {
              setNew(!isNew);
              login.reset();
            }}
          >
            {isNew ? "I already have an account" : "Create an account"}
          </Button>
        </CardContent>
      </Card>
    </main>
  );
}
