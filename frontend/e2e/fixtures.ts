import { randomUUID } from "node:crypto";

import { test as base, expect, type Browser, type Page } from "@playwright/test";

const PASSWORD = "correct horse";

export function newAccount() {
  return { email: `${randomUUID()}@example.com`, password: PASSWORD };
}

type StorageState = Awaited<ReturnType<Awaited<ReturnType<Browser["newContext"]>>["storageState"]>>;

/** Creates a user through the API and returns the login cookie. */
export async function newLogin(browser: Browser, baseURL: string): Promise<StorageState> {
  const context = await browser.newContext({ baseURL, ignoreHTTPSErrors: true });
  const account = newAccount();
  for (const step of ["register", "login"]) {
    const response = await context.request.post(`/api/auth/${step}`, { data: account });
    expect(response.ok(), `${step}: ${response.status()}`).toBe(true);
  }
  const state = await context.storageState();
  await context.close();
  return state;
}

interface TestFixtures {
  noBrowserErrors: undefined;
  /** A page of a user who is already logged in. */
  app: Page;
}

export const test = base.extend<TestFixtures, { login: StorageState }>({
  // One user for all tests of a worker, because registrations are limited.
  login: [
    async ({ browser }, use, info) => {
      await use(await newLogin(browser, info.project.use.baseURL ?? ""));
    },
    { scope: "worker" },
  ],

  app: async ({ page, context, login }, use) => {
    await context.addCookies(login.cookies);
    await use(page);
  },

  // Runs for every test. A blocked script or a crash in the page fails it, even if nobody looks.
  noBrowserErrors: [
    async ({ page }, use) => {
      const errors: string[] = [];
      page.on("pageerror", (error) => errors.push(error.message));
      page.on("console", (message) => {
        // Expected HTTP errors, such as 401 before the login, are logged by the browser too.
        const isHttpError = message.text().startsWith("Failed to load resource");
        if (message.type() === "error" && !isHttpError) errors.push(message.text());
      });
      await use(undefined);
      expect(errors).toEqual([]);
    },
    { auto: true },
  ],
});

export async function upload(page: Page, name: string, text: string): Promise<void> {
  await page.goto("/documents");
  await page
    .getByLabel("Files to upload")
    .setInputFiles({ name, mimeType: "text/markdown", buffer: Buffer.from(text) });
  const row = page.getByRole("listitem").filter({ hasText: name });
  await expect(row.getByText("Ready")).toBeVisible({ timeout: 30_000 });
}

export async function ask(page: Page, question: string): Promise<void> {
  await page.getByLabel("Your question").fill(question);
  await page.getByRole("button", { name: "Ask" }).click();
}

export { expect };
