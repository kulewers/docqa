import { ask, expect, newLogin, test, upload } from "./fixtures";

test("an answer can be stopped, and is not saved", async ({ app }) => {
  await upload(app, "stop.md", "# Pump\n\nThe X200 pump weighs 14 kg. This is the file to stop.");
  await app.goto("/chat");
  await ask(app, "Tell me everything about the X200 pump.");
  // The text grows while the model writes.
  await expect(app.getByText("It weighs 14 kg. It weighs 14 kg.")).toBeVisible();
  await app.getByRole("button", { name: "Stop" }).click();
  await expect(app.getByRole("alert")).toContainText("Stopped. This answer was not saved.");

  await app.reload();
  await expect(app.getByLabel("Your question")).toBeVisible();
  await expect(app.getByRole("article")).toHaveCount(0);
});

test("a question can be repeated after the model was unavailable", async ({ app }) => {
  await upload(app, "oil.md", "# Oil\n\nThe X200 pump needs no oil.");
  await app.goto("/chat");
  await ask(app, "Does the X200 pump need oil?");
  await expect(app.getByRole("alert")).toContainText("The language model is unavailable right now");
  await app.getByRole("button", { name: "Try again" }).click();
  await expect(app.getByText("No, it needs no oil.")).toBeVisible();
  await expect(app.getByRole("alert")).toHaveCount(0);
});

test("deleting a document takes its text out of the conversation", async ({ app }) => {
  await upload(app, "warranty.md", "# Warranty\n\nThe X200 pump has a 24 month warranty.");
  await app.goto("/chat");
  await ask(app, "How long is the warranty of the X200 pump?");
  await expect(app.getByRole("blockquote")).toHaveText("24 month warranty");
  await expect(app).toHaveURL(/\/chat\/.+/);
  const address = app.url();

  await app.getByRole("link", { name: "Documents" }).click();
  await app.getByRole("button", { name: "Delete warranty.md" }).click();
  await app.getByRole("alertdialog").getByRole("button", { name: "Delete" }).click();
  await expect(app.getByText("warranty.md")).toHaveCount(0);

  await app.goto(address);
  await expect(app.getByText("The warranty is 24 months.")).toBeVisible();
  await expect(app.getByText("This document was deleted")).toBeVisible();
  await expect(app.getByRole("blockquote")).toHaveCount(0);
});

test("another user sees neither the documents nor the conversation", async ({
  app,
  browser,
  baseURL,
}) => {
  await upload(app, "private.md", "# Pump\n\nThe X200 pump weighs 14 kg. This is private.");
  await app.goto("/chat");
  await ask(app, "How heavy is the X200 pump?");
  await expect(app.getByRole("region", { name: "Sources" })).toBeVisible();

  const context = await browser.newContext({
    storageState: await newLogin(browser, baseURL ?? ""),
  });
  const other = await context.newPage();
  await other.goto(app.url());
  await expect(other.getByRole("alert")).toContainText("This conversation does not exist.");
  await other.goto("/documents");
  await expect(other.getByText("You have no documents yet.")).toBeVisible();
  await context.close();
});

test("HTML in a document is shown as text and never runs", async ({ app }) => {
  const attack = `<img src="x" onerror="document.title='attacked'">`;
  await upload(app, "attack.md", `# Safety\n\nThe zebra manual says ${attack} on page one.`);
  await app.getByRole("link", { name: "Search" }).click();
  await app.getByLabel("Search your documents").fill("zebra manual");
  await app.getByLabel("Search your documents").press("Enter");
  await expect(app.getByRole("listitem").filter({ hasText: attack })).toBeVisible();
  await expect(app.locator("main img")).toHaveCount(0);
  await expect(app).toHaveTitle("DocQA");
});

test("on a phone, the list of conversations opens and closes", async ({ app }) => {
  await app.setViewportSize({ width: 390, height: 844 });
  await app.goto("/chat");
  const list = app.getByRole("navigation", { name: "Conversations" });
  await expect(list).toBeHidden();
  await app.getByRole("button", { name: "Conversations" }).click();
  await expect(list).toBeVisible();
  // The first one is the button. Conversations without an answer have the same name.
  await list.getByRole("link", { name: "New conversation" }).first().click();
  await expect(list).toBeHidden();
  // Nothing is wider than the screen.
  const width = await app.evaluate(() => document.documentElement.scrollWidth);
  expect(width).toBeLessThanOrEqual(390);
});
