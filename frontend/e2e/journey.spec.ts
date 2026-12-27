import { ask, expect, newAccount, test, upload } from "./fixtures";

test("from a new account to a cited answer, and back after a new login", async ({ page }) => {
  const account = newAccount();
  await page.goto("/");
  await page.getByRole("button", { name: "Create an account" }).click();
  await page.getByLabel("Email address").fill(account.email);
  await page.getByLabel("Password").fill(account.password);
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByText("There is nothing to search yet.")).toBeVisible();

  await upload(page, "pump.md", "# Weight\n\nThe X200 pump weighs 14 kg without packaging.");

  await page.getByRole("link", { name: "Chat" }).click();
  await ask(page, "How heavy is the X200 pump?");
  await expect(page.getByText("It weighs 14 kg.", { exact: true })).toBeVisible();
  const sources = page.getByRole("region", { name: "Sources" });
  await expect(sources.getByText("pump.md · Weight")).toBeVisible();
  await sources.getByText("Show the whole passage").click();
  await expect(sources.locator("mark")).toHaveText("weighs 14 kg");

  // A follow-up shows how it was understood.
  await ask(page, "And how heavy is it?");
  await expect(page.getByText("Searched for: How heavy is the X200 pump?")).toBeVisible();

  await ask(page, "Who is the CEO of the company?");
  await expect(page.getByText("I could not find an answer to this")).toBeVisible();

  // Everything is stored: another login shows the same conversation.
  const address = page.url();
  await page.getByRole("button", { name: "Log out" }).click();
  await expect(page.getByRole("heading", { name: "Log in to DocQA" })).toBeVisible();
  await page.goto(address);
  await page.getByLabel("Email address").fill(account.email);
  await page.getByLabel("Password").fill(account.password);
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page.getByRole("article")).toHaveCount(3);
  await expect(page.getByRole("article").first()).toContainText("It weighs 14 kg.");
});
