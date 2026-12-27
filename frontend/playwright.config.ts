import { defineConfig, devices } from "@playwright/test";

const isCI = !!process.env.CI;

/** Needs the running stack of compose.e2e.yaml. */
export default defineConfig({
  testDir: "e2e",
  // One after the other: all tests share the rate limits of one visitor.
  workers: 1,
  forbidOnly: isCI,
  // No retries. A test that passes only sometimes should be noticed.
  retries: 0,
  reporter: isCI ? [["github"], ["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: process.env.DOCQA_STACK_URL ?? "https://localhost",
    // The certificate is self-signed.
    ignoreHTTPSErrors: true,
    // A recording of every step, to see afterwards what went wrong.
    trace: "retain-on-failure",
  },
  projects: [
    { name: "chromium", use: devices["Desktop Chrome"] },
    // The main path is enough to notice differences between browsers.
    { name: "firefox", use: devices["Desktop Firefox"], testMatch: "journey.spec.ts" },
    { name: "webkit", use: devices["Desktop Safari"], testMatch: "journey.spec.ts" },
  ],
});
