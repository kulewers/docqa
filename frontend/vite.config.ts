import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: {
    // The browser sees one address, as in production, so the login cookie needs no cross-site rules.
    proxy: { "/api": process.env.DOCQA_API_URL ?? "http://127.0.0.1:8000" },
  },
  // The files in e2e belong to Playwright.
  test: { environment: "jsdom", setupFiles: "./src/test/setup.ts", include: ["src/**/*.test.*"] },
});
