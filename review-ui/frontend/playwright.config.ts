import { defineConfig } from "@playwright/test";
export default defineConfig({
  testMatch: "studio.spec.ts",
  use: { channel: "chrome", headless: true },
});
