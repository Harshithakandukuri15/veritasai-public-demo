import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./demo-tests",
  timeout: 60000,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: process.env.VERITASAI_REMOTE_TEST_URL,
    browserName: "chromium",
    viewport: {
      width: 1440,
      height: 1000
    }
  }
});
