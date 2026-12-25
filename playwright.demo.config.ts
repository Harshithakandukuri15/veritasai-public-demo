import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./demo-tests",
  timeout: 60000,
  workers: 1,
  reporter: [
    ["list"],
    ["json", {
      outputFile: "../outputs/release/demo_browser_results.json"
    }]
  ],
  use: {
    baseURL: "http://127.0.0.1:4174",
    browserName: "chromium",
    viewport: { width: 1440, height: 1000 }
  },
  webServer: {
    command: "npm run preview -- --port 4174",
    url: "http://127.0.0.1:4174",
    reuseExistingServer: false,
    timeout: 30000
  }
});
