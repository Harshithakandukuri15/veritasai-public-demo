import { test, expect } from "@playwright/test";

const modules = [
  "Overview",
  "Research Studio",
  "Scientific Search",
  "Knowledge Graph",
  "Evidence Verification",
  "Scientific Corpus",
  "AI Evaluation",
  "Observability",
  "MCP Integration",
  "System Reports"
];

test.beforeEach(async ({ page }) => {
  await page.route("**/api/**", route => route.abort());
  await page.goto("/");
});

test("recorded mode is clearly disclosed", async ({ page }) => {
  await expect(page.getByText(
    "PUBLIC DEMONSTRATION",
    { exact: true }
  )).toBeVisible();

  await expect(page.getByText(
    "Recorded demo",
    { exact: true }
  )).toBeVisible();

  await expect(page.locator(".kpi").first())
    .toContainText("100");
});

for (const name of modules) {
  test(`public module: ${name}`, async ({ page }) => {
    await page.getByRole("navigation")
      .getByRole("button", {
        name, exact: true
      }).click();

    await expect(page.getByRole("heading", {
      name, exact: true, level: 1
    })).toBeVisible();

    await expect(page.locator(".loading"))
      .toHaveCount(0);

    await expect(page.locator(".error-box"))
      .toHaveCount(0);
  });
}

test("recorded research example", async ({ page }) => {
  await page.getByRole("navigation")
    .getByRole("button", {
      name: "Research Studio", exact: true
    }).click();

  await page.getByRole("button", {
    name: "Run research", exact: true
  }).click();

  await expect(page.locator(".research-answer"))
    .toBeVisible();
});

test("recorded scientific search", async ({ page }) => {
  await page.getByRole("navigation")
    .getByRole("button", {
      name: "Scientific Search", exact: true
    }).click();

  await page.getByRole("button", {
    name: "Search papers", exact: true
  }).click();

  await expect(page.locator(".paper").first())
    .toBeVisible();
});

test("recorded verification example", async ({ page }) => {
  await page.getByRole("navigation")
    .getByRole("button", {
      name: "Evidence Verification", exact: true
    }).click();

  await page.getByRole("button", {
    name: "Verify claim", exact: true
  }).click();

  await expect(page.locator(".assessment").first())
    .toBeVisible();
});

test("new questions are not falsely answered", async ({ page }) => {
  await page.getByRole("navigation")
    .getByRole("button", {
      name: "Research Studio", exact: true
    }).click();

  await page.getByRole("textbox", {
    name: "Research question"
  }).fill("An unsupported new research question");

  await page.getByRole("button", {
    name: "Run research", exact: true
  }).click();

  await expect(page.locator(".error-box"))
    .toContainText("recorded example only");

  await expect(page.locator(".research-answer"))
    .toHaveCount(0);
});
