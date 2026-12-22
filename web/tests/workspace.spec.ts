import { test, expect, type Page } from "@playwright/test";
import path from "node:path";

async function capture(page: Page, name: string) {
  if (process.env.CAPTURE_DIR) {
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({
      path: path.join(process.env.CAPTURE_DIR, name + ".png"),
      animations: "disabled",
    });
  }
}
test("ask, inspect the source, leave feedback and review the benchmark", async ({
  page,
}) => {
  await page.goto("/");
  const sample = page.getByText("What is the daily meal allowance for travel?");
  await expect(sample).toBeVisible();
  await capture(page, "workspace");
  await sample.click();
  await expect(page.getByText("$65 per person", { exact: true })).toBeVisible();
  await page
    .getByRole("button", { name: /Fieldwork Handbook.pdf · p. 2/ })
    .click();
  await expect(page.locator("mark")).toHaveText("$65 per person");
  await capture(page, "citation");
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "View retrieval" }).click();
  await expect(page.getByText(/Logit/).first()).toBeVisible();
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByRole("button", { name: "Helpful", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Helpful", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Analytics" }).click();
  await expect(page.getByText("Retrieval benchmark")).toBeVisible();
  await expect(page.getByText(/1 helpful/)).toBeVisible();
  await capture(page, "analytics");
});

test("mobile sidebar, retrieval strategy and a question without evidence", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByText(/daily meal allowance/)).toBeVisible();
  await capture(page, "mobile");
  await page.getByRole("button", { name: "Open sidebar" }).click();
  await page.getByRole("button", { name: "New chat" }).click();
  await page.getByRole("button", { name: "Search method" }).click();
  await page.getByRole("button", { name: /Vector.*Match/ }).click();
  await page
    .getByRole("textbox", { name: "Question" })
    .fill("Does Fieldwork offer pet insurance?");
  await page.getByRole("button", { name: "Send question" }).click();
  await expect(page.getByText(/I don't know/)).toBeVisible();
  await expect(page.locator(".source")).toHaveCount(0);
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
});

test("remove a document, upload a PDF and search inside it", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Library" }).click();
  await page.getByRole("button", { name: /Remove Fieldwork/ }).click();
  await page.getByRole("button", { name: "Remove", exact: true }).click();
  await expect(page.getByText("Load sample handbook")).toBeVisible();
  await page
    .locator('input[type="file"]')
    .setInputFiles("../examples/Fieldwork Handbook.pdf");
  await expect(page.getByRole("button", { name: "Search in" })).toContainText(
    "Fieldwork Handbook",
  );
  await page
    .getByRole("textbox", { name: "Question" })
    .fill("How many paid vacation days do I get?");
  await page.keyboard.press("Enter");
  await expect(
    page.getByText("22 paid vacation days", { exact: true }),
  ).toBeVisible();
});
