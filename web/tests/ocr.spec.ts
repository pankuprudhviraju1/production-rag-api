import { test, expect, type Page } from "@playwright/test";

// Render the fixture in Chromium so the tests need no saved scans or system OCR.
async function invoice(
  page: Page,
  type: "image/png" | "image/jpeg",
  blank = false,
) {
  const data = await page.evaluate(
    ({ type, blank }) => {
      const canvas = document.createElement("canvas");
      canvas.width = 1280;
      canvas.height = 720;
      const ctx = canvas.getContext("2d")!;
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "black";
      ctx.font = "60px Arial, sans-serif";
      if (!blank) {
        const lines = [
          "Invoice number: 73458",
          "Order number: 82673",
          "Amount due: $480.00",
          "Amount paid: $225.00",
        ];
        lines.forEach((line, i) => ctx.fillText(line, 100, 160 + i * 125));
      }
      return canvas.toDataURL(type, 0.98).split(",")[1];
    },
    { type, blank },
  );
  return Buffer.from(data, "base64");
}

// A native cover page followed by a JPEG-only page with no text layer.
// Each Latin-1 character represents one PDF byte, including stream offsets.
function scannedPdf(jpeg: Buffer, coverText: boolean) {
  function stream(data: string, attrs = "") {
    return `<< ${attrs} /Length ${data.length} >>\nstream\n${data}\nendstream`;
  }
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 640 360] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    stream(
      !coverText
        ? ""
        : "BT /F1 16 Tf 24 TL 48 290 Td (Dispatch region: West) Tj T* " +
            "(The next page is a scan of a printed invoice.) Tj T* " +
            "(Check each number against the original document before filing.) Tj ET",
    ),
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 640 360] /Resources << /XObject << /Scan 7 0 R >> >> /Contents 8 0 R >>",
    stream(
      jpeg.toString("latin1"),
      "/Type /XObject /Subtype /Image /Width 1280 /Height 720 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
    ),
    stream("q 640 0 0 360 0 0 cm /Scan Do Q"),
  ];
  let pdf = "%PDF-1.4\n";
  const offsets = objects.map((body, i) => {
    const offset = String(pdf.length).padStart(10, "0");
    pdf += `${i + 1} 0 obj\n${body}\nendobj\n`;
    return `${offset} 00000 n \n`;
  });
  const xref = pdf.length;
  const count = objects.length + 1;
  pdf += `xref\n0 ${count}\n0000000000 65535 f \n${offsets.join("")}`;
  pdf += `trailer\n<< /Root 1 0 R /Size ${count} >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(pdf, "latin1");
}

async function ask(
  page: Page,
  question: string,
  expected: string,
  name: string,
  number: number,
  recognized = true,
) {
  const input = page.getByRole("textbox", { name: "Question" });
  await input.fill(question);
  await input.press("Enter");
  const turn = page
    .locator(".turn")
    .filter({ has: page.getByText(question, { exact: true }) });
  await expect(turn.locator(".answer > p").first()).toHaveText(expected, {
    timeout: 30_000,
  });
  const source = turn.locator("button.source");
  await expect(source).toContainText(`${name} · p. ${number}`);
  await source.click();
  await expect(page.locator("dialog mark")).toHaveText(expected);
  const preview = page.getByText("View original scan", { exact: true });
  if (!recognized) {
    await expect(preview).toHaveCount(0);
  } else {
    await preview.click();
    await expect(
      page.getByRole("img", { name: name + ", page " + number }),
    ).toBeVisible();
  }
  await page.keyboard.press("Escape");
}

test.beforeEach(async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto("/");
  await expect(page.locator("aside button.upload")).toBeEnabled({
    timeout: 30_000,
  });
});

for (const kind of ["png", "jpg", "scan", "mixed"] as const) {
  test(`OCR a ${kind} and cite only the requested value`, async ({ page }) => {
    const pdf = kind === "mixed" || kind === "scan";
    const name = "ocr-" + kind + (pdf ? ".pdf" : "." + kind);
    const format = kind === "png" ? "image/png" : "image/jpeg";
    const bytes = await invoice(page, format);
    const buffer = pdf ? scannedPdf(bytes, kind === "mixed") : bytes;
    const sent = page.waitForRequest(
      (req) => req.method() === "POST" && req.url().includes("/api/documents"),
    );
    await page.locator('input[type="file"]').setInputFiles({
      name,
      mimeType: pdf ? "application/pdf" : format,
      buffer,
    });
    await expect(page.getByRole("button", { name: "Search in" })).toContainText(
      name,
      { timeout: 75_000 },
    );
    const request = await sent;
    expect(new URL(request.url()).pathname).toBe("/api/documents/ocr");
    const payload = request.postDataJSON();
    expect(Object.keys(payload).sort()).toEqual([
      "filename",
      "ocr_pages",
      "pages",
    ]);
    expect(payload.ocr_pages).toEqual([pdf ? 2 : 1]);
    if (kind === "scan") expect(payload.pages[0]).toBe("");
    if (pdf) {
      await ask(page, "What is the invoice number?", "73458", name, 2);
      if (kind === "mixed")
        await ask(page, "What is the dispatch region?", "West", name, 1, false);
    } else {
      await ask(page, "What is the order number?", "82673", name, 1);
    }

    // The local end-to-end server shares its library across browser tests.
    await page.getByRole("button", { name: "Library" }).click();
    const remove = page.getByRole("button", { name: "Remove " + name });
    await remove.click();
    await page.getByRole("button", { name: "Remove", exact: true }).click();
    await expect(remove).toHaveCount(0);
  });
}

test("an empty scan gives a readable error and no indexed document", async ({
  page,
}) => {
  await page.locator('input[type="file"]').setInputFiles({
    name: "blank.png",
    mimeType: "image/png",
    buffer: await invoice(page, "image/png", true),
  });
  await expect(page.getByRole("alert")).toContainText(/no readable text/i, {
    timeout: 75_000,
  });
  await expect(
    page.locator("button.file").filter({ hasText: "blank.png" }),
  ).toHaveCount(0);
});
