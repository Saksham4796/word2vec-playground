import { chromium, expect } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";
const root = process.cwd(),
  executablePath =
    process.env.CHROME_PATH ||
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({ executablePath, headless: true });
const results = [],
  errors = [],
  network = [];
async function check(name, fn) {
  const start = performance.now();
  await fn();
  results.push({ name, milliseconds: Math.round(performance.now() - start) });
  console.log("PASS " + name);
}
try {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
    colorScheme: "light",
  });
  const page = await context.newPage();
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  await check(
    "GitHub Pages subdirectory uses local assets and defers pretrained data",
    async () => {
      page.on("request", (r) => network.push(r.url()));
      await page.goto("http://127.0.0.1:4173/docs/");
      await expect(page.locator("#mini-model")).toBeVisible();
      expect(
        network.every(
          (u) =>
            u.startsWith("http://127.0.0.1:4173/") || u.startsWith("data:"),
        ),
      ).toBeTruthy();
      expect(network.some((u) => /vectors|\.w2v|text8/.test(u))).toBeFalsy();
      expect(await page.locator(".katex").count()).toBeGreaterThan(30);
      expect(await page.locator(".katex-error").count()).toBe(0);
    },
  );
  await check(
    "Public mode accepts only the exact fixed Text8 corpus",
    async () => {
      await page
        .locator("#text8-file")
        .setInputFiles({
          name: "wrong.json",
          mimeType: "application/json",
          buffer: Buffer.from('{"tokens":["wrong"]}'),
        });
      await expect(page.locator("#text8-status")).toContainText(
        "not the exact",
      );
      await page
        .locator("#text8-file")
        .setInputFiles(path.join(root, "data/prepared/text8.json"));
      await expect(page.locator("#train-start")).toBeEnabled();
    },
  );
  await check(
    "Context radius, boundaries, center selection and CBOW pair generation",
    async () => {
      await page.locator("#context-sentence").fill("the cat sleeps");
      await expect(page.locator(".word-token")).toHaveCount(3);
      await expect(page.locator("#window-pairs .pair")).toHaveCount(2);
      await page.locator('[data-mode="cbow"]').click();
      await expect(page.locator("#window-pairs .pair")).toHaveCount(1);
      await page.locator('[data-index="1"]').click();
      await expect(page.locator("#window-pairs")).toContainText("the + sleeps");
      await page.locator("#window-radius").fill("1");
      await page.locator("#dynamic-window").check();
      await expect(page.locator("#example-count")).toHaveText("(3)");
      await page.locator("#context-sentence").fill("");
      await expect(page.locator("#sentence-tokens")).toContainText(
        "Enter at least two words",
      );
      await page
        .locator("#sentence-preset")
        .selectOption({ label: "The quick brown fox" });
      await page.locator('[data-mode="skipgram"]').click();
    },
  );
  await check("Context animation advances, pauses and resets", async () => {
    await page.locator("#window-speed").fill("250");
    await page.locator("#window-play").click();
    await page.waitForTimeout(550);
    await page.locator("#window-play").click();
    const position = await page.locator("#window-position").textContent();
    await page.waitForTimeout(350);
    expect(await page.locator("#window-position").textContent()).toBe(position);
    await page.locator("#window-reset").click();
    await expect(page.locator("#window-position")).toContainText(
      "Position 1 of 9",
    );
  });
  await check(
    "Five self-check questions give immediate explanations and reset",
    async () => {
      for (const [i, a] of [0, 1, 0, 2, 1].entries()) {
        await page
          .locator(`[data-question="${i}"][data-answer="${a}"]`)
          .click();
        await expect(page.locator(`#quiz-feedback-${i}`)).toContainText(
          "Correct.",
        );
      }
      await expect(page.locator("#quiz-score")).toContainText("5 correct");
      await page.locator("#quiz-reset").click();
      await expect(page.locator("#quiz-score")).toContainText("0 of 5");
    },
  );
  await check(
    "Theme, keyboard navigation and responsive mobile layout",
    async () => {
      await page.locator("#theme-toggle").click();
      await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
      await page.locator("#theme-toggle").click();
      await page.locator("#home").scrollIntoViewIfNeeded();
      await page.screenshot({ path: "screenshots/desktop-public.png" });
      await page.setViewportSize({ width: 390, height: 844 });
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({ path: "screenshots/mobile-public.png" });
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBeTruthy();
      await page.keyboard.press("Tab");
      expect(
        await page.evaluate(() => document.activeElement !== document.body),
      ).toBeTruthy();
    },
  );
  await context.close();
  const offline = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
    colorScheme: "light",
  });
  const p = await offline.newPage();
  const offlineRequests = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  p.on("request", (r) => {
    if (/^https?:/.test(r.url())) offlineRequests.push(r.url());
  });
  await offline.setOffline(true);
  await check(
    "Standalone opens via file:// with network disabled and local math/fonts/workers",
    async () => {
      await p.goto("file://" + root + "/dist/word2vec-playground.html");
      await expect(p.locator("#train-start")).toBeEnabled();
      await expect(p.locator("#hero-plot canvas")).toBeVisible();
      expect(await p.locator(".katex").count()).toBeGreaterThan(30);
      await p.screenshot({ path: "screenshots/desktop-offline.png" });
    },
  );
  await check(
    "Full 50,000-entry dataset loads and performs exact worker search offline",
    async () => {
      await p.locator("#load-embeddings").click();
      await expect(p.locator("#model-status")).toContainText("50,000", {
        timeout: 60000,
      });
      await p.locator("#neighbor-word").fill("cat");
      await p.locator("#find-neighbors").click();
      await expect(p.locator("#neighbor-results")).toContainText("0.7609");
      await p.locator("#solve-analogy").click();
      await expect(p.locator("#analogy-answer")).toHaveText("queen");
    },
  );
  await check(
    "Desktop context and analogy screenshots, dark mode and mobile no overflow",
    async () => {
      await p.locator("#context").scrollIntoViewIfNeeded();
      await p.addStyleTag({
        content:
          ".site-header,.reading-progress,.skip-link{visibility:hidden!important}",
      });
      await p
        .locator("#context")
        .screenshot({ path: "screenshots/desktop-context.png" });
      await p.locator("#analogies").scrollIntoViewIfNeeded();
      await p
        .locator("#analogies")
        .screenshot({ path: "screenshots/desktop-analogy.png" });
      await p.addStyleTag({
        content: ".site-header,.reading-progress{visibility:visible!important}",
      });
      await p.locator("#theme-toggle").click();
      await p.evaluate(() => window.scrollTo(0, 0));
      await p.screenshot({ path: "screenshots/desktop-dark.png" });
      await p.locator("#theme-toggle").click();
      await p.setViewportSize({ width: 390, height: 844 });
      await p.evaluate(() => window.scrollTo(0, 0));
      await p.screenshot({ path: "screenshots/mobile-offline.png" });
      expect(
        await p.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      ).toBeTruthy();
      await p.addStyleTag({
        content:
          ".site-header,.reading-progress,.skip-link{visibility:hidden!important}",
      });
      await p
        .locator("#context")
        .screenshot({ path: "screenshots/mobile-context.png" });
      await p
        .locator("#analogies")
        .screenshot({ path: "screenshots/mobile-analogy.png" });
    },
  );
  await check(
    "Offline runtime makes zero HTTP requests and has zero console errors",
    async () => {
      expect(offlineRequests).toEqual([]);
      expect(errors).toEqual([]);
    },
  );
  const memory = await p.evaluate(() =>
    performance.memory
      ? {
          usedJSHeapSize: performance.memory.usedJSHeapSize,
          totalJSHeapSize: performance.memory.totalJSHeapSize,
          jsHeapSizeLimit: performance.memory.jsHeapSizeLimit,
        }
      : null,
  );
  await fs.mkdir("test-results", { recursive: true });
  await fs.writeFile(
    "test-results/browser-report.json",
    JSON.stringify(
      {
        browser: await browser.version(),
        checks: results,
        errors,
        publicRequests: network,
        offlineHttpRequests: offlineRequests,
        memory,
        limitations:
          "Heap figures are Chromium estimates and not full browser/process peak memory.",
      },
      null,
      2,
    ),
  );
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  await browser.close();
}
