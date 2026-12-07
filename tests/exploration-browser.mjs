import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import http from "node:http";
const cwd = process.cwd(),
  report = {
    date: new Date().toISOString(),
    checks: [],
    errors: [],
    timings: {},
  };
const browser = await chromium.launch({
  executablePath:
    process.env.CHROME_PATH ||
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
});
const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
});
const page = await context.newPage();
page.setDefaultTimeout(30000);
page.on("pageerror", (e) => report.errors.push(e.message));
const check = async (name, fn) => {
  const start = Date.now();
  await fn();
  report.checks.push({ name, passed: true, milliseconds: Date.now() - start });
  console.log("PASS " + name);
};
let server;
try {
  const start = Date.now();
  await context.route(/^https?:\/\//, (route) => route.abort());
  await check(
    "standalone opens through file:// with network blocked",
    async () => {
      await page.goto(
        pathToFileURL(path.join(cwd, "dist/word2vec-playground.html")).href,
        { waitUntil: "load", timeout: 120000 },
      );
      await page.waitForFunction(() => window.__playground?.explorer);
    },
  );
  report.timings.offlineInitialLoadMs = Date.now() - start;
  await check(
    "full genuine model loads in a worker, with all 50,000 entries searchable",
    async () => {
      const start = Date.now();
      await page.locator("#load-embeddings").click();
      await page.waitForFunction(
        () =>
          document
            .querySelector("#model-status")
            ?.textContent.includes("Ready · 50,000"),
        { timeout: 120000 },
      );
      await page
        .locator("#analogy-answer")
        .filter({ hasText: "queen" })
        .waitFor();
      assert.equal(
        await page.evaluate(
          () => window.__playground.explorer.getModel().vocabulary.length,
        ),
        50000,
      );
      assert.match(
        await page.locator("#space-caption").innerText(),
        /50,000 points/,
      );
      report.timings.fullModelLoadMs = Date.now() - start;
    },
  );
  await check(
    "original cosine and ranking match independent Python fixtures",
    async () => {
      const text = await page.locator("#neighbor-results").innerText();
      assert.match(text, /cats/);
      assert.match(text, /0\.8099/);
      assert.match(
        await page.locator("#similarity-results").innerText(),
        /0\.7609/,
      );
      assert.match(
        await page.locator("#pca-variance").innerText(),
        /PC1.*PC2.*PC3/,
      );
    },
  );
  await check(
    "full vocabulary autocomplete and multiword selection",
    async () => {
      const word = await page.evaluate(() =>
        window.__playground.explorer.getModel().vocabulary.at(-1),
      );
      await page.locator("#space-word").fill(word);
      await page.locator("#space-add").click();
      assert.ok(
        (await page.locator("#space-selected").innerText()).includes(word),
      );
      await page.locator("#space-word").fill("elect");
      assert.ok(
        (await page.locator("#vocabulary-suggestions option").count()) > 0,
      );
    },
  );
  await check("category filtering and real 2D/3D camera controls", async () => {
    await page.locator("#space-collection").selectOption({ label: "Animals" });
    assert.match(
      await page.locator("#space-caption").innerText(),
      /animals collection/,
    );
    const before = await page
      .locator("#embedding-space canvas")
      .evaluate((el) => el.toDataURL());
    await page.locator("#space-dimension").selectOption("3");
    const after = await page
      .locator("#embedding-space canvas")
      .evaluate((el) => el.toDataURL());
    assert.notEqual(before, after);
    await page.locator("#space-reset").click();
    await page.locator("#space-dimension").selectOption("2");
  });
  await check("projection exports a rendered PNG image", async () => {
    const event = page.waitForEvent("download");
    await page.locator("#space-export").click();
    const download = await event;
    assert.equal(download.suggestedFilename(), "word2vec-projection.png");
    assert.ok((await fs.stat(await download.path())).size > 1000);
  });
  await check(
    "exact least-cosine search and adjustable neighbors",
    async () => {
      await page.locator("#neighbor-count").selectOption("5");
      await page.locator("#neighbor-order").selectOption("least");
      await page.waitForFunction(
        () =>
          document.querySelectorAll("#neighbor-results tbody tr").length ===
            5 &&
          document.querySelector("#find-neighbors")?.disabled === false &&
          document
            .querySelector("#neighbor-results")
            .textContent.includes("-0."),
      );
      assert.match(await page.locator("#neighbor-results").innerText(), /-0\./);
      await page.locator("#neighbor-order").selectOption("nearest");
      await page.waitForFunction(
        () => document.querySelector("#find-neighbors")?.disabled === false,
      );
    },
  );
  await check(
    "unknown case-sensitive vocabulary entry shows useful error",
    async () => {
      await page.locator("#neighbor-word").fill("THIS_WORD_DOES_NOT_EXIST");
      await page.locator("#find-neighbors").click();
      await page
        .locator("#neighbor-error")
        .filter({ hasText: "case-sensitive" })
        .waitFor();
      await page.locator("#neighbor-word").fill("cat");
      await page.locator("#find-neighbors").click();
      await page.waitForFunction(
        () => document.querySelector("#find-neighbors")?.disabled === false,
      );
    },
  );
  await check(
    "pairwise similarity heatmap computes selected words",
    async () => {
      await page.locator("#matrix-words").fill("cat, dog, car");
      await page.locator("#compute-matrix").click();
      await page.waitForFunction(
        () =>
          document.querySelectorAll("#similarity-matrix tbody tr").length === 3,
      );
      assert.match(
        await page.locator("#similarity-matrix").innerText(),
        /0\.761/,
      );
    },
  );
  await check(
    "draggable cosine illustration has accessible numeric controls",
    async () => {
      await page.locator('[data-geometry="orthogonal"]').click();
      assert.match(
        await page.locator(".geometry-result").innerText(),
        /0\.0000/,
      );
      await page.locator('[data-geometry="opposite"]').click();
      assert.match(
        await page.locator(".geometry-result").innerText(),
        /-1\.0000/,
      );
    },
  );
  await check(
    "raw versus normalized analogy arithmetic uses original 300D values",
    async () => {
      await page.locator("#analogy-normalization").selectOption("raw");
      await page.waitForFunction(() =>
        document
          .querySelector("#analogy-results")
          ?.textContent.includes("0.7301"),
      );
      assert.equal(await page.locator("#analogy-answer").innerText(), "queen");
      await page.locator("#analogy-normalization").selectOption("normalized");
      await page.waitForFunction(() =>
        document
          .querySelector("#analogy-results")
          ?.textContent.includes("normalized-input"),
      );
      assert.ok(
        !(
          await page.locator("#analogy-results tbody tr").first().innerText()
        ).includes("0.7301"),
      );
    },
  );
  await check(
    "analogy arithmetic steps animate actual projected vectors in 2D and 3D",
    async () => {
      await page.locator("#animate-analogy").click();
      await page
        .locator("#analogy-step")
        .filter({ hasText: "3 · Add woman" })
        .waitFor();
      const before = await page
        .locator("#analogy-plot canvas")
        .evaluate((el) => el.toDataURL());
      await page.locator("#analogy-dimension").selectOption("3");
      const after = await page
        .locator("#analogy-plot canvas")
        .evaluate((el) => el.toDataURL());
      assert.notEqual(before, after);
      await page.locator("#analogy-dimension").selectOption("2");
    },
  );
  await check("relationship matrix uses actual displacements", async () => {
    await page
      .locator("#relationship-pairs")
      .fill("France, Paris\nGermany, Berlin");
    await page.locator("#compare-relationships").click();
    await page.waitForFunction(
      () =>
        document.querySelectorAll("#relationship-matrix tbody tr").length === 2,
    );
    assert.match(
      await page.locator("#relationship-matrix").innerText(),
      /1\.000/,
    );
  });
  await check(
    "all 300 original coordinates and distributions are inspectable",
    async () => {
      await page.locator("#inspect-vector").click();
      await page.waitForFunction(
        () =>
          document.querySelectorAll("#coordinate-values tbody tr").length ===
          300,
      );
      assert.equal(
        await page.locator("#coordinate-values tbody tr").count(),
        300,
      );
      assert.equal(
        await page
          .locator("#coordinate-distribution .histogram-bars span")
          .count(),
        40,
      );
      assert.match(
        await page.locator("#inspector-stats").innerText(),
        /Magnitude/,
      );
    },
  );
  await check(
    "individual original benchmark question computes actual candidates",
    async () => {
      await page.locator("#benchmark-guess").fill("Iraq");
      await page.locator("#benchmark-check").click();
      await page
        .locator("#benchmark-single")
        .filter({ hasText: "Published answer: Iraq" })
        .waitFor();
      assert.equal(await page.locator("#benchmark-single tbody tr").count(), 5);
    },
  );
  await check(
    "live benchmark batch reports actual eligible denominator and accuracy",
    async () => {
      await page.locator("#benchmark-run").click();
      await page.waitForFunction(
        () =>
          !document.querySelector("#benchmark-run").disabled &&
          document
            .querySelector("#benchmark-results")
            .textContent.includes("25 / 25"),
        { timeout: 60000 },
      );
      const expected = JSON.parse(
        await fs.readFile("data/prepared/benchmark-results.json", "utf8"),
      ).categories[0].results.slice(0, 25);
      const top1 = expected.filter((q) => q.top1).length;
      assert.match(
        await page.locator("#benchmark-results").innerText(),
        new RegExp(((100 * top1) / 25).toFixed(1).replace(".", "\\.") + "%"),
      );
    },
  );
  await check(
    "long benchmark evaluation cancels and reports partial results",
    async () => {
      await page.locator("#benchmark-scope").selectOption("all");
      await page.locator("#benchmark-run").click();
      await page.waitForTimeout(400);
      await page.locator("#benchmark-cancel").click();
      await page
        .locator("#benchmark-results")
        .filter({ hasText: "Cancelled." })
        .waitFor();
      assert.ok(await page.locator("#benchmark-run").isEnabled());
    },
  );
  await check(
    "complete precomputed benchmark matches independent verified dataset",
    async () => {
      await page.locator("#benchmark-precomputed").click();
      await page
        .locator("#benchmark-results")
        .filter({ hasText: "19544 / 19544" })
        .waitFor();
      assert.match(
        await page.locator("#benchmark-results").innerText(),
        /75\.3%/,
      );
      assert.match(
        await page.locator("#benchmark-results").innerText(),
        /89\.5%/,
      );
      assert.match(
        await page.locator("#benchmark-examples").innerText(),
        /Incorrect/,
      );
      assert.equal(
        await page.locator("#benchmark-examples tbody tr").count(),
        40,
      );
    },
  );
  await check(
    "loaded desktop analyses remain within a 390px mobile viewport",
    async () => {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(150);
      const sizes = await page.evaluate(() => ({
        scroll: document.documentElement.scrollWidth,
        width: innerWidth,
      }));
      assert.ok(sizes.scroll <= sizes.width + 1, JSON.stringify(sizes));
      await page.setViewportSize({ width: 1440, height: 1000 });
    },
  );
  report.memory = await page.evaluate(() =>
    performance.memory
      ? {
          usedJSHeapSize: performance.memory.usedJSHeapSize,
          totalJSHeapSize: performance.memory.totalJSHeapSize,
        }
      : null,
  );
  await check("offline explorer has no browser console exceptions", async () =>
    assert.deepEqual(report.errors, []),
  );
  await context.close();
  server = http
    .createServer(async (req, res) => {
      try {
        const url = decodeURIComponent(
          new URL(req.url, "http://localhost").pathname,
        );
        if (!url.startsWith("/Word2Vec-Playground/")) throw Error();
        const relative =
          url.slice("/Word2Vec-Playground/".length) || "index.html";
        const p = path.resolve(cwd, "docs", relative);
        if (!p.startsWith(path.resolve(cwd, "docs") + path.sep)) throw Error();
        const body = await fs.readFile(p);
        const type =
          {
            ".html": "text/html",
            ".js": "text/javascript",
            ".css": "text/css",
            ".json": "application/json",
            ".woff2": "font/woff2",
          }[path.extname(p)] || "application/octet-stream";
        res.writeHead(200, { "Content-Type": type });
        res.end(body);
      } catch {
        res.writeHead(404);
        res.end("Not found");
      }
    })
    .listen(0, "127.0.0.1");
  await new Promise((r) => server.once("listening", r));
  const pub = await browser.newContext({
      viewport: { width: 1000, height: 900 },
    }),
    p = await pub.newPage();
  p.setDefaultTimeout(30000);
  p.on("pageerror", (e) => report.errors.push(e.message));
  const requests = [];
  p.on("request", (r) => requests.push(r.url()));
  await check(
    "GitHub Pages subdirectory serves without pretrained automatic downloads",
    async () => {
      await p.goto(
        `http://127.0.0.1:${server.address().port}/Word2Vec-Playground/`,
      );
      await p.waitForFunction(() => window.__playground?.explorer);
      assert.ok(!requests.some((u) => /vectors-\d|google-news\.w2v/.test(u)));
      assert.ok(await p.locator("#load-embeddings").isEnabled());
    },
  );
  await check(
    "public build rejects unrelated or corrupt local model data",
    async () => {
      await p
        .locator("#model-file")
        .setInputFiles({
          name: "invalid.w2v",
          mimeType: "application/octet-stream",
          buffer: Buffer.from("not an original pretrained model"),
        });
      await p
        .locator("#model-status")
        .filter({ hasText: "cannot be read as a Word2Vec Playground model" })
        .waitFor();
      assert.equal(
        await p.evaluate(() => window.__playground.explorer.getModel()),
        null,
      );
    },
  );
  await check(
    "public-safe build accepts and validates exact local original-model package",
    async () => {
      await p
        .locator("#model-file")
        .setInputFiles(path.join(cwd, "data/prepared/google-news.w2v"));
      await p.waitForFunction(
        () =>
          document
            .querySelector("#model-status")
            ?.textContent.includes("Ready · 50,000"),
        { timeout: 120000 },
      );
      await p.locator("#analogy-answer").filter({ hasText: "queen" }).waitFor();
      assert.match(await p.locator("#neighbor-results").innerText(), /0\.8099/);
    },
  );
  await check("public local import retains zero browser exceptions", async () =>
    assert.deepEqual(report.errors, []),
  );
  await pub.close();
  report.passed = true;
} catch (error) {
  report.passed = false;
  report.failure = error.stack;
  throw error;
} finally {
  await fs.writeFile(
    "tests/exploration-browser-results.json",
    JSON.stringify(report, null, 2) + "\n",
  );
  await browser.close();
  if (server) await new Promise((r) => server.close(r));
}
