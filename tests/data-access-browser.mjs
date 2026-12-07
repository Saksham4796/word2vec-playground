import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import http from "node:http";
import { createHash } from "node:crypto";

const root = process.cwd(),
  checks = [],
  errors = [];
const server = http.createServer(async (req, res) => {
  if (req.url === "/") {
    res.writeHead(200, { "Content-Type": "text/html" });
    res.end(
      '<!doctype html><input type="file" id="file"><script type="module">import {createLocalAssetCache} from "/src/data-access.js";window.createLocalAssetCache=createLocalAssetCache;</script>',
    );
    return;
  }
  try {
    if (req.url !== "/src/data-access.js") throw new Error();
    res.writeHead(200, { "Content-Type": "text/javascript" });
    res.end(await fs.readFile(path.join(root, req.url.slice(1))));
  } catch {
    res.writeHead(404);
    res.end("Not found");
  }
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const browser = await chromium.launch({
  executablePath:
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
});
const context = await browser.newContext(),
  page = await context.newPage();
page.on("pageerror", (e) => errors.push(e.message));
const requests = [];
page.on("request", (r) => requests.push({ url: r.url(), method: r.method() }));
const url = `http://127.0.0.1:${server.address().port}/`;
const check = async (name, fn) => {
  await fn();
  checks.push({ name, passed: true });
  console.log("PASS " + name);
};
try {
  await page.goto(url);
  await page.waitForFunction(() => window.createLocalAssetCache);
  const modelPath = path.join(root, "data/prepared/google-news.w2v");
  const bytes = await fs.readFile(modelPath),
    digest = createHash("sha256").update(bytes).digest("hex");
  await page.evaluate(
    (hash) =>
      (window.cache = window.createLocalAssetCache(
        "original-model-test",
        hash,
      )),
    digest,
  );
  await check(
    "storage starts empty and retains no model without save opt-in",
    async () => assert.equal(await page.evaluate(() => cache.info()), null),
  );
  await page
    .locator("#file")
    .setInputFiles({
      name: "wrong.w2v",
      mimeType: "application/octet-stream",
      buffer: Buffer.from("not original data"),
    });
  await check(
    "checksum-pinned cache rejects unrelated bytes without storing them",
    async () => {
      const message = await page.evaluate(async () => {
        try {
          await cache.save(document.querySelector("#file").files[0]);
          return "";
        } catch (e) {
          return e.message;
        }
      });
      assert.match(message, /file does not match the original data/i);
      assert.equal(await page.evaluate(() => cache.info()), null);
    },
  );
  await page.locator("#file").setInputFiles(modelPath);
  await check(
    "explicit save stores the exact original local package",
    async () => {
      const result = await page.evaluate(() =>
        cache.save(document.querySelector("#file").files[0]),
      );
      assert.equal(result.sha256, digest);
      assert.equal(result.bytes, bytes.length);
    },
  );
  await page.reload();
  await page.waitForFunction(() => window.createLocalAssetCache);
  await page.evaluate(
    (hash) =>
      (window.cache = window.createLocalAssetCache(
        "original-model-test",
        hash,
      )),
    digest,
  );
  await check(
    "saved original package survives page reload and is rehashed on read",
    async () => {
      const result = await page.evaluate(async () => {
        const value = await cache.read();
        return { sha256: value.sha256, bytes: value.buffer.byteLength };
      });
      assert.equal(result.sha256, digest);
      assert.equal(result.bytes, bytes.length);
    },
  );
  await check("removal clears only this selected cached asset", async () => {
    await page.evaluate(() => cache.remove());
    assert.equal(await page.evaluate(() => cache.info()), null);
    assert.equal(await page.evaluate(() => cache.read()), null);
  });
  await check(
    "unsupported asset names and checksums fail clearly",
    async () => {
      const results = await page.evaluate(() =>
        ["bad/key", "model"].map((key, i) => {
          try {
            createLocalAssetCache(key, i ? "not-a-hash" : null);
            return false;
          } catch {
            return true;
          }
        }),
      );
      assert.deepEqual(results, [true, true]);
    },
  );
  await check("local persistence sends no data or upload request", async () => {
    assert.ok(requests.every((r) => r.method === "GET"));
    assert.ok(requests.every((r) => r.url.startsWith(url)));
    assert.deepEqual(errors, []);
  });
} finally {
  await fs.writeFile(
    "tests/data-access-browser-results.json",
    JSON.stringify(
      { checks, errors, passed: checks.length === 7 && errors.length === 0 },
      null,
      2,
    ) + "\n",
  );
  await context.close();
  await browser.close();
  await new Promise((resolve) => server.close(resolve));
}
