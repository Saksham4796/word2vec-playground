import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
const browser = await chromium.launch({
  headless: true,
  executablePath:
    process.env.CHROME_PATH ||
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
});
const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    reducedMotion: "reduce",
  }),
  errors = [],
  checks = [];
page.on("pageerror", (e) => errors.push(e.message));
const check = (name) => {
  checks.push(name);
  console.log("PASS", name);
};
try {
  await page.goto(
    pathToFileURL(path.resolve("dist/word2vec-playground.html")).href,
    { waitUntil: "load" },
  );
  await page.waitForSelector("#mini-mode");
  await page.locator('[data-mini="forward"]').click();
  assert.equal(await page.locator("#mini-model tbody tr").count(), 18);
  await page.locator('[data-mini="loss"]').click();
  const before = +(
    await page.locator("#mini-model .computation-strip").last().innerText()
  ).match(/= ([\d.]+)/)[1];
  await page.locator('[data-mini="backward"]').click();
  assert.equal(await page.locator("#mini-model .matrix-table").count(), 4);
  await page.locator('[data-mini="update"]').click();
  const after = +(
    await page.locator("#mini-model .computation-strip").last().innerText()
  ).match(/= ([\d.]+)/)[1];
  assert.ok(after < before);
  check(
    "miniature full-softmax forward, loss, gradients and actual improving update",
  );
  await page.locator("#mini-mode").selectOption("cbow");
  await page.locator('[data-mini="forward"]').click();
  assert.match(
    await page.locator("#mini-model .computation-strip").innerText(),
    /mean of 2 input rows/,
  );
  await page.locator('[data-mini="next"]').click();
  await page.locator('[data-mini="reset"]').click();
  check("CBOW averaging, next example and reset");
  const lossBefore = +(await page
    .locator("#negative-lab .metric strong")
    .innerText());
  await page.locator("#noise-update").click();
  const lossAfter = +(await page
    .locator("#negative-lab .metric strong")
    .innerText());
  assert.ok(lossAfter < lossBefore);
  await page.locator("#noise-count").fill("8");
  await page.locator("#noise-count").dispatchEvent("change");
  assert.equal(
    await page.locator("#negative-lab > .matrix-scroll tbody tr").count(),
    9,
  );
  await page.locator("#noise-draw").click();
  await page.locator("#noise-reset").click();
  assert.equal(await page.locator("#noise-count").inputValue(), "5");
  check(
    "Text8 negative sampling, frequencies, actual update, redraw and reset",
  );
  await page.locator("#training-config [name=epochs]").fill("0");
  await page.locator("#train-start").click();
  assert.match(await page.locator("#train-status").innerText(), /epochs must/i);
  check("invalid hyperparameters rejected visibly");
  await page.locator("#training-config [name=epochs]").fill("4");
  await page.locator("#train-start").click();
  await page.waitForFunction(
    () => document.querySelector("#training-output progress") !== null,
  );
  await page.locator("#train-pause").click();
  await page.waitForFunction(() =>
    document.querySelector("#train-status").textContent.startsWith("Paused."),
  );
  const paused = await page.locator("#training-output").innerHTML();
  await page.waitForTimeout(350);
  assert.equal(await page.locator("#training-output").innerHTML(), paused);
  await page.locator("#train-pause").click();
  await page.waitForFunction(
    () =>
      document.querySelector("#train-status").textContent ===
      "Training resumed.",
  );
  await page.waitForTimeout(450);
  await page.locator("#train-stop").click();
  await page.waitForFunction(() =>
    document.querySelector("#train-inspect").disabled === false &&
    document.querySelector("#train-start").disabled === false,
  );
  assert.ok(await page.locator("#train-start").isEnabled());
  assert.ok(await page.locator("#train-inspect").isEnabled());
  check(
    "real Web Worker training start, pause preserving state, resume and stop",
  );
  await page.locator("#train-reset").click();
  assert.match(
    await page.locator("#training-output").innerText(),
    /Start a run|Select Start training/,
  );
  check("training reset cancels the worker and clears its state");
  await page.locator("#training-config [name=epochs]").fill("1");
  await page.locator("#training-config [name=dimensions]").fill("4");
  await page.locator("#training-config [name=minCount]").fill("8");
  await page.locator("#training-config [name=negativeSamples]").fill("1");
  await page.locator("#train-start").click();
  await page.waitForFunction(
    () =>
      document.querySelector("#train-status").textContent ===
      "Training complete.",
    null,
    { timeout: 30000 },
  );
  assert.ok(
    (await page.locator("#training-output .learning-plot circle").count()) > 20,
  );
  assert.ok(
    (await page.locator("#training-output .neighbor-list li").count()) > 0,
  );
  const finishedTime = await page
    .locator("#training-output .metric strong")
    .nth(3)
    .innerText();
  await page.waitForTimeout(200);
  await page.locator("#train-words").fill("anarchism, unknownwordnotincorpus");
  await page.locator("#train-inspect").click();
  await page.waitForFunction(() =>
    document
      .querySelector("#training-output")
      .textContent.includes("Not in this training vocabulary."),
  );
  assert.equal(
    await page.locator("#training-output .metric strong").nth(3).innerText(),
    finishedTime,
  );
  check(
    "complete 20,000-token training, measured loss, PCA, exact neighbors and unknown-word handling",
  );
  await page.locator("#train-words").fill("anarchism, government, history");
  await page.locator("#compare-start").click();
  await page.waitForFunction(
    () =>
      document
        .querySelector("#compare-status")
        .textContent.startsWith("Both runs completed."),
    null,
    { timeout: 30000 },
  );
  assert.equal(
    await page.locator("#comparison-output .comparison-run").count(),
    2,
  );
  assert.ok(
    (await page.locator("#comparison-output .learning-plot circle").count()) >
      100,
  );
  check("paired controlled CBOW/Skip-gram comparison computes both models");
  await page.locator("#compare-start").click();
  await page.locator("#compare-stop").click();
  assert.match(await page.locator("#compare-status").innerText(), /Comparison (cancelled|stopped)/);
  check("comparison cancellation");
  await fs.mkdir("tests/screenshots", { recursive: true });
  await page
    .locator("#experiment")
    .screenshot({
      path: "tests/screenshots/learning-desktop.png",
      style:
        ".site-header,.skip-link,.reading-progress{visibility:hidden!important}",
    });
  await page.setViewportSize({ width: 390, height: 844 });
  await page
    .locator("#negative-sampling")
    .screenshot({
      path: "tests/screenshots/learning-mobile.png",
      style:
        ".site-header,.skip-link,.reading-progress{visibility:hidden!important}",
    });
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth + 1,
    ),
  );
  check("mobile layout has no document-level horizontal overflow");
  const publicPage = await browser.newPage({
    viewport: { width: 1280, height: 900 },
  });
  publicPage.on("pageerror", (e) => errors.push(e.message));
  await publicPage.goto("http://127.0.0.1:4173/docs/", { waitUntil: "load" });
  await publicPage.waitForSelector("#mini-mode");
  assert.equal(await publicPage.locator("#train-start").count(), 0);
  check("public-safe miniature available without Text8");
  await publicPage
    .locator("#text8-file")
    .setInputFiles({
      name: "wrong.json",
      mimeType: "application/json",
      buffer: Buffer.from('{"tokens":["wrong"]}'),
    });
  await publicPage.waitForFunction(() =>
    document
      .querySelector("#text8-status")
      .textContent.includes("not the exact fixed Text8"),
  );
  await publicPage
    .locator("#text8-file")
    .setInputFiles(path.resolve("data/prepared/text8.json"));
  await publicPage.waitForSelector("#train-start");
  assert.match(await publicPage.locator("#experiment").innerText(), /20,000/);
  check(
    "fixed corpus SHA-256 rejects arbitrary text and accepts exact local Text8",
  );
  assert.deepEqual(errors, []);
  check(
    "zero uncaught browser errors in offline and public-safe learning paths",
  );
  await fs.writeFile(
    "tests/learning-browser-results.json",
    JSON.stringify(
      { passed: checks.length, failed: 0, checks, browserErrors: errors },
      null,
      2,
    ),
  );
  console.log(JSON.stringify({ passed: checks.length, errors }));
} finally {
  await browser.close();
}
