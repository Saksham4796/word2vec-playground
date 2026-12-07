/** Live GitHub Pages audit. Local file inputs stay inside the browser; no uploads are allowed. */
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
const baseURL =
  process.env.LIVE_URL || "https://saksham4796.github.io/word2vec-playground/";
const outputDir = path.resolve(
  process.env.LIVE_REPORT_DIR || "test-results/live",
);
await fs.mkdir(outputDir, { recursive: true });
const report = {
  url: baseURL,
  started: new Date().toISOString(),
  checks: [],
  consoleErrors: [],
  pageErrors: [],
  failedRequests: [],
  httpErrors: [],
  requests: [],
  blockedRequests: [],
  timings: {},
};
const browser = await chromium.launch({
  headless: true,
  executablePath:
    process.env.CHROME_PATH ||
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
});
report.browser = await browser.version();
const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
  deviceScaleFactor: 1,
  colorScheme: "light",
  reducedMotion: "reduce",
});
await context.route(/^https?:/, async (route) => {
  const request = route.request();
  const relative = request.url().startsWith(baseURL)
    ? request.url().slice(baseURL.length)
    : null;
  const allowed =
    relative !== null &&
    (["", "index.html"].includes(relative) ||
      /^assets\/(?:app\.js|style\.css|fonts\/[^/]+\.woff2|data\/(?:manifest|benchmark)\.json)$/.test(
        relative,
      ));
  if (!allowed || request.method() !== "GET" || request.postData()) {
    report.blockedRequests.push({
      url: request.url(),
      method: request.method(),
      hasBody: !!request.postData(),
    });
    await route.abort("blockedbyclient");
  } else await route.continue();
});
const page = await context.newPage();
page.setDefaultTimeout(30000);
page.on("pageerror", (e) => report.pageErrors.push(e.message));
page.on("console", (m) => {
  if (m.type() === "error") report.consoleErrors.push(m.text());
});
page.on("request", (r) => {
  if (/^https?:/.test(r.url()))
    report.requests.push({
      url: r.url(),
      method: r.method(),
      hasBody: !!r.postData(),
    });
});
page.on("requestfailed", (r) =>
  report.failedRequests.push({ url: r.url(), error: r.failure()?.errorText }),
);
page.on("response", (r) => {
  if (r.status() >= 400)
    report.httpErrors.push({ url: r.url(), status: r.status() });
});
async function check(name, fn) {
  const start = performance.now();
  await fn();
  const result = {
    name,
    passed: true,
    milliseconds: Math.round(performance.now() - start),
  };
  report.checks.push(result);
  console.log("PASS " + name);
}
const waitModel = () =>
  page.waitForFunction(
    () =>
      document
        .querySelector("#model-status")
        ?.textContent.includes("Ready · 50,000"),
    null,
    { timeout: 120000 },
  );
const hiddenChrome =
  ".site-header,.skip-link,.reading-progress{visibility:hidden!important}";
const guideViewports = [
  { width: 1440, height: 1000 },
  { width: 390, height: 844 },
];
async function assertGuideVisibleBelowHeader(id) {
  assert.equal(new URL(page.url()).hash, `#${id}`);
  // Observe the resulting position without scrolling the locator into view:
  // doing that here would conceal a broken anchor or sticky-header offset.
  try {
    await page.waitForFunction(
      (guideId) => {
        const guide = document.getElementById(guideId);
        const header = document.querySelector(".site-header");
        const summary = guide?.querySelector(":scope > summary");
        const introduction = guide?.querySelector(":scope > p");
        const firstStep = guide?.querySelector(":scope > ol > li");
        if (!guide?.open || !header || !summary || !introduction || !firstStep)
          return false;
        const headerBottom = header.getBoundingClientRect().bottom;
        const summaryBounds = summary.getBoundingClientRect();
        const startsBelowHeader = (element) => {
          const bounds = element.getBoundingClientRect();
          return bounds.height > 0 && bounds.top >= headerBottom - 1 &&
            bounds.top + Math.min(bounds.height, 32) <= innerHeight;
        };
        return startsBelowHeader(summary) && summaryBounds.bottom <= innerHeight &&
          startsBelowHeader(introduction) && startsBelowHeader(firstStep);
      },
      id,
      { timeout: 8000 },
    );
  } catch (error) {
    const geometry = await page.evaluate((guideId) => {
      const guide = document.getElementById(guideId);
      const bounds = (element) => element?.getBoundingClientRect().toJSON();
      return {
        id: guideId,
        open: guide?.open,
        viewport: { width: innerWidth, height: innerHeight },
        header: bounds(document.querySelector(".site-header")),
        summary: bounds(guide?.querySelector(":scope > summary")),
        introduction: bounds(guide?.querySelector(":scope > p")),
        firstStep: bounds(guide?.querySelector(":scope > ol > li")),
      };
    }, id);
    throw new Error(`Guide did not open below the header: ${JSON.stringify(geometry)}`, { cause: error });
  }
}
async function openColdGuide(id, viewport) {
  await page.setViewportSize(viewport);
  await page.goto("about:blank");
  const response = await page.goto(`${baseURL}#${id}`, {
    waitUntil: "networkidle",
    timeout: 120000,
  });
  assert.equal(response.status(), 200);
  await page.waitForFunction(() => window.__playground?.explorer);
  assert.equal(await page.evaluate(() => window.__playground.explorer.getModel()), null);
  await assertGuideVisibleBelowHeader(id);
}
try {
  await check(
    "site page and all relative assets load at the repository subdirectory",
    async () => {
      const start = performance.now(),
        response = await page.goto(baseURL, {
          waitUntil: "networkidle",
          timeout: 120000,
        });
      assert.equal(response.status(), 200);
      await page.waitForFunction(() => window.__playground?.explorer);
      report.timings.initialLoadMs = Math.round(performance.now() - start);
      assert.equal(
        await page.title(),
        "Word2Vec Playground — Discover the Geometry of Language",
      );
      assert.match(await page.locator("h1").innerText(), /geometry/);
      assert.ok(
        report.requests.every(
          (r) => r.url.startsWith(baseURL) && r.method === "GET" && !r.hasBody,
        ),
      );
      assert.ok(
        !report.requests.some((r) =>
          /vectors-\d|google-news\.w2v|text8\.json|vocab\.json|projection\.json/.test(
            r.url,
          ),
        ),
      );
      assert.equal(
        await page.evaluate(() => window.__playground.explorer.getModel()),
        null,
      );
    },
  );
  await check(
    "safe public landing uses an explicitly conceptual illustration and gated corpus controls",
    async () => {
      assert.match(
        await page.locator("#hero-chart-mode").innerText(),
        /CONCEPTUAL/,
      );
      assert.equal(await page.locator("#hero-plot canvas").count(), 0);
      assert.equal(await page.locator("#train-start").count(), 0);
      assert.ok(await page.locator("#text8-file").count());
      assert.ok(await page.locator("#model-file").count());
      assert.equal(await page.locator("#remember-model").isChecked(), false);
      assert.equal(await page.locator("#text8-remember").isChecked(), false);
      assert.equal(await page.locator("#load-saved-model").isVisible(), false);
      assert.equal(await page.locator("#text8-load-saved").isVisible(), false);
    },
  );
  await check(
    "local math fonts and notation render without errors",
    async () => {
      assert.ok((await page.locator(".katex").count()) > 30);
      assert.equal(await page.locator(".katex-error").count(), 0);
      assert.ok(
        await page.evaluate(() => document.fonts.check("16px KaTeX_Main")),
      );
    },
  );
  await check(
    "main and laboratory navigation reaches the intended anchors",
    async () => {
      for (const id of ["understand", "explore", "experiment", "assessment"]) {
        await page.locator(`.main-nav a[href="#${id}"]`).click();
        assert.equal(new URL(page.url()).hash, `#${id}`);
      }
      for (const id of [
        "context",
        "analogies",
        "mathematics",
        "negative-sampling",
        "benchmark",
        "provenance",
      ]) {
        await page.locator(`.quick-nav a[href="#${id}"]`).click();
        assert.equal(new URL(page.url()).hash, `#${id}`);
      }
    },
  );
  await check(
    "cold model and Text8 guide links open their first instructions below the header on desktop and mobile",
    async () => {
      for (const viewport of guideViewports)
        for (const id of ["model-setup-guide", "text8-setup-guide"])
          await openColdGuide(id, viewport);
    },
  );
  await check(
    "the unloaded map links reach model access and open the setup guide on desktop and mobile",
    async () => {
      for (const viewport of guideViewports) {
        await page.setViewportSize(viewport);
        await page.goto("about:blank");
        await page.goto(baseURL, { waitUntil: "networkidle" });
        await page.waitForFunction(() => window.__playground?.explorer);
        assert.equal(await page.locator("#map-setup").isVisible(), true);
        const fileLink = page.locator('#map-setup a[href="#model-access"]');
        const guideLink = page.locator('#map-setup a[href="#model-setup-guide"]');
        assert.equal(await fileLink.count(), 1);
        assert.equal(await guideLink.count(), 1);
        await fileLink.click();
        assert.equal(new URL(page.url()).hash, "#model-access");
        await page.waitForFunction(() => {
          const header = document.querySelector(".site-header").getBoundingClientRect();
          const heading = document.querySelector("#model-access h3").getBoundingClientRect();
          return heading.top >= header.bottom - 1 && heading.bottom <= innerHeight;
        });
        assert.equal(await page.locator("#model-setup-guide").evaluate((el) => el.open), false);
        await guideLink.click();
        await assertGuideVisibleBelowHeader("model-setup-guide");
        // Reopening the same hash must also work after manually closing a guide.
        await page.locator("#model-setup-guide > summary").click();
        await guideLink.click();
        await assertGuideVisibleBelowHeader("model-setup-guide");
        assert.equal(await page.evaluate(() => window.__playground.explorer.getModel()), null);
      }
    },
  );
  await check(
    "Text8 preparation links open the instructions below the header without loading a corpus",
    async () => {
      for (const viewport of guideViewports) {
        await page.setViewportSize(viewport);
        if (await page.locator("#text8-setup-guide").evaluate((el) => el.open))
          await page.locator("#text8-setup-guide > summary").click();
        await page.locator('#negative-lab a[href="#text8-setup-guide"]').click();
        await assertGuideVisibleBelowHeader("text8-setup-guide");
        assert.equal(await page.locator("#train-start").count(), 0);
      }
      await page.setViewportSize(guideViewports[0]);
    },
  );
  await check(
    "context windows truncate boundaries, select centers and generate real Skip-gram/CBOW examples",
    async () => {
      await page.locator("#context-sentence").fill("the cat sleeps");
      assert.equal(await page.locator(".word-token").count(), 3);
      await page.locator("#window-radius").fill("1");
      await page.locator('[data-index="0"]').click();
      assert.equal(await page.locator("#window-pairs .pair").count(), 1);
      await page.locator('[data-index="1"]').click();
      assert.equal(await page.locator("#window-pairs .pair").count(), 2);
      await page.locator('[data-mode="cbow"]').click();
      assert.equal(await page.locator("#window-pairs .pair").count(), 1);
      assert.match(
        await page.locator("#window-pairs").innerText(),
        /the \+ sleeps/,
      );
      await page.locator("#dynamic-window").check();
      assert.equal(await page.locator("#example-count").innerText(), "(3)");
      await page.locator("#context-sentence").fill("");
      assert.match(
        await page.locator("#sentence-tokens").innerText(),
        /Enter at least two words/,
      );
      await page
        .locator("#sentence-preset")
        .selectOption({ label: "The quick brown fox" });
      await page.locator('[data-mode="skipgram"]').click();
    },
  );
  await check(
    "context playback supports speed, pause, previous, next and reset",
    async () => {
      await page.locator("#window-reset").click();
      await page.locator("#window-next").click();
      assert.match(
        await page.locator("#window-position").innerText(),
        /Position 2 of 9/,
      );
      await page.locator("#window-prev").click();
      await page.locator("#window-speed").fill("250");
      await page.locator("#window-play").click();
      await page.waitForTimeout(600);
      await page.locator("#window-play").click();
      const position = await page.locator("#window-position").innerText();
      await page.waitForTimeout(350);
      assert.equal(
        await page.locator("#window-position").innerText(),
        position,
      );
      await page.locator("#window-reset").click();
      assert.match(
        await page.locator("#window-position").innerText(),
        /Position 1 of 9/,
      );
    },
  );
  await check(
    "all five self-check questions explain correct answers and reset the score",
    async () => {
      for (const [i, answer] of [0, 1, 0, 2, 1].entries()) {
        await page
          .locator(`[data-question="${i}"][data-answer="${answer}"]`)
          .click();
        assert.match(
          await page.locator(`#quiz-feedback-${i}`).innerText(),
          /Correct\./,
        );
      }
      assert.match(await page.locator("#quiz-score").innerText(), /5 correct/);
      await page.locator("#quiz-reset").click();
      assert.match(await page.locator("#quiz-score").innerText(), /0 of 5/);
    },
  );
  await check(
    "data-free miniature executes forward pass, loss, gradients and parameter update",
    async () => {
      await page.locator('[data-mini="forward"]').click();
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
      await page.locator("#mini-mode").selectOption("cbow");
      await page.locator('[data-mini="forward"]').click();
      assert.match(
        await page.locator("#mini-model .computation-strip").innerText(),
        /mean of 2 input rows/,
      );
      await page.locator('[data-mini="reset"]').click();
    },
  );
  await check(
    "public desktop, dark mode and mobile layout are usable without local data",
    async () => {
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({
        path: path.join(outputDir, "desktop-public.png"),
      });
      await page.locator("#theme-toggle").click();
      assert.equal(
        await page.locator("html").getAttribute("data-theme"),
        "dark",
      );
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({
        path: path.join(outputDir, "desktop-public-dark.png"),
      });
      await page.locator("#theme-toggle").click();
      await page.setViewportSize({ width: 390, height: 844 });
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({
        path: path.join(outputDir, "mobile-public.png"),
      });
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      );
      await page.keyboard.press("Tab");
      assert.ok(
        await page.evaluate(() => document.activeElement !== document.body),
      );
      await page.setViewportSize({ width: 1440, height: 1000 });
    },
  );
  await check(
    "corrupt or unrelated local pretrained packages are rejected",
    async () => {
      await page
        .locator("#model-file")
        .setInputFiles({
          name: "invalid.w2v",
          mimeType: "application/octet-stream",
          buffer: Buffer.from("unrelated file"),
        });
      await page.waitForFunction(() =>
        document
          .querySelector("#model-status")
          ?.textContent.includes("cannot be read as a Word2Vec Playground model"),
      );
      assert.equal(
        await page.evaluate(() => window.__playground.explorer.getModel()),
        null,
      );
    },
  );
  await check(
    "exact genuine local model loads all 50,000 by 300 original coordinates without an upload",
    async () => {
      const start = performance.now();
      await page
        .locator("#model-file")
        .setInputFiles(path.resolve("data/prepared/google-news.w2v"));
      await waitModel();
      await page
        .locator("#analogy-answer")
        .filter({ hasText: "queen" })
        .waitFor();
      report.timings.localModelLoadMs = Math.round(performance.now() - start);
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
      assert.ok(!report.requests.some((r) => r.method !== "GET" || r.hasBody));
    },
  );
  await check(
    "exact pretrained cosine and nearest neighbors match independently verified fixtures",
    async () => {
      assert.match(await page.locator("#neighbor-results").innerText(), /cats/);
      assert.match(
        await page.locator("#neighbor-results").innerText(),
        /0\.8099/,
      );
      assert.match(
        await page.locator("#similarity-results").innerText(),
        /0\.7609/,
      );
    },
  );
  await check(
    "complete vocabulary search, collection filtering and genuine 2D/3D rendering work",
    async () => {
      const last = await page.evaluate(() =>
        window.__playground.explorer.getModel().vocabulary.at(-1),
      );
      await page.locator("#space-word").fill(last);
      await page.locator("#space-add").click();
      assert.ok(
        (await page.locator("#space-selected").innerText()).includes(last),
      );
      await page.locator("#space-word").fill("elect");
      assert.ok(
        (await page.locator("#vocabulary-suggestions option").count()) > 0,
      );
      await page
        .locator("#space-collection")
        .selectOption({ label: "Animals" });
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
      await page.locator("#space-dimension").selectOption("2");
      await page.locator("#space-reset").click();
    },
  );
  await check(
    "unknown pretrained words show a useful case-sensitive error",
    async () => {
      await page.locator("#neighbor-word").fill("UNKNOWN_WORD_NOT_PRESENT");
      await page.locator("#find-neighbors").click();
      await page
        .locator("#neighbor-error")
        .filter({ hasText: "case-sensitive" })
        .waitFor();
      await page.locator("#neighbor-word").fill("cat");
      await page.locator("#find-neighbors").click();
      await page.waitForFunction(
        () => !document.querySelector("#find-neighbors").disabled,
      );
    },
  );
  await check(
    "pairwise similarity, relationship displacement matrix and all 300 coordinates compute locally",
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
      await page
        .locator("#relationship-pairs")
        .fill("France, Paris\nGermany, Berlin");
      await page.locator("#compare-relationships").click();
      await page.waitForFunction(
        () =>
          document.querySelectorAll("#relationship-matrix tbody tr").length ===
          2,
      );
      assert.match(
        await page.locator("#relationship-matrix").innerText(),
        /1\.000/,
      );
      await page.locator("#inspect-vector").click();
      await page.waitForFunction(
        () =>
          document.querySelectorAll("#coordinate-values tbody tr").length ===
          300,
      );
      assert.equal(
        await page
          .locator("#coordinate-distribution .histogram-bars span")
          .count(),
        40,
      );
    },
  );
  await check(
    "raw and normalized 300D analogy arithmetic, animation, 2D and 3D views agree with actual results",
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
  await check(
    "original analogy benchmark evaluates a question and a genuine batch",
    async () => {
      await page.locator("#benchmark-guess").fill("Iraq");
      await page.locator("#benchmark-check").click();
      await page
        .locator("#benchmark-single")
        .filter({ hasText: "Published answer: Iraq" })
        .waitFor();
      assert.equal(await page.locator("#benchmark-single tbody tr").count(), 5);
      await page.locator("#benchmark-run").click();
      await page.waitForFunction(
        () =>
          !document.querySelector("#benchmark-run").disabled &&
          document
            .querySelector("#benchmark-results")
            .textContent.includes("25 / 25"),
        null,
        { timeout: 60000 },
      );
    },
  );
  await check(
    "long benchmark evaluation cancels and unpublished precomputed results remain unavailable",
    async () => {
      await page.locator("#benchmark-scope").selectOption("all");
      await page.locator("#benchmark-run").click();
      await page.waitForTimeout(300);
      await page.locator("#benchmark-cancel").click();
      await page
        .locator("#benchmark-results")
        .filter({ hasText: "Cancelled." })
        .waitFor();
      assert.equal(
        await page.locator("#benchmark-precomputed").isVisible(),
        false,
      );
      assert.ok(
        !report.requests.some((r) => r.url.includes("benchmark-results.json")),
      );
    },
  );
  await check(
    "only the fixed original Text8 subset is accepted by the public corpus loader",
    async () => {
      await page
        .locator("#text8-file")
        .setInputFiles({
          name: "unrelated.json",
          mimeType: "application/json",
          buffer: Buffer.from('{"tokens":["unrelated"]}'),
        });
      await page.waitForFunction(() =>
        document
          .querySelector("#text8-status")
          ?.textContent.includes("not the exact fixed Text8"),
      );
      await page
        .locator("#text8-file")
        .setInputFiles(path.resolve("data/prepared/text8.json"));
      await page.waitForSelector("#train-start");
      assert.match(await page.locator("#experiment").innerText(), /20,000/);
    },
  );
  await check(
    "negative sampling uses real corpus counts and changes actual parameters and loss",
    async () => {
      const before = +(await page
        .locator("#negative-lab .metric strong")
        .innerText());
      await page.locator("#noise-update").click();
      const after = +(await page
        .locator("#negative-lab .metric strong")
        .innerText());
      assert.ok(after < before);
      await page.locator("#noise-count").fill("8");
      await page.locator("#noise-count").dispatchEvent("change");
      assert.equal(
        await page.locator("#negative-lab > .matrix-scroll tbody tr").count(),
        9,
      );
      await page.locator("#noise-draw").click();
      await page.locator("#noise-reset").click();
      assert.equal(await page.locator("#noise-count").inputValue(), "5");
    },
  );
  await check(
    "Text8 training starts, pauses without changes, resumes, cancels and resets",
    async () => {
      await page.locator("#training-config [name=epochs]").fill("4");
      await page.locator("#train-start").click();
      await page.waitForFunction(
        () => document.querySelector("#training-output progress") !== null,
      );
      await page.locator("#train-pause").click();
      await page.waitForFunction(() =>
        document
          .querySelector("#train-status")
          .textContent.startsWith("Paused."),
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
      await page.waitForTimeout(350);
      await page.locator("#train-stop").click();
      await page.waitForFunction(() =>
        document
          .querySelector("#train-status")
          .textContent.startsWith("Training stopped."),
      );
      await page.locator("#train-reset").click();
      assert.match(
        await page.locator("#training-output").innerText(),
        /Select Start training/,
      );
    },
  );
  await check(
    "full fixed-corpus training completes with measured loss, PCA and exact learned neighborhoods",
    async () => {
      for (const [name, value] of Object.entries({
        epochs: "1",
        dimensions: "4",
        minCount: "8",
        negativeSamples: "1",
      }))
        await page.locator(`#training-config [name=${name}]`).fill(value);
      await page.locator("#train-start").click();
      await page.waitForFunction(
        () =>
          document.querySelector("#train-status").textContent ===
          "Training complete.",
        null,
        { timeout: 30000 },
      );
      assert.ok(
        (await page.locator("#training-output .learning-plot circle").count()) >
          20,
      );
      assert.ok(
        (await page.locator("#training-output .neighbor-list li").count()) > 0,
      );
    },
  );
  await check(
    "controlled comparison completes both architectures and supports cancellation",
    async () => {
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
      await page.locator("#compare-start").click();
      await page.locator("#compare-stop").click();
      assert.match(
        await page.locator("#compare-status").innerText(),
        /Comparison stopped/,
      );
    },
  );
  await check(
    "loaded analyses remain responsive on mobile and screenshots stay in ignored local results",
    async () => {
      await page
        .locator("#analogies")
        .screenshot({
          path: path.join(outputDir, "desktop-local-analogy.png"),
          style: hiddenChrome,
        });
      await page
        .locator("#experiment")
        .screenshot({
          path: path.join(outputDir, "desktop-local-training.png"),
          style: hiddenChrome,
        });
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(150);
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      );
      await page
        .locator("#context")
        .screenshot({
          path: path.join(outputDir, "mobile-context.png"),
          style: hiddenChrome,
        });
      await page
        .locator("#analogies")
        .screenshot({
          path: path.join(outputDir, "mobile-local-analogy.png"),
          style: hiddenChrome,
        });
      await page
        .locator("#negative-sampling")
        .screenshot({
          path: path.join(outputDir, "mobile-local-negative-sampling.png"),
          style: hiddenChrome,
        });
    },
  );
  await check(
    "local files are not retained unless the visitor explicitly opts in",
    async () => {
      assert.equal(await page.locator("#load-saved-model").isVisible(), false);
      assert.equal(await page.locator("#text8-load-saved").isVisible(), false);
      await page.reload({ waitUntil: "networkidle" });
      await page.waitForFunction(() => window.__playground?.explorer);
      assert.equal(
        await page.evaluate(() => window.__playground.explorer.getModel()),
        null,
      );
      assert.equal(await page.locator("#train-start").count(), 0);
      assert.equal(await page.locator("#load-saved-model").isVisible(), false);
      assert.equal(await page.locator("#text8-load-saved").isVisible(), false);
    },
  );
  await check(
    "opt-in browser storage saves both verified files without transmitting them",
    async () => {
      await page.locator("#remember-model").check();
      await page
        .locator("#model-file")
        .setInputFiles(path.resolve("data/prepared/google-news.w2v"));
      await waitModel();
      await page.locator("#load-saved-model").waitFor({ state: "visible" });
      await page.locator("#text8-remember").check();
      await page
        .locator("#text8-file")
        .setInputFiles(path.resolve("data/prepared/text8.json"));
      await page.locator("#text8-load-saved").waitFor({ state: "visible" });
      assert.match(
        await page.locator("#text8-status").innerText(),
        /Saved in this browser/,
      );
    },
  );
  await check(
    "a new visit explicitly loads and revalidates the saved model and corpus",
    async () => {
      await page.reload({ waitUntil: "networkidle" });
      await page.waitForFunction(() => window.__playground?.explorer);
      await page.locator("#load-saved-model").waitFor({ state: "visible" });
      await page.locator("#text8-load-saved").waitFor({ state: "visible" });
      assert.equal(
        await page.evaluate(() => window.__playground.explorer.getModel()),
        null,
      );
      assert.equal(await page.locator("#train-start").count(), 0);
      await page.locator("#load-saved-model").click();
      await waitModel();
      await page
        .locator("#analogy-answer")
        .filter({ hasText: "queen" })
        .waitFor();
      await page.locator("#text8-load-saved").click();
      await page.waitForSelector("#train-start");
      assert.match(
        await page.locator("#text8-status").innerText(),
        /verified and loaded/,
      );
    },
  );
  await check(
    "removing both saved copies preserves the current session and prevents later reuse",
    async () => {
      await page.locator("#forget-saved-model").click();
      await page.locator("#text8-remove-saved").click();
      await page.locator("#load-saved-model").waitFor({ state: "hidden" });
      await page.locator("#text8-load-saved").waitFor({ state: "hidden" });
      assert.equal(
        await page.evaluate(
          () => window.__playground.explorer.getModel().vocabulary.length,
        ),
        50000,
      );
      assert.ok(await page.locator("#train-start").isEnabled());
      await page.reload({ waitUntil: "networkidle" });
      await page.waitForFunction(() => window.__playground?.explorer);
      assert.equal(await page.locator("#load-saved-model").isVisible(), false);
      assert.equal(await page.locator("#text8-load-saved").isVisible(), false);
      assert.equal(
        await page.evaluate(() => window.__playground.explorer.getModel()),
        null,
      );
      assert.equal(await page.locator("#train-start").count(), 0);
    },
  );
  await check(
    "live page has zero console exceptions, failed requests, HTTP errors or data transmissions",
    async () => {
      assert.deepEqual(report.pageErrors, []);
      assert.deepEqual(report.consoleErrors, []);
      assert.deepEqual(report.httpErrors, []);
      assert.deepEqual(report.failedRequests, []);
      assert.deepEqual(report.blockedRequests, []);
      assert.ok(
        report.requests.every(
          (r) => r.method === "GET" && !r.hasBody && r.url.startsWith(baseURL),
        ),
      );
      assert.ok(
        !report.requests.some((r) =>
          /vectors-\d|google-news\.w2v|text8\.json|benchmark-results\.json/.test(
            r.url,
          ),
        ),
      );
    },
  );
  report.passed = true;
} catch (error) {
  report.passed = false;
  report.failure = error.stack;
  console.error(error);
  process.exitCode = 1;
} finally {
  report.finished = new Date().toISOString();
  report.checkCount = report.checks.length;
  await fs.writeFile(
    path.join(outputDir, "report.json"),
    JSON.stringify(report, null, 2) + "\n",
  );
  await browser.close();
  console.log(
    JSON.stringify({
      url: baseURL,
      passed: report.passed,
      checks: report.checks.length,
      report: path.join(outputDir, "report.json"),
    }),
  );
}
