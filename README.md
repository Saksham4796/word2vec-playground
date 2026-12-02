# Word2Vec Playground

**Discover the Geometry of Language** — a local, interactive scientific learning website dedicated to Word2Vec.

## Open the website

**[Word2Vec Playground on GitHub Pages](https://saksham4796.github.io/word2vec-playground/)**

The introductory lessons, context window, cosine illustration, architecture miniature and self-check work immediately. The original-vector labs and corpus training run entirely in your browser after you open verified data files from your device. No file is uploaded.

### Get the original data in one command

Download/clone this source repository, install Python 3.9–3.12, then run:

```sh
git clone https://github.com/Saksham4796/word2vec-playground.git
cd word2vec-playground
python3 scripts/prepare_local.py
```

The script creates a Python environment inside this checkout, installs pinned NumPy, downloads and verifies the original Google News model and original Text8 corpus, and prepares exactly the required subset. The Google News download is approximately **1.74 GB**; allow several GB of free disk space. If you already have the exact original model, use `--model /path/to/GoogleNews-vectors-negative300.bin.gz`.

On the public website, open `data/prepared/google-news.w2v` for the original-vector and analogy labs, and `data/prepared/text8.json` for training. You can opt in to **Remember on this device** and use **Load saved model/corpus** on later visits. The saved copies belong only to this site's browser storage and can be removed in the interface. Nothing is cached until you opt in, and cached data is reverified before use. Private browsing or storage limits may prevent persistence; direct local-file loading still works.

The original release download does not currently provide the browser CORS headers required for a direct cross-site fetch. The site does not proxy or rehost restricted data and never replaces it with invented embeddings. The one-command preparation and local cache provide the permitted access route. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md).

### Local development and offline artifact

```sh
npm ci
npm run dev
```

Open **http://127.0.0.1:4173/docs/**. The server is a local preview tool, not a production backend.

After data preparation, `npm run build` can create `dist/word2vec-playground.html`, a populated standalone file usable by double-clicking with networking disabled. That artifact contains restricted local data and is intentionally absent from this public repository. The existing standalone in the original development workspace is preserved during public-only deployments.

## What is included

- Intuition and one-hot versus dense representations; rigorous notation and locally rendered equations.
- Sliding context windows: custom illustrative sentences, exact Skip-gram/CBOW examples, edge truncation, seeded dynamic radius, complete example list, adjustable playback.
- Numerical six-word architecture: lookup, means, logits, softmax, cross-entropy, gradients, and actual updates.
- Negative-sampling laboratory using real Text8 frequencies, the ¾-power distribution, repeated samples, loss terms, and simultaneous gradients.
- Genuine pretrained explorer: all 50,000 entries searchable; 2D/3D global PCA; pan, zoom, rotation, category collections, selected words, PNG export, explained variance.
- Exact full-subset neighbors, cosine and Euclidean comparison, a draggable geometric illustration, and a similarity matrix.
- Raw and normalized analogy arithmetic, projected displacement arrows, step playback, honest nearest candidates, and examples that fail.
- Original benchmark: individual questions and predictions, live cancellable batches/categories, and the reproducible complete 19,544-question evaluation.
- Relationship displacement comparisons and a complete 300-coordinate vector inspector.
- Real CBOW/Skip-gram training on one fixed Text8 excerpt, with bounded hyperparameters, actual loss/PCA/neighbors, worker controls, and matched two-configuration comparisons.
- Twelve misconceptions, five scored self-checks with explanations, academic references, data provenance, light/dark themes, keyboard controls, and responsive layouts.

Hierarchical softmax is explained mathematically. The miniature model implements full softmax; the controlled corpus trainer implements negative sampling. This is not a general model-training or arbitrary embedding-import tool.

## Data identity and distribution modes

| Property | Exact value |
| --- | --- |
| Original model | `GoogleNews-vectors-negative300.bin.gz` |
| Included entries | **50,000 unique, case-sensitive entries** |
| Original dimensions | **300** |
| Original storage precision | **float32, unchanged** |
| Raw selected matrix | **60,000,000 bytes** |
| Binary chunks | Four × 15,000,000 bytes |
| Fixed Text8 prefix | **20,000 tokens / 4,290 distinct words** |
| Original analogy benchmark | **19,544 questions / 14 categories** |

The selected matrix's SHA-256 is `4400c1b6fbf44acf5952064a75ead6c36b9a8eec43fa277946c78cc7270f636f`. All 15 million coordinates were independently compared byte-for-byte with the original source. Benchmark vocabulary is prioritized before source-order filling; analogy success never enters selection. Source vocabulary order is not asserted to be exact frequency order.

**Model redistribution permission could not be established.** Text8's historical Wikipedia/GFDL provenance was identified, but complete corpus-specific attribution obligations were not resolved. Consequently:

- The **local standalone** contains the locally acquired data for local examination, subject to applicable rights. Keep it out of public repositories.
- The **public-safe `docs/` version** omits the pretrained matrix, PCA derivatives, and Text8 tokens. Its lessons and illustrative miniature work immediately. For full exploration, choose **Open prepared .w2v file** and select `data/prepared/google-news.w2v`. For training, choose **Load the fixed Text8 subset** and select `data/prepared/text8.json`.
- Imports are restricted by exact source/model dimensions, vocabulary size, schema, and SHA-256 checks. They are not uploaded and cannot be used to replace Word2Vec or its fixed training corpus.
- Public assets include the original benchmark questions, code, local fonts, integrity metadata and third-party notices. Precomputed prediction tables and every screenshot remain local; after importing the exact model, the browser computes benchmark results itself. No vector data is loaded before the explicit model action.

See [DATA_PROVENANCE.md](DATA_PROVENANCE.md), [DATA_VERIFICATION.md](DATA_VERIFICATION.md), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Project code is MIT-licensed; that does not license third-party datasets.

## Reproduce the data

Python 3.9+ and a project-local environment are sufficient. The model download is approximately 1.74 GB. Keep several GB of free disk space. The parser streams the model rather than holding all three million vectors in RAM.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-data.txt
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/prepare_text8.py
.venv/bin/python scripts/prepare_benchmark.py
.venv/bin/python scripts/prepare_embeddings.py
.venv/bin/python scripts/verify_original.py
.venv/bin/python scripts/evaluate_benchmark.py
```

The acquisition script verifies the Gensim mirror's published size and MD5, and records SHA-256. Text8 is checked against the author's original uncompressed MD5. Benchmark downloads are pinned to the original repository commit. Every prepared asset has a manifest checksum.

If automatic acquisition fails, download the original file from the upstream Google Drive release linked in the project archive, or the exact Gensim-maintained release specified in `DATA_PROVENANCE.md`. Place it at `data/raw/GoogleNews-vectors-negative300.bin.gz`. A differently compressed or uncompressed original can be passed to `prepare_embeddings.py --model PATH --original-sha256 SHA256_OF_YOUR_FILE`; the complete decompressed original hash must also match. No substitute model is accepted.

The original 60 MB vector matrix and canonical vocabulary must match pinned SHA-256 checksums exactly. A known prepared package can use a whole-file checksum fast path. For independently regenerated packages, a six-decimal fingerprint of the PCA basis/mean/variance tolerates tiny LAPACK serialization differences; every projected point is also checked against the original vectors within 10⁻⁵. Only fingerprints—not PCA arrays—are hosted. Stored pretrained coordinates are never rounded, normalized in place or changed.

## Build both distributions

```sh
npm ci
npm run build
```

Use `npm run build:public` to regenerate only the public `docs/` website while preserving an existing standalone byte-for-byte. Run `npm run audit:public` before staging. The build uses esbuild and KaTeX. A full local build creates:

- `docs/`: relative-path, static GitHub Pages files. No model, corpus, PCA or precomputed prediction data is hosted. No public asset exceeds 20 MB.
- `dist/word2vec-playground.html`: locally populated, self-contained file with losslessly gzip-compressed binary model data encoded as base64; there are no verbose vector JSON arrays.
- `dist/build-report.json`: exact byte sizes and distribution flags.

Workers are bundled into Blob URLs so the same computation works over `file://` and HTTP. The pretrained worker owns the transferred float32 matrix and cached norms. Exact searches run off the main thread. Training uses a different worker and cannot mutate pretrained values. Fonts and mathematical rendering are local. There are no paid APIs, backend services, accounts, analytics, or API keys.

## Test and inspect

```sh
npm test
.venv/bin/python -m unittest discover -s tests -p 'test_data.py' -v
npm run dev
```

In a second terminal, run the browser suites against the local server and standalone artifact:

```sh
npm run test:browser
node tests/exploration-browser.mjs
node tests/learning-browser.mjs
```

The browser scripts use the installed Chrome at `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`. All three suites support a `CHROME_PATH` environment override. For a different operating system, set that path to your Chrome installation or use Playwright's installed Chromium. No browser installation is required on this machine.

See [MATHEMATICAL_VERIFICATION.md](MATHEMATICAL_VERIFICATION.md) for finite-difference gradients, repeated indices, stable objectives, sampling, PCA and reproducibility. See [TEST_REPORT.md](TEST_REPORT.md) for full-data parity, browser tests, timings, memory limitations, and screenshots. Browser integration uses the full 50,000-entry dataset, not a substitute fixture.

## Academic requirement map

| Requirement | Website location |
| --- | --- |
| Short intuition | `#understand` |
| Formal definition | `#mathematics` |
| Sliding context window | `#context` |
| Meaningful numerical interaction | `#architecture`, `#negative-sampling`, `#experiment` |
| Analogy arithmetic in 2D | `#analogies` |
| Common misconceptions | `#misconceptions` |
| Five self-checks and answers | `#assessment` |
| Academic references | `#references` |

The two central demonstrations are directly linked from the landing page. Scores always use the original 300-dimensional geometry; the first two PCA components preserve only about 5.76% of variance. An attractive 2D arrangement is not evidence of a strong semantic result.

## Deploy on free GitHub Pages when authorized

Deployment target: this repository, branch `main`, folder `/docs`. The user explicitly authorized public deployment on 2026-12-02. To reproduce the Pages configuration:

1. Review `DATA_PROVENANCE.md` and `THIRD_PARTY_NOTICES.md`. Deploy **only the public-safe `docs/` build**. Do not include `dist/`, `data/raw/`, or `data/prepared/`; `.gitignore` excludes them.
2. Create or choose your GitHub repository. Commit only the audited source and `docs/` to its `main` branch. Run `python3 scripts/audit_public.py --staged --history` before pushing; all reachable commits are checked.
3. In GitHub, open **Settings → Pages → Build and deployment**. Select **Deploy from a branch**, branch **main**, folder **/docs**, then save.
4. Wait for GitHub's Pages workflow. The URL is ordinarily `https://YOUR_USERNAME.github.io/YOUR_REPOSITORY/`. The application uses relative URLs and includes `.nojekyll`, so repository subdirectories work.
5. Verify the introductory lessons, load the matching prepared local model and fixed corpus, and check one analogy and one training run.

Visitors acquire/prepare their own exact data locally. Recheck redistribution permissions before changing this distribution policy. A custom domain, paid hosting, API key, or cloud subscription is unnecessary.

## Scientific and practical limits

These vectors are static, corpus-dependent and can encode biases. Similarity is not synonymy or a statement about people. Standard Word2Vec cannot generate an embedding for an unknown vocabulary entry. The small Text8 prefix is a deliberately limited teaching corpus, not a replacement for the Google News training data.

Benchmark scores apply to this 50,000-candidate, benchmark-prioritized subset with exact case and normalized-input arithmetic, not to all three million original entries. Full live benchmark evaluation can take time; use cancellable browser batches or the reproducible locally generated evaluation. Training PCA is recomputed on the 80 most frequent retained words and is not aligned across snapshots or runs. Training losses with different negative counts or objectives should not be directly compared.

Browser timings and heap figures vary by machine. Chromium was tested; Safari and Firefox have not been independently verified. The long-form article has accessible text/tables for important numerical plots, but no external accessibility conformance audit has been performed.
