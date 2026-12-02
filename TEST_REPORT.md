# Initial local testing and performance report

This report records the initial local build. The subsequent GitHub Pages deployment excludes all screenshots and precomputed prediction tables, adds local persistence and cross-platform validation, and is verified separately by `tests/public-live.mjs`. See `DEPLOYMENT_AUDIT.md`. The original standalone remains unchanged.

Verified locally on **2026-12-02**, macOS ARM64, Google Chrome **158.0.8127.107**, Node **20.16.0**, Python **3.9.6**, NumPy **2.0.2**. Tests use real complete data, not synthetic replacement embeddings.

## Results

| Suite | Passing | Failed / skipped |
| --- | ---: | ---: |
| JavaScript mathematics, contexts, original-data parity | 84 | 0 / 0 |
| Python scientific-data checks | 10 | 0 / 0 |
| General browser integration | 10 | 0 / 0 |
| Full pretrained exploration browser integration | 24 | 0 / 0 |
| Training and numerical laboratory browser integration | 13 | 0 / 0 |

**94 automated mathematical/data tests and 47 browser integration checks passed.** Browser suites reported zero uncaught exceptions. The general suite additionally checks console errors and recorded none. Tests ran against the standalone file and the public-safe `/docs/` repository subdirectory. No permission or file-access relaxation was needed for the standalone tests.

Reproduction commands and browser executable configuration are in [README.md](README.md). TAP output is in `test-results/math-full.tap`; browser reports are in `test-results/browser-report.json`, `tests/exploration-browser-results.json`, and `tests/learning-browser-results.json`. These are measured integration checks, not a claim of exhaustive cross-browser coverage.

## Scientific data

- Exactly **50,000 unique case-sensitive original entries**, each with **300 original float32 coordinates**.
- All **15,000,000 coordinates** independently compared with the source, byte-for-byte, using a separate original-model scan.
- SHA-256 checked for each 15 MB vector chunk, complete matrix, prepared package and data manifest entries; original source published MD5 and byte length verified.
- Fixed Text8: first **20,000 tokens**, **4,290 distinct words**, exact token order and checksum retained.
- Benchmark: all **19,544 original questions** retained and eligible under this benchmark-prioritized vocabulary. All results computed from the same exact matrix.
- Independent Python parity: 10 similarity/Euclidean pairs, five complete top-10 neighbor rankings, and 20 raw/normalized analogy rankings. JavaScript scans all 50,000 candidates, with the same exclusions and tie policy.
- PCA basis orthonormality, centered projection and explained variance verified. Arithmetic point projection and displacement projection tested separately.

The independent full benchmark gives **75.2916% top-1** and **89.5415% top-5**. These are scores for this 50,000-candidate subset, not the full three-million-entry model. The vocabulary prioritizes benchmark words; 100% question coverage is intentional and disclosed. See [DATA_VERIFICATION.md](DATA_VERIFICATION.md).

## Numerical correctness

Full-softmax and negative-sampling derivatives were checked with central finite differences for every parameter of small SG/CBOW objectives, including repeated context rows, duplicate negatives, and positive/noise collisions. Step size is 10⁻⁵; absolute gradient error tolerance is 2 × 10⁻⁸. Stable sigmoid, softplus, log-sigmoid, softmax and log-sum-exp were checked at extreme logits. Sampling distributions, seeded randomness, actual SGD updates, window boundaries, PCA, zero vectors, invalid settings and unknown words were tested.

Training runs with different chunk schedules produce identical final parameters for a fixed seed/configuration. Pause preserves weights and random state; stop/reset cancel work. Inspecting completed models no longer changes reported duration or adds fake loss points. More detail is in [MATHEMATICAL_VERIFICATION.md](MATHEMATICAL_VERIFICATION.md).

## Browser behavior

The standalone was opened directly via **file://**, with networking disabled. It made **zero HTTP requests**, including for workers, fonts, model data, corpus data, benchmark data or mathematical rendering. Real model loading, exact searches and analogy arithmetic worked offline.

The HTTP version was served at `/docs/`, validating repository-relative paths. Initial requests included application code, local fonts, the benchmark and its manifest; no pretrained vector or Text8 token download occurred. Wrong/corrupt model files and arbitrary corpus JSON were rejected. Exact original-model and fixed-corpus packages were accepted after SHA-256 validation.

Covered controls include navigation, custom context sentences, center selection, radius, CBOW/SG, seeded dynamic windows, animation timing/pause/reset, all five quiz answers/retry, theme, keyboard focus, exact autocomplete, collections, selection, 2D/3D cameras, PNG export, neighbor count/order, similarity matrix, raw/normalized analogies, step animation, relation directions, all 300 coordinates, benchmark predictions/batches/cancellation/full results, miniature forward/loss/backward/update, negative sampling, real training and paired comparisons.

Both desktop **1440 × 1000** and mobile **390 × 844** layouts were checked, including resizing after all pretrained analyses were populated. No document-level horizontal overflow remained. Wide numerical tables scroll within their panels. Mathematical rendering produced no KaTeX errors. Keyboard controls and alternative tables/text for numerical plots were checked; a formal WCAG audit was not performed.

## Performance and artifact sizes

| Measurement | Recorded value |
| --- | ---: |
| Standalone HTML | 47,113,877 bytes (47.11 MB) |
| Entire public-safe website | 8,156,896 bytes (8.16 MB) |
| Raw selected embedding matrix | 60,000,000 bytes (60 MB) |
| Losslessly gzipped prepared model package | 28,181,580 bytes |
| Local import package | 63,683,255 bytes |
| Largest public asset | 6,547,848 bytes; benchmark evaluation JSON |
| Standalone initial render in isolated explorer run | 323 ms |
| Full model load + initialization in isolated explorer run | 1741 ms |

The complete offline file embeds a gzip-compressed binary package as base64. The original float32 values are not quantized. The public website includes no vector matrix, PCA derivatives or Text8 token asset; it accepts matching local packages. All public assets are below 20 MB. Large benchmark evaluation results load only when requested. `dist/build-report.json` is the authoritative byte inventory for the current build.

Chrome main-context heap snapshots after loading and analysis were approximately **123–139 MB used** and **188–199 MB reserved** in two test paths. These are coarse browser estimates, exclude some worker/native allocations, and are not peak process-memory measurements. The model's immutable raw vector storage is 60 MB, plus cached norms and PCA/vocabulary metadata. All exact scans and training execute in background workers.

Real one-epoch full-prefix Node measurements at d=24, radius2, K=5, minimum count3 retained 1,156 vocabulary entries. Skip-gram processed 48,766 examples in about 0.274 seconds of pure computation; CBOW processed 16,212 examples in about 0.111 seconds. Browser training deliberately yields every 500 examples to make control and learning changes observable; its displayed wall time includes this pacing and PCA/report work, excluding explicit user pause. These are educational performance observations on this machine, not cross-device benchmarks or comparable-quality claims.

## Visual review and refinements

Reviewed the following rendered screenshots:

- Desktop landing, genuine pretrained PCA — `screenshots/desktop-offline.png` (local only)
- Public-safe conceptual landing — `screenshots/desktop-public.png` (local only)
- Dark mode — `screenshots/desktop-dark.png` (local only)
- Desktop context window — `screenshots/desktop-context.png` (local only)
- Desktop analogy arithmetic — `screenshots/desktop-analogy.png` (local only)
- Mobile landing — `screenshots/mobile-offline.png` (local only)
- Mobile context window — `screenshots/mobile-context.png` (local only)
- Mobile analogy arithmetic — `screenshots/mobile-analogy.png` (local only)
- Actual training results — `tests/screenshots/learning-desktop.png` (local only)
- Mobile negative-sampling laboratory — `tests/screenshots/learning-mobile.png` (local only)

Refinements addressed headings, readable control text, relationship-table overflow on viewport changes, mobile analogy-input widths, hero labels, selected-point label collisions, and arithmetic annotations. Label offsets and leader lines improve readability without moving any PCA points. Plot bounds use the visible components and the same scale on both axes. Tall component captures temporarily hide sticky navigation to avoid screenshot-stitching artifacts; this does not change the delivered website.

## Limitations and deployment boundary

The in-app browser preview host was unavailable, so verification used the user-requested Playwright workflow against the locally installed Chrome. Safari/Firefox and very low-memory mobile devices have not been independently tested. Canvas plots provide keyboard/search controls and adjacent numerical alternatives, but accessibility conformance is not independently certified.

Google News model redistribution permission and Text8-specific attribution completeness remain unresolved. The public build deliberately loads the verified data from the visitor's device; the locally populated standalone is not intended for public redistribution without resolving those rights. The Google News source and prepared local data, build output and caches are excluded from Git. Nothing was published, pushed remotely or registered with a hosting provider.

Small-corpus training can produce weak or misleading neighborhoods. Global PCA retains only about 5.76% of variance in two dimensions; its geometry is a view, not a replacement for 300D cosine. Losses from different negative counts/architectures are not directly comparable. Whole-benchmark live evaluation can take time, so exact precomputed results and cancellation are available.
