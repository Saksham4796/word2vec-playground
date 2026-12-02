# Local scientific data

`curated-vocabulary.json` and `licenses/` are source-controlled. `raw/` and `prepared/` are generated, local-only data and must remain ignored by Git.

Run the pipeline in `DATA_PROVENANCE.md`; do not edit prepared vectors. The Google News source is unrelated to the fixed Text8 training corpus.

Prepared assets:

- `manifest.json`: sources, checksums, selection rules, licensing status, dimensions and benchmark coverage.
- `vocab.json`: exactly 50,000 distinct strings, retaining original case/phrase identifiers and order.
- `vectors-000.bin` through `vectors-003.bin`: original LE float32 coordinates, 12,500 rows / 15 MB per file.
- `projection.json`: exact centered PCA of all raw vectors, 3 components and explained variance.
- `metadata.json`: educational category tags, original row indices and prioritized vocabulary.
- `google-news.w2v`: purpose-specific local import container; header plus identical vector bytes.
- `text8.json`: exact first 20,000 tokens; token counts and immutable corpus fingerprint.
- `benchmark.json`: original 19,544 analogy questions in 14 categories.
- `benchmark-results.json`: reproducibly computed full-subset top-five results and summary statistics.
- `reference-results.json`: independent Python outputs for browser cross-checks.
- `preservation.json`: individual original row byte checksums.
- `original-verification.json`: result of a separate parser's complete original-to-prepared comparison.

Google News vectors, projections, the import container, and Text8 token data are excluded from the public-safe build because redistribution/attribution conditions were not fully established. The public app can open only these precisely identified local datasets. Locally acquired files are not uploaded by the app.
