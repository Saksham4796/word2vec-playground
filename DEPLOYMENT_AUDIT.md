# Public deployment data audit

Publication scope: the user-authorized repository `https://github.com/Saksham4796/word2vec-playground`, branch `main`, GitHub Pages source `/docs`. This audit does not authorize any other destination.

## Distribution boundary

The repository and its reachable Git history may contain project source, dependency manifests, test **source**, data-preparation scripts, original human-authored documentation, third-party notices/licenses, curated educational word lists, the original Apache-licensed analogy benchmark questions, and the public-safe `docs/` website. Its model/corpus import controls process the visitor's local files; they do not publish those files.

The following remain local and must never be staged, committed, pushed, or included in Pages assets:

- `data/raw/`, `data/prepared/`, and any renamed copies of their generated data.
- Google News float32 matrices, vocabulary dumps, prepared `.w2v` containers, PCA coordinates/bases/means, and numerical reference fixtures.
- Text8 corpus tokens, corpus JSON, or substantial corpus excerpts.
- Full pretrained-derived benchmark prediction/score tables (`benchmark-results.json`). Although factual aggregate measurements can be described in research reports, the complete computed asset is excluded under this deployment's conservative boundary.
- The populated standalone `dist/word2vec-playground.html`, any other offline bundle containing model or corpus data, and compressed/base64 copies.
- **All screenshots**, including ones that appear harmless. Genuine-model screenshots expose derived PCA positions; training screenshots expose corpus words/learned geometry. Excluding every screenshot prevents inconsistent treatment.
- Generated test result JSON/TAP, training measurement dumps, logs, caches, dependencies, local browser profiles, credentials, and session files.

Aggregate scientific metrics and a few named educational examples in authored documentation are factual explanations, not a distribution of the vector matrix, PCA geometry, vocabulary dump, or corpus. Exact SHA-256 hashes, byte sizes, source URLs, and the local package identity are allowed integrity metadata. A filename or hash referring to a local-only asset does not embed that asset, but the public manifest should expose only required import-verification metadata and must not advertise a bundled computed benchmark table.

## Initial findings

The initial pre-Git audit found no existing Git repository/history. The public directory did contain `docs/assets/data/benchmark-results.json` (6,547,848 bytes) and a manifest pointer to it. The build copied that file unconditionally. These were reported for removal from the public-only build; the complete evaluation remains available in the preserved local standalone and can be recomputed from a visitor's exact imported model.

The audit also identified screenshots under both `screenshots/` and `tests/screenshots/`, plus generated test JSON/TAP and data logs. They are excluded from the publication allowlist. Test source references the local prepared fixtures rather than containing original 300D vectors. Educational synthetic arrays used for mathematical unit tests are labeled test fixtures and are independent of the pretrained dataset.

## Automated audit

`scripts/audit_public.py` is read-only and performs no network operations or Git mutations. It checks an explicit set of allowed public paths and file types; every file under `docs/` is inspected, including unexpected files. It checks:

- Public-mode entry point and absence of populated model, corpus or hero-data HTML elements.
- No unexpected binary files; only verified KaTeX WOFF2 fonts are permitted.
- File size below 20 MB, long encoded payloads, known credential/private-key patterns, and substantial local Text8 token sequences.
- Exact file hashes against local restricted-data fingerprints, detecting complete renamed copies.
- Manifest identity/distribution policy and absence of embedded vector, vocabulary, corpus or PCA arrays.
- Original benchmark schema; model-derived prediction tables are outside the allowed paths.
- With `--staged`, every actual Git index blob and file mode.
- With `--history`, every path/blob in every reachable commit, so deleting a forbidden file in a later commit does not hide it from the check.

Run after the final public build and before staging:

```sh
python3 scripts/audit_public.py --report .local/deployment-audit-working.json
```

Then, after the explicit source/docs allowlist is staged, inspect the actual index:

```sh
python3 scripts/audit_public.py --staged --report .local/deployment-audit-index.json
```

After committing, and **before pushing**, inspect the index and all reachable history:

```sh
python3 scripts/audit_public.py --staged --history --report .local/deployment-audit-history.json
```

Reports must remain under ignored `.local/`. A nonzero exit status blocks publication until the reported issue is resolved. The script prints file paths and reasons, never matching secret values or corpus contents. A successful working-tree audit does not by itself establish a clean staged index or history; those modes must be run against the concrete proposed commit.

## Staging recommendation

Use explicit paths for source files, scripts, source tests, allowed documentation/licenses, dependency manifests and the audited public directory. Do not run `git add .`, `git add -A`, or broad `git add tests data` commands. In particular, the `tests/` directory mixes safe source with local-only generated reports and screenshots. Keep restrictive ignore rules as an additional guard, not as a replacement for the staged-blob/history audit.

This is a project-specific content audit rather than a universal secret detector or legal guarantee. Source provenance and unresolved redistribution conditions remain documented in `DATA_PROVENANCE.md`. Browser behavior and destination/Pages configuration require their own verification. Final audit command results are recorded locally in the `.local/deployment-audit-*.json` reports at publication time.
