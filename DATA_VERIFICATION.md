# Independent data verification

Verified locally on 2026-12-02. No substitute embedding model or synthetic pretrained vectors were used.

## Completed checks

| Check | Observed result |
| --- | --- |
| Original Google News mirror acquisition | 1,743,563,840 bytes; matched the maintainer-published MD5 |
| Original binary header | `3000000 300` |
| Selected vocabulary | Exactly 50,000 unique, case-sensitive entries |
| Original precision | 300 little-endian float32 values per entry |
| Complete selected matrix | 15,000,000 coordinates / 60,000,000 bytes |
| Non-finite or zero-norm rows | None |
| Split binary assets | Four 15,000,000-byte files, each below 20 MB |
| Independent source preservation scan | All 50,000 vectors compared byte-for-byte with the original source using a second parser |
| Per-row preservation | SHA-256 recorded for every original 1,200-byte row; all prepared rows match |
| Prepared import container | Header/dimensions/vocabulary checked; payload is byte-identical to the four chunks |
| Corpus | Exactly 20,000 initial Text8 tokens; 4,290 unique words; verified against author-published full Text8 MD5 |
| Benchmark | Exactly 19,544 questions, 14 categories, 905 unique original case-sensitive words |
| Benchmark coverage | All 905 source words present; 19,544 eligible / 19,544 total; zero excluded |
| Full-data Python unit suite | 10 tests passed in 0.427 seconds on the recorded run |

`tests/test_data.py` tests the full prepared dataset, not a small fixture. It checks shape/precision/uniqueness, every chunk checksum, every original row checksum, independent preservation evidence, PCA orthonormality/centering/projection, the complete import payload, corpus counts/fingerprint, benchmark source preservation/coverage, scalar cosine cross-checks, benchmark summary derivation, and provenance policy.

Commands:

```sh
python3 scripts/verify_original.py
python3 -m unittest discover -s tests -p 'test_data.py' -v
python3 scripts/evaluate_benchmark.py
```

The immutable vector payload SHA-256 is `4400c1b6fbf44acf5952064a75ead6c36b9a8eec43fa277946c78cc7270f636f`.

## Independent numerical reference

`reference-results.json` contains 10 pairwise cosine/Euclidean comparisons, five complete nearest-neighbor top-ten results, and 20 analogy results (10 expressions, each with raw and normalized-input arithmetic). They were computed independently in NumPy float64 using all unchanged float32 coordinates and an exhaustive scan across all 50,000 candidates.

The Python test suite additionally recomputes the 10 cosine values with scalar Python arithmetic and agrees to 12 decimal places. Browser-versus-Python agreement, worker behavior and UI tests are reported separately in `TEST_REPORT.md` and `MATHEMATICAL_VERIFICATION.md`; this document does not claim browser checks that were not performed by the data verifier.

The global display PCA uses all 50,000 raw vectors, a float64 mean and covariance matrix, and `numpy.linalg.eigh`. Tests verify its mean, orthonormal components, actual coordinates, and finite positive explained variance. The first three explained variance fractions are `0.034944083755333366`, `0.022649966985774216`, and `0.016053746944933722`. Semantic rankings never use these projected distances.

## Complete original benchmark computation

The exhaustive NumPy computation took 9.12 seconds on this machine, using batches of 128 questions and the exact selected vocabulary. Timing is device-dependent and is not a browser performance claim.

For each original `a b c d` question, form `unit(b) − unit(a) + unit(c)`. Rank every selected candidate by cosine; exclude the three inputs. Match case exactly. Resolve ties by original subset index. This differs from the original C evaluator's forced-uppercase convention, so published scores with other policies are not directly comparable.

| Scope | Eligible | Correct top-1 | Top-1 | Correct top-5 | Top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 19,544 | 14,715 | 75.2916% | 17,500 | 89.5415% |
| Semantic | 8,869 | 6,730 | 75.8823% | 7,934 | 89.4577% |
| Syntactic | 10,675 | 7,985 | 74.8009% | 9,566 | 89.6112% |

Every result has its actual top-five candidates and scores in `benchmark-results.json`; aggregate statistics are re-derived from those records by automated tests. The results file is tied to the exact vector SHA-256.

Vocabulary selection deliberately prioritized benchmark vocabulary, improving coverage. It did not use benchmark outcomes. These scores concern only the selected 50,000 candidates and are not results for the full original model.

## Independent source review

The data verifier reviewed the educational text, sliding-window generator, main integration, numerical objectives, training worker, and relevant explorer math. The CBOW mean and its repeated-row derivatives, Skip-gram pair generation, sampled binary loss, positive-collision policy, repeated-negative accumulation, pre-update gradients, seeded dynamic windows, and PCA point-versus-displacement distinction are consistent with the stated implementations.

The review identified and reported three concrete corrections: the Text8 snapshot month (March rather than April), qualification of dynamic windows as the training default because they can be disabled, and omission of the actual raw-data directory from Git exclusions. It also found that the hero's label flag did not match the plotting API; the root integrator corrected these items. Training models are explicitly distinguished from original immutable Google News vectors.

The training implementation deliberately permits a sampled negative to equal the positive target and accumulates all repeated gradients simultaneously. It therefore optimizes the documented K-draw negative-sampling objective, with an explicit distinction from the original C implementation's skipped-positive-collision policy. This is not a claim of bitwise reproduction of the C trainer.

## Distribution and limits

Google News redistribution permission was not established. Text8 has historical Wikipedia/GFDL provenance, but corpus-specific attribution and quotation conditions were not fully audited. The public-safe build therefore omits both local datasets and Google News PCA derivatives; exact local-file loading restores the functionality. See `DATA_PROVENANCE.md` for source evidence and `THIRD_PARTY_NOTICES.md` for notices.

The original model's full-source digest checks depend on the trusted Gensim mirror and its published checksum, not a signature from the original authors. Word2Vec's source-code license is not assumed to license the pretrained model. No data was published during this verification.
