# Data provenance and reproducibility

This project uses only original Google News Word2Vec vectors for pretrained semantic calculations, the original Word2Vec analogy benchmark, and a fixed Text8 prefix for controlled training. The Google News model and the Text8 demonstration models are independent. No alternate embedding model, synthetic replacement, retraining, quantization, or value adjustment is used.

## Authentic pretrained source

The upstream [Word2Vec project archive](https://code.google.com/archive/p/word2vec/) describes its Google News model as 3,000,000 words and phrases with 300 dimensions, trained on approximately 100 billion words. Its original model link is [GoogleNews-vectors-negative300.bin.gz on Google Drive](https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit?usp=sharing). The archived project metadata, retrieved from [Google's archive storage](https://storage.googleapis.com/google-code-archive/v2/code.google.com/word2vec/project.json), confirms that link and description.

For reliable automatic acquisition, this project uses the [Gensim-maintained release mirror](https://github.com/RaRe-Technologies/gensim-data/releases/download/word2vec-google-news-300/word2vec-google-news-300.gz). Its [registry](https://raw.githubusercontent.com/RaRe-Technologies/gensim-data/master/list.json) identifies exactly that original model and publishes its file length and MD5 checksum. Gensim's release reader uses `KeyedVectors.load_word2vec_format(..., binary=True)`. This project does not depend on or run Gensim; a bounded-memory parser reads the original binary records.

| Integrity check | Value |
| --- | --- |
| Download length | 1,743,563,840 bytes |
| Mirror-published MD5 | `a5e5354d40acb95f9ec66d5977d140ef` |
| Download SHA-256, recorded locally | `cdd97c3b73abcd8e1437ad3837b8faf98fc21258f61f031721fe3e2096ed89d9` |
| Decompressed original binary SHA-256 | `6cb30ecf940501bdb0a0b2921562d4008ab3e461c342b44b48f801211f9c0f8e` |
| Selected raw float32 bytes SHA-256 | `4400c1b6fbf44acf5952064a75ead6c36b9a8eec43fa277946c78cc7270f636f` |

The published MD5 checks transfer integrity against the maintainer's registry. It is not a digital signature. HTTPS, the upstream-to-maintainer provenance chain, recorded SHA-256 hashes, gzip CRC checking, and independent byte comparison provide complementary checks. No claim of cryptographic author attestation is made.

## Exact vocabulary selection

Selection is deterministic and independent of analogy outcomes:

1. Parse all 905 unique, case-sensitive vocabulary strings in the original analogy benchmark.
2. Union them with the reviewed educational list in `data/curated-vocabulary.json`. This list covers places, people, animals, nature, food, science, technology, sports, emotions, and grammar.
3. Scan all original binary records in order. Retain the first exact occurrence of every available priority entry. Of 1,165 requested priority strings, 1,160 exist; all 905 benchmark words exist.
4. Fill to exactly 50,000 unique entries using the earliest remaining original entries matching `[A-Za-z][A-Za-z0-9_.'-]{0,79}`. This excludes the sentence marker, malformed/non-English byte strings, and unnecessarily long entries. Preserve all selected original capitalization, punctuation, and phrase underscores.
5. Write the final selected rows in their original model order.

The five unavailable curated phrases are `machine_learning`, `mobile_phone`, `open_source`, `operating_system`, and `social_media`. Their absence is reported, not filled with fabricated vectors. Other phrases, such as `New_York`, remain available.

The original vocabulary order is used only as a stable selection order. **It is not asserted to be an exact frequency ranking.** The curation file, source model, benchmark, selected words, original row indices, row byte checksums, and final assets are hashed in the manifest.

Each selected vector is copied as its 1,200 original bytes: **300 little-endian float32 coordinates**, unchanged. The vector matrix contains exactly **15,000,000 coordinates / 60,000,000 bytes**. Four binary chunks contain 12,500 vectors / 15,000,000 bytes each. Normalization occurs only in temporary numerical calculations; stored pretrained values stay immutable.

## PCA and illustrative categories

The global projection is exact PCA of all 50,000 raw vectors after subtracting their float64 mean. `numpy.linalg.eigh` decomposes the 300 × 300 covariance matrix. Each component's sign is fixed by making its largest-magnitude loading positive. `projection.json` stores the mean, three components, all projected coordinates, eigenvalues, and explained variance ratios.

PC1, PC2, and PC3 explain approximately 3.4944%, 2.2650%, and 1.6054% of total variance. The first two explain only 5.7594%; apparent closeness in that display is not a similarity ranking. All reported semantic results use all 300 dimensions.

Semantic category labels are manually curated navigation aids, not learned classifications, clustering results, or interpretations of individual embedding dimensions. The majority of words are uncategorized. All 50,000 remain searchable.

## Fixed Text8 corpus

Source: [Matt Mahoney, Text8 ZIP](https://mattmahoney.net/dc/text8.zip), documented on [About the Test Data](https://mattmahoney.net/dc/textdata.html). Text8 is a 100,000,000-byte prefix of cleaned English Wikipedia text from a March 2006 dump. The original [Word2Vec demo-word.sh](https://github.com/tmikolov/word2vec/blob/20c129af10659f7c50e86e3be406df663beff438/demo-word.sh) uses this corpus.

The author-published uncompressed MD5 is `3bea1919949baf155f99411df5fada7e`, which the preparation script verifies. The uncompressed SHA-256 is `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7`. The ZIP SHA-256 is `a6640522afe85d1963ad56c05b0ede0a0c000dddc9671758a6cc09b7a38e5232`.

This project selects exactly the **first 20,000 whitespace-delimited tokens**, starting at token zero and retaining order. The prefix contains **4,290 distinct words**. No additional case conversion, stemming, sentence segmentation, stopword deletion, sampling, or shuffling occurs during preparation. Text8 itself already lowercases text, spells digits, removes markup, and reduces separators to spaces. Its first tokens are `anarchism originated as a`.

The selected token sequence, joined with single ASCII spaces, has SHA-256 `f4a0c50e09f5cab455b69c7f6459a28ba8d4f7537a38843ab5b2aefdd379f355`. The JSON asset has SHA-256 `4b779153ad446ee056ae5dfee9895611e920f70c778389b34fc1ddea7c161ee6`. The public application accepts only that fixed prefix. Minimum count and frequent-word subsampling are training-time hyperparameters and do not replace the underlying corpus.

The prefix was selected before training outcomes were observed, at a size within the requested 10,000–50,000-token range. It is small enough for responsive browser demonstrations; it is not representative of Wikipedia as a whole. Browser timing and responsiveness measurements are in `TEST_REPORT.md`.

## Original analogy benchmark

Source: [questions-words.txt](https://raw.githubusercontent.com/tmikolov/word2vec/20c129af10659f7c50e86e3be406df663beff438/questions-words.txt), pinned to repository commit `20c129af10659f7c50e86e3be406df663beff438`. There are **19,544 questions in 14 categories**: 8,869 semantic and 10,675 syntactic. The original spelling and capitalization are retained. Source checksum is recorded in `benchmark.json`.

For a question `a b c d`, the default query is `unit(b) − unit(a) + unit(c)`. Rank cosine similarity to every one of the 50,000 selected vectors, excluding `a`, `b`, and `c`. Match vocabulary case exactly; do not uppercase all strings as the original C accuracy program does. Break equal scores by selected vocabulary index. Unknown source or expected-answer words make a question ineligible. These implementation choices mean the scores are not a direct reproduction of a published full-model result.

`evaluate_benchmark.py` computes every question using NumPy float64 arithmetic on the unchanged float32 inputs. It writes actual top-five predictions and correctness flags, plus aggregate metrics and the vector checksum. All 905 benchmark words were prioritized during vocabulary selection, yielding 100% coverage. No analogy correctness information was used to select them.

| Scope | Eligible / total | Top-1 | Top-5 |
| --- | ---: | ---: | ---: |
| All | 19,544 / 19,544 | 75.2916% | 89.5415% |
| Semantic | 8,869 / 8,869 | 75.8823% | 89.4577% |
| Syntactic | 10,675 / 10,675 | 74.8009% | 89.6112% |

These are results for this **benchmark-prioritized 50,000-candidate subset**. They are not full 3,000,000-word model scores and should not be compared without matching coverage, candidate vocabulary, case policy, exclusions, and arithmetic convention. `reference-results.json` also contains independent cosine, Euclidean, nearest-neighbor and raw/normalized analogy fixtures for JavaScript verification.

## Licensing and distribution decisions

Reviewed on 2026-12-02 using the linked primary/maintainer sources.

- **Google News vectors:** redistribution permission was not established. The Gensim registry explicitly says `license: not found`. The upstream code archive lists Apache-2.0 for the code but no separate model-content license. This project does not infer a vector license from the code's license. The locally acquired vectors and their PCA derivatives are omitted from the public-safe website. A precise local-file loader restores the full pretrained experience without uploading the file or supporting arbitrary embedding models.
- **Text8:** Wikipedia's [copyright policy](https://en.wikipedia.org/wiki/Wikipedia:Copyrights#Additional_availability_of_text_under_the_GNU_Free_Documentation_License) confirms that pre-June-2009 Wikipedia text was released under the GFDL. The underlying March-2006 material therefore has historical GFDL provenance. However, Text8's distributor does not specify a separate corpus license; its cleaning removes article-level provenance and notices. Gensim's registry also says its Text8 license was not found. The distributor's public-domain statement applies to its Perl filtering program, not to Wikipedia text. Because this project has not audited the transformed prefix's article-level attribution and quotation exceptions, the public-safe website also omits the token corpus and accepts only the exact prepared local prefix. A copy of GFDL 1.2 is supplied as background, not a claim that this project has resolved all redistribution conditions.
- **Original analogy benchmark:** supplied within the original Word2Vec repository under its Apache-2.0 license, with no separate contrary notice found. Its license is included in `data/licenses/WORD2VEC_APACHE_2_LICENSE.txt` and the third-party notices. This permission is not extended to separately hosted Google News vectors.
- **Project code and dependencies:** see `LICENSE` and `THIRD_PARTY_NOTICES.md`. Dependency licenses do not license datasets.

The fully populated local standalone artifact is for local examination subject to applicable rights; it is not the public-distribution build. Keep it, `data/raw`, and `data/prepared` out of Git. The deployment-ready `docs/` directory uses the conservative local-import mode. This project is independent and is not an official Google product.

## Reproduce locally

From the project root, use Python 3.9+ and NumPy 2.0.2 in a project-local virtual environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-data.txt
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/prepare_text8.py
.venv/bin/python scripts/prepare_benchmark.py
.venv/bin/python scripts/prepare_embeddings.py
.venv/bin/python scripts/verify_original.py
.venv/bin/python scripts/evaluate_benchmark.py
.venv/bin/python -m unittest discover -s tests -p 'test_data.py' -v
```

The model download is approximately 1.74 GB compressed. Preparation streams the model and never holds all three million vectors in memory. Keep several GB of disk space available. Only the selected 60 MB matrix is used by the browser.

If automated download is unavailable, obtain the exact original file from the upstream archive link or the verified Gensim release, place it in `data/raw/GoogleNews-vectors-negative300.bin.gz`, and run the preparation commands. The default path requires the published mirror length and MD5. A differently compressed original or an uncompressed original `.bin` can be supplied with `--model` and `--original-sha256 YOUR_FILE_SHA256`; the script additionally checks the full decompressed SHA-256 against the authenticated original binary above. A renamed or altered alternative model is rejected.

`google-news.w2v` is a project-specific local container, not a general Word2Vec import format. It contains a 4-byte little-endian unsigned JSON-header length, a UTF-8 JSON header (`format: word2vec-playground-v1`, exact vocabulary, dimensions, count, projection and vector SHA-256), followed by the unchanged little-endian float32 matrix. The header may not end at a four-byte boundary; readers must copy/slice the vector bytes before creating an aligned typed array.

No data was uploaded or published while preparing this project.

## Public GitHub Pages deployment policy

The authorized public repository is `Saksham4796/word2vec-playground`, with Pages built from `main` and `/docs`. The deployment additionally excludes full computed benchmark tables, all screenshots, generated test results, logs and caches. Visitors compute original-vector results only after opening verified local files. Public integrity metadata contains hashes and dimensions, not vector/PCA/corpus arrays. An optional opt-in browser cache retains verified files on the visitor's device and never uploads them.

To prepare local files in a freshly cloned repository, run `python3 scripts/prepare_local.py` (Python 3.9–3.12). The same verified acquisition and deterministic selection pipeline is used. Cross-platform import preserves the exact matrix/vocabulary hashes while permitting only numerically verified PCA serialization differences; see README.

The Gensim release and its release-asset redirect were checked with the Pages origin: they do not currently provide the cross-origin headers needed for direct browser fetching. The source download link remains available for normal user downloads; this site neither proxies it nor creates a new model mirror.
