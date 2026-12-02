# Third-party notices

## Original Word2Vec benchmark

The original analogy questions come from Tomas Mikolov and contributors' [Word2Vec repository](https://github.com/tmikolov/word2vec), commit `20c129af10659f7c50e86e3be406df663beff438`.

Copyright 2013 Google Inc. Licensed under the Apache License, Version 2.0. The full license is included at `data/licenses/WORD2VEC_APACHE_2_LICENSE.txt`. Original questions are converted from line-oriented text into JSON; spelling, capitalization, category boundaries, and question order are unchanged. This project's evaluation implementation is independent.

## Google News pretrained vectors

Attribution: Google News Word2Vec vectors released by the original Word2Vec authors. Acquisition through the [Gensim data release mirror](https://github.com/RaRe-Technologies/gensim-data/releases/tag/word2vec-google-news-300), linked to the [upstream project archive](https://code.google.com/archive/p/word2vec/).

**No redistribution license has been verified.** Gensim's registry says the license was not found. This notice is attribution, not a grant of rights. Public-safe artifacts omit the vectors, prepared local import file, and PCA derivatives. See `DATA_PROVENANCE.md` for exact hashes and source details. Apache-2.0 on the implementation does not establish the license of separately hosted pretrained data.

## Text8

Underlying text: Wikipedia contributors. Text8 extraction and filtering: Matt Mahoney, [About the Test Data](https://mattmahoney.net/dc/textdata.html); [original Text8 download](https://mattmahoney.net/dc/text8.zip).

This project selects the first 20,000 tokens and converts them to JSON; it does not replace or augment that corpus. Historical Wikipedia material has GFDL provenance. A reference copy of GFDL 1.2 is at `data/licenses/GFDL_1_2.txt`. Text8-specific redistribution and full article-level attribution have not been verified. Public-safe artifacts omit the token corpus and offer exact local-file loading. Matt Mahoney's public-domain notice applies to his filtering program, not the underlying Wikipedia prose. See [Wikipedia's copyright policy](https://en.wikipedia.org/wiki/Wikipedia:Copyrights) and `DATA_PROVENANCE.md`.

## NumPy

The local data-preparation and independent verification scripts use [NumPy](https://numpy.org/), version 2.0.2 (BSD 3-Clause). NumPy is a development dependency, not shipped in the browser. Its installed distribution contains the copyright notices and licenses for NumPy and bundled numerical libraries. [NumPy's license](https://github.com/numpy/numpy/blob/v2.0.2/LICENSE.txt).

## Browser mathematics and build dependencies

KaTeX 0.16.25 is used for local mathematical rendering under the MIT license; its fonts and distribution carry their own notices. The build copies the installed package's license into the website notices. esbuild 0.25.12 (MIT) and @playwright/test 1.56.1 (Apache-2.0) and Prettier 3.6.2 (MIT) are development tools; no hosted services are needed. The exact versions are recorded in `package-lock.json`, and installed distributions contain their notices.

No externally hosted image, icon, or font service is required at runtime. Diagrams are project-generated SVG/canvas. System font families are resolved by the user's operating system.

## Project identity

Word2Vec Playground is an independent educational project. It is not an official Google, Wikipedia, Gensim, NumPy, or KaTeX product. Dataset attribution does not imply endorsement.
