export const intro = String.raw`
<section class="chapter" id="understand">
  <div class="section-heading"><div><span class="eyebrow">PART I · UNDERSTAND</span><h2>You shall know a word<br>by the company it keeps.</h2></div><span class="section-tag">The intuition</span></div>
  <div class="editorial-grid"><div><p class="lead">A word starts as a symbol. Its contexts give it a place.</p><p>“The <strong>cat</strong> sleeps on the sofa.” “The <strong>dog</strong> sleeps on the rug.” Cat and dog can fill similar roles, even when they never appear in the same sentence. Word2Vec turns this regularity into a learning problem: predict a word from its neighbors, or predict its neighbors from a word.</p><p>Each vocabulary entry gets a dense numerical vector. Prediction errors adjust those vectors. Words useful in similar contexts often develop similar representations. This is the <em>distributional hypothesis</em>, made computational.</p><p>A doctor and a nurse share many contexts; apple and orange do too. Paris and France have a different relationship: association does not imply interchangeability. Neither co-occurrence nor vector similarity guarantees synonymy. <a href="#ref-1" class="citation">[1, 2]</a></p></div>
  <div class="intuition-card"><span class="eyebrow">SAME FRAME · DIFFERENT WORD</span><div class="context-line">the <mark>cat</mark> sleeps on the sofa</div><div class="context-line">the <mark>dog</mark> sleeps on the rug</div><div class="context-line">the <mark>fox</mark> sleeps in the den</div><div class="context-caption"><span class="tiny-orbit">v</span><p>Similar prediction tasks<br><strong>Related representations</strong></p></div><small>Illustrative sentences, not pretrained model results.</small></div></div>
  <div class="panel representation"><div><h3>From identity to relationship</h3><p>A one-hot vector identifies a word. A learned vector can express how it relates to others.</p><div class="segmented" aria-label="Representation"><button id="onehot-tab" class="active" aria-pressed="true">One-hot</button><button id="dense-tab" aria-pressed="false">Dense embedding</button></div></div><div id="representation-output"></div></div>
</section>`;
export const theory = String.raw`
<section class="chapter" id="mathematics"><div class="section-heading"><div><span class="eyebrow">THE MATHEMATICAL FOUNDATION</span><h2>Two objectives. One useful space.</h2></div><span class="section-tag">Formal definition</span></div>
<p class="section-intro">Word2Vec is a family of shallow prediction models. There is no nonlinear hidden activation between the embedding lookup and the output scores. The useful representation lives in the learned weight matrices. <a href="#ref-1" class="citation">[1, 2, 4]</a></p>
<details class="notation" open><summary>A shared notation</summary><div class="table-wrap"><table><thead><tr><th>Symbol</th><th>Meaning</th><th>Shape or range</th></tr></thead><tbody><tr><td>\(w_1,\ldots,w_T\)</td><td>Corpus token sequence</td><td>\(w_t\in\mathcal V\)</td></tr><tr><td>\(V, d, R\)</td><td>Vocabulary size, dimension, window radius</td><td>Positive integers</td></tr><tr><td>\(C_t\)</td><td>Context positions within radius, excluding \(t\)</td><td>Truncated at corpus boundaries</td></tr><tr><td>\(E,U\)</td><td>Input and output embedding matrices</td><td>\(\mathbb R^{V\times d}\)</td></tr><tr><td>\(v_w,u_w\)</td><td>Rows of \(E,U\), written as column vectors</td><td>\(\mathbb R^d\)</td></tr><tr><td>\(h,z,p\)</td><td>Hidden representation, logits, probabilities</td><td>\(d, V, V\)</td></tr></tbody></table></div></details>
<div class="grid-two objectives"><article class="panel"><span class="pill teal">CBOW</span><h3>Context predicts the center.</h3><p>Look up every context embedding, then take its mean. The mean loses context order; this is a continuous bag of words.</p>$$h_t=\frac{1}{|C_t|}\sum_{j\in C_t}v_{w_j},\quad z_w=u_w^\top h_t$$ $$p(w\mid C_t)=\frac{e^{z_w}}{\sum_{q\in\mathcal V}e^{z_q}}$$ $$\mathcal L_{\mathrm{CBOW}}=-\sum_{t:|C_t|>0}\log p(w_t\mid C_t)$$<details><summary>From a one-hot vector to a gradient</summary><p>For a one-hot column \(x_w\in\mathbb R^V\), the lookup is \(E^\top x_w=v_w\). Let \(y=x_{w_t}\). A single-example cross-entropy is \(-z_{w_t}+\operatorname{LSE}(z)\). Its logit gradient is \(p-y\).</p>$$\nabla_U\ell=(p-y)h^\top,\qquad\nabla_h\ell=U^\top(p-y)$$<p>Each context occurrence receives \(\nabla_h\ell/|C_t|\). If a word repeats in the context, contributions to its shared matrix row add. The miniature walkthrough below uses these exact gradients.</p></details></article>
<article class="panel"><span class="pill violet">SKIP-GRAM</span><h3>The center predicts its context.</h3><p>One center embedding participates in a separate prediction for each context position. The same word can be a target many times.</p>$$h_t=v_{w_t},\quad z_w=u_w^\top v_{w_t}$$ $$p(w_j\mid w_t)=\frac{\exp(u_{w_j}^\top v_{w_t})}{\sum_{q\in\mathcal V}\exp(u_q^\top v_{w_t})}$$ $$\mathcal L_{\mathrm{SG}}=-\sum_{t=1}^T\sum_{j\in C_t}\log p(w_j\mid w_t)$$<details><summary>Follow the optimization</summary><p>For each center–context pair, use the same softmax gradients as CBOW, with \(h=v_{w_t}\) and target \(w_j\). Only one input row receives the hidden gradient. All output rows receive a full-softmax gradient.</p>$$\theta\leftarrow\theta-\eta\nabla_\theta\ell$$<p>The training lab instead uses negative sampling for efficient updates. Its displayed loss is the sampled binary objective, not full-softmax cross-entropy.</p></details></article></div>
<div class="panel efficient"><h3>Making millions of words tractable</h3><div class="grid-three"><div><h4>Full softmax</h4><p>A normalized distribution over the vocabulary. One prediction scores every output word: \(O(Vd)\).</p></div><div><h4>Hierarchical softmax</h4><p>Words are leaves of a binary tree. A probability is the product of branch decisions along a path; a Huffman tree shortens common-word paths. Cost is roughly \(O(d\log V)\), with word-dependent path length.</p></div><div><h4>Negative sampling</h4><p>A positive pair and \(K\) sampled negatives train binary classifiers. Cost is \(O((K+1)d)\). Sigmoid scores are <strong>not</strong> a normalized vocabulary distribution.</p></div></div>
$$\ell_{\mathrm{NS}}=-\log\sigma(u_o^\top h)-\sum_{k=1}^{K}\log\sigma(-u_{n_k}^\top h),\qquad P_n(w)=\frac{f(w)^{3/4}}{\sum_q f(q)^{3/4}}$$
<details><summary>Negative-sampling derivatives & numerical stability</summary><p>For a sampled output row \(r\), label \(y\in\{0,1\}\), and dot product \(s=u_r^\top h\), let \(g=\sigma(s)-y\). Then \(\nabla_{u_r}\ell=g h\) and \(\nabla_h\ell=g u_r\). Contributions for repeated sampled indices are summed before applying a simultaneous update. The same CBOW averaging rule distributes the hidden gradient.</p><p>Compute binary cross-entropy with stable softplus, and softmax by subtracting the largest logit before exponentiation. Cache the original vectors during an update so gradients are evaluated at the same parameter state. <a href="#ref-4" class="citation">[4]</a></p></details>
</div>
<div class="grid-two prose-panels"><article><h3>Less frequent noise, more useful context</h3><p>Raising frequencies to the ¾ power flattens the noise distribution. Frequent words still appear often, but less disproportionately. This is separate from <em>subsampling</em>, which drops frequent tokens before generating examples.</p><p>The optional training subsampling uses the original code's keep probability \(\min(1,(\sqrt{f/t}+1)t/f)\), where \(f\) is relative token frequency and \(t=10^{-3}\). Removed tokens shorten the sequence before windows are generated.</p></article><article><h3>One word, two rows</h3><p>The input and output matrices serve different roles. Standard downstream use takes the input embeddings; the Google News release supplies one static vector per vocabulary entry. The original prediction head is not needed to compare those vectors.</p><p>Dynamic windows uniformly draw a radius from 1 through R. A word at distance \(k\) is included with probability \((R-k+1)/R\), favoring nearby context. Our training laboratory uses these seeded dynamic windows by default; its dynamic-window switch can select fixed windows instead. <a href="#ref-5" class="citation">[5]</a></p></article></div>
</section>`;
const myths = [
  [
    "“Word2Vec understands language like a person.”",
    "It learns statistical regularities in prediction tasks. The vectors do not establish human understanding, grounded experience, or factual reasoning.",
  ],
  [
    "“Words that occur together must be close.”",
    "Co-occurrence creates input–output prediction pressure. Similar input embeddings are more closely connected to sharing contexts; words need not co-occur to be similar.",
  ],
  [
    "“Similar means synonymous.”",
    "Antonyms, related professions, and related objects often share contexts. Good and bad may be close without meaning the same thing.",
  ],
  [
    "“Every dimension has a semantic label.”",
    "Coordinates depend on the learned basis. A joint orthogonal rotation preserves dot products while changing every coordinate. A dimension is not universally “royalty” or “gender.”",
  ],
  [
    "“King − man + woman must equal queen.”",
    "Analogy structure is approximate and corpus-dependent. Rankings also depend on normalization and the candidate vocabulary. The explorer always reports the computed result.",
  ],
  [
    "“PCA preserves the meaning of every distance.”",
    "PCA maximizes retained variance, not semantic fidelity. Two or three components discard most of the original geometry. Compute semantic scores in 300 dimensions.",
  ],
  [
    "“The same word changes its vector in every sentence.”",
    "Word2Vec is static. The token bank has one vector that can mix its financial and river-related uses. It does not create contextual embeddings.",
  ],
  [
    "“More dimensions always mean better embeddings.”",
    "Extra capacity can help with enough data, but can overfit a small corpus and costs more memory and computation. Try controlled runs on the fixed corpus.",
  ],
  [
    "“Negative sampling is just full softmax.”",
    "They optimize different objectives. Sampled sigmoid scores do not sum to one across the vocabulary, and sampled losses depend on the number of negatives.",
  ],
  [
    "“The vectors are neutral.”",
    "The corpus can encode stereotypes and historical social and cultural biases. Relationships in a model describe its training data, not facts about people or prescriptions for decisions.",
  ],
  [
    "“Word2Vec invents a vector for any new word.”",
    "A standard Word2Vec vocabulary is closed. Unknown words have no stored vector; capitalization and underscore phrase identifiers also matter.",
  ],
  [
    "“Google News and this Text8 lab are the same model.”",
    "They are independent. The original pretrained vectors are immutable, 300-dimensional, and trained at a vastly larger scale. The small seeded Text8 model is only an educational experiment.",
  ],
];
export const misconceptions = `<section id="misconceptions" class="chapter"><div class="section-heading"><div><span class="eyebrow">PART IV · THINK CRITICALLY</span><h2>A useful map has limits.</h2></div><span class="section-tag">12 misconceptions</span></div><p class="section-intro">A vector is a representation of patterns in a corpus. It is neither a definition of a word nor a claim about the world.</p><div class="myth-grid">${myths.map(([a, b]) => `<details><summary>${a}</summary><p>${b}</p></details>`).join("")}</div></section>`;
export const references = String.raw`<section id="references" class="chapter references"><div class="section-heading"><div><span class="eyebrow">GO TO THE SOURCE</span><h2>Built on the original work.</h2></div></div>
<ol class="reference-list"><li id="ref-1"><span>Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013).</span><a href="https://arxiv.org/abs/1301.3781" target="_blank" rel="noreferrer">Efficient Estimation of Word Representations in Vector Space.</a><small>ICLR workshop · The two architectures and their efficiency.</small></li><li id="ref-2"><span>Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013).</span><a href="https://arxiv.org/abs/1310.4546" target="_blank" rel="noreferrer">Distributed Representations of Words and Phrases and their Compositionality.</a><small>NeurIPS · Negative sampling, subsampling, phrases, and composition.</small></li><li id="ref-3"><span>Mikolov, T., Yih, W., & Zweig, G. (2013).</span><a href="https://aclanthology.org/N13-1090/" target="_blank" rel="noreferrer">Linguistic Regularities in Continuous Space Word Representations.</a><small>NAACL-HLT · Linear linguistic relationships.</small></li><li id="ref-4"><span>Rong, X. (2014; revised 2016).</span><a href="https://arxiv.org/abs/1411.2738" target="_blank" rel="noreferrer">word2vec Parameter Learning Explained.</a><small>Detailed derivations of the training updates.</small></li><li id="ref-5"><span>Mikolov et al. · Original implementation.</span><a href="https://github.com/tmikolov/word2vec" target="_blank" rel="noreferrer">word2vec source, demo-word.sh, and questions-words.txt.</a><small>The reference code and original semantic/syntactic analogy benchmark.</small></li><li><span>Google News · Pretrained negative-sampling vectors.</span><a href="https://code.google.com/archive/p/word2vec/" target="_blank" rel="noreferrer">Original release documentation.</a><a href="https://github.com/piskvorky/gensim-data" target="_blank" rel="noreferrer">Google News downloads and file information from Gensim.</a><small>3 million entries · 300 dimensions · approximately 100 billion news tokens. Gensim lists no redistribution license for the model.</small></li><li><span>Mahoney, M. · Text8.</span><a href="https://mattmahoney.net/dc/textdata.html" target="_blank" rel="noreferrer">Wikipedia-derived corpus description and download.</a><small>Training experiments use the first 20,000 words of Text8.</small></li></ol>
<div class="panel provenance" id="provenance"><span class="eyebrow">PROVENANCE & ACKNOWLEDGMENTS</span><h3>Real vectors. Visible assumptions.</h3><p>The explorer uses 50,000 case-sensitive words and phrases from the original Google News Word2Vec model. Each keeps all 300 original coordinates at their original precision (float32). The selection includes all 905 words from the analogy benchmark and the available words chosen for the lessons. The remaining entries come from eligible words and phrases in their original order. That order does not establish an exact frequency ranking.</p>
<p>Each nearest-neighbor and analogy search considers the full 50,000-entry selection. Including the benchmark words gives coverage of all 19,544 questions. Scores apply to this vocabulary rather than the original three million entries. PCA changes only the view. Similarities and analogy rankings use all 300 dimensions.</p>
<p>Permission to redistribute the Google News vectors could not be confirmed. To explore them here, follow the <a href="#model-access">model preparation and upload instructions</a>. Your browser reads your copy and runs the calculations on your device. Word2Vec Playground is independent of Google.</p>
<div id="data-facts" class="data-facts"></div><details><summary>Corpus sources and third-party notices</summary>
<p>Text8 contains 100 million characters of English Wikipedia text from March 2006, prepared by Matt Mahoney. Training uses its first 20,000 whitespace-delimited tokens in their original order. Wikipedia text carries attribution and share-alike requirements. The Text8 download has no separate corpus license, and permission to redistribute this excerpt could not be confirmed. <a href="https://github.com/Saksham4796/word2vec-playground/blob/main/DATA_PROVENANCE.md" target="_blank" rel="noreferrer">Read the data sources and licensing notes.</a></p>
<p>The analogy questions come from the original Word2Vec project, whose code is licensed under Apache 2.0. That license does not establish redistribution rights for the separately released Google News model. KaTeX renders the equations using fonts included with the site. <a href="https://github.com/Saksham4796/word2vec-playground/blob/main/THIRD_PARTY_NOTICES.md" target="_blank" rel="noreferrer">See the KaTeX MIT license and third-party notices.</a> No account or API key is required. The site runs its calculations in your browser and uses no analytics.</p></details></div>
</section>`;
export const quizItems = [
  {
    q: "At the first word in “the cat sleeps”, a fixed radius of 2 gives which Skip-gram examples?",
    options: [
      "(the, cat) and (the, sleeps)",
      "(cat, the) and (sleeps, the)",
      "(the, the), (the, cat), and (the, sleeps)",
    ],
    correct: 0,
    why: "Skip-gram uses the center as input and each available context word as a separate target. The center itself is excluded, and the left boundary is truncated.",
  },
  {
    q: "The CBOW context is [cat, cat, sleeps]. How does a mean-based model form its hidden vector?",
    options: [
      "(v(cat) + v(sleeps)) / 2",
      "(2v(cat) + v(sleeps)) / 3",
      "v(cat) + v(sleeps)",
    ],
    correct: 1,
    why: "The mean is over context occurrences, not unique word types. Repeated words contribute repeatedly to both the forward value and their shared-row gradient.",
  },
  {
    q: "If u = (1, 0) and v = (3, 0), what is their cosine similarity?",
    options: [
      "1, because their directions match",
      "3, because their dot product is 3",
      "0, because their magnitudes differ",
    ],
    correct: 0,
    why: "cos(u,v) = (u · v) / (‖u‖ ‖v‖) = 3 / (1 × 3) = 1. Cosine removes magnitude; Euclidean distance does not.",
  },
  {
    q: "Why raise unigram frequencies to the ¾ power for negative sampling?",
    options: [
      "To make every vocabulary item equally likely",
      "To make sigmoid scores sum to one",
      "To give less-frequent words more relative sampling weight",
    ],
    correct: 2,
    why: "The exponent flattens the frequency distribution while preserving its ordering. Negative sampling learns binary discrimination; it does not produce a full-softmax distribution.",
  },
  {
    q: "A candidate appears closest to king − man + woman in the 2D PCA plot. Must it rank first?",
    options: [
      "Yes; PCA preserves all pairwise angles",
      "No; ranking uses cosine in the original 300-dimensional space",
      "Yes; famous analogies are mathematical identities",
    ],
    correct: 1,
    why: "A low-dimensional projection discards information. Analogy arithmetic is empirical, and the correct ranking is computed using the actual high-dimensional query and complete selected vocabulary.",
  },
];
export function mountQuiz(root) {
  root.innerHTML = `<section id="assessment" class="chapter"><div class="section-heading"><div><span class="eyebrow">CHECK YOUR UNDERSTANDING</span><h2>Five questions. Better intuition.</h2></div><span class="section-tag" id="quiz-score" aria-live="polite">0 of 5 answered</span></div><div class="quiz-list">${quizItems.map((q, i) => `<fieldset class="quiz-question"><legend><span class="question-marker">${i + 1}</span>${q.q}</legend><div class="quiz-options">${q.options.map((o, j) => `<button class="quiz-option" data-question="${i}" data-answer="${j}"><span>${String.fromCharCode(65 + j)}</span>${o}</button>`).join("")}</div><p class="quiz-feedback" id="quiz-feedback-${i}" aria-live="polite"></p></fieldset>`).join("")}</div><button class="secondary" id="quiz-reset">Retry the self-check</button></section>`;
  const answers = new Map();
  root.querySelectorAll("[data-answer]").forEach(
    (b) =>
      (b.onclick = () => {
        const i = +b.dataset.question,
          j = +b.dataset.answer,
          q = quizItems[i];
        if (answers.has(i)) return;
        answers.set(i, j);
        root.querySelectorAll(`[data-question="${i}"]`).forEach((x) => {
          x.disabled = true;
          if (+x.dataset.answer === q.correct) x.classList.add("correct");
          else if (x === b) x.classList.add("incorrect");
        });
        root.querySelector(`#quiz-feedback-${i}`).textContent =
          `${j === q.correct ? "Correct." : "Not quite."} ${q.why}`;
        const score = [...answers].filter(
          ([k, v]) => quizItems[k].correct === v,
        ).length;
        root.querySelector("#quiz-score").textContent =
          `${score} correct · ${answers.size} of 5 answered`;
      }),
  );
  root.querySelector("#quiz-reset").onclick = () => mountQuiz(root);
}
