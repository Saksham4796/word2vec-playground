# Mathematical verification

This report concerns implemented computations, rather than demonstrations chosen for a favorable outcome. The pretrained explorer and the learned Text8 models are separate stores and use separate workers. Educational miniature parameters are explicitly labeled and never substituted for Google News vectors.

## Implemented notation and objectives

`src/math.js` stores input and output matrices in row-major order. Both have shape V × d. A word selects one input row; CBOW takes the arithmetic mean of the selected context rows, including repeated token occurrences. The hidden vector is h. Output scores are s_j = u_j^T h.

Full softmax is evaluated with log-sum-exp. The loss for target o is logsumexp(s) − s_o. The gradients are ∂L/∂u_j = (p_j − 1[j=o])h and ∂L/∂h = Σ_j (p_j − 1[j=o])u_j. Each input occurrence receives ∂L/∂h divided by the number of context occurrences. Repeated input indices accumulate before updating.

The negative-sampling loss is softplus(−u_o^T h) + Σ_k softplus(u_nk^T h). Each term's score derivative is sigmoid(s) − label. Negative words are drawn independently with replacement from counts raised to the 3/4 power and normalized over the retained vocabulary. Duplicate negative indices and positive collisions remain individual loss terms. Their gradients are accumulated at the row level, with every term evaluated using the pre-update parameters. This stated K-draw policy intentionally differs from the original C implementation's skip-on-positive-collision policy. It is not presented as full softmax or as a normalized vocabulary probability.

The miniature architecture uses full softmax over six words and three dimensions. Its parameter update learning rate is 0.2. The negative-sampling laboratory uses a separate four-dimensional model, actual Text8 counts and adjacent corpus pairs, and learning rate 0.1. Both report exact scores, loss terms, gradients, and parameter changes.

## Context windows and training

Fixed windows contain indices j satisfying 0 < |j − i| ≤ r, truncated at corpus boundaries. Dynamic windows draw an integer radius uniformly from 1 through r, then apply the same boundary rule. Skip-gram creates a separate center-to-context example for each context occurrence. CBOW creates one averaged-context-to-center example.

All controlled training uses the first 20,000 whitespace-delimited tokens of Text8. Minimum frequency is a training-time filter on this fixed corpus. Optional subsampling keeps a token of relative frequency f with probability min(1, (sqrt(f/t)+1)t/f), with t = 0.001. Windows are formed after filtering and subsampling. An epoch is a complete pass through that epoch's retained token sequence. The learning rate decreases linearly in corpus-position progress, bounded below by 0.0001 times its configured initial value. This is an educational single-worker implementation, not bit-for-bit reproduction of the multithreaded C trainer.

Initialization is uniform in [−0.5/d, 0.5/d] for input parameters and zero for output parameters. Seeded PRNGs determine all random choices. Batches contain at most 500 examples, with worker yields for responsive observation. Pausing retains the current weights, epoch, pending examples, and random state. Scheduling changes report spacing, not example order or final parameters.

Loss reports are measured mean losses of actual examples since the previous report. An additional all-run mean is accumulated over every processed example. Examples evaluated at successively changing parameters are not a fixed held-out objective. Different architectures and negative-sample counts do not share a directly comparable loss scale. There are no fabricated training curves.

## PCA and vector operations

The learned-space PCA is centered, based on the covariance of the 80 most frequent retained input vectors, and implemented with seeded power iteration and orthogonal deflation. Explained variance uses the original covariance trace. Degenerate constant data returns zero coordinates and zero explained variance. This PCA is recomputed at each snapshot; independently fitted axes are explicitly not treated as aligned across runs or snapshots.

All displayed training nearest neighbors use exact cosine similarity over every word in the retained training vocabulary and every learned dimension, excluding the query itself. Zero-norm comparisons return zero. Out-of-vocabulary queries produce an explicit message. These are independent of all pretrained-neighbor results.

## Automated checks

Run `node --test tests/math.test.js`. The initial verification run passed **27 tests with zero failures**. The TAP transcript is `tests/math-results.tap`.

The tests include:

- Vector dot product, norm, normalized vectors, cosine, Euclidean distance, zero vectors, and mismatched dimensions.
- Stable sigmoid, softplus, log-sigmoid, log-sum-exp, and softmax under logits as large as ±1000; non-finite logits rejected.
- Fixed and seeded dynamic windows, sentence boundaries, CBOW contexts, and Skip-gram pair generation.
- The exact 3/4-power frequency transformation, normalized probabilities, and deterministic sampling frequencies.
- Seeded initialization and parameter bounds.
- Explicit hand-checkable CBOW averages, logits, normalized probabilities, and cross-entropy.
- Central finite differences for **every input and output parameter** of full softmax in Skip-gram, CBOW, and repeated-input CBOW.
- Central finite differences for **every input and output parameter** of negative sampling in Skip-gram, CBOW, and a case combining repeated input rows, repeated negative rows, and positive-target noise collisions.
- Numerical derivatives use ε = 10⁻⁵ and require absolute error below 2 × 10⁻⁸.
- Duplicate negative loss multiplicity and small-step objective decrease.
- PCA centering, orthogonality, explained variance, reconstruction, full-dimensional distance preservation, empty and constant inputs.
- Exact training neighbors, self-exclusion, unknown words, and invalid hyperparameters.
- Actual CBOW and Skip-gram training with identical final matrices across different batch schedules.
- Reproducibility of subsampling and dynamic windows.
- Inspection snapshots preserve the last measured loss without adding an unmeasured history point.

## Full fixed-corpus measurements

`tests/training-performance.json` records actual one-epoch computations over all 20,000 fixed tokens in Node, with d = 24, radius = 2, initial learning rate = 0.035, K = 5, minimum count = 3, seed = 42, dynamic windows on, subsampling off. Both runs retained 1,156 words and 16,212 corpus tokens.

| Run | Actual examples | Mean training loss | Pure computation time in recorded run |
| --- | ---: | ---: | ---: |
| Skip-gram | 48,766 | 3.7401896329 | 0.274 s |
| CBOW | 16,212 | 4.1524076806 | 0.111 s |

Both complete parameter matrices contained only finite values. These timings exclude browser-worker pacing and vary by machine. Low-quality neighborhoods from tiny runs are displayed honestly; the recorded one-epoch vectors are not claimed to reproduce Google News quality. The performance JSON stores actual neighbors and PCA variance for auditing.

## Primary references used to audit the implementation

- Mikolov et al. (2013), [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546): negative sampling, 3/4-power noise, and subsampling.
- Rong (2014; revised 2016), [word2vec Parameter Learning Explained](https://arxiv.org/abs/1411.2738): CBOW and Skip-gram parameter gradients.
- [Original Word2Vec C implementation](https://github.com/tmikolov/word2vec/blob/master/word2vec.c): window reduction, initialization, subsampling, learning-rate decay, and implementation-policy distinctions.

The public deployment does not infer corpus redistribution rights from the source-code license. Its verified local corpus loader gates corpus-dependent modules; the miniature full-softmax laboratory remains available without external data.

## Browser integration checks

`node tests/learning-browser.mjs` executes the real bundled standalone file under `file://` and the public-safe build over HTTP in headless Google Chrome. Thirteen integration checks passed with zero uncaught page errors. These cover full-softmax forward/loss/backward/update, CBOW averaging and reset, actual negative-sampling updates and redraws, invalid hyperparameters, training start/pause/resume/stop/reset, a complete run over all 20,000 fixed tokens, PCA and exact neighborhoods, unknown words, paired CBOW/Skip-gram runs and cancellation, mobile overflow, and exact-corpus import with rejection of arbitrary input. Completed-run inspection retains measured training duration and does not append a loss point.

The component screenshots `tests/screenshots/learning-desktop.png` and `tests/screenshots/learning-mobile.png` were visually inspected. Sticky page chrome is suppressed only in those component captures to avoid an overlay in a screenshot taller than the viewport; the actual page navigation is unchanged.
