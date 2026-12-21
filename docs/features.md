[Home](../README.md) · [History](../HISTORY.md) · [Next · contexts](context.md)

# How a good match can be misleading

Suppose two models are unusually sensitive to the same prompts. A small push changes both next-token distributions a great deal on those prompts. One model could still be moving probability toward a number while the other moves it toward a comma.

The first experiments measured **which prompts moved most**. Two controls made the gap between sensitivity and identity hard to ignore.

## From an activation to a pair

A sparse autoencoder (SAE) maps a residual vector to a sparse set of activations. Each feature has a decoder direction in that model’s residual space. The adapters store one direction per row. The two models can have different widths. Each gets its own direction.

1. Summarize each feature’s activations across tokens to make one signature over prompts. The extraction code supports maximum, character-span-weighted mean, upper quantile and binary summaries.
2. Find the best rank correlation in model B for each candidate in A. The null shuffles prompts on the B side and repeats the search. The stored threshold is the pooled 99th percentile of best scores from 50 shuffles.
3. Check whether at least two of three prompt subsets choose the same best partner. Combining this check with the threshold gives level 1.
4. Regress out available metadata such as length, domain and language. Demand that the original winner still wins and clears a new threshold. Those level 2 anchors enter the steering comparison.

| Search | Candidates per model | Above threshold | Level 1 | Level 2 |
|---|---:|---:|---:|---:|
| Gemma 2, 2B to 9B | 4,000 | 3,935 | 2,572 | 1,040 |
| Gemma 2, 2B to Llama 3, 8B | 4,000 | 3,894 | 2,316 | 766 |
| Concept factors | 100 | 100 | 93 | 39 |
| Prompt-bank factors | 500 | 500 | 389 | 83 |

These are counts of anchors. Several can choose the same partner. A separate [many-to-many check](../methods/match/many_to_many.py) used up to five candidates to reconstruct a signature. For the two SAE searches, mean held-out $R^2$ was 0.378 and 0.337. That exercise predicts activation patterns. It cannot certify what the partner does downstream.

The original comparisons used Gemma 2 2B at layer 12 with Gemma 2 9B at layer 20 or Llama 3 8B at layer 16. The saved same-family configuration specified the layer pair directly. A recorded CKA similarity of 0.85 was a configured value. It supplies no independent evidence for the choice of layer.

[Screening counts](../data/features/screening.csv) · [Matching](../methods/match/run_matching.py) · [Shuffled null](../methods/match/nulls.py) · [Stability](../methods/match/stability.py)

### Frequency changes the odds of surviving

On the Gemma pair, 979 of 3,925 anchors in the 1% to 5% firing bin reached level 2 or above. In the 5% to 15% bin, 38 of 47 did. This is a striking descriptive difference, 24.9% versus 80.9%. The bins differ enormously in size, rare signatures have much less support, and the [archived bins](../data/features/frequency.csv) cover 3,992 of the 4,000 candidates. This is evidence about selection by this screen. It leaves open whether more frequent features actually travel better.

## The first control moved with the signal

For a feature pair, calculate the KL divergence between original and perturbed next-token distributions on each prompt, separately in each model. **KL rank agreement** is the Spearman correlation of those two lists. The reference implementation drops a prompt if both divergences are at most 0.01 nats. It returns zero for degenerate or very short samples. The historical variable name is `das`. The statistic has no sign for which token gained probability.

The A intervention stays in place. On B the controls replace the winner with a frequency-matched feature, the runner-up, a random direction, or the matched direction at a different layer. Each entry below averages the saved per-anchor score.

| Run | Anchors | Matched | Random feature | Runner-up | Random direction | Other layer |
|---|---:|---:|---:|---:|---:|---:|
| Gemma pair | 1,040 | .5650 | .4738 | .4911 | .4969 | .5138 |
| Cross-family, shared strength | 406 | −.0281 | −.0330 | −.0270 | −.0257 | −.0277 |
| Cross-family, separate strengths | 766 | .1688 | .1370 | .1451 | .1626 | .0585 |
| Concept factors | 39 | .0679 | .0619 | .0626 | .0403 | .0418 |
| Prompt-bank factors | 83 | .1437 | .1516 | .1526 | .1583 | .0126 |

The Gemma result is the clearest separation from these controls. For the cross-family runs, compare the **same 406 anchor indices** before interpreting the change in means.

![For 406 anchors, matched KL rank agreement increases from negative 0.028 to 0.174 after recalibration. A random direction goes from negative 0.026 to 0.164.](../figures/calibration.svg)

The earlier run used one strength for both models. Mean matched KL on B was 12.402 nats. Separate calibration brought that down to 2.217 on the common anchors. Among all 766 later records the median A/B strength ratio was 13.04. Both matched and random scores rose substantially. Several details changed between runs, so their difference alone cannot isolate a dose effect. The small gap to the random direction is the important constraint on the interpretation.

### How stable are the individual matches?

There is a mismatch in the [historical scoring code](../methods/steer/metrics.py). The displayed correlations use the 0.01-nat filter separately for each condition. The paired bootstrap resamples **all prompts** and compares unfiltered correlations. A resample with constant anchor values contributes nothing to the numerator but still counts in the denominator. The saved proportions therefore cannot establish significance for the displayed differences. Recovering that test would require the per-prompt divergences.

Four separate Benjamini–Hochberg screens of the saved proportions at 0.05 have five Gemma anchors in common. No other run has an anchor passing all four screens. There were 56, 42, 30 and 10 stored zeros among the four sets of Gemma bootstrap proportions. As a sensitivity check, replacing each $p$ by $(1000p+1)/1001$ before screening leaves zero common anchors. The four-list intersection has no demonstrated joint false discovery guarantee. The sensitivity calculation is retrospective.

[Anchor rows](../data/features/anchors.csv) · [Strengths](../data/features/strengths.csv) · [Scoring](../methods/steer/metrics.py) · [Controls](../methods/steer/controls.py) · [Replay](../replay/features.py)

## What the logits added

Two changes tested different explanations for the weak cross-family result.

**Change the features.** Fit semi-nonnegative matrix factorizations to post-activation MLP states separately in Gemma and Llama. Project the resulting factors through the output weights. There were 100 factors per model on a concept collection and 500 on a larger prompt bank. The latter used 120,000 fit tokens per model. Changing corpus, rank and calibration together prevents a clean comparison of factorization methods. Neither row in the table gives a consistent advantage over its controls.

**Change the score.** Preserve the vector of logit changes, reduce each view to rank 50, then use canonical correlation analysis (CCA) to find linear combinations that covary. The recorded check used 512 fit prompts and 256 disjoint test prompts for 16 factors. These were distinct indices within the same bank. There was no source-held-out split.

| Pair of views | Mean first test correlation |
|---|---:|
| Matched factors | .949413 |
| Anchor against random direction | .954081 |
| Random direction in each model | .953781 |
| Gemma anchor against itself at half strength | .997404 |

![Differences between matched and random directions for all 16 factors. The matched intervention wins seven times.](../figures/factors.svg)

The high correlation persists when feature identity is broken. The random direction actually scores higher on **nine of the sixteen factors**. Holding prompts out guards against fitting those individual rows, but a common prompt property can still work on new rows.

### Could we recover the intended partner?

A separate check used linear centered kernel alignment (CKA) to score every possible partner. It asks which candidate has the most similar pattern across the 256 held-out prompts. Rank the intended partner in its own row, giving ties within $10^{-10}$ the same rank. The first win column counts ties for first. The second requires a unique winner.

![The intended factor is the unique top choice on 15 of 16 within-Gemma rows and one of 16 Gemma-to-Llama rows.](../figures/retrieval.svg)

| Comparison | Candidates | Top including ties | Sole winner | Median rank |
|---|---:|---:|---:|---:|
| Gemma against itself at half strength | 16 | 15 | 15 | 1 |
| Llama against itself at half strength | 15 | 15 | 11 | 1 |
| Gemma against Llama | 16 | 2 | 1 | 8 |
| Gemma against Llama after control projection | 16 | 1 | 0 | 9 |

The Gemma-to-Llama comparison contains only 14 distinct target arrays. The same array appears for factors 240 and 300, and again for 263 and 265. The Llama half-strength comparison has only 15 available pairs. Reference directions were also reused across anchors. The last row is exploratory and removes eight components learned from random-direction responses on training prompts. The replay ranks the resulting scores. It does not re-estimate the projection.

**Try pair 40.** Run `python3 -m replay feature 40` or open [Features in the casebook](../casebook.html) locally. Its matched CCA score is 0.9412, compared with 0.9608 after replacing the Llama direction. In the separate CKA search, this pair ranks 15th of 16 across models and first in both within-model comparisons. Pair 29 wins outright across models. Pair 240 ties with 300.

[All 6,400 test coefficients](../data/features/spectra.csv) · [All 993 retrieval cells](../data/features/retrieval.csv) · [CCA implementation](../methods/steer/logit_cca.py) · [Symmetric probe](../methods/steer/cca_symmetric_probe.py)

The next experiment kept the identity of each output token and the sign of its change. That exposed a different shortcut, a response shared by nearly every prompt.

**Continue to [signed responses and context matching](context.md).**
