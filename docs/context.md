[Home](../README.md) · [Features](features.md) · [Next · attention](attention.md)

# When does a context need its own direction?

Take a token that appears in several kinds of code. Fit one group of directions using examples of the first kind, another using the second, and so on. Apply **every fit to every set of examples**. A high diagonal is a start. A reader who wants to choose an intervention also needs to know whether a single fit works well everywhere.

![The same matrix from code. Matching the fit to the context scores 0.0605. Always using fit three scores 0.0735.](../figures/context.svg)

Run `python3 -m replay block 0` or open [the casebook](../casebook.html) locally and select **Contexts**. The three values along the diagonal are 0.0063, 0.0088 and 0.1664. The third fit also works on the first two context sets. That is why the diagonal beats mismatches yet loses to a fixed row.

## What is in a cell?

The models here are Gemma 2 2B after layer 18 and Llama 3.1 8B after layer 22. The earlier [feature screen](features.md) used different sites and a different Llama release.

- **Block.** Hold one token and one source of text fixed. The token has a separate integer ID in each tokenizer. Divide occurrences into classes using the pair of top regions from two mixture of factor analyzers (MFA) models. The recorded checkpoints have 8,000 components each.
- **Row.** Within a class, use 80 fitting occurrences. Remove a position trend, reduce to ten principal components per model and use canonical correlation analysis to pair three coordinates. Each coordinate has its own covariance-based write vector in each model. The axes are paired before the intervention. Neither model receives the other model’s vector.
- **Column.** Take a set of evaluation contexts ending in that token. Apply positive and negative shifts at the last position, one coordinate at a time. The primary step is one local standard deviation.
- **Cell.** Measure how the two models change their predictions on the same contexts. Average three correlations, one per paired axis. Each is computed over the whole set of contexts and output strings.

The readout uses 4,096 strings that are each a single token in both models. Selection used 3,072 high-probability strings by average across the models, plus 1,024 random others. This is a shared set of outputs with no guarantee of equal probability coverage.

For each prompt take half the difference of the plus and minus log probabilities. Subtract the mean across strings. This cancels the log-normalization term, leaving a signed logit contrast. Scale the row to unit root mean square. In each model remove the top three components estimated from 20 random-direction responses across the prompt-by-string array. Subtract each string’s average response across prompts, flatten the array and correlate across models.

That final centering removes effects common to every prompt. The projections and means depend on the context set, so a cell is a **group statistic**. Its 4,096 columns do not give 4,096 independent data points.

[Class counts and fits](../data/context/classes.csv) · [Evaluation membership](../data/context/membership.csv) · [Signed readout](../methods/steer/signed_probe.py) · [Output frame](../methods/steer/signed_frame.py)

## Why the design grew from A to I

### A. Check the control before trusting the match

The first signed comparison required every independent random-direction audit to have $p>0.05$. The last-position cells cleared it. Three of four context-only cells failed, at 0.0253, 0.0448 and 0.0343. The cells shared one bank of 16 directions. Correcting for several comparisons after seeing these values would change the rule. Run A stays a failed check. Later runs increased the control bank and fixed their treatment of multiplicity in advance.

[All 48 recorded tests](../data/context/validity.csv)

### B to D. Separate the response shared by prompts

A direction can consistently favor a set of output tokens even when the prompts have little in common. For these runs, split the correlation numerator into the contribution of the prompt-average profile and the residual, retaining the same total denominator. That gives an additive decomposition. Later runs also calculated a correlation after re-normalizing the residuals.

This retrospective comparison uses 192 evaluation prompts and a target KL of 0.03 nats. The gap compares matched SAE features with harder alternatives. B and C used alternatives with the same top trigger token. D used the next four candidates. In C only 44 of 48 SAE anchors had a usable negative.

| Run and placement | Gap | Fixed part | Prompt-specific part |
|---|---:|---:|---:|
| B, last token | .0990 | .0814 | .0176 |
| C, last token | .1282 | .1045 | .0237 |
| D, last token | .1205 | .0925 | .0280 |
| D, all but the last four | .0971 | .0781 | .0190 |

Most of the gap survived averaging away prompt variation. A separate historical check in D found a 0.108 gap by projecting directly through the output weights. B lacked a full random reference bank away from the last position. Blank entries in the [profile table](../data/context/profiles.csv) mark comparisons that were unavailable. These limits motivated the context-specific readout.

### E and F. Change the basis, token and dictionary

| Run | Comparison | What made it useful |
|---|---|---|
| [E1](../data/context/bases.csv) | 77 pairs, MFA-derived axes minus principal components | Mean agreement difference −0.0074. A common covariance write rule made the two constructions similar. |
| [E2](../data/context/token_swap.csv) | 44 pairs, own token versus a different token | At three standard deviations, the MFA gap was +0.0497. Median KL was 0.156 versus 0.045. [Strengths](../data/context/token_strength.csv) changed too. |
| [F](../data/context/widths.csv) | 16K and 65K SAE dictionaries on the same model | Across 126 pairs the rank correlation of agreement with decoder cosine was .987 at the last token and .971 in context. This gives a positive control in a shared coordinate system. |

Changing the **basis** for the same class, as in E1, is different from changing how the classes themselves are formed. Run I tests the latter with k-means.

### G and H. Keep the token fixed

G crossed nine classes across two punctuation tokens. The KL-adjusted home advantage was +0.0245. Its recorded interval [−0.0005, 0.0495] includes zero. The recorded relabelling test gave $p=0.05625$.

H used eight tokens and 29 classes. At one standard deviation the prompt-specific diagonal advantage was **+0.04678**. Restricting the same matrices to classes from the same source brought it to **+0.02269**, across seven usable submatrices. The context-sensitive rule’s advantage over the best single row also fell, from +0.01163 to +0.00146. Restricting the matrices changes the available classes and their weights. Dividing those numbers cannot tell us what fraction was caused by source.

[All G and H cells](../data/context/crossover.csv) · [Crossover statistics](../methods/analysis/crossover.py)

## I. Two comparisons on exactly the same cells

For a block of size $m$, let $C_{ij}$ be agreement when fit $i$ is applied to set $j$. Define

$$
H = \frac{1}{m}\sum_i C_{ii}, \qquad
A = \frac{1}{m(m-1)}\sum_{i\ne j} C_{ij}, \qquad
F = \max_i\frac{1}{m}\sum_j C_{ij}.
$$

The original comparison was $T=H-A$. The later comparison $H-F$ asks whether choosing by context could beat any constant row in this table. Across blocks each mean uses weight $m-1$.

| Partition | Blocks | Matched $H$ | Mismatched $A$ | Best fixed $F$ | $H-A$ | $H-F$ | Blocks beating $F$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| MFA | 12 | .08276 | .05982 | .08337 | +.02294 | −.00060 | 4 |
| k-means | 12 | .07614 | .05739 | .08161 | +.01875 | −.00547 | 2 |
| Previous word | 4 | .05204 | .02970 | .05981 | +.02235 | −.00776 | 1 |

The fixed row is selected separately **after seeing each block**. It is an optimistic benchmark. Selecting the best row separately for every column, also in hindsight, would reach .08841 on the MFA blocks. That leaves only .00504 over the best fixed row on these recorded means. Neither hindsight comparison measures performance on unseen data. A prospective choice would need to select on one split and score on a different split.

### What else could explain the effect?

- **Class selection.** Only 12 of 17 candidate blocks qualified. All eight tokens were punctuation or markup. Eligibility used unsteered evaluation states. The fitting and steering occurrences were separate, but selection had information about which sets were available. Even the split-half fit diagnostic shared preprocessing.
- **Reuse.** Twelve MFA classes appeared in H and 19 of 45 appeared in some earlier comparison. After removing all 19, the remaining 26 give $T=0.01515$ across the 12 smaller blocks. On these smaller blocks, matching beats a fixed row eight times, by just 0.00040 on average. Both numbers are retrospective.
- **Different examples.** The MFA and k-means procedures kept 2,012 and 2,019 context cuts. Only 221 cuts coincide. Across all partitions the 4,300 cut IDs come from 1,914 source snippets. A historical overlap check found 103 cut texts contained in the earlier prompt bank after word normalization. Separate IDs need not imply disjoint text.
- **Source concentration.** Court text accounts for seven blocks and 22 of 33 weight units. The four wins over the best fixed row all come from that source. The 12 positive diagonal contrasts are encouraging within this selection. There are only five sources.
- **Intervention size.** The geometric summary of KL was 1.65 times higher at home. At three standard deviations $T=0.02420$. Nominal KL matching gives 0.02250, with about 17% of MFA cells clamped during interpolation. That interpolation used processed responses. It cannot replace a fresh, dose-controlled comparison.
- **Shared input state.** The unsteered projection contrast on the same blocks is +0.12298. It uses a different readout. The small signed advantage may depend on how similar the states already were.

### How much confidence does the design support?

The historical constant-shift relabelling interval for MFA $T$ was [0.0174, 0.0284], conditional on the retained classes and prompts. The recorded MFA minus k-means contrast was +0.0042 with interval [−0.0033, 0.0124]. The data establish neither superiority nor equivalence.

One check against a pure row-times-column effect averages $C_{ii}C_{jj}-C_{ij}C_{ji}$ across class pairs. A noiseless product matrix has zero such determinants. The rounded MFA cells give +0.00212. Subtracting a common floor $c$ from every cell changes the statistic by $-2cT$, while leaving both row comparisons unchanged. Inference about the determinants also needs assumptions about estimation noise and exchangeability. Even if the five sources could be independently sign-flipped, the smallest possible two-sided tail probability would be $2/2^5=0.0625$.

**What survives** is a small association between where directions were fitted and where their signed effects agree. A claim that context selection improves an intervention on new examples would need a different experiment.

[408 cells](../data/context/blocks.csv) · [Recompute these comparisons](../replay/context.py) · [Next · interventions on a shared physical scale](attention.md)
