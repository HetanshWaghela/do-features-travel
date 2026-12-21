[Home](../README.md) · [Replay](../docs/replay.md) · [Methods](../methods/README.md) · [Sources](../SOURCES.md)

# Measurement tables

25 CSV files contain 25,773 rows, excluding headers. A row can be an aggregate, a fitted class, a comparison or an individual measurement. Never use the total as a sample size.

All files are UTF-8 with one header row. Blanks mean unavailable or inapplicable. Booleans use 0 and 1. Identifiers are local to their experiment. Logarithms are natural. The [SHA-256 manifest](SHA256SUMS) covers every CSV in this directory. Verify from the repository root with `python3 -m tools.checksums`.

**Starting points** · [Feature searches](#feature-searches) · [Context experiments](#context-experiments) · [Attention experiments](#attention-experiments)

## Feature searches

[Guide](../docs/features.md) · [Calculations](../replay/features.py)

A denotes Gemma 2 2B. B is Gemma 2 9B for `gemma` and Llama 3 8B for the other runs. The `shared` and `separate` labels distinguish calibration protocols. The `concepts` and `bank` labels distinguish semi-NMF runs on two collections.

| File | Rows | Unit |
|---|---:|---|
| [screening.csv](features/screening.csv) | 4 | Run with matching summary |
| [frequency.csv](features/frequency.csv) | 8 | Run and firing-frequency bin |
| [anchors.csv](features/anchors.csv) | 2,334 | Run and source feature index |
| [strengths.csv](features/strengths.csv) | 766 | Anchor in the separate-calibration run |
| [spectra.csv](features/spectra.csv) | 128 | Factor and view comparison |
| [retrieval.csv](features/retrieval.csv) | 993 | One anchor against one candidate in a CKA matrix |

**Screening.** `n_features_a` and `n_features_b` give search sizes. `n_perms` and `threshold_percentile` define the pooled best-of-search null. `threshold_tau` is the realized cutoff. `n_significant` and `n_stable` count each screen separately. `n_level1` counts their intersection. `n_level2` also requires the same winner after metadata adjustment. The remaining fields summarize the multi-candidate fit on level 1 anchors. They give test $R^2$, coverage by the union of top prompt sets, effective width and split stability.

**Frequency.** `low` is inclusive, `high` exclusive. `total` sums the five mutually exclusive historical levels. Levels 0, 1 and 2 correspond to missing the first screen, passing the first only and passing both. Levels 3 and 4 were further steering and combination screens. Sum levels 2 through 4 when comparing with level 2 eligibility. The higher-level labels are historical classifications, distinct from the four-list calculation in the replay.

**Anchors and strengths.** `anchor` is a selected feature column, not a vocabulary ID. The five agreement columns are correlations across prompts. `wrong_feature` is the runner-up and `wrong_layer` applies the chosen feature at another site. `p_*` stores the original bootstrap comparison proportions. Those resamples included all prompts, while the displayed correlations used an [effect-size filter](../docs/features.md#how-stable-are-the-individual-matches). `kl_matched` and `kl_random` are mean KL in B for the chosen and frequency-matched features, in nats. Join `strengths` on `anchor` with `run=separate` only. Strength is the actual additive coefficient and multiplier is the grid factor applied to an activation scale.

**Spectra.** `rho_1` through `rho_50` are test correlations in the fitted canonical order. The rank-50 views came from 512 fit and 256 test indices. The first coefficient is the leading fitted component, not the maximum over test columns. `matched`, `wrong_match`, `random_feat`, `random_dir` and `wrong_layer` compare the A anchor with B. `anchor_a_half` compares it to the half-strength A intervention. `randAB` and `randBB` compare random-direction views across models and within B respectively.

**Retrieval.** `anchor` and `candidate` index the original factor-pair records. Equal indices are the intended pair. `cka` measures linear centered kernel alignment on held-out scores. `crossmodel` and `withinA_half` are 16 × 16. `withinB_half` is 15 × 15 because one half-strength view is absent. `crossmodel_conditional_rank8` is the 16 × 16 comparison after removing eight training components of control responses. Repeated candidate arrays can tie.

## Context experiments

[Guide](../docs/context.md) · [Calculations](../replay/context.py)

The models are Gemma 2 2B at layer 18 and Llama 3.1 8B at layer 22. `last` denotes the last position, `ctx4` all real positions except the last four, and `all` every real position. `k01` and `k03` denote KL targets of 0.01 and 0.03 nats. `sd1` and `sd3` use one or three local standard deviations. Many historical cell summaries were rounded to four decimal places before preservation. Extra decimals in a replayed mean reflect arithmetic on those rounded cells.

| File | Rows | Run and unit |
|---|---:|---|
| [validity.csv](context/validity.csv) | 48 | A, one recorded test |
| [profiles.csv](context/profiles.csv) | 29 | B through D, one group summary |
| [bases.csv](context/bases.csv) | 77 | E1, one region pair |
| [token_swap.csv](context/token_swap.csv) | 176 | E2, 44 pairs × two bases × two scales |
| [token_strength.csv](context/token_strength.csv) | 4 | E2, basis and scale summaries |
| [widths.csv](context/widths.csv) | 252 | F, 126 feature pairs × two placements |
| [crossover.csv](context/crossover.csv) | 577 | G and H, one fit-by-context cell |
| [classes.csv](context/classes.csv) | 104 | I, one selected class |
| [membership.csv](context/membership.csv) | 4,641 | I, one context cut included in a class |
| [blocks.csv](context/blocks.csv) | 408 | I, one fit-by-context cell with its sensitivity measurements |

**A.** Each combination of `placement`, `dose`, `response` and `family` has a contrast, recorded tail probability and null mean and standard deviation. `anti` uses both signs, `plus` only the positive response. `reg` indicates a region pull and `regoff` a region offset. The original validity check uses `random_audit`.

**B to D.** `n` counts units in the named group. `raw` splits into `fixed` and `prompt_specific`. `n_gap` counts units with an eligible comparator. `neg_raw` is the negative comparison where recorded. `gap` and its two components use the eligible subset, and `n_gap_positive` counts positive individual gaps. Because denominators can differ, subtracting displayed group means can give the wrong gap.

**E and F.** E1 reports aligned agreement for MFA and PCA at three standard deviations averaged over the two placements. E2 compares agreement on `own` and `foreign` tokens. `scale` is the number of standard deviations. The smaller strength table reports median KL and historical interval limits for the **agreement difference**. F pairs two SAE feature IDs in one model. `type` and `label` are design categories. `signature_r` measures co-firing, `decoder_cosine` compares directions, and `agreement` compares signed effects.

**G and H.** `token` joins the two tokenizer IDs with an underscore. Group by `run`, `token` and `measure`. A row selects the axes, a column selects the context set. `A_` denotes overall agreement and `PS_` the prompt-specific correlation. The suffix gives basis and dose or KL adjustment. H includes both source labels for reconstructing same-source submatrices. G lacks those labels.

### Joining the final context tables

The key is `(token, source, partition)`. Partitions are joint MFA regions (`mfa`), joint k-means clusters (`km`) and preceding-word classes (`prev`). The 12 MFA, 12 k-means and four preceding-word blocks are separate matrices.

- **Classes.** Within a key, `class` indexes both a fit and its own evaluation set. `n_match` counts available match occurrences before selecting 80. `available`, `n_eval` and `distinct` give available evaluation occurrences, selected cuts and distinct contexts. `region_a`, `region_b`, `in_h` and `used_before` apply only to MFA. Reuse was checked against H by token and region pair, and against earlier runs by region pair. `fit1` to `fit3` and `parity1` to `parity3` are fit and split diagnostic correlations. Preprocessing was shared before the parity split.
- **Membership.** `cut` and `snippet` are replacement integers scoped to this experiment. The same cut ID across partitions denotes reuse of an evaluation unit. Multiple cuts may share a snippet. Distinct IDs do not guarantee unique text or independent documents.
- **Blocks.** `row` and `column` are zero-based class indices. The casebook labels them **Fit 1** and **Set 1** for index 0. `agreement` and `triple_dose` are prompt-specific correlations at one and three standard deviations. `matched_kl` is the interpolated comparison. `common` correlates the prompt-average profiles. `log_kl` summarizes log median KL, `log_push` summarizes log response magnitude, `position` is the absolute difference in median transformed token positions, and `unsteered` is agreement of clean-state projections.

## Attention experiments

[Two heads](../docs/attention.md) · [Probability costs](../docs/support.md) · [One head](../docs/matched.md)

`case` is a zero-based list ID from 0 to 191. Each `group` contains 12 lists. A and C are queries. B and D are candidate tokens. The **physical score always means B minus D**, even when D is correct. `live` uses ordinary logits. `fixed` shares the clean final LayerNorm denominator across both questions.

| File | Rows | Unit |
|---|---:|---|
| [groups.csv](attention/groups.csv) | 16 | One word group with 28 distinct integer token IDs |
| [cases.csv](attention/cases.csv) | 192 | One list and its calibrated coefficients |
| [weights.csv](attention/weights.csv) | 768 | List × question × head |
| [geometry.csv](attention/geometry.csv) | 192 | List-level probability budgets and inner products |
| [endpoints.csv](attention/endpoints.csv) | 10,176 | 53 conditions per list |
| [answers.csv](attention/answers.csv) | 1,536 | List × question × four stages or endpoints |
| [swaps.csv](attention/swaps.csv) | 2,304 | List × question × six readings |
| [precision.csv](attention/precision.csv) | 24 | One public validation input |
| [repeats.csv](attention/repeats.csv) | 16 | One repeated list per word group |

**Design.** Each group has `a` through `d` and fillers 0 through 23. In `cases`, binding 0 is AB and CD. Binding 1 is AD and CB. Order 0 starts with A and order 1 with C. Use `gap` fillers starting at 0 after the first pair and `gap` starting at 12 after the second. Add token ID 0 at the beginning and the query at the end. `slot_a` and `slot_c` are signed conditional B−D attention differences for head 1. `u1` and `u3` are the coefficients chosen from E. `predicted` is the predicted minimum margin on E. `valid1` and `valid3` record eligibility for the separate single-head control.

**Weights and geometry.** `p0` through `p29` are the original probabilities of the final query attending to each position. The last populated entry is self attention. Padding is blank. `raw_cap1` and `raw_cap3` are amplitude limits relative to each axis before clipping. `retain_reference` and `retain_chosen` are feasible fractions of both signs around the original state. `radius_fraction` is a vector norm ratio. The two `min_cost` fields and `actual_E` and `actual_L` are mean raw total variations across four head and question combinations. `gram11`, `gram13` and `gram33` are dot products of the two projected step vectors.

### Endpoint names

One row gives the four gaps `a_live`, `c_live`, `a_fixed` and `c_fixed`. Positive and negative steps end in `_pos` and `_neg`. In this table E and L use earlier and later keys.

| Conditions | Interpretation |
|---|---|
| `L0` | Held center with equal answer-slot weights |
| `Eaxis0`, `Eaxis1`, `Laxis0`, `Laxis1` | Individual axes in head order 1, 3 on the indicated background |
| `ref`, `proposed` | Sum of both axes and the calibrated combination |
| `fixed`, `direct`, `native` | Oriented subtraction, two-probe selection and single-head response estimate |
| `rot0` through `rot6` | Independently recalibrated residual controls |
| `halfRef`, `halfProp` | Half-size reference and calibrated combination |
| `matchedproposed`, `matchedfixed`, `matcheddirect` | Common-length versions of those three edits |
| `one10` through `one13`, `one1c` | Head 1, four versions and their center |
| `one30` through `one33`, `one3c` | Head 3, four versions and their center |

**Answers.** `change` is `clean`, `center`, `positive` or `negative`. `target` names the correct candidate. `b` and `d` are ordinary logits. Subtract `log_z` from the target logit for log probability. `rank` is one plus the count of strictly larger logits. `top` records whether the target was the vocabulary winner.

**Swaps.** `H_neg` and `H_pos` use the larger original step. `K_neg` and `K_pos` use its background with the smaller step. `L_neg` and `L_pos` use the smaller pattern itself. Here L refers to **size**, independent of mention order. Candidate logits for both readouts give the gaps by subtraction. `top_id` and `target_top` record the ordinary vocabulary winner and its correctness.

**Precision.** Fixture IDs 384 through 407 are separate from the new lists. `entries` counts attention probabilities. The `archive` and `repeat` columns record the two attempts against the archived rows in binary32 and binary64. `independent_attention` and `independent_logit` give maximum absolute discrepancies from high-precision arithmetic. The separate repeats file reports the largest gap and half-change differences between binary32 and binary64 on the first new list of each group.
