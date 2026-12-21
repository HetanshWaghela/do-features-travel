[Home](README.md) · [Data](data/README.md) · [Methods](methods/README.md) · [Sources](SOURCES.md)

# Experiment history

The project began with a search for the same feature in two models. It ended with a more concrete question. When the network responds differently, did we actually give it the same input change?

These dates follow the 2026 implementation and run records. They describe changes to the experiment, including abandoned measurements and failed checks. **Replayed** means the calculation can be repeated from the included tables. **Recorded** means a historical check is summarized here. **Retrospective** means the question was chosen after inspecting related outcomes.

## February to March · finding counterparts

**13–19 February.** Built a common model interface, prompt bank, feature census and signature extraction. Models with different tokenizers could now contribute one value per prompt. A common mathematical space for hidden vectors was never required.

**1–8 March.** Joined those pieces into an evaluation pipeline. Added controls for sampling variability and prompt metadata, comparisons against combinations of features and records of run inputs. Batching, attention kernels and numerical settings also changed. The later tables are tied to particular runs, so current defaults cannot reconstruct every historical choice.

[Adapter interface](methods/adapters/base.py) · [Census](methods/extract/run_census.py) · [Signatures](methods/extract/run_signatures.py) · [Matching](methods/match/run_matching.py)

## May to June · calibrating the intervention

**3–11 May.** The first steering runs exposed several engineering problems. Converting bfloat16 states for array analysis required a float32 cast. Parallel elastic-net fits needed convergence checks. Most seriously, one compiled forward path bypassed steering hooks and produced zero KL throughout. Compilation was disabled on that path. Layer pairs in the main comparisons were specified directly. The configured CKA placeholder was excluded as evidence.

**13–18 May.** The same strength produced radically different perturbations in Gemma and Llama. Recalibrating each model and expanding the search grid brought the measured KL down. On the 406 common anchors the matched score rose from −.028 to .174. The random direction rose from −.026 to .164. The full within-family run used 1,040 Gemma anchors. Separate cross-family calibration yielded 766.

**June.** The score acquired a more precise name, KL rank agreement. It compares which prompts change most, with no information about which output gains. The older `das` field names survive in the method code. The firing-rate breakdown and four-control intersection were useful leads. Small bins, zero bootstrap proportions and overlapping controls made strong individual claims fragile. The [bootstrap used a different prompt filter](docs/features.md#how-stable-are-the-individual-matches) from the reported correlations.

[Replayed calibration comparison](docs/features.md) · [All five runs](data/features/anchors.csv) · [Calibration records](data/features/strengths.csv)

## July to early November · changing the features and the score

**7–9 July.** Switched feature families. A semi-nonnegative factorization of MLP activations yielded 100 factors per model for a concept collection and 500 for the prompt bank. Initial doses barely changed the output. The multiplier ceiling was extended to 10,000. The two searches produced 39 and 83 steering pairs. Stronger claims about the choice of decomposition remained unsupported.

**24–26 July.** Replaced the scalar change with a view of logit differences. Added a low-rank held-out canonical correlation score, then a symmetric probe with control directions on both sides. The score looked excellent, even when one feature was replaced with a random direction.

**7–8 November.** Asked a harder question. Could a score find the intended partner among other candidates? In the recorded 16-way CKA check only one intended partner won outright. A second tied. Two pairs of target arrays were identical. The reduced views lacked the vocabulary bases needed to reconstruct signed changes for the same output strings. This led to a new forward measurement.

[Factors](methods/extract/factors.py) · [Replayed CCA means](data/features/spectra.csv) · [Replayed identity check](docs/features.md#could-we-recover-the-intended-partner)

## November · signed effects and local context

**10–11 November.** Moved to Gemma 2 2B at layer 18 and Llama 3.1 8B at layer 22. Historical checks compared each hook with the corresponding hidden state. A first signed probe used six SAE pairs, six region pairs and 96 evaluation prompts. Region activations were strongly tied to token identity. Some apparent matches relied on the same handful of prompts. Subsequent comparisons required more support and harder alternatives.

| Date | Run | What changed and what survived |
|---|---|---|
| 15 Nov | [A](data/context/validity.csv) | Independent random directions failed the stated audit in three of four context-only cells. The original failure stands. |
| 15 Nov | [B](data/context/profiles.csv) | Added support and lexical controls. Most signed agreement came from the output profile shared across prompts. Context and all-position measurements lacked the full reference bank. |
| 15–16 Nov | [C](data/context/profiles.csv) | Used alternatives sharing the same trigger token and mixtures over token identities. Only a subset of anchors had eligible alternatives. |
| 16 Nov | [D](data/context/profiles.csv) | Used fresh pairs, runner-up controls and context-only steering. Two interrupted runs resumed from saved chunks. Direct projection through output weights accounted for a large last-position signal. |
| 17–18 Nov | [E1](data/context/bases.csv) | Within-region MFA coordinates did no better than principal components under the shared write rule. |
| 17–18 Nov | [E2](data/context/token_swap.csv) | Moving the intervention to an unrelated token reduced agreement and perturbation strength together. |
| 17–18 Nov | [F](data/context/widths.csv) | Compared two SAE widths inside Gemma. Similar decoder directions gave similar signed effects. |
| 18 Nov | [G](data/context/crossover.csv) | Crossed contexts of the same two punctuation tokens. The adjusted contrast had an interval spanning zero. |
| 18 Nov | [H](data/context/crossover.csv) | Expanded to 29 classes on eight tokens. Restricting comparisons to one source at a time roughly halved the effect. |
| 21–22 Nov | [I](data/context/blocks.csv) | Held token and source fixed from the start. All 12 MFA blocks favored matching over mismatches. K-means showed a similar pattern. |

During the preparation of I, an outdated synthetic check mixed generator versions. The checks were repeated before fixing the design for the run. Extraction for one model needed smaller chunks after a memory failure. The completed run recorded 1,290 evaluations per model. Fit and steering examples were separate, but class selection used clean evaluation states.

**22–26 November.** The original interpretation narrowed. The main partitions shared just 221 evaluation cuts. Court text supplied two thirds of the block weight. Some classes had been used before. Later adjustments involving intervention strength, token position and unsteered similarity did not separate shared state from causal response.

[How the cells were made](docs/context.md) · [Selected classes](data/context/classes.csv) · [Which examples overlap](data/context/membership.csv)

## December · testing the alternatives

**19 December.** Recomputed the scalar summaries and the crossed comparisons. A retrospective check replaced the average mismatch with the strongest constant choice in each block. Matching won in only four of twelve blocks. The constant choice saw the evaluation table, so it bounds the argument for switching but cannot serve as a prospective estimate. The next test moved to one small model where the physical increment could be specified explicitly.

**20 December, numerical checks.** Implemented a CPU forward pass for Pythia-14M. Two comparisons to archived attention rows failed. A separate high-precision reference replaced that one comparison before measuring the new lists. It agreed on all 9,600 entries. The original logit and top-token checks were retained.

**20 December, planned comparison.** Tested two attention heads on 192 synthetic lists. Each list’s coefficients were recorded before its held responses. The calibrated edit beat simple subtraction but failed the required gain over rotated controls. The rule stopped here.

**20 December, retrospective checks.** Reconstructing the original distributions showed how little symmetric movement was possible around the clean state. Comparing equal steps on two backgrounds reversed the mean one-head contrast. Two tests of restricted response models could be defeated by a one-scalar construction. A simpler rule for predicting unmeasured scores reduced mean error, with substantial errors still present.

[Precision checks](data/attention/precision.csv) · [Planned comparison](docs/attention.md) · [What the center cost](docs/support.md) · [Six readings](docs/matched.md)

## Where the evidence ends

The project stops at the recorded Pythia comparison and the subsequent analysis of saved outputs. No later model run validates the exploratory diagnostics. The most useful things to reuse are the checks themselves. Test whether identity survives a strong control, compare conditional choices with a constant one, and measure what happened while setting up an intervention.

[Run the replay](docs/replay.md) · [Open the casebook locally](casebook.html)
