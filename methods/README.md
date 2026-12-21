[Home](../README.md) · [Reproduce the results](../docs/replay.md) · [Measurements](../data/README.md) · [Sources](../SOURCES.md)

# How the measurements were made

This directory contains the numerical methods behind the experiments. Start with [the replay](../replay/) to check the reported numbers on a laptop. The replay uses the standard library and never imports these modules.

The code here starts further upstream. It assumes a caller can supply compatible local models, dictionaries, activations or fitted matrices. It does not include training corpora, prompt banks, model weights, cluster launchers or an end-to-end environment for the historical runs. The saved measurements are the reference for what actually happened.

## From activations to candidate partners

| Step | Where to look | Input and output |
|---|---|---|
| Capture | [Model adapter](adapters/model_hf.py) and [interfaces](adapters/base.py) | Text to token IDs, mask and optional character spans. A forward hook captures a layer output or the input of the MLP down projection. |
| Encode | [Dense](adapters/sae_saelens.py), [sparse](adapters/sae_sparsify.py) and [semi-NMF](adapters/sae_snmf.py) dictionaries | Hidden vectors to feature coefficients. Each decoder **row** gives one intervention direction. |
| Screen | [Census](extract/run_census.py) and [signatures](extract/run_signatures.py) | Estimate firing rates, select features by frequency and pool their activations into a prompt-by-feature matrix. |
| Pair | [Matching](match/run_matching.py), [correlations](match/match_corr.py), [nulls](match/nulls.py) and [stability](match/stability.py) | Score candidate partners from response profiles. [Confound adjustment](match/confound_control.py) and [combinations](match/many_to_many.py) test other explanations. |

`HFModelAdapter` takes an already placed model and a tokenizer with a pad ID and right padding. It puts the model in evaluation mode. Character spans require a tokenizer that provides offset mappings. Use the layer and dictionary from the same site. Token IDs and hidden widths can differ between models.

The [semi-NMF path](extract/factors.py) is unusual. It encodes the hidden activation **before** the down projection. Its input factors have shape `[d_mlp, k]`. The adapter solves for nonnegative coefficients and returns directions in residual space with shape `[k, d_model]`. Those two spaces have different meanings, so reconstruction is disabled. The [upstream algorithm](../SOURCES.md#feature-construction-and-matching) supplies the fit.

## From a pair to a claim about its effect

1. [Calibration](steer/calibrate.py) sets the strength of an edit. [The benchmark](steer/steerbench.py) applies it and its [controls](steer/controls.py). The historical `das` fields in [metrics](steer/metrics.py) measure how similarly prompts rank by the **magnitude** of the change in distribution. They do not encode which tokens benefited.
2. [Logit CCA](steer/logit_cca.py) reduces the output changes, fits paired axes and scores a held-out split. The [symmetric probe](steer/cca_symmetric_probe.py) collects further controls. [Partner retrieval](../replay/features.py) uses the saved CKA matrices to ask whether the intended match beats the other candidates.
3. [The signed probe](steer/signed_probe.py) keeps the sign of each change. [The shared frame](steer/signed_frame.py) aligns output strings between tokenizers. See [direction banks](steer/direction_banks.py), [identity tests](analysis/signed_identity.py) and [profile processing](analysis/profiles.py) for the comparisons.
4. [Basis fitting](analysis/bases.py), [crossing fits with contexts](analysis/crossover.py), [block diagnostics](analysis/blocks.py) and [partition comparisons](analysis/partitions.py) show how the later analyses changed the unit of comparison. The [context replay](../replay/context.py) reconstructs the final contrasts directly from cell values.

The [feature](../docs/features.md) and [context](../docs/context.md) guides identify which controls were used in each run. The existence of a function here does not mean that every run used it.

## One synthetic list through Pythia

A list tests two questions with the same prefix. The [replay](../replay/attention.py) reconstructs the integer inputs, answer slots and binding from [groups](../data/attention/groups.csv) and [cases](../data/attention/cases.csv). For instance, `python3 -m replay case 68 --json` includes the exact input under `specification`.

| Module | Responsibility |
|---|---|
| [storage.py](attention/storage.py) | Check SHA-256 digests of the local config and safetensors file for the [pinned revision](../SOURCES.md#models-and-dictionaries). Refuse to overwrite existing records. |
| [forward.py](attention/forward.py) | `Net(dtype, model_dir)` implements the six-block forward pass, final-token continuation and readout. |
| [intervene.py](attention/intervene.py) | `Case` prepares attention rows, checks the changed states and records the paired endpoints. |
| [rules.py](attention/rules.py) | Choose coefficients and controls, then score the comparisons. |
| [measure.py](attention/measure.py) | `prefix` calibrates on E, saves the choices, reloads them and only then evaluates the changed L states. Its output directory must already exist. Repeats reuse the serialized choices. |
| [decimalcheck.py](attention/decimalcheck.py) | `rows(model_dir, ids)` independently computes final-query attention rows for all six layers and four heads with 60-digit decimal arithmetic. It checks attention, without implementing the final logit readout. |

E and L here refer to the earlier and later key. In the separate [six-reading analysis](../docs/matched.md), H and L denote **larger and smaller steps**. The two conventions have different meanings. The one-head and two-head comparisons use different interventions.

## Dependencies and provenance

The early methods use PyTorch, NumPy, SciPy, scikit-learn and joblib in different combinations. The model and dictionary adapters accept objects supplied by the caller. Rebuilding those runs also requires the original selections, splits and intermediate data. Some matching routines default to using all available CPU workers. Give them an explicit worker limit on small machines. File-writing functions for the early runs can replace existing arrays, so use separate output directories. The [source list](../SOURCES.md) gives the available checkpoint and model details.

The recorded Pythia run used CPU inference on Apple silicon with Python 3.14.6, NumPy 2.5.3 and safetensors 0.8.0. Token selection used tokenizers 0.23.2. The integer inputs are already in the snapshot. Computation used binary64 with a binary32 repeat on one list in each word group. See the [numerical checks](../docs/attention.md#numerical-failure-and-amendment) for the original failed comparison and the independent check.

These modules are curated source. They retain the numerical routines, with local input interfaces, explicit capture options and reorganized imports. The many-to-many comparison leaves convergence warnings visible. Loading weights, fitting the upstream dictionaries and recreating historical environments are outside the offline tests. The replay tests check the recorded outcomes and downstream arithmetic.
