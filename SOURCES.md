[Home](README.md) · [Experiment history](HISTORY.md) · [Methods](methods/README.md) · [Measurements](data/README.md)

# Sources and attribution

The numerical tables come from the runs described in [the history](HISTORY.md). The links below identify the systems, methods and earlier experiments that informed them. The offline replay reads no external files.

## Models and dictionaries

| Stage | Model and site | Feature source |
|---|---|---|
| Initial SAE search | [Gemma 2 2B](https://huggingface.co/google/gemma-2-2b), layer 12 | [Gemma Scope 2B residual stream](https://huggingface.co/google/gemma-scope-2b-pt-res), width 16K, average L0 82 |
| Within-family comparison | [Gemma 2 9B](https://huggingface.co/google/gemma-2-9b), layer 20 | [Gemma Scope 9B residual stream](https://huggingface.co/google/gemma-scope-9b-pt-res), width 16K, average L0 68 |
| Initial cross-family comparison | [Llama 3 8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B), layer 16 | [EleutherAI 32× dictionary](https://huggingface.co/EleutherAI/sae-llama-3-8b-32x), `layers.16` |
| Signed responses and regions | Gemma 2 2B, layer 18 and [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B), layer 22 | Gemma Scope, [Llama Scope 8×](https://huggingface.co/OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x) and the MFA checkpoints below |
| Attention | [EleutherAI Pythia-14M, exact revision](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac), layer 3 | Individual attention heads 1 and 3 |

The early links identify model families and sites. They do not specify every historical byte. The [Pythia loader](methods/attention/storage.py) contains the configuration and weight digests for the later test. Model descriptions are available in [Gemma Scope](https://arxiv.org/abs/2408.05147) and [Pythia](https://arxiv.org/abs/2304.01373).

## Feature construction and matching

- [Constructing Interpretable Features from Compositional Neuron Groups](https://arxiv.org/abs/2506.10920) and its [semi-NMF implementation](https://github.com/ordavid-s/snmf-mlp-decomposition/blob/ab58c781a66289c70bcf4f1fc5eda969d92e2ef5/factorization/seminmf.py) supplied the factorization method. This project used the fitted factors in the same cross-model screening and steering comparisons as the SAE features.
- [From Directions to Regions](https://proceedings.mlr.press/v306/shafran26a.html) introduced the local geometry approach used here. The [checkpoint listing](https://github.com/ordavid-s/decomposing-activations-local-geometry/blob/ae8aa7c8f25a917256826d2d50561784942d8fed/README.md#L18) identifies `ordavids1/decomposing-local-geometry-MFAs`. The [upstream intervention code](https://github.com/ordavid-s/decomposing-activations-local-geometry/blob/ae8aa7c8f25a917256826d2d50561784942d8fed/intervention/mfa_steering.py#L58-L143) provides context for the region interventions. The crossed fit-by-context comparisons are described [separately](docs/context.md).
- [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) gives background on centered kernel alignment and canonical correlation. In this project, the held-out logit score and the partner retrieval check ask different questions.

## Attention interventions

The starting point was [the October copy-routing study](https://github.com/gavenren/mechanistic-interpretability-research/tree/cbef1d53517787c5af7bf370db1e26e24dc5ce0f/studies/2026-10-13-copy-routing) in the `gavenren/mechanistic-interpretability-research` repository. The [input and intervention code](https://github.com/gavenren/mechanistic-interpretability-research/blob/cbef1d53517787c5af7bf370db1e26e24dc5ce0f/studies/2026-10-13-copy-routing/code/run.py#L58-L182) and [selected head](https://github.com/gavenren/mechanistic-interpretability-research/blob/cbef1d53517787c5af7bf370db1e26e24dc5ce0f/studies/2026-10-13-copy-routing/results/selected-head.json#L124-L129) are pinned to the version used. The paired-key task, original swaps and first head come from that work.

This project used a separate token set, a second head chosen with knowledge of public results, a two-head calibration rule, rotated controls and an additional matched step in the one-head comparison. The [precision table](data/attention/precision.csv) gives discrepancies against public fixtures. The later numerical observations come from the separately implemented [forward pass](methods/attention/forward.py).

[On Identifiability in Transformers](https://arxiv.org/abs/1908.04211) explains why a statement about attention weights requires care when applied to head outputs. [Low-Rank Matrix Approximation in the Infinity Norm](https://arxiv.org/abs/1706.00078) gives context for uniform approximation. The [six-reading calculation](docs/matched.md) uses its particular two-column structure and known affine inputs.

## What is distributed

The [data dictionary](data/README.md) describes numeric measurements, categorical labels and synthetic token IDs. Natural-language prompt collections, weights, downloaded implementations and full intermediate tensors are excluded. Consult the sources above for upstream access conditions and terms. The cover uses a schematic illustration. Every quantitative diagram is generated from local measurements by [the figure code](tools/figures.py).
