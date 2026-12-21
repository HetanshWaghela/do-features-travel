[Home](../README.md) · [Experiment history](../HISTORY.md) · [Data dictionary](../data/README.md) · [Method code](../methods/README.md)

# Reproduce the results

Download the repository, extract it and open a terminal in the directory that contains `README.md`. Use Python 3.10 or newer. Everything below works offline with the standard library.

```sh
python3 -m tools.checksums
python3 -m replay
```

The first command checks the names and bytes of all 25 measurement tables against the [manifest](../data/SHA256SUMS). The second repeats that check automatically and recomputes the main comparisons. **Expect `Rate rule           FAIL` with a successful exit.** The proposed edit missed the experimental threshold. A software error instead produces a nonzero exit status.

| Checkpoint | Expected value |
|---|---|
| First held-out canonical correlation | 0.949413 matched, 0.954081 random direction |
| Intended CKA partner wins outright | 15/16 within Gemma, 1/16 across models |
| Matched context minus mismatch | +0.022943, positive in 12/12 blocks |
| Matched context minus best single row | −0.000602, positive in 4/12 blocks |
| Two-head success | 53/192, compared with 388/1,344 rotations |
| Correct candidate among B and D | 378 originally, 207 at the center, 209 after taking the signed step |
| One-head contrast before and after matching | +1.3891 and −0.1706 on ordinary logits |
| Shared correction fails on both readouts | 24/192 lists, including five requiring both added readings |

## Three ways to inspect an example

Open [casebook.html](../casebook.html) from disk in a browser with JavaScript enabled. It includes its own measurements, styles and script. The same examples are available as plain text or JSON.

| Casebook selection | Command | What to check |
|---|---|---|
| **Features**, pair 40 | `python3 -m replay feature 40` | Switch from Llama partners to Gemma at half strength. The intended partner moves from rank 15 to rank 1. |
| **Contexts**, block 0 | `python3 -m replay block 0` | The diagonal mean is 0.06050. Fit 3 alone gives 0.07347. |
| **Attention**, case 68, ask A | `python3 -m replay case 68` | Compare K+ and L+. The B−D gaps are +0.94981 and −0.40238 at the same step size. |

A feature ID is a [pair record](../data/features/retrieval.csv), so the IDs are sparse. Pair 360 has no Llama half-strength measurement. Block IDs run from 0 to 11 and case IDs from 0 to 191. Block matrices use zero-based indices in CSV and JSON. In the displayed matrix, index 0 is **Fit 1** or **Set 1**. The displayed scores are rounded. The Python comparisons use the stored precision.

```sh
python3 -m replay --json
python3 -m replay feature 40 --json
python3 -m replay block 0 --json
python3 -m replay case 68 --json
```

The aggregate JSON has five sections, described below. For a single case, `specification` reconstructs the synthetic token inputs. `primary` holds the two-head scores and behavior. `matched` holds the six one-head readings and the fit errors. `support` describes how much attention could be moved in both directions around the original state. `allocation` gives the original and reconstructed B and D position weights in each head.

## Where each calculation starts

| Section | Saved inputs | Recomputed here |
|---|---|---|
| [features](../replay/features.py) | Screen counts, per-anchor scores and bootstrap proportions, calibration strengths, held-out CCA spectra and CKA matrices | Control contrasts, paired changes, multiple-testing sensitivity, partner ranks and ties |
| [context](../replay/context.py) | Signed response summaries, fitted class membership and crossed score matrices | Selection and overlap counts, source restrictions, weighted contrasts and the strongest single-row comparison |
| [attention](../replay/attention.py) | Per-list endpoints, coefficients, candidate logits, ranks, log normalizers and precision checks | Directional scores and controls, threshold sweep, group comparisons and changes in answer quality |
| [support](../replay/support.py) | Original attention rows and the edit geometry | Position weights across the edit, feasible step fractions and minimum probability costs |
| [matched](../replay/matched.py) | B and D logits for six readings per query, plus the two step sizes | Equal-step contrasts, uniform approximation errors, one-turn checks and prediction errors |

This is a replay of measured effects. It does not refit feature dictionaries, resample the original texts, relearn the eight-component projection or execute transformer inference. The earlier screens survive at different levels of aggregation. For example, one can recount how many features passed a bootstrap threshold but cannot recreate the bootstrap draws from those proportions. The [measurement guide](../data/README.md) documents the units and available precision. The [source list](../SOURCES.md) and [method notes](../methods/README.md) identify the upstream inputs.

### Optional comparison with local model outputs

If you have binary64 records from the [Pythia measurement code](../methods/attention/measure.py), run `python3 -m tools.compare_records records --case 68` from the repository root. Replace `records` with your directory of `068.choices.json` and `068.outcomes.json` files. Omit `--case 68` to check a full set of 192 pairs. These files are unnecessary for any other command in this guide.

The [checker](../tools/compare_records.py) compares the saved hash of the chosen settings, reconstructed inputs, selected coefficients, attention rows, step inner products, endpoint gaps, answer measurements and individual swap logits. It also resolves the two different meanings of L in the attention tables. Equality is exact, so an otherwise equivalent run on a different numerical backend can fail. This checks agreement with the recorded fields, without validating the checkpoint or the origin of the choices.

## Check the distribution

```sh
python3 -m unittest discover -s tests
python3 -m tools.figures --check
python3 -m tools.casebook --check
```

The tests cover [feature and context comparisons](../tests/test_evidence.py), [paired attention scores and probability costs](../tests/test_attention.py), [the six-reading calculations and counterexamples](../tests/test_matched.py), [the record mapping](../tests/test_records.py) and [the command line and distributed files](../tests/test_distribution.py). The last two commands compare the included illustrations and casebook with fresh in-memory builds. None of these checks modifies the tables or requires optional model libraries.

To update the illustrations, edit [the generator](../tools/figures.py) or [the cover artwork](../figures/source/traces.svg) and run `python3 -m tools.figures`. For the casebook, edit [the builder](../tools/casebook.py) or its [HTML, CSS and JavaScript](../tools/web/) and run `python3 -m tools.casebook`. The builder embeds the measurements and computes a new hash for the inline script. Both outputs use the cover artwork.

If a table fails verification, compare it with a fresh copy before drawing conclusions. The manifest checks for changes to this snapshot. It cannot validate the original experiment.
