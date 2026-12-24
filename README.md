<h1 align="center"><img src="figures/cover.svg" width="100%" alt="Do features travel? Feature matching and interventions in Gemma, Llama and Pythia"></h1>

<p align="center"><b><a href="https://hetanshwaghela.github.io/do-features-travel/">Try it in your browser</a></b></p>

<p align="center">
  <a href="HISTORY.md">Experiment&nbsp;history</a> &nbsp; · &nbsp;
  <a href="casebook.html">Interactive&nbsp;casebook</a> &nbsp; · &nbsp;
  <a href="data/README.md">Data&nbsp;dictionary</a> &nbsp; · &nbsp;
  <a href="methods/README.md">Methods</a> &nbsp; · &nbsp;
  <a href="SOURCES.md">Sources</a>
</p>

**What does it take to show that two language models use a feature in the same way?**

Pick a feature in Gemma and a candidate counterpart in Llama. Push each model along its own direction and compare the changes in its predictions on new prompts. Across 16 pairs, the leading [held-out canonical correlation](docs/features.md#what-the-logits-added) averaged **0.949**. Replacing the Llama direction with a random one gave **0.954**.

That control changed the investigation. A high correlation could survive the loss of the very feature it was meant to identify. **The experiments found some shared responses across models, but did not establish feature transfer.**

The next tests asked whether a score could recover the right partner, whether fitting directions to each context helped, and how to give two questions the same intervention inside a single model.

## Try it locally

Run these commands from the repository root with Python 3.10 or later.

```sh
python3 -m replay
python3 -m replay feature 40
python3 -m replay block 0
python3 -m replay case 68
```

The replay uses only the Python standard library and the included tables. For a visual walkthrough, open [**casebook.html**](casebook.html) in a browser after downloading the repository. Explore all 16 feature pairs, 12 context matrices and 192 attention cases offline.

## Can we find the intended partner?

A separate retrieval test compared every Gemma factor with every candidate using centered kernel alignment (CKA). Each outlined square is an intended pairing. A dot marks the best score in a row.

![When finding the same factor in Gemma at half strength, 15 of 16 win outright. When finding the intended Llama counterpart, just 1 of 16 does.](figures/retrieval.svg)

Within Gemma, the intended partner won outright **15 times out of 16**. Across models, it won once. Two pairs of Llama candidates had identical records, so the figure shows ties too. For pair 40, the intended partner drops from first place within Gemma to **15th** across models.

[See how the features were chosen](docs/features.md) · [Inspect the retrieval scores](data/features/retrieval.csv)

## Does the right direction depend on context?

A later experiment kept track of which output tokens gained and lost probability. Each row below represents three pairs of directions fitted in Gemma and Llama. Each column is a set of evaluation contexts for the **same token in code**. The cells measure agreement between the models after the interventions.

![One matrix with two selections. Averaging its diagonal gives 0.0605. Always using the third row gives 0.0735.](figures/context.svg)

Matching beats mismatched contexts in all 12 blocks. The weighted gain in correlation is **+0.02294**. Against the strongest single row in each block, matching wins just **4 of 12**. That row was chosen in hindsight, so it is a demanding diagnostic. The experiment leaves open how well a rule chosen in advance could do.

[Walk through the matrix](docs/context.md) · [Inspect all 408 cells](data/context/blocks.csv)

## Where the edit lost the answer

What would it take to give two contexts the same intervention? In **Pythia-14M**, two questions share a list. In case 68 the pairs are `A D … C B`, so the answer to A is D and the answer to C is B. The experiment tries to move the model’s preference in opposite directions on those two questions using the same change in two attention heads.

The **planned** edit passed that directional test on **53 of 192 lists** (27.60%). Rotated controls passed on 388 of 1,344 paired trials (28.87%). The most revealing measurement was the one just before the final step.

![Out of 384 questions, the model prefers the correct candidate 378 times originally, 207 at the edited center, and 209 after the signed step. The step recovers four answers and loses two.](figures/center.svg)

Making room to step in both directions meant first balancing the attention on B and D. That change alone cost **171 correct choices** between the two candidates. The final step recovered four and lost two. Across all 192 lists it never improved both requested answers’ probabilities over the original model.

[See the controls and uncertainty](docs/attention.md) · [Trace the attention weights in case 68](docs/support.md)

## Comparing equal steps

A separate one-head comparison exposed a second problem. Swapping attention between B and D moves different amounts of probability depending on the starting pattern. Is a bigger response simply the result of a bigger step?

Two extra readings let us compare equal changes within a question. In case 68 the model prefers B on one background and D on the other, even at the same positive step.

![Case 68. On a positive step of 62.7 percent, the B minus D gap for A is positive 0.950 on one background and negative 0.402 on the other.](figures/six-readings.svg)

An **exploratory** test asked whether both questions could share one correction to a linear response. It ruled out that explanation on **24 of 192 lists** at the chosen tolerance. Five readings already suffice for case 68. Five other lists require all six readings, yet none of those five switches the preferred candidate between matched steps. Even a model driven by one scalar can fail the test.

[Derive the six-reading test](docs/matched.md) · [Inspect the swaps](data/attention/swaps.csv)

## Follow the investigation

| Question | Evidence |
|---|---|
| Can activation patterns find a counterpart? | [Signatures, feature matching and strength calibration](docs/features.md) |
| Can a misleading match survive a held-out check? | [Factorizations, correlations and identity controls](docs/features.md#what-the-logits-added) |
| Does the answer depend on the context? | [Signed responses, runs A through I](docs/context.md) |
| Can two heads steer opposite answers? | [Paired controls in Pythia-14M](docs/attention.md) |
| When do two more observations help? | [A falsifiable model, a counterexample and a cheaper estimate](docs/matched.md) |

The [reproduction guide](docs/replay.md) covers the checks, measurement boundaries and input versions. The repository replays saved evidence. Full model runs, earlier text collections and model weights are outside the replay.
