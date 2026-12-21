[Home](../README.md) · [Contexts](context.md) · [Next · cost of the edit](support.md)

# Can one edit move two answers in opposite directions?

Give a transformer two key-value pairs. Query the first key, then the other. Try to make the same change inside the network favor B on one question and D on the other. A second, reference change should favor B on both. A solution would demonstrate a particular form of context dependence.

**The planned rule fell short of its control.** The chosen combination of two heads worked on 53 of 192 lists. On average, the seven rotated controls worked slightly more often. The distinction between a directional change and an improvement in the answer turned out to be equally important.

![Across 16 word groups, the calibrated rule has a 27.60 percent success rate. Rotations have 28.87 percent. Seven groups favor the rule.](../figures/groups.svg)

## Inputs and selection

[The precursor study](../SOURCES.md) supplied the task and the first head. The second head was chosen after examining public results. The new lists were evaluated on **Pythia-14M**, a six-block transformer with width 128 and four heads per block. Layer 3 and heads 1 and 3 use zero-based indices.

For each of 16 disjoint word groups, use four distinct one-token words as A, B, C and D, plus 24 fillers. Draw the 448 token IDs by a fixed hash ordering after excluding the precursor’s tokens. Cross both bindings, both orders and three filler lengths. Repeat the appropriate key at the end.

| Ingredient | Choices |
|---|---|
| Binding | A → B and C → D, or A → D and C → B |
| Order | Mention A first or C first |
| Filler length | 0, 4 or 12 after each pair |
| Query | Repeat A or repeat C |

That makes 12 lists per word group and 384 questions. Including the initial end-of-text token, lengths are 6, 14 and 30 tokens. The list is the unit for scoring. The word group is the unit for uncertainty.

[Token IDs](../data/attention/groups.csv) · [Crossings and coefficients](../data/attention/cases.csv) · [Input reconstruction](../replay/attention.py)

## Calibrate before looking at the second pattern

At the final position, a head allocates weight to the question itself and to preceding tokens. Keep self attention and total mass on preceding tokens fixed for each recipient. For the two chosen heads, use the same **conditional distribution over the past** on both questions. Split the total weight of B and D evenly to make a center.

Two source patterns give two centers. **E** uses the query for the earlier key, **L** the query for the later key. A and C always refer to the recipient. All other heads stay unchanged.

For head $h$, let $x_h$ be the smaller past mass times the smaller absolute B−D difference in conditional probabilities, each minimum taken over the two queries. Move $u_h x_h / 2$ of raw probability from D to B, where $-1\le u_h\le1$. If $v_{hB}$ and $v_{hD}$ are the two projected values, the head writes the increment

$$
u_h W_h = u_h\frac{x_h}{2}(v_{hB}-v_{hD}).
$$

The sum of these increments is identical across recipients and across E and L. The displacement from each **original** state also includes the change to the center. Those center changes differ.

Use the B−D logit gap under two readouts. The ordinary one uses the model’s own final LayerNorm. The fixed readout uses the average of the two clean denominators, retaining centering, gain and bias. Only the last denominator is held fixed.

At E, measure both signs of each axis. Put their fixed-readout half-changes in a matrix $G$ with rows A and C, columns 1 and 3. Choose coefficients in the unit box that maximize the smaller of $(Gu)_A$ and $-(Gu)_C$. For positive entries $a,b,c,d$ in row order, the solution here was

$$
u = \operatorname{sign}(ad-bc)\frac{(b+d, -a-c)}{\max(a+c,b+d)}.
$$

All 192 matrices were positive. The [replay](../replay/attention.py) recomputes both coefficients and the predicted margin from the E endpoints. The original procedure recorded these coefficients before measuring the edited L outcomes. Every new list got its own calibration. Only the response to the chosen combination on the second background was held out.

[Row changes](../methods/attention/intervene.py) · [Calibration and controls](../methods/attention/rules.py) · [Order of measurement](../methods/attention/measure.py)

## What counted as a success?

Let $g_i(v)$ be half the difference in B−D scores between $+v$ and $-v$ on question $i$ at L. With $r=(1,1)$ and the chosen $u$, take

$$
T = \min_{\text{both readouts}} \{g_A(r),g_C(r),g_A(u),-g_C(u)\}.
$$

All eight signed changes must exceed 0.10. Equality fails. The secondary score $Q$ checks each signed endpoint against the measured center, taking half the smallest of the 16 signed endpoint-to-center differences. A positive pair difference can occur with both endpoints on the same side of the center.

| Direction or alternative | $T>0.10$ | $Q>0.05$ | $Q>0.10$ |
|---|---:|---:|---:|
| Calibrated combination | 53 | 20 | 9 |
| Fixed subtraction, oriented on E | 2 | 0 | 0 |
| Two direct probes with interpolation or selection | 31 | 6 | 3 |
| Coefficients from single-head response estimates | 53 | 19 | 7 |
| Either one head, choosing endpoints in hindsight | 11 | 0 | 0 |
| Seven rotations, summed over 1,344 trials | 388 | 199 | 107 |

The first five rows use 192 lists each. The generous one-head alternative can choose two different pairs from four versions for $T$. For $Q$ it tries all assignments of the four endpoints around that head’s own center. The two methods with 53 successes have only 42 successful lists in common.

### The most consequential control

Preserve $W_1+W_3$. Take $W_1-W_3$ and rotate the part orthogonal to the sum, the all-ones vector, the two gain-weighted answer readouts and the four center states. Preserve its length. Reconstruct two axes from the sum and the rotated difference. This preserves norms and direct projections **at any fixed coefficient pair**. Recalibrate each control with the same number of observations. Its selected coefficients, and hence its final length, can differ.

These are residual-vector controls. There is no requirement that real attention probabilities can produce them. Their performance tests whether the chosen head directions have an advantage under this comparison. It leaves the natural roles of both heads open.

### The decision and its uncertainty

The rule was fixed locally before evaluating the new L outcomes. Every requirement had to hold at both 0.10 and 0.10 plus the precision discrepancy. At 0.10 the results were as follows.

| Requirement | Observed |
|---|---:|
| Succeed on at least 20% | 27.60% |
| Beat fixed subtraction by at least 10 percentage points | +26.56 |
| Beat rotations by at least 10 points | **−1.26** |
| Beat the favorable one-head alternative by at least 5 points | +21.88 |
| Trail the direct rule by at most 5 points | +11.46 |
| Trail the single-head estimate by at most 5 points | 0.00 |

At least eight groups also had to supply two successes. Eleven did. The smallest margin against the requirements was **−11.26 points** at the original cutoff and **−10.89** after the precision adjustment. Omitting any single group still leaves a negative decision margin. Even the most favorable common nonnegative cutoff for $T$, chosen retrospectively, gives only +4.6875 points over rotations.

Seven groups favored the calibrated rule. Two accounted for 24 of its 53 successes. Across the 16 paired group differences the illustrative 95% Student interval spans −14.25 to +11.72 points. It includes +10. The seven controls are repeated measurements on each list, and these deterministic groups come from one checkpoint and task. The result failed the practical rule. It cannot establish equality or inferiority in a wider population.

[All 10,176 endpoint rows](../data/attention/endpoints.csv) · [Scoring and threshold sweep](../replay/attention.py)

## Did the answers improve?

For an independent check of usefulness, choose $+u$ when A is bound to B and $-u$ otherwise. Use one sign for both questions. Compare the target’s probability in the entire vocabulary, as well as its rank against the other candidate.

![Correct candidate counts at the original state, edited center and signed endpoint are 378, 207 and 209. The final step wins four questions and loses two.](../figures/center.svg)

| Stage | Correct among B/D, of 384 | Both correct, of 192 | Target ranks first, of 384 | Mean log probability of target |
|---|---:|---:|---:|---:|
| Original | 378 | 186 | 92 | −5.686 |
| L center | 207 | 36 | 13 | −8.699 |
| Binding-signed step | 209 | 36 | 7 | −8.832 |

On **zero** lists did the step raise both target probabilities above the original values. That finding concerns the tested step. It does not cover every possible intervention. Inspect [the candidate logits and normalizers](../data/attention/answers.csv) or open the casebook and expand **Follow the answer through the edit**.

## Numerical failure and amendment

The first two comparisons to 24 public fixtures failed the attention tolerance of $10^{-4}$. The largest absolute discrepancy was 0.00198731. All 24 unmodified top tokens agreed, and the candidate-logit errors were below the separate 0.002 limit. Large unshifted scores can round to a coarse grid in binary32, even when their differences matter to softmax.

Before measuring any new list, the attention check was replaced with a comparison against an [independent 60-digit calculation](../methods/attention/decimalcheck.py). The new limit was $10^{-8}$. The largest discrepancy over 9,600 probabilities was $2.63\times10^{-12}$. The original logit and winner checks remained in force. The original attention discrepancies remain in [the fixture table](../data/attention/precision.csv).

The main run used binary64 on CPU. Repeating the first list of each group in binary32 with frozen coefficients gave a maximum discrepancy of 0.002029455 across gaps and half-changes. This is the observed sensitivity on [16 repeats](../data/attention/repeats.csv). Unmeasured cases need not share that bound.

**Continue to [what the new center costs](support.md) or [the one-head diagnostic](matched.md).**
