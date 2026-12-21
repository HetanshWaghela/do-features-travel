[Home](../README.md) · [Two-head test](attention.md) · [Next · matched steps](matched.md)

# What did it cost to make the edit possible?

**A retrospective check using the original attention probabilities.** The two-head experiment matched the step measured from an edited center. Reaching that center was a substantial intervention in its own right.

Take [case 68](../data/attention/weights.csv). For question A, head 1 puts about **93.46%** of its attention on the correct D position and **0.000335%** on B. Moving probability from D to B is easy. Moving the same amount from B to D is almost impossible. Yet a symmetric experiment needs both signs.

![Case 68. In head 1 the center raises B from 0.000335 percent to 29.32 percent for A, while lowering B from 59.80 to 29.91 percent for C. The signed step then adds 11.02 percentage points to B for both questions.](../figures/allocation.svg)

The bars show **attention on input positions**, which is different from the probability of generating a token. The edited center uses the later key’s pattern. The total weight on earlier tokens still differs between queries. The final step in head 1 moves 11.02 percentage points from D to B in each row. Head 3 moves 32.76 points in the opposite direction. The [two-head score](attention.md) measures the network’s response to both together.

Run `python3 -m replay case 68` to inspect both heads. The original B and D weights are `p16` and `p2` in this example. These positions depend on the binding, order and filler length.

The original asymmetry was consistent. On all 192 lists, both heads gave the correct slot more weight on both questions. The correct slot changes between questions. Equalizing B and D therefore removes a consistent signal.

## A bound you can compute before editing

Write $p$ for the raw weights on the past, with total mass $m$. Leave the self weight alone. To allow zero-sum steps $\pm e^j$ around a center $c$, define a floor for each position

$$
\ell_i = \max_j |e^j_i|.
$$

The center must satisfy $c_i\ge\ell_i$ and $\sum_i c_i=m$. These constraints are feasible exactly when $\sum_i\ell_i\le m$. The least probability mass that must move is

$$
\min_c \frac{1}{2}\sum_i|c_i-p_i| = \sum_i (\ell_i-p_i)_+ .
$$

Every deficient slot must gain at least its deficit. Raise each of those slots to its floor and take the same total from the surplus. Feasibility guarantees enough surplus. This proves both the lower bound and how to attain it. It describes weights edited after softmax. A query constrained by the actual keys may have fewer options.

For a two-slot move of size $\delta$, holding $a=p_B+p_D$ fixed, clip $p_B$ to the interval $[\delta,a-\delta]$ and give the remainder to D. This requires $2\delta\le a$. If the original center must stay unchanged, the most that can move in **both** directions is $\min(p_B,p_D)$.

## Could we have kept the original centers?

For the [chosen coefficients](../data/attention/cases.csv) the absolute move on head $h$ is $|u_h|x_h/2$. The largest fraction of the chosen step feasible for **both signs, questions and heads** is the smallest available slot weight divided by its required move, capped at one. Ignore zero moves.

| Quantity across 192 lists | Result |
|---|---:|
| Median retained fraction | 0.000011705 |
| Same median expressed as a percentage | 0.00117% |
| Largest retained fraction | 4.796% |
| Lists retaining at least 1% | 5 |
| Largest feasible vector norm relative to the chosen norm, even allowing any direction in the clipped two-head box | 8.945% |

For the last line, clip each axis coefficient to the capacity allowed by both questions. The largest vector norm on this rectangle occurs at a corner. The [stored inner products](../data/attention/geometry.csv) suffice to evaluate the two distinct corner lengths. A different intervention using other positions is outside this bound.

## What if both queries need the same conditional center?

Two heads can have different centers, but for a given head the two recipients in the planned experiment had to share a normalized pattern over the past. The recipients can still have different masses $a\ge b>0$ on the past. Call their normalized distributions $p,q$. Let $D$ denote total variation between $p$ and $q$ and let $\ell$ now be a floor on the **normalized** common center $y$.

For the reference step use $\ell_B=\ell_D=x_h/(2b)$ and zero elsewhere. Define three sums, with minimum and maximum applied elementwise.

$$
\begin{aligned}
F &= \sum_i (\ell_i-p_i)_+ \\
J &= \sum_i (\ell_i-\max(p_i,q_i))_+ \\
H &= \left(\sum_i \max(\ell_i,\min(p_i,q_i))-1\right)_+ .
\end{aligned}
$$

The smallest **sum** of the two raw movement costs is

$$
\min_y \{a\,\mathrm{TV}(p,y)+b\,\mathrm{TV}(q,y)\}
= bD+(a-b)F+b(J+H).
$$

<details>
<summary>Why the formula works</summary>

For one coordinate, the sum of distances to two numbers equals their separation plus twice the distance to the interval between them. Apply this coordinate by coordinate. The objective becomes $bD$ plus $(a-b)$ times the movement from $p$ and $b$ times the total distance outside the coordinate intervals.

The first movement is at least $F$. Overshooting interval tops costs at least $J$. If the floored interval bottoms sum above one, mass must go below them elsewhere by at least $H$. Start at the coordinatewise maximum of $p$ and the floor. Withdraw $F$ first from mass above the floored interval bottoms. If necessary, withdraw the remaining $H$ down to the floors. This attains the bounds together.

</details>

## The size of the setup

Total variation here means the amount of raw probability moved. Compute one cost per list by averaging over its four query and head combinations. The first three rows give lower bounds under different constraints. The last two give measured costs of setting up the experiment, before the signed step.

| Constraint | Mean | Median |
|---|---:|---:|
| Separate centers, chosen direction only | .17447 | .16946 |
| Separate centers, full coefficient box | .26346 | .26321 |
| Common conditional centers, full box | .39754 | .42266 |
| Actual earlier-key center | .40236 | .42310 |
| Actual later-key center | .40838 | .43010 |

A common conditional pattern was expensive even without demanding equal answer weights. The proximity of the actual cost to the lower bound describes these probability constraints. It cannot attribute the loss of 171 correct choices to a particular part of the setup.

**Practical lesson.** Check both signs against the original slot weights first. If those steps need a new center, report the original score, the center score and the signed endpoints separately. A balanced response around an artificial center can coexist with much worse answers.

[Recompute from all 768 attention rows](../replay/support.py) · [Next · compare equal steps without conflating backgrounds](matched.md)
