[Home](../README.md) · [Two-head test](attention.md) · [Attention constraints](support.md) · [Replay](replay.md)

# How much can six readings tell us?

The following checks were developed **after looking at the outcomes**. They reuse the same lists as the two-head test. They do not change its result.

Focus on layer 3, head 1. Swap the attention paid to the B and D positions. The two questions naturally supply two attention patterns. A swap changes one pattern much more than the other. A larger logit change could simply reflect that larger input step.

![Case 68. H uses the full swap. K and L both use 62.7 percent of it, on the original H and L backgrounds respectively.](../figures/six-readings.svg)

## Two extra readings make the steps equal

For one question, keep its self attention and total weight on previous tokens fixed. In the conditional distribution on those tokens, call the total B+D weight $a$ and the signed difference $s$. Set the two probabilities to $(a+s)/2$ and $(a-s)/2$. The rest of that pattern stays unchanged.

Let $D$ and $d$ denote the larger and smaller **absolute conditional differences** in the two original patterns, with $0<d<D$. Call their backgrounds H and L and set $t=d/D$. Here L means the smaller difference. In the [two-head test](attention.md) L instead meant the later key. The two labels need not pick the same pattern.

| Pair | Background | Signed step in units of $D$ | Source |
|---|---|---|---|
| H−, H+ | Larger-difference pattern | −1, +1 | Original and mirror |
| K−, K+ | Larger-difference pattern | −$t$, +$t$ | Two added readings |
| L−, L+ | Smaller-difference pattern | −$t$, +$t$ | Original and mirror |

Each reading yields a pair of B−D logit gaps, one for A and one for C. Thus six readings mean **12 scores per list per readout**. Within one recipient, the K and L plus-minus differences at the head’s output are the same vector. Other attention positions and the midpoint can still differ between K and L. Each recipient keeps its own past mass.

Write $h,k,l$ for the three half-changes. For example, $k=(K_+-K_-)/2$. Then

$$
h-l=(h-k)+(k-l).
$$

The first term changes step size on one background. The second changes background at a common step size. An affine response to the head’s message makes the second term zero. A nonlinear response or an ordinary change in gain can make it nonzero.

| Mean over 384 questions | Original $h-l$ | Matched $k-l$ | Groups with negative matched mean |
|---|---:|---:|---:|
| Ordinary logits | +1.3891 | −0.1706 | 16 of 16 |
| Fixed final scale | +1.5638 | −0.1019 | 14 of 16 |

The sign of the average reverses. This is a comparison of finite changes. It does not locate a particular downstream operation.

**Try case 68.** For A the correct candidate is D. At K+ the ordinary gap is +0.94981, favoring B. At L+ it is −0.40238, favoring D. That comparison concerns the preferred candidate among two, not the top of the vocabulary. Use `python3 -m replay case 68` to see both questions and both scales.

## Test 1. Can both questions use one correction?

Allow each question a separate affine response to step and background. Also allow a shared correction of completely arbitrary shape. Each question gets its own gain on this correction, fixed across the six readings. For one list and one readout, order the rows H−, H+, K−, K+, L−, L+. Let $Y$ be the six-by-two table of gaps. Define

$$
x=(-1,1,-t,t,-t,t)^\top,\quad b=(0,0,0,0,1,1)^\top,\quad X=[\mathbf 1,x,b].
$$

The explanation under test is

$$
Y=X\Theta+fv^\top .
$$

Here $f$ has six free entries and $v$ has two. Fit everything anew for each list and scale. The restriction is a **fixed ratio of gains** wherever the correction contributes.

### Why the original four always fit

Let $M=(H_-+H_+)/2$. Compute three two-component residuals.

$$
R=l-th,\qquad U_-=K_--(M-th),\qquad U_+=K_+-(M+th).
$$

Each contrast removes the affine terms. They are linearly independent as contrasts because only $R$ uses L and each $U$ uses its own K row. They span the three-dimensional space orthogonal to the columns of $X$.

The explanation holds exactly when the resulting two-component vectors lie on one line through the origin. Necessity follows from the single gain vector $v$. Conversely, project onto a direction perpendicular to the line. All three residuals vanish, so that projection is affine. The other coordinate can be absorbed into $f$.

With H and L alone, **only $R$ remains**. One vector always lies on a line. A fifth row can expose another direction. If $R=0$, either fifth row alone still fits and the sixth can decide.

### Allowing error in the observations

Use the smallest uniform change allowed in **each original score** that makes the explanation fit. A tolerance of 0.10 means each B−D gap may move up or down by that amount. Taking the residuals as independent would double-count shared endpoints.

<details>
<summary>Derivation of the small minimax calculation</summary>

Choose a normal $n$ to the correction, scaled to $\lVert n\rVert_1=1$. The projected observations $Yn$ must be affine. An entrywise allowance $e$ permits any projected scalar change in $[-e,e]$ independently in each row. This follows by choosing each coordinate’s change with the sign of the corresponding component of $n$.

Write the projected line as one common slope with separate intercepts for the two backgrounds. Within either background take a pair of rows in increasing $x$ order. Write $a>0$ for the horizontal distance and $r$ for the two-component output difference. The common slope must lie between $(r\cdot n-2e)/a$ and $(r\cdot n+2e)/a$. These bounds are sufficient too. At any slope satisfying every pair, the residuals within each background have range at most $2e$, so an intercept can be placed at their midpoint.

All slope intervals intersect if every two intersect. Pairing $(a,r)$ with $(c,s)$ gives

$$
e\ge\frac{|(cr-as)\cdot n|}{2(a+c)} .
$$

Up to a sign, write $n=(w,\pm(1-w))$ with $0\le w\le1$. Each inequality now bounds an absolute affine function of $w$. For each sign, intersect the bounds on $w$ with the unit interval. The smallest feasible allowance comes from the endpoints and intersections of rising and falling bounds. [The implementation](../replay/matched.py) uses these directly, with no grid resolution or iterative optimizer.

</details>

### What the extra points caught

The following counts require the minimum repair to **exceed 0.10 on both readouts** for the same list. Each readout can choose its own fit. The tolerance was chosen for descriptive use.

| Readings allowed | Lists that fail, of 192 |
|---|---:|
| H and L pairs only | 0 by construction |
| Add K− | 14 |
| Add K+ | 14 |
| Either five-row test, checked after seeing both | 19 |
| All six | **24**, across 12 groups |

The two five-row sets overlap on nine lists. The five extra cases are **44, 72, 82, 135 and 150**. Looking at the union of two five-row tests already requires measuring both signs. It is a diagnostic comparison, not a cheaper policy.

The six-row count is sensitive to tolerance. It is 56 at 0.05 and 5 at 0.20. Seven of the 24 at 0.10 come from one word group. **Case 183** is the most extreme joint discrepancy. It requires 0.30728 on ordinary scores and 0.27180 on fixed scores. Neither matched comparison changes which candidate wins.

Among the 96 matched comparisons in the 24 lists, only two reverse the ordinary B/D preference. One is case 68. The other, case 170, ends at +0.00475 on one side, very close to a tie. Neither requires all six readings to fail. The five additional cases have **zero** preference changes.

## Test 2. Can one projected input and one turn explain each response?

Suppose both questions use the same scalar projection of the head’s message, followed by separate functions. Each function can have one peak or one valley, including monotone cases. Within a list, positive rescaling and translation reduce the possible input orders to the orders of

$$
-1,\quad 1,\quad -t,\quad t,\quad \delta-t,\quad \delta+t .
$$

Only the L points slide. The ordering can change only when one crosses an H or K point. Enumerate the open intervals between crossings, including both tails. A tie adds equality constraints, so it cannot give a lower repair cost than both neighboring orders.

For any fixed order, an interior dip between two higher observations forces at least half its depth in uniform error to fit a single peak. The largest such bound is sufficient. Take the smaller of the running maximum from the left and the running maximum from the right, then lower this envelope by half the largest dip. Negate scores to test a valley. Minimize over orientations per question and over the common order.

**16 lists** need more than 0.10 on each scale. Eight also fail the fixed-gain explanation. These are two restrictions on the same measurements.

### A counterexample to counting features

Set $t=1/2$ and compute one scalar $q=x+2b$. Let the two responses be $q^2$ and $q^3-q/2$. Both tests fail above 0.10 even though the construction uses one scalar. The second response rises, falls and rises on the four ordered H-background inputs. The two nonlinear parts also fail to share a constant gain after an affine fit.

The restriction matters in the measured data too. On every list and scale, each question increases in the order H−, K−, K+, H+ and also from L− to L+. Placing the L pair after H+ gives two increasing pieces separated by at most one drop. Allowing two turns suffices to fit every observed table. The diagnostic cannot identify a unique circuit or a latent dimension.

## If only two extra scores are affordable

Measuring both K signs on both questions costs four extra scalar observations per readout. Here are two ways to measure two scores and predict the other two.

1. **Both signs on one question.** Pick the question with larger $|R|$. Predict the other’s K residuals using the ratio of its $R$ to the observed question’s $R$. This is the fixed-gain prediction. It is undefined if both components vanish.
2. **One sign on each question.** Estimate $k$ by $(th+l)/2$. Given K−, predict K+ by adding twice that estimate. Reversing the measured sign gives the same absolute error.

| Mean absolute error on the two missing scores | Ordinary | Fixed |
|---|---:|---:|
| Both signs on one question | .22051 | .18427 |
| One sign on each question | .12210 | .08940 |

The second rule does better in 13 of 16 groups on ordinary scores, but 159 of its 384 missing-score errors exceed 0.10. The two policies leave different entries unmeasured. This comparison uses the same outcomes that suggested the rules. It does not validate replacement of measured endpoints.

[All 2,304 swap rows](../data/attention/swaps.csv) · [Exact checks and prediction errors](../replay/matched.py) · [Reproduction guide](replay.md)
