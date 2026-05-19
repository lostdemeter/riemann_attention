# Chapter 5: Signed Weights, No Softmax

*Why softmax positivity is structurally incompatible with the explicit formula.*

---

## 5.1 The sign distribution of head contributions

For each conjugate-pair head $n$ at position $x$, the contribution to $\psi(x)$ is

$$h_n(x) \;=\; -\frac{2\sqrt{x}}{|\tfrac{1}{2}+i\gamma_n|}\,\cos\!\left(\gamma_n \log x - \arctan(2\gamma_n)\right).$$

The amplitude is positive; the sign of $h_n(x)$ is determined by the cosine of the phase. As $\gamma_n$ ranges over the Riemann zeros and $x$ is held fixed, the phase $\gamma_n \log x - \arctan(2\gamma_n)$ is essentially equidistributed modulo $2\pi$ (Weyl's equidistribution theorem applies because $\log x$ is fixed and $\gamma_n$ grows without bound), so the cosine is positive about half the time and negative about half the time.

Measuring this empirically at $x = 100$ over the first 500 heads:

| Sign | Count | Fraction |
|---|---|---|
| $h_n(x) > 0$ | 245 | 49.0% |
| $h_n(x) < 0$ | 255 | 51.0% |
| Mean of $h_n(x)$ | $-0.008$ | (sum / 500) |
| Mean of $|h_n(x)|$ | $0.046$ | (per-head scale) |

The signs are within a couple of percent of evenly split. The mean is close to zero, an order of magnitude smaller than the mean absolute value. **The head contributions are not weights in the probabilistic sense; they are signed amplitudes that cancel by destructive interference.**

![*Figure 5.1: Sign distribution of head contributions at $x = 100$, first 500 conjugate-pair heads. Panel A: histogram of $h_n(x)$ values — symmetric around zero, with a fat tail at small $|h_n|$ (heads with $\gamma_n \gg 1$) and a narrower tail at the larger values from low-index heads. Panel B: running sum $\sum_{n=1}^{N} h_n(x)$ as $N$ increases. The partial sum oscillates with progressively smaller amplitude as cancellation kicks in; this is destructive interference visible in the time series.*](../figures/fig5_1_sign_distribution.png)

---

## 5.2 Why softmax positivity destroys convergence

A "softmax-style" reformulation of the head sum would replace each signed weight $w_n = -2\sqrt{x}\,\mathrm{Re}[(1/(\tfrac{1}{2}+i\gamma_n)] / \mathrm{(normalisation)}$ with a non-negative probability $p_n \ge 0$ such that $\sum_n p_n = 1$. Concretely, one might try

$$\psi_{\text{softmax}}(x) \;\stackrel{?}{=}\; x \;+\; A \sum_{n=1}^{H} p_n(x) \cdot |h_n(x)| \;-\; \log(2\pi)$$

where $p_n(x) = \mathrm{softmax}_n(s_n(x))$ for some position-dependent scores $s_n(x)$, and $A$ is a scalar normalising constant chosen by least-squares fit.

The problem: every term $p_n \cdot |h_n|$ is positive. The sum $\sum_n p_n \cdot |h_n|$ is a positive quantity. But $\psi(x) - x + \log(2\pi)$ is a *signed* quantity that oscillates around zero as $x$ increases through prime powers — it can be positive or negative. No positive-weight linear combination of the (positive) magnitudes $|h_n|$ can reproduce a signed function.

We measured this directly. Take 620 heads (the full cached zero table) and evaluate $\psi(x) - \mathrm{smooth}(x)$ on half-integer positions $x \in \{10.5, 11.5, \dots, 200.5\}$. (Half-integers avoid the prime-power discontinuities of $\psi$, where the explicit formula gives the midpoint of the jump rather than the left or right limit.) Fit the best scalar $A$ for the softmax-positive variant via least squares.

| Method | Max $|\mathrm{err}|$ on $x \in [10.5, 200.5]$ | Mean $|\mathrm{err}|$ |
|---|---|---|
| Signed weights (true explicit formula) | $5.7 \times 10^{-1}$ | $1.3 \times 10^{-1}$ |
| Softmax-positive weights (uniform $p_n = 1/H$, best $A$) | $8.2 \times 10^{0}$ | $1.7 \times 10^{0}$ |
| Softmax ratio / signed ratio | $14\times$ worse | $13\times$ worse |

The softmax-positive variant is about **an order of magnitude worse** on every metric we measured. The signed prediction tracks the oscillating target visually; the softmax-positive prediction is a smooth positive function near zero with no relationship to the target's oscillation. The factor would grow without bound on a wider $x$-range — softmax-positive cannot represent oscillation no matter how large $A$ is, because the underlying basis $|h_n|$ is non-negative.

This experiment is reproduced exactly by `output/code/02_softmax_vs_signed_demo/softmax_vs_signed.py`.

![*Figure 5.2: Signed vs softmax-positive weights. Panel A: prediction of $\psi(x) - \mathrm{smooth}(x)$ on half-integer $x \in \{10.5, \dots, 200.5\}$ using the signed explicit-formula sum (gold dashed) tracks the target (black). Panel B: same prediction using softmax-positive weights with the best-fit normalising constant; the softmax curve is a smooth positive function with no relationship to the target's oscillation. Panel C: absolute error histogram. Signed errs by ${\sim}0.1$; softmax-positive errs by ${\sim}1.7$. The gap is ${\sim}13\times$ on this range and grows without bound as the range widens.*](../figures/fig5_2_softmax_vs_signed.png)

---

## 5.3 The structural reason

The deeper reason softmax fails here, and signed weights succeed, is the *kind* of function being represented.

Standard attention treats $\text{out}_i = \sum_j A_{ij} v_j$ as a *convex combination* of value vectors. Softmax enforces this: $A_{ij} \ge 0$, $\sum_j A_{ij} = 1$. The output is in the convex hull of the values. This makes sense when the values are token embeddings in a learned vector space — taking convex combinations preserves "semantic plausibility."

Riemann attention's "values" are signed complex numbers $e^{i\gamma_n \log x}/(\tfrac{1}{2}+i\gamma_n)$ in a fixed analytic basis. Their convex hull is a bounded region of the complex plane. The target $\psi(x) - x + \log(2\pi)$ at large $x$ is *not* bounded by any convex combination of the individual value magnitudes — it can be larger (in absolute value) than any single one, because the heads constructively reinforce in some directions and destructively cancel in others.

In short: standard attention is a *signal-mixing* operation; Riemann attention is an *interference* operation. They have different algebraic structures.

The standard transformer's softmax is well-suited to signal-mixing tasks where positive interpolation is appropriate. It is structurally incompatible with interference tasks, where cancellation between positive and negative components is essential.

---

## 5.4 What this implies for LLM architecture

The conventional wisdom is that softmax-positive attention is essential and that removing it causes training instability. This is empirically grounded — removing softmax does cause practical training problems in standard transformers. But the *reason* it causes problems is rarely articulated.

Two hypotheses for why softmax helps in practice:

**(H1) Sparsity.** Softmax produces sparse attention patterns — most $A_{ij}$ are near zero, with attention concentrated on a few positions. This sparsity may be important for interpretable, content-based retrieval.

**(H2) Gradient stabilisation.** Softmax bounds attention weights into $[0, 1]$, which prevents the gradient through the attention matrix from exploding during training. Signed unbounded weights might cause training divergence.

Neither hypothesis is settled. The Riemann case gives an interesting data point: a problem where signed weights are *necessary* (softmax cannot work) and the resulting weights are *not* sparse (about half are positive, half are negative). If similar problems exist in language modelling — and many natural language phenomena involve cancellation (negation, contrastive structure, parallelism) — then signed attention may be both representationally richer and a useful inductive bias.

The actionable experiment for LLM design: train a small language model with **signed gain attention** — replace the softmax with learned signed per-head gains that can be negative, and apply careful normalisation (e.g., bound the $L_1$ norm of weights rather than enforcing positivity). Compare against a softmax baseline on tasks with strong contrastive structure (negation detection, antonym selection, contradiction detection).

This experiment does not require believing the Riemann interpretation. It is a falsifiable architectural question that the Riemann case motivates.

---

## 5.5 The "all positive" experiment in detail

To be concrete about what "softmax incompatible" means, here is the experimental setup of `softmax_vs_signed.py`:

```python
# Target: psi(x) - smooth(x) on half-integer x in {10.5, ..., 200.5}.
# 620 heads = first 620 non-trivial zero pairs (cached zero table).

# Signed: take the actual head contributions h_n(x), sum them.
# Softmax-positive: take |h_n(x)|, weight by uniform p_n = 1/H,
# multiply by best-fit scalar A.

A_star = optimize.minimize_scalar(
    lambda A: ((psi_target - A * abs_h.mean(axis=1))**2).sum()
).x

# Errors:
err_signed  = np.abs(psi_target - signed_pred)     # max ~5.7e-1, mean ~1.3e-1
err_softmax = np.abs(psi_target - softmax_pred)    # max ~8.2e+0, mean ~1.7e+0
```

The signed prediction tracks the target with max error ${\sim}10^{-1}$ across the full range (the remaining error is the finite-truncation tail from $H = 620$, which decays as $1/\gamma_H$). The softmax-positive prediction is a smooth slowly-varying function with no relationship to the target's structure. The qualitative difference is visible in Figure 5.2 panel B.

The concern that a *learned* score function might do better is illuminating. With $s_n$ optimised end-to-end (via gradient descent on $A$ and $s_n$ jointly), the prediction is

$$\hat\psi(x) \;=\; A \sum_n \mathrm{softmax}(s_n) \cdot |h_n(x)| \;=\; A \sum_n p_n |h_n(x)|.$$

The weights $p_n$ are fixed (do not depend on $x$); the only $x$-dependence is in $|h_n(x)|$. The fitted function is therefore a fixed *positive* linear combination of the positive basis functions $\{|h_n(x)|\}$, with no signed cancellation. The achievable error is bounded below by the amplitude of the target oscillation. With *content-dependent* softmax weights $p_n(x)$ — true attention with a query-key dot product — one could in principle approximate the oscillation; but at that point the architecture is no longer position-only, and the $O(N \cdot H)$ complexity benefit (Chapter 4) is lost. The failure of position-only softmax is a representational impossibility, not a fitting problem.

---

## 5.6 Summary

The empirical observations of this chapter:

1. **Head contributions are signed**, roughly evenly split between positive and negative, with mean $\approx 0$ and bounded amplitude.
2. **Destructive interference is essential** — replacing signed weights with softmax-positive weights makes the prediction an order of magnitude worse, and the gap would grow without bound on a wider $x$-range because softmax-positive cannot represent oscillation at all.
3. **The failure is representational, not optimisation** — no choice of softmax scores can recover the oscillatory target.
4. **The lesson is testable in LLMs** — train a model with signed gain attention and compare against softmax on tasks with strong contrastive structure.

The deeper implication, which we develop in Chapter 6, is that conjugate-pair grouping *is what makes the destructive interference work cleanly* — it pairs each $\gamma_n$ with its negative to ensure the imaginary components cancel exactly, leaving only the real (signed) interference.

---
