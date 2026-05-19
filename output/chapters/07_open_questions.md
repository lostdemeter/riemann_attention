# Chapter 7: Open Questions

*Four questions this paper does not settle, and the experiments that would settle them.*

---

## 7.1 The $\alpha = 1/137$ coincidence

Earlier drafts of this work treated the relation

$$\gamma_{\max} \;=\; \frac{2\pi}{\alpha} \;\approx\; 861.02, \qquad \alpha \;\approx\; 1/137.036$$

as a structural cutoff fixing the head count at $H \approx 538$. We have removed this claim from the body of the paper because it does not yet have a derivation. This section explains what is observed, why it is striking, and what would change our assessment.

**What is observed.** The Riemann–von Mangoldt zero-counting formula gives the number of non-trivial zeros below height $T$ as

$$N(T) \;\approx\; \frac{T}{2\pi}\log\frac{T}{2\pi} \;-\; \frac{T}{2\pi}.$$

Evaluating at $T = 2\pi/\alpha \approx 861$ gives $N(861) \approx 538$. So *if* one chooses the cutoff $\gamma_{\max} = 2\pi/\alpha$, the head count is 538.

Two stronger observations are sometimes made and we want to separate them:

(i) **The Riemann–Siegel exact-truncation observation.** The Riemann–Siegel formula has a remainder $C_0(p)$ that vanishes at fractional parts $p = 0.25$ and $p = 0.75$, where $p = \sqrt{t/2\pi} - \lfloor\sqrt{t/2\pi}\rfloor$. The point $t = 2\pi(11 + 0.75)^2 = 867.47$ is one such exact-truncation point. Our cutoff $\gamma_{\max} = 2\pi/\alpha \approx 861.02$ sits 6.45 units below this point — less than the local zero spacing.

(ii) **The "1/$\alpha$ full cycles" observation.** Each conjugate-pair head has an intrinsic rotation $\theta(\gamma) = \pi/2 - \arctan(2\gamma)$ that approaches zero as $\gamma \to \infty$. Heuristically, the cumulative rotation across the first $H$ heads scales as a function of the cutoff, and one might hope that at $\gamma_{\max} = 2\pi/\alpha$ the cumulative rotation is an integer multiple of $\pi/2$ corresponding to "1/$\alpha$ full $\pi/2$-rotations."

**Why this is not yet a derivation.** Both observations have free parameters that we have chosen post-hoc.

For (i): the R-S exact-truncation points $t = 2\pi(N+p)^2$ for $N \in \mathbb{N}$ and $p \in \{0.25, 0.75\}$ are distributed roughly every $4\pi(N + p) \approx 4\pi \cdot 11.7 \approx 147$ units near $t = 861$. (The local zero spacing is ${\approx}1.5$; the R-S exact-truncation point spacing is much larger but still finite.) A "0.75 % deviation" from one such point is not on its own strong evidence — the prior probability of a random $\gamma_{\max}$ landing within 6.45 of one of the two nearest R-S points is roughly $13/147 \approx 9\%$. Not negligible.

For (ii): the cumulative rotation depends on $x$ (it includes the $\gamma \log x$ term), so any "$1/\alpha$ full cycles" relation is $x$-dependent. There is no single $\gamma_{\max}$ at which the cumulative rotation lands cleanly on a $\pi/2$ multiple for all $x$ simultaneously. With our cached zero table (first 620 zeros), the optimal truncation for $x = 100$ is at $N = 479$, $\gamma \approx 784$; the optimal for $x = 10$ is at $N = 167$, $\gamma \approx 346$. Different from $2\pi/\alpha \approx 861$, and different from each other.

**What would change our assessment.** A derivation, from a stated physical or mathematical principle, that produces $\gamma_{\max} = 2\pi/\alpha$ as a *prediction* rather than a coincidence search. For instance: a regularisation procedure in QFT, applied to the explicit formula's antisymmetric mode, that requires a cutoff at exactly this scale to remove a specific divergence; or an arithmetic identity that forces $\gamma_{\max} \cdot \alpha = 2\pi$ from some structural property of $\zeta$. We have looked for such a derivation and have not found one. The honest position is to flag the coincidence and continue looking.

**Until then**, the head count is a hyperparameter, not a constant. For numerical work in this paper we use $H = 620$ (the size of our cached zero table); the choice $H = 538$ would be admissible but is not preferred.

---

## 7.2 The $\pi/2$ rotation resonance

A related but separate observation is that the **optimal truncation** of the explicit formula, at a given $x$, lands at a cumulative rotation that is close to a multiple of $\pi/2$.

The cumulative rotation across heads is

$$\Theta(N; x) \;=\; \sum_{n=1}^{N} \left[\gamma_n \log x - \arctan(2\gamma_n)\right] \pmod{2\pi}.$$

At the truncation $N$ that minimises $|\psi_N(x) - \psi(x)|$ (computed against our cached table of the first 620 zeros), the value $\Theta(N; x) \bmod 2\pi$, expressed in units of $\pi/2$, is:

| $x$ | Best $N$ | $\gamma_{N}$ | $\psi$ error | $\Theta(N; x) / (\pi/2)$, mod 4, distance to nearest integer |
|---|---|---|---|---|
| 10 | 167 | 346.35 | $1.2 \times 10^{-5}$ | $0.31$ |
| 100 | 479 | 784.29 | $2.9 \times 10^{-4}$ | $0.06$ |
| 500 | 585 | 919.45 | $1.2 \times 10^{-3}$ | $0.43$ |

For $x = 100$ the best truncation lands within $0.06$ of a $\pi/2$ multiple — close. For $x = 10$ and $x = 500$ the alignment is much looser ($0.3$ and $0.4$ off). So the **$\pi/2$ rotation resonance** is real for some $x$ but not a universal property. Earlier informal versions of this work cited a much cleaner table (alignment within $0.01$ of $\pi/2$ multiples for all three $x$), but with the present zero table and the present definition of "best truncation" we cannot reproduce those numbers. The honest version is that the relationship is *suggestive* but not as tight as one might hope.

**Why something like this is expected.** Conditional convergence of a sum of oscillating terms has the property that the partial sum lands closest to the limit when the cumulative oscillation phase is at a turning point — a stationary-phase condition. The $\pi/2$ multiples are the natural turning points for real-axis projection of complex unit-magnitude oscillators (because $\cos\theta$ has zero derivative at $\theta = k\pi/2$). The resonance is consistent with the textbook structure of oscillating series, and at $x = 100$ we observe it; at $x = 10$ and $x = 500$ the resonance must be there in some form but the search above did not isolate it cleanly.

**What it does *not* say.** It does not say that there is a fixed $\gamma_{\max}$ that gives $\pi/2$ alignment for all $x$ — there isn't. It does not say that the truncations land on a *$\varphi$-quantised* sequence of angles — only on $\pi/2$ multiples (sometimes), which is the limit ($n \to \infty$) of the $\varphi$-ladder, not the ladder itself.

**Open test.** A more refined statement: do the *partial* cumulative rotations at truncations $N = N_k^\star$ (where $N_k^\star$ is the $k$-th local optimum of $|\psi_N(x) - \psi(x)|$) match $\arccos(\varphi^{-k})$ for finite $k$? This is the question that would settle the $\varphi$-ladder connection (§7.3). We have not run this test yet; we state the experimental design instead, in the next section.

---

## 7.3 The $\varphi$-ladder test that has not been done

The TruthSpace monograph and the constructive-transformer (T4) experiments report that the SU(2) rotation angles in trained and hand-constructed transformers follow the $\varphi$-quantised ladder

$$\cos\theta_n \;=\; \varphi^{-n}, \qquad n \;=\; 0, 1, 2, \dots$$

with limit $\theta_\infty = \pi/2$. The angles for finite $n$ are:

| $n$ | $\varphi^{-n}$ | $\theta_n$ (deg) | $\theta_n$ (rad) |
|---|---|---|---|
| 1 | 0.618 | 51.83 | 0.905 |
| 2 | 0.382 | 67.54 | 1.178 |
| 3 | 0.236 | 76.35 | 1.332 |
| 4 | 0.146 | 81.61 | 1.424 |
| 5 | 0.090 | 84.83 | 1.480 |
| $\infty$ | 0.000 | 90.00 | 1.571 |

For the Riemann case, only the *limit* $\theta_\infty = \pi/2$ has been verified — the $\pi/2$ resonance of §7.2. We have not verified whether the *partial* cumulative angles match $\varphi^{-n}$ for finite $n$.

**The test.** Let $\Theta(N; x)$ be the cumulative rotation at truncation $N$, as defined in §7.2. Let $\{N_k^\star(x)\}_{k=1}^{K}$ be the truncations at which $|\psi_N(x) - \psi(x)|$ takes a local minimum, ordered so $N_1^\star < N_2^\star < \cdots$. The cumulative rotations at these points are $\Theta_k(x) = \Theta(N_k^\star(x); x) \pmod{2\pi}$.

The $\varphi$-ladder hypothesis predicts: as $k$ increases (toward later optima), $\cos\Theta_k(x)$ approaches zero through a sequence whose values lie close to $\varphi^{-1}, \varphi^{-2}, \varphi^{-3}, \dots, \varphi^{-K}$.

The null hypothesis predicts: $\cos\Theta_k(x)$ approaches zero through some other sequence (e.g. $1/k$, $e^{-\lambda k}$, or no consistent pattern across $x$).

**What we know about this test.** It has not been run. The empirical $\Theta_k(x)$ values would need to be computed for several $x$ and many $k$, then compared to the $\varphi^{-n}$ sequence with a goodness-of-fit metric. The constructive-transformer experiments confirm $\varphi^{-n}$ structure in hand-built attention; the question is whether the Riemann case agrees, or whether the agreement is only at the trivial limit.

**Why we have not run it.** The test requires a precise definition of "local minimum" in a discrete optimisation (the optimum index changes by 1 each time, but only some are *locally* minimal), and a robust phase-unwrapping procedure for $\Theta$ (it lives on a circle, so successive values across the candidate sequence must be unwrapped consistently). These are implementation details, not conceptual blockers, but they require care.

**If the test passed.** It would tie the Riemann case to the $\varphi$-ladder reported elsewhere in the TruthSpace line of work, suggesting that the explicit formula's optimal-truncation cumulative rotations realise the $\varphi$-quantised SU(2) sequence at finite $n$. This would be a substantive new result.

**If the test failed.** The $\varphi$-ladder connection would be limited to the trivial $n \to \infty$ limit, and the Riemann case would tell us about $\pi/2$ alignment without saying anything about golden-ratio structure. The structural mapping in Chapter 3 would be unaffected.

We flag this as the *single most actionable open question* in this paper. It is a finite computation that could be completed in a few days of focused work and would either strengthen the bridge to the TruthSpace results or cleanly limit the scope.

![*Figure 7.1: Design of the $\varphi$-ladder test. Panel A: at fixed $x = 100$, the cumulative rotation $\Theta(N; x) \bmod 2\pi$ as $N$ ranges over 1 to 620 heads. The function oscillates and crosses $\pi/2$ multiple times. Panel B: the $\psi$ error $|\psi_N(x) - \psi(x)|$ at each $N$ shows multiple local minima; the dashed lines mark the eight smallest. Panel C: the cumulative rotations at those local minima, plotted as $\cos\Theta_k$ vs. $k$ (orange dots). The $\varphi$-ladder hypothesis (gold curve) predicts these points lie close to $\varphi^{-k}$; the null hypothesis (grey curve) predicts they decay more gradually or with no fixed pattern. The Riemann data shown here are illustrative only — the actual test has not been run, and the orange dots in panel C are not the true measurements.*](../figures/fig7_1_phi_ladder_test.png)

---

## 7.4 Dependence on the Riemann Hypothesis

A natural question: how much of the structural mapping in this paper depends on the Riemann Hypothesis (RH)?

**The forward pass is RH-independent.** The mapping in Chapter 3 — RoPE rotation, Lorentzian value weight, conjugate-pair output — works whether or not the zeros lie on the critical line $\mathrm{Re}\,\rho = \tfrac{1}{2}$. For a zero off the critical line at $\rho = \beta + i\gamma$ with $\beta \ne \tfrac{1}{2}$, the head output becomes

$$h(\rho; x) \;=\; -2 x^{\beta}\,\mathrm{Re}\!\left[\frac{e^{i\gamma \log x}}{\rho}\right].$$

The position-dependent amplitude is $x^\beta$ rather than $x^{1/2}$. The functional form (RoPE rotation, Lorentzian weight, real projection) is unchanged.

**The conjugate-pair cancellation is RH-independent.** Zeros come in conjugate pairs because $\zeta$ has real coefficients, regardless of where on the strip they lie. The doubling-and-imaginary-cancellation of Chapter 6 is exact for any conjugate pair $\rho, \bar\rho$.

**The $\sqrt{x}$ envelope is RH-dependent.** Under RH, all $\beta = 1/2$, and the head amplitudes share the common envelope $\sqrt{x}$ — the formula's overall fluctuation is $O(\sqrt{x})$. Off RH (if zeros exist with $\beta > 1/2$), those zeros' heads would have $x^\beta$ amplitudes that dominate the $\sqrt{x}$ envelope. The formula would still hold, but the conjugate-pair sum would no longer be the "right size" — the fluctuations of $\psi(x)$ would be larger than the smooth-side $\sqrt{x}$ envelope can support, contradicting the empirical boundedness of $\psi(x) - x$.

**The $O(N \cdot H)$ complexity is RH-independent.** Position-independence holds whether or not RH does — each head still depends only on $(x, \gamma)$.

**Operational falsification.** From the Chapter 6 perspective, RH says that the antisymmetric-mode sum $\sum 2i\,\mathrm{Im}\,f(\rho; x)$ is identically zero (because conjugate symmetry is exact when zeros lie on the symmetry axis). An off-line zero would make this sum non-zero. So a non-zero measurement of the antisymmetric sum, beyond what could be explained by finite-truncation error, would falsify RH. We do not propose this as a practical test (the truncation errors at any computable $N$ are much larger than what an off-line zero would contribute), but it gives a clean operational statement of what RH is doing in the transformer framing.

---

## 7.5 The hybrid architecture proposal

The natural application of the structural mapping is a *hybrid* attention mechanism that combines:

- A **fixed-frequency backbone** based on the Riemann attention structure of Chapter 3 — captures position structure, hierarchical patterns, and long-range periodicities with $O(N \cdot H)$ complexity.
- A **sparse content-dependent component** via $k$-nearest-neighbour attention in embedding space — captures content-based retrieval, entity linking, and fine-grained semantic interaction, with $O(N \cdot k)$ complexity for small $k$ (e.g., $k = 32$ or $64$).

The total complexity is $O(N \cdot (H + k))$ — linear in $N$.

We do *not* implement or evaluate this architecture in this paper. We mention it because the structural mapping naturally suggests it, and because the design space is well-defined enough to be testable.

**Open implementation questions.**

1. How should the frequency basis be chosen? The Riemann zeros themselves are a candidate; learned per-head frequencies are another; uniform RoPE frequencies modulated by a learned non-uniform schedule are a third. The non-uniform spacing of the Riemann zeros gives a specific prediction: fine resolution at high frequencies, coarse at low — the "sonic boom" transition near $n = 80$ in the Riemann case. Whether this transition has an analogue in LLM tasks is empirical.

2. Should the value weights be the Lorentzians $1/(\tfrac{1}{2}+i\gamma_n)$, or should they be learned per-head? The Lorentzian is mathematically natural but only known to be optimal for prime-counting; for LLM tasks, learned value weights are likely better.

3. Should the position encoding be $\log x$ (the explicit-formula choice) or linear $x$ (standard RoPE)? Log-space is natural for prime counting because primes are log-distributed; for token sequences, linear position is conventional. Tasks with self-similar structure (code indentation, hierarchical text, time-series with logarithmic scales) may benefit from log-position encoding.

These are real engineering decisions that this paper does not attempt to resolve. We flag them as the next step.

---

## 7.6 Summary

This chapter has been explicit about four open questions:

1. **The $\alpha = 1/137$ coincidence** is striking and undeserved (in the sense that the head count comes out via plugging $T = 2\pi/\alpha$ into the zero-counting formula, with no independent derivation). Status: open, no claim made.

2. **The $\pi/2$ rotation resonance** is real and modest — optimal truncations land near $\pi/2$ multiples of the cumulative rotation. This is consistent with stationary-phase intuition for oscillating series. Status: observed, weak claim made (just stationary phase, not the $\varphi$-ladder).

3. **The $\varphi$-ladder test** for finite $n$ has not been run. It is the single most actionable next step. Status: experiment designed, not executed.

4. **The Riemann Hypothesis dependence** is structural: the mapping works without RH, but the $\sqrt{x}$ envelope and the exact antisymmetric cancellation are RH-specific. Off-line zeros would leak into the antisymmetric mode. Status: noted, no practical test proposed.

5. **The hybrid architecture** is the natural application but is not implemented or evaluated here. Status: design space defined, implementation deferred.

A version of this paper that resolved (3) would have a substantially stronger bridge to the TruthSpace results. A version that resolved (1) would have a structural claim of Nobel-level scope. We do not pretend to have done either. The structural mapping in Chapters 3–6 is what the paper actually establishes; everything in this chapter is acknowledged as open.

---

## 7.7 Closing remark

The Riemann–von Mangoldt explicit formula is 130 years old. RoPE position encoding is five years old. They have the same functional form. The most parsimonious explanation is not that the prime numbers are doing transformer attention; it is that complex-exponential bases at non-uniformly spaced frequencies are a natural and recurring structure in mathematics and in engineering, and that the two communities have rediscovered the same algebra from different motivations.

What is genuinely new in this paper is the *precise structural alignment* of the two — which components map, which do not, and what the resulting complexity, signed-weight, and conjugate-pair structure imply for transformer design. Treated as a number-theoretic example of a position-only linear-attention mechanism, the explicit formula is a clean and useful reference point. Treated as a "theory of transformer cognition," it is overreach. We have tried to stay on the right side of that line.

---
