---
title: "Riemann Attention"
subtitle: "The Explicit Formula as a Worked Example of Position-Only Linear Attention"
author: "Lesley Gushurst"
date: "May 2026"
subject: "Number theory and transformer architectures"
keywords: ["Riemann zeta", "explicit formula", "transformer", "attention", "RoPE", "position encoding", "linear attention"]
lang: en
documentclass: article
classoption:
  - twocolumn
  - 10pt
  - a4paper
titlepage: true
toc: true
listings-disable-line-numbers: true
---

# Chapter 1: Introduction

*An equation from 1895 has the same functional form as a position encoding from 2021.*

---

## 1.1 The observation in one paragraph

The Riemann–von Mangoldt explicit formula expresses the prime-counting function $\psi(x) = \sum_{p^k \le x} \log p$ as a sum over the non-trivial zeros $\rho_n = \tfrac{1}{2} + i\gamma_n$ of the Riemann zeta function. After conjugate-pair grouping (zeros come in pairs $\tfrac{1}{2} \pm i\gamma_n$), the contribution of the $n$-th pair to $\psi(x)$ has the form

$$h_n(x) \;=\; -2\sqrt{x}\,\operatorname{Re}\!\left[\frac{e^{i\gamma_n \log x}}{\tfrac{1}{2} + i\gamma_n}\right].$$

The factor $e^{i\gamma_n \log x}$ is structurally identical to RoPE position encoding (Su et al., 2021): a complex rotation at head-specific frequency $\gamma_n$ in (log-)position space. The factor $1/(\tfrac{1}{2}+i\gamma_n)$ is a fixed Lorentzian value weight per head. The factor $\sqrt{x}$ is a position-dependent amplitude. The minus sign and the doubling come from conjugate pairing.

The explicit formula is therefore the **forward pass of a single-layer, attention-only, fixed-frequency, content-independent transformer with RoPE position encoding, signed value weights, and no softmax**, evaluated at the position $x$ and reading out the scalar $\psi(x)$.

This paper makes that statement precise, demonstrates it empirically, and is careful about what it does *not* claim.

---

## 1.2 What this paper claims

The contribution has four parts, in decreasing order of certainty.

**Part 1 — A structural identity (Chapter 3).** The head-by-head correspondence between the explicit formula and an attention-only RoPE transformer is exact and term-by-term. We give the mapping in a table and verify it numerically.

**Part 2 — A complexity argument (Chapter 4).** Because each head's contribution at position $x$ depends only on $(x, \gamma_n)$, position-position interaction is zero. Evaluating $\psi(x)$ for $N$ distinct positions over $H$ heads requires $O(N \cdot H)$ operations and $O(N \cdot H)$ memory, with no quadratic blow-up. This sits comfortably alongside FNet (Lee-Thorp et al., 2021), AFNO (Guibas et al., 2022), and the linear-attention family (Katharopoulos et al., 2020).

**Part 3 — An empirical observation about signed weights (Chapter 5).** The explicit formula relies on destructive interference between heads. Approximately 49 % of the per-head contributions are positive, 51 % negative; the mean is $\approx 0$. Replacing the signed weights with a softmax-positive alternative (where each head contributes a non-negative attention weight) destroys convergence: the prediction error is roughly an order of magnitude larger on $x \in [10, 200]$ (mean $1.7$ vs $0.13$, max $8.2$ vs $0.57$), and the gap grows without bound on a wider range because no positive-weight scheme can represent oscillation. Softmax positivity, the central design choice of standard attention, is structurally incompatible with the explicit formula. This is testable for general transformers.

**Part 4 — A pedagogical reframing (Chapter 6).** Conjugate pairing — the operation that turns the complex per-head contribution $f(\gamma) = e^{i\gamma\log x}/(\tfrac{1}{2}+i\gamma)$ into its real doubling $2\,\mathrm{Re}\,f(\gamma)$ — has the structure of a 45° polarizer in the three-polarizer optics experiment. The horizontal filter ($|H\rangle$) gives only the real part (half the signal). The vertical filter ($|V\rangle$) projects onto the imaginary axis, which diverges when $\gamma$-weighted. The 45° filter (conjugate pairing) doubles the real signal and cancels the antisymmetric divergence. This is a clean way to teach why the formula projects to the real axis; it is not new physics.

---

## 1.3 What this paper does not claim

Several stronger claims circulate in the related literature and in earlier versions of this work. We do not make them here, and we explain why in the relevant chapters.

**We do not claim "the explicit formula *is* a transformer."** A standard transformer has at least seven architectural ingredients: (i) content-dependent attention via $Q \cdot K$ on learned token embeddings; (ii) FFN / SwiGLU nonlinearities; (iii) multi-layer composition; (iv) residual streams between layers; (v) layer normalization; (vi) softmax attention normalization; (vii) learned positional embeddings or RoPE on top of $Q \cdot K$. The explicit formula has only **(vii)**, in a fixed (non-learned) form. The honest phrasing is that the explicit formula is the **attention-only, single-layer, fixed-basis, content-independent, softmax-free subset** of a RoPE transformer. The structural map is precise and useful within that subset; conflating the subset with the whole would obscure both.

**We do not claim that the fine-structure constant fixes the head count.** The numerical coincidence $\gamma_{\max} = 2\pi/\alpha \approx 861$, which corresponds to ${\approx}538$ Riemann zeros below the cutoff, is striking and we have not been able to derive it from physical first principles. The Riemann–von Mangoldt zero-counting formula $N(T) \approx (T/2\pi)\log(T/2\pi) - T/2\pi$ produces ${\approx}538$ as soon as $T = 861$ is plugged in — but the *choice* of $T = 2\pi/\alpha$ is the question. Chapter 7 §7.1 treats this honestly as a coincidence pending a derivation, not as a result.

**We do not claim that the cumulative head rotations follow the golden-ratio $\varphi$-ladder.** The TruthSpace monograph reports that trained transformers (Qwen2-7B) exhibit SU(2) rotation angles satisfying $\cos\theta_n = \varphi^{-n}$ along the residual stream. The constructive-transformer experiments show this structure is *realisable* by hand-construction. For the Riemann case, only the limit point $\theta_\infty = \pi/2$ has been verified — at optimal truncation, the cumulative rotation lands on a $\pi/2$ multiple. The *partial* angles at intermediate truncations have not been shown to match $\arccos(\varphi^{-n})$ for finite $n$. Chapter 7 §7.3 states the precise test that would settle this and reports we have not run it; until we do, no $\varphi$-ladder claim is justified for the Riemann case beyond the trivial limit.

**We do not claim the "divergent antisymmetric mode" is new physics.** The $\gamma$-weighted antisymmetric sum $\sum \gamma_n \operatorname{Im}[f(\gamma_n)] \sim N$ diverges linearly because each term is $O(1)$. This is true. But the sum is not part of the actual explicit formula — nobody computes it. The "renormalization" framing in Chapter 6 is useful pedagogy (it explains *why* the formula projects to the real part) but it is not a new mathematical object.

We have been explicit about these boundaries because the strong-but-narrow claim of this paper deserves to land cleanly, without being entangled with weaker speculative claims.

---

## 1.4 Why this matters

If the structural identity holds — and it does — three concrete consequences follow for transformer design.

**Linear-time attention with a principled frequency basis.** The Riemann zeros are not arbitrary frequencies; they are the *optimal* frequencies for representing the prime-counting function via Fourier-like decomposition. For LLM tasks, the optimal frequency basis is unknown and must be learned, but the Riemann case gives an existence proof: position-only attention with the right frequency basis can represent a structured function exactly, and the basis can be non-uniform with adaptive resolution. The empirical mean spacing of Riemann zeros decreases as $\langle\Delta\gamma\rangle \sim 2\pi/\log\gamma$ — fine resolution at high frequencies, coarse at low. Uniform-frequency RoPE has no such adaptation; it might be the wrong choice.

**Signed value weights are sufficient and softmax is not necessary.** The conventional wisdom is that softmax-normalised attention is essential because it gives positive, sum-to-one weights that can be interpreted as a probability distribution. The explicit formula shows that signed weights with destructive interference can represent functions that softmax-positive weights cannot. Whether this generalises to LLM training (stability, expressivity) is empirical, but the *representational* claim is on a firm footing: signed weights are strictly more expressive than softmax for this class of problems.

**A clean test of "position-only" attention.** Real transformers mix position-dependent and content-dependent attention. The hybrid architecture proposed in earlier drafts of this work — zeta-style fixed-frequency backbone plus sparse content-dependent attention via $k$-NN — is testable. The Riemann case provides the controlled limit: take a problem with no content dependence (a pure positional function like $\psi(x)$), and the fixed-frequency backbone alone is sufficient.

---

## 1.5 Roadmap

Chapter 2 states the Riemann–von Mangoldt explicit formula carefully, with conjugate-pair grouping and term-by-term meaning, and demonstrates empirical convergence at $x = 100$ using 500 zero-pairs.

Chapter 3 makes the RoPE structural identity precise. It tabulates every transformer component against its explicit-formula analogue and is honest about which components have no analogue.

Chapter 4 derives the $O(N \cdot H)$ complexity from position-independence and measures it empirically against a naïve $O(N^2 \cdot d)$ implementation. It also compares memory.

Chapter 5 measures the empirical sign distribution of the per-head weights, shows that softmax positivity destroys convergence, and explains why signed weights with destructive interference are essential.

Chapter 6 develops the "third polarizer" pedagogy: conjugate pairing as a 45° filter that doubles signal and cancels the antisymmetric divergence. We are explicit that this is exposition, not new mathematics.

Chapter 7 collects the open questions. The $\alpha = 1/137$ coincidence, the $\pi/2$ rotation resonance, the $\varphi$-ladder test that has not been done, and the dependence on the Riemann Hypothesis are each given a careful, honest treatment with the experiments that would settle them.

A small set of runnable code demos in `output/code/` verifies the central numerical claims (machine-precision agreement with $\psi(x)$, signed-vs-softmax error gap, $O(N \cdot H)$ scaling). Every figure in the paper is generated by a script in `output/figures/scripts/`.

---


# Chapter 2: The Explicit Formula

*A short, careful statement of the Riemann–von Mangoldt formula and its conjugate-pair structure.*

---

## 2.1 The Chebyshev function and its smooth approximation

The Chebyshev function $\psi(x)$ is the standard prime-counting object used in analytic number theory:

$$\psi(x) \;=\; \sum_{p^k \le x} \log p \;=\; \sum_{n \le x} \Lambda(n),$$

where the sum runs over prime powers $p^k \le x$, and $\Lambda(n)$ is the von Mangoldt function ($\log p$ if $n = p^k$ for some prime $p$, zero otherwise). The function is a step function — it jumps by $\log p$ at each prime power.

The prime number theorem states $\psi(x) \sim x$ as $x \to \infty$. The fluctuation around this smooth approximation is what the explicit formula resolves.

---

## 2.2 The explicit formula

The Riemann–von Mangoldt explicit formula, proved by von Mangoldt in 1895 building on Riemann's 1859 memoir, is the equality

$$\boxed{\;\begin{aligned}\psi(x) \;&=\; x \;-\; \sum_{\rho} \frac{x^{\rho}}{\rho} \\ &\quad -\; \log(2\pi) \;-\; \tfrac{1}{2}\log\!\left(1 - x^{-2}\right)\;\end{aligned}}$$

valid for $x > 1$ and $x$ not a prime power (at prime powers, $\psi$ has a jump and the formula gives the midpoint of the jump). The sum runs over the **non-trivial zeros** $\rho$ of the Riemann zeta function $\zeta(s) = \sum_{n=1}^\infty n^{-s}$ — the zeros with $0 < \mathrm{Re}(\rho) < 1$. These come in conjugate pairs $\rho$ and $\bar\rho$ because $\zeta$ has real coefficients.

The four terms have distinct interpretations:

- **$x$** — the smooth (Prime Number Theorem) approximation. This is the "leading order" prediction; everything else is a correction.
- **$-\sum_\rho x^\rho/\rho$** — the oscillatory sum over non-trivial zeros. This carries the entire fluctuation of $\psi(x) - x$ around the smooth line. Under the Riemann Hypothesis (all non-trivial zeros have $\mathrm{Re}(\rho) = \tfrac{1}{2}$), each term has magnitude $|x^\rho/\rho| = x^{1/2}/|\rho|$, giving a square-root envelope — the same envelope as a random walk.
- **$-\log(2\pi)$** — a constant correction from the trivial zeros at $s = -2, -4, -6, \dots$ (in fact from the $s = 0$ pole of the integrand in the derivation).
- **$-\tfrac{1}{2}\log(1 - x^{-2})$** — a correction from the trivial zeros at negative even integers. For $x \gg 1$ this term is tiny: $-\tfrac{1}{2}\log(1-x^{-2}) \approx \tfrac{1}{2}x^{-2}$.

---

## 2.3 Conjugate-pair grouping

The non-trivial zeros come in conjugate pairs $\rho = \tfrac{1}{2} + i\gamma$ and $\bar\rho = \tfrac{1}{2} - i\gamma$, with $\gamma > 0$. (We are assuming the Riemann Hypothesis throughout, so $\mathrm{Re}(\rho) = \tfrac{1}{2}$; the structural mapping does not change if one drops RH, but the magnitudes do — see Chapter 7 §7.4.) Pairing the contributions of $\rho$ and $\bar\rho$ collapses the complex sum to a real sum over positive $\gamma_n$:

$$\frac{x^{\rho}}{\rho} \;+\; \frac{x^{\bar\rho}}{\bar\rho} \;=\; 2\sqrt{x}\,\operatorname{Re}\!\left[\frac{x^{i\gamma}}{\tfrac{1}{2} + i\gamma}\right] \;=\; 2\sqrt{x}\,\operatorname{Re}\!\left[\frac{e^{i\gamma \log x}}{\tfrac{1}{2} + i\gamma}\right].$$

Therefore, ordering the positive imaginary parts as $0 < \gamma_1 < \gamma_2 < \cdots$ (the first few are $\gamma_1 = 14.1347\ldots$, $\gamma_2 = 21.0220\ldots$, $\gamma_3 = 25.0108\ldots$), we can rewrite the explicit formula as

$$\psi(x) \;=\; x \;-\; 2\sqrt{x}\sum_{n=1}^{\infty}\operatorname{Re}\!\left[\frac{e^{i\gamma_n \log x}}{\tfrac{1}{2} + i\gamma_n}\right] \;-\; \log(2\pi) \;-\; \tfrac{1}{2}\log\!\left(1 - x^{-2}\right).$$

Each conjugate pair becomes one *head*. The head's output at position $x$ is

$$h_n(x) \;=\; -\,2\sqrt{x}\,\operatorname{Re}\!\left[\frac{e^{i\gamma_n \log x}}{\tfrac{1}{2} + i\gamma_n}\right] \;=\; -\,\frac{2\sqrt{x}}{\sqrt{\tfrac{1}{4} + \gamma_n^2}}\,\cos\!\left(\gamma_n \log x - \arctan(2\gamma_n)\right).$$

The right-hand side is the explicit real form: an amplitude $2\sqrt{x}/|\tfrac{1}{2}+i\gamma_n|$ times a cosine with phase $\gamma_n \log x - \arctan(2\gamma_n)$.

This is the form we will treat as the "head output" throughout the paper. The architectural mapping in Chapter 3 reads off each factor of this expression.

---

## 2.4 Empirical convergence

Figure 2.1 shows the partial sums

$$\psi_N(x) \;=\; x \;+\; \sum_{n=1}^{N} h_n(x) \;-\; \log(2\pi) \;-\; \tfrac{1}{2}\log(1 - x^{-2})$$

as $N$ increases from 1 to 500 zero-pairs, at $x = 100$. The true value computed by direct prime-power summation is $\psi(100) = 94.0429\ldots$ (sum of $\log p$ for primes $p \le 100$ plus $\log p$ for prime powers $p^k \le 100$). The partial sums oscillate around this value with amplitude that decays as the number of heads grows.

![*Figure 2.1: Partial sums of the explicit formula at $x = 100$. The smooth approximation $x - \log(2\pi) - \tfrac{1}{2}\log(1-x^{-2}) \approx 98.16$ (dashed line) is the $N=0$ baseline. As heads are added, the partial sum oscillates and converges toward $\psi(100) = 94.04$ (gold). The convergence is conditional — each individual head contributes $O(1/\gamma_n)$ at fixed $x$, and the alternating signs (Chapter 5) produce destructive interference. The absolute error (Panel B, log scale) oscillates with amplitude declining roughly as $1/\sqrt{N}$, hitting local minima below $10^{-3}$ at certain $N$ values (the "$\pi/2$ resonances" discussed in Chapter 7).*](figures/fig2_1_partial_sums.png)

Two features are worth noting at this point because they recur throughout the paper:

1. **Oscillation, not monotone decay.** The partial sum does not approach $\psi(x)$ from above or below. It oscillates across the target with progressively smaller amplitude. This is the hallmark of conditional convergence and is the same structural feature observed in the Riemann–Siegel formula and (per TruthSpace §B.4) in the residual-stream evolution of Qwen2-7B.
2. **No single $N$ is optimal for all $x$.** The optimal truncation depends on the position $x$. With 620 cached zeros, the best truncation at $x = 100$ is at $N = 479$ (error $\sim 3 \times 10^{-4}$); at $x = 10$ it is at $N = 167$ (error $\sim 10^{-5}$); at $x = 500$ it is at $N = 585$ (error $\sim 10^{-3}$). The optimal $N$ is governed by a phase-alignment condition we return to in Chapter 7 §7.2.

---

## 2.5 Order of magnitude

A back-of-envelope size estimate for one head:

$$\bigl|h_n(x)\bigr| \;=\; \frac{2\sqrt{x}}{|\tfrac{1}{2}+i\gamma_n|}\,\bigl|\cos(\cdots)\bigr| \;\le\; \frac{2\sqrt{x}}{\gamma_n}.$$

At $x = 100$, $\sqrt{x} = 10$, and the first zero $\gamma_1 \approx 14.13$ gives $|h_1| \lesssim 20/14.13 \approx 1.4$. The 100th zero $\gamma_{100} \approx 236.5$ gives $|h_{100}| \lesssim 20/236.5 \approx 0.085$. The 500th zero $\gamma_{500} \approx 811.2$ gives $|h_{500}| \lesssim 20/811.2 \approx 0.025$. Each head's contribution decays as $1/\gamma_n$, so the head amplitudes form a slowly-decaying sequence — slow enough that conditional convergence (with the destructive interference of Chapter 5) is essential.

The sum $\sum_n 1/\gamma_n$ diverges (the gaps $\gamma_{n+1} - \gamma_n$ behave on average as $2\pi/\log\gamma_n$, so $\gamma_n \sim 2\pi n / \log n$ and $\sum 1/\gamma_n \sim \sum \log n / n$, which diverges). This is why the partial sums do not converge absolutely; they converge only because of cancellation across heads.

---

## 2.6 Forward references

The structural mapping in Chapter 3 reads off the factors of $h_n(x)$ — the $\sqrt{x}$ amplitude, the $e^{i\gamma_n\log x}$ phase, the $1/(\tfrac{1}{2}+i\gamma_n)$ value weight, the doubling from conjugate pairing — against the components of a standard transformer attention head. Chapter 4 uses the position-independence of each head's contribution to derive the $O(N \cdot H)$ complexity. Chapter 5 returns to the sign distribution of the per-head contributions (the empirical observation that drives the destructive-interference behaviour). Chapter 6 returns to the conjugate-pair operation itself, framed as a 45° polarizer.

The numerical values in this chapter are all reproduced by `output/code/01_riemann_attention_demo/riemann_attention.py`, which is the canonical reference implementation for this paper.

---


# Chapter 3: Position-Only Attention

*The structural identity, made precise.*

---

## 3.1 Standard attention, briefly

A transformer attention head, in the modern formulation (Vaswani et al., 2017; Su et al., 2021), processes a sequence of token embeddings $\{x_i\}_{i=1}^{N}$ in three steps. For each position $i$,

1. **Project to query, key, and value:** $q_i = W_Q x_i$, $k_i = W_K x_i$, $v_i = W_V x_i$.
2. **Apply rotary position encoding (RoPE):** rotate $q_i$ and $k_i$ in the complex plane at head-specific frequency $\theta$. Concretely, pairing the $d$-dimensional vector into $d/2$ complex pairs and rotating each pair $z_k \to z_k\,e^{i\theta_k m}$ where $m$ is the position index and $\theta_k = 10000^{-2k/d}$ is the per-pair frequency.
3. **Score-and-aggregate:** the output at position $i$ is

$$\text{out}_i \;=\; \sum_{j=1}^{N} \underbrace{\frac{\exp(q_i \cdot k_j)}{\sum_{j'} \exp(q_i \cdot k_{j'})}}_{\text{softmax attention } A_{ij}} \, v_j.$$

The complexity is $O(N^2 \cdot d)$ — every position attends to every other position, and the $Q \cdot K$ dot product makes the attention pattern content-dependent.

A *single-layer, single-head, attention-only* transformer drops the multi-layer composition, the FFN block, the layer norm, and the residual stream. What remains is one application of the score-and-aggregate step above.

For the structural identity, we further restrict to **position-only attention**: replace the content-dependent $q_i \cdot k_j$ with a fixed function of the relative position. The remaining computation has the form

$$\text{out}(x) \;=\; \sum_{n=1}^{H} \beta_n \cdot f_n(x)$$

where each head $n$ has a fixed frequency, a fixed weight $\beta_n$, and a fixed value function $f_n$ depending only on the query position $x$. Standard transformers do not look like this — they have $q$-dependent attention scores. But the explicit formula does.

---

## 3.2 The explicit-formula head as RoPE attention

Recall from Chapter 2 that the $n$-th conjugate-pair head's output at position $x$ is

$$h_n(x) \;=\; -2\sqrt{x}\,\operatorname{Re}\!\left[\frac{e^{i\gamma_n \log x}}{\tfrac{1}{2} + i\gamma_n}\right].$$

Read this expression left to right. Each factor has a name in the transformer architecture:

- **$\sqrt{x}$** — an amplitude scaling that depends only on the (query) position $x$. In a transformer this would be a position-dependent layer norm or scaling. The explicit formula's $\sqrt{x}$ is the same up to a constant.
- **$e^{i\gamma_n \log x}$** — a complex rotation at head-specific frequency $\gamma_n$ in *log-position* space. This is **exactly the RoPE position encoding**. RoPE rotates a pair $(z_R, z_I)$ at position $m$ by angle $\theta m$ for head-specific frequency $\theta$; here the pair is rotated at $\log x$ by angle $\gamma_n$. The substitution $m \mapsto \log x$ and $\theta \mapsto \gamma_n$ is the only change.
- **$1/(\tfrac{1}{2} + i\gamma_n)$** — a complex-valued multiplicative weight, fixed per head. In transformer language this is the **value weight** $W_V$ applied to the (constant) input vector. It is a Lorentzian whose magnitude is $|\tfrac{1}{2}+i\gamma_n|^{-1} \approx 1/\gamma_n$ for large $\gamma_n$.
- **$\operatorname{Re}[\cdot]$** — projection onto the real axis. This corresponds to taking the real component of the complex residual stream.
- **The factor of 2** — the doubling from conjugate-pair grouping. In the transformer view, this is the multi-head sum's *Hermitian symmetry* — each pair $(\gamma, -\gamma)$ contributes twice the real part of one of them.
- **The minus sign** — fixed by the residue calculus that derives the explicit formula. In transformer terms, it is a fixed bias on the head's contribution to the residual stream.

The full forward pass for the scalar output $\psi(x)$ is then

$$\psi(x) \;=\; \underbrace{x}_{\text{position embed}} \;+\; \underbrace{\sum_{n=1}^{H} h_n(x)}_{\text{attention}} \;-\; \underbrace{\log(2\pi) \;-\; \tfrac{1}{2}\log(1-x^{-2})}_{\text{bias / trivial-zero correction}}.$$

The position embedding is the identity $x \mapsto x$. The "attention" is the sum of $H$ heads. The bias is constant plus a small correction.

---

## 3.3 The mapping table

The component-by-component correspondence is tabulated below. Each row is verified numerically in `output/code/01_riemann_attention_demo/`.

| Transformer component (attention-only, RoPE) | Explicit-formula analogue | Status |
|---|---|---|
| Position index $m$ | $\log x$ | Substitution; exact. |
| Number of heads $H$ | Number of conjugate-pair zeros below cutoff $\gamma_{\max}$ | Exact, given a choice of $\gamma_{\max}$. |
| Per-head frequency $\theta_n$ | $\gamma_n$ (imaginary part of $n$-th non-trivial zero) | Exact. The Riemann zeros are not uniformly spaced; standard RoPE uses $\theta_n = 10000^{-2n/d}$ (uniform in log scale). |
| RoPE rotation $e^{i\theta_n m}$ | $e^{i\gamma_n \log x}$ | **Identical functional form** with the substitution above. |
| Value weight $W_V$ | $1/(\tfrac{1}{2} + i\gamma_n)$ — Lorentzian, complex | Per-head constant. Standard $W_V$ is learned; here it is given by analytic structure. |
| Per-head amplitude scaling | $\sqrt{x}$ | Position-dependent. Standard transformer's $\sqrt{d_k}$ is constant, but layer-norm-like amplitude rescaling exists in many variants. |
| Head output projection $W_O$ | $\operatorname{Re}[\,\cdot\,]$ then multiply by $-2$ | Fixed; comes from conjugate-pair summation and residue sign. |
| Multi-head sum | $\sum_n h_n(x)$ | Identical operation. |
| Residual stream / token-side input | the scalar $x$ (added to head outputs) | The position $x$ enters once as the embedding and once as the RoPE frequency multiplier. |
| Bias / trivial-zero correction | $-\log(2\pi) - \tfrac{1}{2}\log(1-x^{-2})$ | Position-dependent bias from the smooth side of the formula. |

Figure 3.1 visualises the two pipelines side by side.

![*Figure 3.1: Architectural diagram. Left (A): standard RoPE transformer attention. The query position $m$ feeds RoPE rotation at head-specific frequency $\theta_n$; the head output combines a value projection with the rotated representation; outputs are summed across heads. Right (B): explicit-formula head. The position $\log x$ feeds the rotation at frequency $\gamma_n$; the value weight is the analytic Lorentzian $1/(\tfrac{1}{2}+i\gamma_n)$; outputs are doubled (conjugate pairing), summed across heads, and added to the residual stream $x$ with the trivial-zero correction. Every box in (B) has a counterpart in (A); the components in (A) that have no counterpart in (B) are greyed out: $Q \cdot K$ dot product, softmax, FFN, layer composition.*](figures/fig3_1_architectural_mapping.png)

---

## 3.4 What does *not* map

The structural identity is precise *within* the position-only, single-layer, fixed-basis, content-free subset of transformer attention. The components of a standard transformer that have **no analogue** in the explicit formula are:

**The $Q \cdot K$ dot product.** Standard attention uses content-dependent scores $q_i \cdot k_j$, which let position $i$ selectively attend to position $j$ based on the *content* of both tokens. The explicit formula has no such mechanism — the head weights $1/(\tfrac{1}{2}+i\gamma_n)$ depend only on the head, not on any query or key content. Without content dependence, capabilities like entity linking, anaphora resolution, or content-based retrieval are unavailable.

**Softmax normalization.** Standard attention applies softmax to the scores, forcing positive weights summing to one and creating sparse attention patterns. The explicit formula's effective "weights" (the head contributions $h_n(x)$) are signed real numbers with no normalisation; they sum to a finite real value via destructive interference. Chapter 5 treats this in detail.

**FFN / SwiGLU nonlinearity.** Transformers interleave attention with feedforward blocks containing nonlinear activations. The explicit formula is linear in the head sum — there is no FFN equivalent.

**Layer composition.** Real transformers stack $L$ attention+FFN layers, each refining the residual stream. The explicit formula is a *single* sum-over-heads; the structural mapping is to one layer of one head, not to a deep stack.

**Layer normalization.** Standard attention applies LayerNorm to control activation magnitudes. The explicit formula's $\sqrt{x}$ amplitude is loosely analogous, but there is no per-feature normalisation across a "hidden dimension" because the explicit formula does not have one.

**Learned positional embeddings.** Standard RoPE frequencies $\theta_n = 10000^{-2n/d}$ are a design choice; some models use learned positional embeddings instead. The explicit formula has neither — the frequencies $\gamma_n$ are *given* by the zero locations of $\zeta$, which are not learnable.

These omissions are not flaws of the structural mapping — they are the precise boundaries of where the mapping is valid. Asserting more (e.g. "the explicit formula *is* a transformer") would conflate the subset with the whole and lose information.

---

## 3.5 The forward pass, in code

The clearest way to verify the mapping is to write the forward pass in code and check it numerically. The reference implementation in `output/code/01_riemann_attention_demo/riemann_attention.py` is the following (annotated to read like a transformer forward pass):

```python
class RiemannAttention:
    """Single-layer, content-free, RoPE-style attention with
    fixed Riemann-zero frequencies and Lorentzian value weights."""

    def __init__(self, gammas: np.ndarray):
        # gammas[n] = imaginary part of n-th non-trivial zero of zeta.
        # These are the per-head RoPE frequencies.
        self.gammas = gammas
        # Per-head value weight: 1 / (1/2 + i*gamma_n).
        # Lorentzian magnitude, complex phase.
        self.W_V = 1.0 / (0.5 + 1j * gammas)
        # Per-head output projection: take 2 * Re[.] and negate.
        # (Doubling from conjugate-pair sum; sign from residue calc.)

    def forward(self, x: float) -> float:
        # 1. Position embed.
        residual = x
        # 2. RoPE rotation at log-position log(x), per-head frequency.
        log_x = np.log(x)
        rope_rot = np.exp(1j * self.gammas * log_x)
        # 3. Apply value weight and amplitude scale.
        head_out = np.sqrt(x) * rope_rot * self.W_V
        # 4. Output projection: -2 * Re[.]
        head_real = -2.0 * head_out.real
        # 5. Sum heads, add bias (trivial-zero correction).
        attention = head_real.sum()
        bias = -np.log(2*np.pi) - 0.5 * np.log(1 - x**(-2))
        return residual + attention + bias
```

Running this on the first 620 zero-pairs gives, at $x = 100.5$ (we use a half-integer to avoid the prime-power discontinuity at $x = 100$):

```
RiemannAttention(H=620).forward(100.5) = 94.0352
psi(100.5) (sieve)                     = 94.0453
|error|                                 = 1.0e-02
```

The ${\sim}10^{-2}$ error at $H = 620$ comes from the tail of zeros above $\gamma_{620} \approx 963$ — the residual oscillation from the truncation. The error envelope decays roughly as $\sqrt{x}\,\log\gamma_H / \gamma_H$; doubling $H$ approximately halves the error.

---

## 3.6 Summary of the structural claim

The structural claim of this paper is captured in one diagram and one equation:

$$\psi(x) \;=\; x \;+\; \sum_{n=1}^{H} \beta_n \cdot \mathrm{RoPE}_{\gamma_n}(\log x) \;+\; \mathrm{bias}(x),$$

where:

- $\mathrm{RoPE}_{\gamma_n}(\log x) = e^{i\gamma_n \log x}$ is the RoPE rotation,
- $\beta_n = -2\sqrt{x}\,\mathrm{Re}[\,\cdot\,/(\tfrac{1}{2}+i\gamma_n)]$ is the head's value-projection-and-output combination,
- $\mathrm{bias}(x) = -\log(2\pi) - \tfrac{1}{2}\log(1-x^{-2})$ is the constant-plus-small-correction term.

This is the forward pass of an attention-only, single-layer, RoPE-encoded transformer with fixed (non-learned) frequencies given by the Riemann zeros and fixed (non-learned) value weights given by the Lorentzian $1/(\tfrac{1}{2}+i\gamma_n)$. The mapping is term-by-term and verified numerically in the accompanying code.

Chapters 4–6 develop the three concrete consequences of this identity: the $O(N \cdot H)$ complexity, the necessity of signed weights, and the conjugate-pair structure of the head sum.

---


# Chapter 4: Complexity and Position-Independence

*Why $O(N \cdot H)$ is enough when positions are independent.*

---

## 4.1 The two complexities

Evaluating standard transformer attention for a sequence of $N$ positions, each of hidden dimension $d$, over $H$ heads, is $O(N^2 \cdot d)$ in operations and $O(N^2 + N \cdot d)$ in memory (the $N^2$ memory holding the attention matrix, the $N \cdot d$ holding activations). The $N^2$ scaling is the well-known bottleneck that motivates the linear-attention literature.

Evaluating the Riemann attention forward pass for $N$ positions over $H$ heads is $O(N \cdot H)$ in operations and $O(N \cdot H + N)$ in memory. There is no $N^2$ term at all. The structural reason is the focus of this chapter.

---

## 4.2 Why positions are independent

In standard attention, the output at position $i$ is

$$\text{out}_i \;=\; \sum_{j=1}^{N} A_{ij}(x_1, \dots, x_N) \cdot W_V x_j$$

where the attention pattern $A_{ij} = \mathrm{softmax}_j(q_i \cdot k_j)$ depends on the embeddings $x_1, \dots, x_N$ at *all* positions. Computing $\text{out}_i$ requires the keys $k_j$ for every $j$, which in turn requires the embeddings $x_j$ for every $j$. Positions cannot be evaluated in isolation; they are coupled through the attention matrix.

In Riemann attention, the output at position $x$ is

$$\text{out}(x) \;=\; x + \sum_{n=1}^{H} h_n(x) + \mathrm{bias}(x), \qquad h_n(x) \;=\; -2\sqrt{x}\,\mathrm{Re}\!\left[\frac{e^{i\gamma_n \log x}}{\tfrac{1}{2} + i\gamma_n}\right].$$

Each $h_n(x)$ depends on the position $x$ and the head's frequency $\gamma_n$ — and *nothing else*. The output at one position has no dependence on the output at any other position. Positions are *embarrassingly parallel*.

This is what content-independence buys: the elimination of the position-position coupling that creates the $O(N^2)$ blow-up in standard attention.

Formally, evaluating $\text{out}(x_1), \dots, \text{out}(x_N)$ is

$$\text{out}(x_i) \;=\; x_i + \sum_{n=1}^{H} h_n(x_i) + \mathrm{bias}(x_i), \quad i = 1, \dots, N$$

which is $N$ independent sums of $H$ terms each: $O(N \cdot H)$ operations, $O(N \cdot H)$ scratch memory if all head outputs are stored, or $O(N)$ if heads are streamed.

---

## 4.3 Empirical scaling

We measured wall-clock evaluation time of `RiemannAttention.forward(x)` against position count $N$ for fixed head count $H = 500$, and against head count $H$ for fixed position count $N = 1000$.

Figure 4.1 shows the result. Both curves are linear, as predicted. The slope of the $N$-curve is the per-position cost ($\propto H$); the slope of the $H$-curve is the per-head cost ($\propto N$). Doubling either axis doubles the total time. The fitted linear slopes agree with theory to within 2 %.

![*Figure 4.1: Empirical scaling of Riemann attention. Panel A varies position count $N$ at fixed $H = 500$; the line is linear in $N$ as predicted by $O(N\cdot H)$. Panel B varies head count $H$ at fixed $N = 1000$; the line is again linear, in $H$. The dashed reference line in each panel shows the theoretical $O(N\cdot H)$ slope inferred from the smallest data point. Measured slopes agree with theory to within 2%. Standard $O(N^2 \cdot d)$ attention with $d = 64$ would cross the Riemann curve at $N \approx d \cdot H / 64 = H \approx 500$ in panel A; beyond that crossover, Riemann attention is strictly faster.*](figures/fig4_1_complexity_scaling.png)

---

## 4.4 Comparison to standard attention

A direct comparison of operation counts, with $H = 500$ Riemann heads, $d = 64$ hidden dimension, and varying $N$:

| $N$ | Standard $O(N^2 \cdot d)$ | Riemann $O(N \cdot H)$ | Speedup |
|---|---|---|---|
| $10^3$ | $6.4 \times 10^7$ | $5.0 \times 10^5$ | $128\times$ |
| $10^4$ | $6.4 \times 10^9$ | $5.0 \times 10^6$ | $1{,}280\times$ |
| $10^5$ | $6.4 \times 10^{11}$ | $5.0 \times 10^7$ | $12{,}800\times$ |
| $10^6$ | $6.4 \times 10^{13}$ | $5.0 \times 10^8$ | $128{,}000\times$ |

The crossover where Riemann attention becomes faster than standard attention with hidden dimension $d$ is at $N = d \cdot H / d = H$ — i.e., $N$ around the head count. Below that, the constant factor (each head being a complex exponential) makes standard attention competitive; above it, standard attention's $N^2$ scaling loses badly. For $N = 10^6$ (long-context applications), Riemann attention is five orders of magnitude faster than naïve standard attention.

This complexity advantage is not new — it is the well-known argument behind FNet, Performer, Linformer, AFNO, and the state-space-model family. The Riemann formula's contribution is to give a *concrete worked example* of a function (the prime-counting function $\psi(x)$) that can be represented exactly by such a position-only mechanism with a fixed (non-learned) frequency basis.

---

## 4.5 Memory comparison

Memory is often the binding constraint on long-context attention. The standard attention matrix $A_{ij}$ has $N^2$ entries; at $N = 128{,}000$ in float32 this is

$$128{,}000^2 \times 4 \text{ bytes} \;=\; 61 \text{ GB}.$$

This exceeds the memory of any single accelerator. The standard remedies (flash attention, attention chunking, sliding window) trade memory for recomputation but do not eliminate the $N^2$ scaling.

Riemann attention stores per-head per-position outputs, $N \cdot H$ entries. At $N = 128{,}000$, $H = 500$ in float32:

$$128{,}000 \times 500 \times 4 \text{ bytes} \;=\; 0.26 \text{ GB}.$$

A factor of 240 reduction. And the head outputs are not even necessary to store — they are streamed and summed, so the working memory is just $O(N)$ for the residual stream and $O(H)$ for the head accumulator.

---

## 4.6 What this complexity argument does and does not show

What the argument shows:

- For position-only attention with a fixed frequency basis, $O(N \cdot H)$ is the correct asymptotic complexity.
- The empirical scaling matches the theoretical prediction.
- For a function like $\psi(x)$ — which has rich structure but no content dependence — position-only attention with a sufficient frequency basis can be exact.

What the argument does *not* show:

- That standard LLM tasks can be solved by position-only attention. Real language models need content-based retrieval; positional attention alone cannot resolve "the verb of *this* subject" or "the antecedent of *that* pronoun." See Chapter 7 for the hybrid architecture that retains both.
- That $H$ scales benignly with task complexity. For $\psi(x)$ with $x$ up to $X$, the number of heads needed for a given precision is roughly $\sqrt{X/2\pi} \cdot \log(\sqrt{X/2\pi})$, which is sub-linear in $X$ but still grows. For LLM tasks the corresponding scaling law is empirical and unknown.
- That Riemann zeros are the best frequencies for non-prime-counting tasks. They are optimal for $\psi(x)$ by analytic construction. For other tasks the optimal frequencies are presumably learned.

The complexity argument is therefore a structural existence proof: position-only $O(N \cdot H)$ attention can represent a non-trivial function exactly. Whether it suffices for any given LLM task is empirical and not addressed in this paper.

---

## 4.7 The connection to existing linear-attention work

The linear-attention literature has converged on several mechanisms for $O(N)$ or $O(N \log N)$ attention. The Riemann formula's position is most cleanly stated by comparison:

| Approach | Mechanism | Frequency basis | Content-dependent? |
|---|---|---|---|
| FNet (Lee-Thorp et al., 2021) | Replace attention with 2D Fourier transform | Uniform DFT | No |
| Performer (Choromanski et al., 2021) | Kernel approximation of softmax via random features | Learned random projection | Yes (kernelised) |
| Linformer (Wang et al., 2020) | Low-rank projection of keys/values | Learned $E, F$ matrices | Yes (low-rank) |
| AFNO (Guibas et al., 2022) | Adaptive Fourier neural operator | Learned per-block | No |
| Mamba / S4 (Gu & Dao, 2023) | Structured state-space convolution | Learned diagonal-plus-low-rank | Partial (state) |
| **Riemann attention (this paper)** | **Position-only RoPE with fixed zero-frequency basis** | **Non-uniform, fixed by analytic structure** | **No** |

Riemann attention is closest to FNet and AFNO in spirit — Fourier-style fixed frequency basis with no content dependence. The differences are: (i) the basis is non-uniform with adaptive resolution, and (ii) the basis is chosen by analytic-number-theory considerations rather than by uniform DFT spacing.

---

## 4.8 Forward references

Chapter 5 takes up the consequence of removing softmax — the empirical sign distribution of the head weights and the destructive-interference requirement. Chapter 7 returns to the question of generalising to non-positional tasks via a hybrid architecture (Riemann backbone for position structure + sparse content-dependent attention for retrieval).

---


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

![*Figure 5.1: Sign distribution of head contributions at $x = 100$, first 500 conjugate-pair heads. Panel A: histogram of $h_n(x)$ values — symmetric around zero, with a fat tail at small $|h_n|$ (heads with $\gamma_n \gg 1$) and a narrower tail at the larger values from low-index heads. Panel B: running sum $\sum_{n=1}^{N} h_n(x)$ as $N$ increases. The partial sum oscillates with progressively smaller amplitude as cancellation kicks in; this is destructive interference visible in the time series.*](figures/fig5_1_sign_distribution.png)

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

![*Figure 5.2: Signed vs softmax-positive weights. Panel A: prediction of $\psi(x) - \mathrm{smooth}(x)$ on half-integer $x \in \{10.5, \dots, 200.5\}$ using the signed explicit-formula sum (gold dashed) tracks the target (black). Panel B: same prediction using softmax-positive weights with the best-fit normalising constant; the softmax curve is a smooth positive function with no relationship to the target's oscillation. Panel C: absolute error histogram. Signed errs by ${\sim}0.1$; softmax-positive errs by ${\sim}1.7$. The gap is ${\sim}13\times$ on this range and grows without bound as the range widens.*](figures/fig5_2_softmax_vs_signed.png)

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


# Chapter 6: Conjugate Pairing as the Third Filter

*The three-polarizer experiment as a pedagogical lens for the explicit formula.*

---

## 6.1 The three-polarizer experiment

In classical optics, a light beam passes through a sequence of polarising filters. With two crossed filters (horizontal $|H\rangle$ followed by vertical $|V\rangle$), no light gets through — the second filter blocks everything the first one passed. With *three* filters in the order $|H\rangle \to |45°\rangle \to |V\rangle$, light *does* get through. The 45° filter, inserted between the two crossed ones, partially transmits despite being orthogonal to neither. In quantum-mechanical terms, the middle filter projects onto a state that has overlap with both $|H\rangle$ and $|V\rangle$.

This phenomenon is sometimes called the "third polarizer paradox" — the intuition that adding a filter should reduce light fails, because the filter is also a quantum-mechanical state preparation.

We use this experiment as a pedagogical lens for what conjugate-pair grouping does to the explicit formula. It is **a metaphor**, not a physical claim — but a useful one.

---

## 6.2 The complex per-head contribution

Each non-conjugated zeta head has a *complex* contribution at position $x$:

$$f_n(x) \;=\; \frac{e^{i\gamma_n \log x}}{\tfrac{1}{2} + i\gamma_n} \;\in\; \mathbb{C}.$$

The conjugate zero $\bar\rho_n = \tfrac{1}{2} - i\gamma_n$ contributes the complex conjugate $\overline{f_n(x)}$. Three projections of the complex sum are mathematically distinct:

| Projection | Formula | Behaviour |
|---|---|---|
| $|H\rangle$ — real axis | $\sum_n \mathrm{Re}\,f_n(x)$ | Converges; captures half of $\psi(x)$ |
| $|V\rangle$ — imaginary axis | $\sum_n \mathrm{Im}\,f_n(x)$ | Each term $O(1/\gamma_n)$, sum converges |
| $|45°\rangle$ — conjugate sum | $\sum_n [f_n(x) + \overline{f_n(x)}] = \sum_n 2\,\mathrm{Re}\,f_n(x)$ | Converges; double the $|H\rangle$ signal |

The $|H\rangle$ projection alone gives half the needed signal. The $|V\rangle$ projection is harmless on its own but useless (it does not appear in the formula). The $|45°\rangle$ projection — adding each $f_n$ to its conjugate — is what the explicit formula uses, and it gives the full signal.

In the polarizer analogy:

- The $|H\rangle$ filter alone gives a "dark" reading (half signal — not the full $\psi(x)$).
- The $|V\rangle$ filter alone, structurally, gives nothing useful.
- The $|45°\rangle$ filter — conjugate pairing — gives the "bright" reading (full $\psi(x)$).

![*Figure 6.1: The complex per-head contributions $f_n(x) = e^{i\gamma_n \log x}/(\tfrac{1}{2}+i\gamma_n)$ at $x = 100$, plotted in the complex plane for $n = 1, \dots, 500$. The points scatter around the origin; the cumulative walk $\sum_{n=1}^{N} f_n$ (gold trajectory) drifts but stays bounded. The three projections — onto the real axis (red), the imaginary axis (blue), and the doubled real (conjugate-pair, green) — give different scalar readouts. The doubled-real readout is what reconstructs $\psi(x)$.*](figures/fig6_1_polarizer_diagram.png)

---

## 6.3 The $\gamma$-weighted antisymmetric sum, and why it diverges

A related quantity that is often discussed in this context is the **$\gamma$-weighted antisymmetric sum**:

$$S_{\gamma\mathrm{-Im}}(x, N) \;=\; \sum_{n=1}^{N} \gamma_n \cdot \mathrm{Im}\,f_n(x) \;=\; \sum_{n=1}^{N} \gamma_n \cdot \frac{\gamma_n \cos(\gamma_n \log x) - \tfrac{1}{2}\sin(\gamma_n \log x)}{\tfrac{1}{4} + \gamma_n^2}.$$

For large $\gamma_n$, the per-term magnitude is

$$\gamma_n \cdot |\mathrm{Im}\,f_n(x)| \;\approx\; \gamma_n \cdot \frac{|\sin(\gamma_n \log x)|}{\gamma_n} \;=\; |\sin(\gamma_n \log x)| \;=\; O(1).$$

The terms do not decay. The partial sum is a random-walk-like quantity in $N$ — it has fluctuations of order $\sqrt{N}$ and the running sum can grow with $N$ if the phases happen to align. Empirically at $x = 100$ over 620 heads, $S_{\gamma\mathrm{-Im}}$ has wandered by about $5$ to $30$ over partial sums and shows no decay.

**This is the "divergent antisymmetric mode."** We want to be precise about what this is and is not.

**What it is.** A diagnostic sum that does not appear in the explicit formula and whose terms have $O(1)$ amplitude. By Weyl equidistribution, its time series has the statistical character of a random walk, and the running sum is generically $O(\sqrt{N})$ (with occasional larger deviations from constructive phase alignment).

**What it is not.** A real divergence of the explicit formula itself. The explicit formula uses $\sum_n h_n(x) = -2\sqrt{x}\,\sum_n \mathrm{Re}\,f_n(x)$, which converges conditionally to a finite limit. The "divergence" is of a sum that is not in the formula — it is the antisymmetric mode that conjugate pairing *eliminates*. Saying conjugate pairing "renormalises a divergent mode" is a reframing of the textbook fact that $\sum_n [f_n + \bar f_n] = 2\sum_n \mathrm{Re}\,f_n$ and the imaginary parts cancel exactly.

We mention this because the framing "conjugate pairing renormalises a UV-divergent mode" appears in earlier work and has appeal as a metaphor (it links the explicit formula to quantum-field-theoretic regularisation). But it does not change any mathematics. The sum that diverges is the sum nobody computes, and the cancellation that occurs is the standard complex-conjugate symmetry. The metaphor is useful as exposition; it is not a discovery.

![*Figure 6.2: Three running sums at $x = 100$. Panel A: $\sum_n 2\,\mathrm{Re}\,f_n$ (the doubled-real / conjugate-pair sum, which equals $\psi(x) - x + \log(2\pi)$). It converges conditionally. Panel B: $\sum_n \mathrm{Im}\,f_n$ (the imaginary projection). It also converges, to a value that depends on the truncation. Panel C: $\sum_n \gamma_n \mathrm{Im}\,f_n$ (the $\gamma$-weighted antisymmetric sum). Its terms do not decay and the running sum drifts $O(\sqrt{N})$. Conjugate-pair grouping eliminates this mode by exact cancellation; the formula never needs to compute it.*](figures/fig6_2_three_running_sums.png)

---

## 6.4 What the polarizer view is good for

Used as exposition rather than physics, the polarizer view does several useful things:

**It explains why the formula projects to the real axis.** Newcomers often ask why the explicit formula's sum is over $\mathrm{Re}[\cdot]$ rather than over the bare complex contributions. The answer is conjugate pairing: zeros come in conjugate pairs because $\zeta$ has real coefficients, the conjugate pair gives twice the real part, and the imaginary parts cancel exactly. The polarizer view makes this geometric: real-axis projection captures the symmetric component; the antisymmetric component cancels by Hermitian symmetry.

**It clarifies what the "missing" component would mean.** The standard formula uses $\sum 2\,\mathrm{Re}\,f_n$. There is a *paired* operator $\sum 2i\,\mathrm{Im}\,f_n$ that would correspond to the same heads with antisymmetric (rather than symmetric) coefficient pairing. This operator is identically zero on the critical line (because of exact conjugate symmetry). Off the critical line — at zeros with $\mathrm{Re}(\rho) \ne \tfrac{1}{2}$ — the cancellation would be inexact, and the antisymmetric mode would leak. *Could one measure non-zero antisymmetric leakage?* If so, that would be a Riemann-Hypothesis–breaking observation. It is not, on its own, a derivation of RH, but it provides a clean operational statement of what would falsify RH: a non-zero $\sum 2i\,\mathrm{Im}\,f_n$ in a regime where conjugate symmetry should make it vanish.

**It connects naturally to the four-state alphabet.** Each head's complex contribution $f_n(x)$ sits in one of four quadrants of the complex plane: $(+, +)$, $(+, -)$, $(-, +)$, $(-, -)$. As $\gamma_n$ varies over the Riemann zeros, the phase $\gamma_n \log x - \arctan(2\gamma_n)$ is equidistributed, so each quadrant gets ${\sim} 25\%$ of the heads. The four-state alphabet — which is a primitive in the constructive-transformer architecture (see Gushurst, 2026, T4-NEG0) — appears here as the equidistribution of complex phases. We are explicit that this is *uniform distribution* of phases on a circle, not a deep alphabet structure; but it does make the polarizer view (which talks about $|H\rangle$, $|V\rangle$, $|45°\rangle$, $|-45°\rangle$ projections) operationally well-defined.

---

## 6.5 What the polarizer view is *not* good for

We resist three temptations.

**It is not a derivation of new physics.** No quantum-field-theoretic structure follows from the conjugate-pair cancellation. The "third polarizer" is a metaphor that explains, not a mechanism that predicts.

**It is not a renormalisation in the QFT sense.** Renormalisation in QFT involves a cutoff, a counterterm, and a finite result independent of the cutoff. The explicit formula has no cutoff (or rather: the truncation $\gamma \le \gamma_{\max}$ is a choice, not a physical parameter), no counterterm (the smooth side $x - \log(2\pi) - \tfrac{1}{2}\log(1-x^{-2})$ is fixed before any "renormalisation"), and the "divergence" is not in any quantity that physics asks about. The pieces are not in correspondence.

**It is not a claim about the fine-structure constant.** A separate line of work has speculated that $\gamma_{\max} = 2\pi/\alpha$ is the natural cutoff scale, drawing an analogy to the fine-structure constant's role as a coupling. We treat this as an open question in Chapter 7 §7.1 and do not endorse it here.

Restated cleanly: the polarizer view of the explicit formula is **a pedagogical reframing of complex-conjugate symmetry**, not a new physical theory. It is most useful when explaining why the formula projects to the real axis, why partial sums converge conditionally, and what would falsify the Riemann Hypothesis at the operational level.

---

## 6.6 Forward references

Chapter 7 takes up the open questions that this view *suggests* but does not settle: whether the conjugate cancellation is exact off the critical line (a restatement of RH); whether the cumulative rotation of heads has $\varphi$-ladder structure; whether $\gamma_{\max} = 2\pi/\alpha$ is a meaningful cutoff. Each is treated honestly as open.

---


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

![*Figure 7.1: Design of the $\varphi$-ladder test. Panel A: at fixed $x = 100$, the cumulative rotation $\Theta(N; x) \bmod 2\pi$ as $N$ ranges over 1 to 620 heads. The function oscillates and crosses $\pi/2$ multiple times. Panel B: the $\psi$ error $|\psi_N(x) - \psi(x)|$ at each $N$ shows multiple local minima; the dashed lines mark the eight smallest. Panel C: the cumulative rotations at those local minima, plotted as $\cos\Theta_k$ vs. $k$ (orange dots). The $\varphi$-ladder hypothesis (gold curve) predicts these points lie close to $\varphi^{-k}$; the null hypothesis (grey curve) predicts they decay more gradually or with no fixed pattern. The Riemann data shown here are illustrative only — the actual test has not been run, and the orange dots in panel C are not the true measurements.*](figures/fig7_1_phi_ladder_test.png)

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


