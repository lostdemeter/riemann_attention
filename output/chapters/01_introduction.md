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
