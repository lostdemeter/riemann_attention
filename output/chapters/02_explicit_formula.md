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

![*Figure 2.1: Partial sums of the explicit formula at $x = 100$. The smooth approximation $x - \log(2\pi) - \tfrac{1}{2}\log(1-x^{-2}) \approx 98.16$ (dashed line) is the $N=0$ baseline. As heads are added, the partial sum oscillates and converges toward $\psi(100) = 94.04$ (gold). The convergence is conditional — each individual head contributes $O(1/\gamma_n)$ at fixed $x$, and the alternating signs (Chapter 5) produce destructive interference. The absolute error (Panel B, log scale) oscillates with amplitude declining roughly as $1/\sqrt{N}$, hitting local minima below $10^{-3}$ at certain $N$ values (the "$\pi/2$ resonances" discussed in Chapter 7).*](../figures/fig2_1_partial_sums.png)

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
