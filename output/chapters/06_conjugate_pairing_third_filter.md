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

![*Figure 6.1: The complex per-head contributions $f_n(x) = e^{i\gamma_n \log x}/(\tfrac{1}{2}+i\gamma_n)$ at $x = 100$, plotted in the complex plane for $n = 1, \dots, 500$. The points scatter around the origin; the cumulative walk $\sum_{n=1}^{N} f_n$ (gold trajectory) drifts but stays bounded. The three projections — onto the real axis (red), the imaginary axis (blue), and the doubled real (conjugate-pair, green) — give different scalar readouts. The doubled-real readout is what reconstructs $\psi(x)$.*](../figures/fig6_1_polarizer_diagram.png)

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

![*Figure 6.2: Three running sums at $x = 100$. Panel A: $\sum_n 2\,\mathrm{Re}\,f_n$ (the doubled-real / conjugate-pair sum, which equals $\psi(x) - x + \log(2\pi)$). It converges conditionally. Panel B: $\sum_n \mathrm{Im}\,f_n$ (the imaginary projection). It also converges, to a value that depends on the truncation. Panel C: $\sum_n \gamma_n \mathrm{Im}\,f_n$ (the $\gamma$-weighted antisymmetric sum). Its terms do not decay and the running sum drifts $O(\sqrt{N})$. Conjugate-pair grouping eliminates this mode by exact cancellation; the formula never needs to compute it.*](../figures/fig6_2_three_running_sums.png)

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
