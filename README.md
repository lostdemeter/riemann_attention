# Riemann Attention

**The Explicit Formula as a Worked Example of Position-Only Linear Attention**

📄 **[Read the full paper (PDF)](output/paper.pdf)** | 7 chapters, 2 code demos, 8 figures

All figures are generated from scripts in `output/figures/scripts/` — tweak and regenerate with `python3 output/figures/scripts/figX_Y_title.py`. The full PDF is built by `./scripts/build_paper.sh`.

---

## What this paper does, and what it does not

This paper makes one structural claim, supports it with empirical verification, and is explicit about what it does not claim.

**The structural claim.** The Riemann–von Mangoldt explicit formula for the Chebyshev function $\psi(x)$,

$$\psi(x) \;=\; x \;-\; \sum_{\rho} \frac{x^{\rho}}{\rho} \;-\; \log(2\pi) \;-\; \tfrac{1}{2}\log(1 - x^{-2}),$$

is structurally isomorphic to the **attention-only, single-layer, fixed-frequency, content-independent, softmax-free** limit of a transformer with RoPE-style position encoding. Each non-trivial zero $\rho = \tfrac{1}{2} + i\gamma_n$ contributes one fixed-frequency head whose phase rotation is precisely the RoPE position encoding $e^{i\gamma_n \log x}$, whose value weight is the Lorentzian $1/(\tfrac{1}{2} + i\gamma_n)$, and whose head output is the doubled real projection $-2\sqrt{x}\,\mathrm{Re}[\,e^{i\gamma_n \log x}/(\tfrac{1}{2} + i\gamma_n)\,]$.

**What follows from the claim.**

| Observation | Status |
|-------------|--------|
| RoPE position encoding $\equiv \exp(i\gamma_n \log x)$ functional form | **Proved** (Ch 3) |
| Sum-over-heads is independent per position $\Rightarrow O(N\cdot H)$ complexity | **Proved** (Ch 4) |
| Signed weights with destructive interference are essential (softmax incompatible) | **Demonstrated empirically** (Ch 5) |
| Conjugate pairing acts as a "third filter" that doubles signal and cancels antisymmetric divergence | **Demonstrated** (Ch 6) |

**What this paper does *not* claim.**

| Claim | Why we don't make it |
|-------|----------------------|
| "The explicit formula *is* a transformer." | Standard transformers have content-dependent Q·K attention, FFN nonlinearities, layer composition, residual streams, and LayerNorm. The explicit formula has none of these. It is the attention-only, fixed-basis subset. |
| "The fine-structure constant $\alpha$ fixes the head count at 538." | The numerical coincidence $\gamma_{\max} = 2\pi/\alpha \approx 861$ is striking but not derived. We treat it as an open question in Chapter 7, not a result. |
| "The cumulative head rotations follow the golden-ratio $\varphi$-ladder $\cos\theta_n = \varphi^{-n}$." | Only the limit point $\pi/2$ has been verified for the Riemann case; the partial angles have not been shown to match $\arccos(\varphi^{-n})$ for finite $n$. We state the test that would settle this in Chapter 7. |
| "The divergent $\gamma$-weighted antisymmetric sum is new physics." | The cancellation by conjugate pairing is exact complex-conjugate symmetry; the "renormalization" framing is pedagogy, not new structure. |

---

## Paper structure

| Ch | Title | Core idea |
|----|-------|-----------|
| 1 | Introduction | The structural observation, its scope, and the relation to the prime-counting / transformer literatures |
| 2 | The Explicit Formula | Riemann–von Mangoldt formula; conjugate-pair grouping; empirical convergence of partial sums |
| 3 | Position-Only Attention | The RoPE identity; head-by-head mapping table; what maps and what doesn't |
| 4 | Complexity and Position-Independence | $O(N \cdot H)$ vs $O(N^2 \cdot d)$ analysis with empirical timing |
| 5 | Signed Weights, No Softmax | Why softmax is structurally incompatible; the destructive-interference experiment |
| 6 | Conjugate Pairing as the Third Filter | The "third polarizer" pedagogy; the divergent antisymmetric component, framed honestly |
| 7 | Open Questions | The $\alpha$ coincidence; the $\pi/2$ rotation resonance; the $\varphi$-ladder test that has not been done; dependence on the Riemann Hypothesis |

---

## Code demos

| Demo | Location | What it shows |
|------|----------|---------------|
| Riemann attention forward pass | `output/code/01_riemann_attention_demo/` | The explicit formula as a forward pass over 620 fixed-frequency heads; conjugate-pair doubling; $O(N\cdot H)$ scaling; convergence to $\psi(x)$ at the predicted truncation envelope |
| Softmax vs. signed weights | `output/code/02_softmax_vs_signed_demo/` | Direct demonstration that softmax-positive weights cannot recover $\psi(x)$ while signed weights do; the destructive-interference signature is essential |

```bash
# Verify the central convergence claim:
python3 output/code/01_riemann_attention_demo/riemann_attention.py
# Outputs: "psi(100.5) = 94.0453, model = 94.0352, |error| = 1.0e-02 at H=620"

# Verify signed weights are essential:
python3 output/code/02_softmax_vs_signed_demo/softmax_vs_signed.py
# Outputs: "Signed mean |err| = 1.3e-01    Softmax mean |err| = 1.7e+00  (13x gap)"
```

---

## Building the PDF

```bash
# Regenerate figures and build PDF
./scripts/build_paper.sh

# Skip figure regeneration (if you only changed text)
./scripts/build_paper.sh --skip-figures
```

Requirements: `pandoc`, `xelatex` (via TeX Live), Python 3 with `numpy`, `matplotlib`, and `mpmath`.

---

## Relationship to prior work

This paper is **complementary to**, not in conflict with, the existing transformer-architecture literature. The specific contribution is:

1. **A clean mathematical example** of position-only attention with fixed non-uniform frequencies that exactly represents a non-trivial structured function (the prime-counting function).
2. **An empirical demonstration** that signed weights and conjugate symmetry are sufficient to recover the function — softmax positivity is not required and is in fact structurally incompatible.
3. **A precise structural alignment** between RoPE (Su et al., 2021) and a 19th-century formula, making explicit which transformer components map to which parts of the explicit formula and which do not.

This complements existing linear-attention work (Performer, Linformer, FNet, AFNO) by providing a number-theoretic example where the optimal frequency basis (the Riemann zeros) is non-arbitrary, and where the function being represented is exactly known. The architectural lessons — adaptive frequency spacing, signed gains, no softmax — are independently testable.

It is also complementary to the *TruthSpace* monograph (Gushurst, 2026) and its Appendix B on the critical line as operating regime. TruthSpace treats $\sigma = 1/2$ as the geometric operating point of transformer computation; this paper treats the *sum-over-zeros* structure on that line as a worked example of position-only attention. The two papers can be read independently; this one is more focused and narrower in scope.

---

## License

GPLv3 — see [LICENSE](LICENSE).
