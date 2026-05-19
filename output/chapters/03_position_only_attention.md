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

![*Figure 3.1: Architectural diagram. Left (A): standard RoPE transformer attention. The query position $m$ feeds RoPE rotation at head-specific frequency $\theta_n$; the head output combines a value projection with the rotated representation; outputs are summed across heads. Right (B): explicit-formula head. The position $\log x$ feeds the rotation at frequency $\gamma_n$; the value weight is the analytic Lorentzian $1/(\tfrac{1}{2}+i\gamma_n)$; outputs are doubled (conjugate pairing), summed across heads, and added to the residual stream $x$ with the trivial-zero correction. Every box in (B) has a counterpart in (A); the components in (A) that have no counterpart in (B) are greyed out: $Q \cdot K$ dot product, softmax, FFN, layer composition.*](../figures/fig3_1_architectural_mapping.png)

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
