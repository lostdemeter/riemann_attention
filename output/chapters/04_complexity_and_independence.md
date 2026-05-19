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

![*Figure 4.1: Empirical scaling of Riemann attention. Panel A varies position count $N$ at fixed $H = 500$; the line is linear in $N$ as predicted by $O(N\cdot H)$. Panel B varies head count $H$ at fixed $N = 1000$; the line is again linear, in $H$. The dashed reference line in each panel shows the theoretical $O(N\cdot H)$ slope inferred from the smallest data point. Measured slopes agree with theory to within 2%. Standard $O(N^2 \cdot d)$ attention with $d = 64$ would cross the Riemann curve at $N \approx d \cdot H / 64 = H \approx 500$ in panel A; beyond that crossover, Riemann attention is strictly faster.*](../figures/fig4_1_complexity_scaling.png)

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
