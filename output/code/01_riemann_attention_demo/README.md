# Demo 1: Riemann Attention Forward Pass

A reference implementation of the Riemann–von Mangoldt explicit formula written as a transformer attention forward pass. Verifies the structural mapping of Chapter 3 and the $O(N \cdot H)$ complexity of Chapter 4.

## Run

```bash
python3 riemann_attention.py
```

Requires `numpy` and (on the first run only) `mpmath` to compute the zero table. The cached zero table lives at `../../figures/scripts/gammas_620.npy` and is shared with the figure scripts.

## What it does

1. **Loads** the first 620 imaginary parts $\gamma_n$ of the non-trivial Riemann zeros (cached after first computation).
2. **Constructs** a `RiemannAttention(gammas)` object: per-head value weights $1/(\tfrac12 + i\gamma_n)$ and RoPE frequencies $\gamma_n$.
3. **Evaluates** `model.forward(x)` for $x \in \{10.5, 20.5, 50.5, 100.5, 150.5, 200.5, 500.5\}$ and compares to $\psi(x)$ from a direct prime-power sieve.
4. **Benchmarks** the vectorised forward pass for varying $(N, H)$ to confirm $O(N \cdot H)$ wall-clock scaling.

## Expected output (abridged)

```
================================================================
  Riemann Attention - reference implementation
================================================================

[1/3]  Loading first 620 non-trivial zero pairs ...
       gamma range  [14.1347,  963.5670]
       mean spacing 1.5338

[2/3]  Convergence to psi(x):
         x        psi(x)         model       |err|
      10.5        7.8320        7.8487    1.66e-02
      20.5       19.2657       19.2573    8.34e-03
      50.5       49.4854       49.4559    2.95e-02
     100.5       94.0453       94.0352    1.01e-02
     150.5      146.6650      146.3658    2.99e-01
     200.5      206.1459      206.1179    2.80e-02
     500.5      501.6521      501.8363    1.84e-01

  psi(100.5) = 94.0453,  model = 94.0352,  |error| = 1.0e-02  at H=620

[3/3]  Empirical O(N * H) scaling  (median of 3 runs):
         N       H     wall-clock (ms)     ms / pair
       100     100               0.470       47.0395
      1000     500              13.843       27.6852
      5000     500              64.652       25.8608
     10000     500             121.930       24.3860
```

The error envelope decays roughly as $\sqrt{x}\,\log\gamma_H / \gamma_H$, so doubling $H$ approximately halves the error. Errors at half-integers that are very close to a recent prime power (e.g. $x = 150.5$ just past $149$, a prime) are larger than the running average because the partial sum has not yet settled after the jump.

The wall-clock time scales linearly with both $N$ and $H$: the `ms / pair` column is roughly constant, confirming $O(N \cdot H)$.

## What this verifies (and what it doesn't)

**Verifies.**

- The forward pass `x + sum(head_outputs) + bias = psi(x)` reproduces the prime-counting function to within the truncation envelope predicted by the explicit-formula tail bound.
- The vectorised computation is $O(N \cdot H)$ in both operations and wall-clock time.
- Conjugate-pair doubling (the factor of $-2$ in front of `Re[head_complex]`) is essential — removing it halves the signal.

**Does not verify.**

- The fine-structure-constant cutoff $\gamma_{\max} = 2\pi/\alpha$ (an open question — see Chapter 7).
- The $\varphi$-ladder structure of partial cumulative rotations (also open — see Chapter 7 §7.3).
- Generalisation to non-positional tasks. The demo is for the prime-counting function only.
