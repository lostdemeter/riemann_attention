# Demo 2: Softmax vs Signed Weights

Reproduces the Chapter 5 experiment showing that softmax-positive attention weights cannot represent the oscillating target $\psi(x) - \mathrm{smooth}(x)$, while signed weights (the actual explicit-formula sum) do.

## Run

```bash
python3 softmax_vs_signed.py
```

Requires `numpy`, `scipy`, and the cached zero table at `../../figures/scripts/gammas_620.npy`.

## What it does

1. **Target.** Compute $\psi(x) - \mathrm{smooth}(x)$ on half-integers $x \in \{10.5, 11.5, \dots, 200.5\}$ (half-integers avoid the prime-power discontinuities of $\psi$).
2. **Signed prediction.** Sum the actual per-head contributions $h_n(x) = -2\sqrt{x}\,\mathrm{Re}[\,e^{i\gamma_n \log x}/(\tfrac12 + i\gamma_n)]$ across $H = 620$ heads.
3. **Softmax-positive prediction.** Take $|h_n(x)|$, weight by uniform $p_n = 1/H$ (max-entropy softmax), multiply by a best-fit scalar $A$ chosen by least-squares.
4. **Compare** the max and mean absolute errors of the two methods.

## Expected output

```
================================================================
  Softmax vs signed weights
================================================================

Loading 620 non-trivial zero pairs ...
Evaluating on 191 half-integer positions x in [10.5, 200.5]

Method                              max |err|    mean |err|
------------------------------------------------------------
Signed (explicit formula)            5.7411e-01    1.2745e-01
Softmax-positive (best A)            8.1735e+00    1.6831e+00

Best-fit softmax scale  A* = 5.3529
Max-error ratio  (softmax / signed) = 14.2x
Mean-error ratio (softmax / signed) = 13.2x
```

## Why softmax-positive necessarily fails

The target $\psi(x) - \mathrm{smooth}(x)$ oscillates between negative and positive values as $x$ sweeps through the primes. The softmax-positive prediction

$$\hat\psi(x) \;=\; A \sum_n p_n \, |h_n(x)|, \qquad p_n \ge 0, \quad \sum p_n = 1,$$

is a positive linear combination of positive basis functions, hence non-negative everywhere (when $A > 0$) or non-positive everywhere (when $A < 0$). It cannot reproduce a function that changes sign.

Signed weights — where each $h_n(x)$ carries its own sign — allow *destructive interference*. The amplitudes cancel between heads whose phases align oppositely, and the sum reproduces the target's oscillation.

This is not an artefact of our particular softmax choice. Any content-independent positive-weight scheme has the same failure mode. The only way to recover signed cancellation in a softmax framework is to make the weights **content-dependent** ($p_n(x)$ depending on the query), which is what standard $Q \cdot K$ attention does — but at $O(N^2)$ cost.

## Caveat

This demo establishes that **position-only** softmax attention cannot reproduce the explicit formula. It does not establish that softmax attention in general is "wrong" for language modelling — content-dependent softmax is a different beast and works on different tasks. The point is narrower: for the specific class of problems the explicit formula models, signed weights are necessary and softmax positivity is structurally incompatible.

Whether similar "interference-requiring" structure exists in language tasks is an empirical question; Chapter 5 §5.4 proposes the architecture experiment that would settle it.
