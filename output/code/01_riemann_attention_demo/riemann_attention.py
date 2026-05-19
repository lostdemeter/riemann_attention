#!/usr/bin/env python3
"""
01_riemann_attention_demo  —  Reference implementation.

Implements the Riemann attention forward pass: the Riemann-von Mangoldt
explicit formula written as a content-free, single-layer, RoPE-encoded
attention computation.

  psi(x) = x + sum_{n=1..H} h_n(x) - log(2 pi) - (1/2) log(1 - x^-2)

where each conjugate-pair head computes

  h_n(x) = -2 sqrt(x) Re[ exp(i gamma_n log x) / (1/2 + i gamma_n) ]

and gamma_n is the imaginary part of the n-th non-trivial zero of zeta.

Run:
  python3 riemann_attention.py

Expected output: convergence to psi(x) at multiple x values, the
sieve-truth comparison, and a small benchmark of the O(N*H) forward
pass.

Dependencies: numpy, mpmath (for zero computation on first run only;
zero table is cached as gammas_620.npy in the figures/scripts dir).
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np


# Reach the cached zero table from figures/scripts.  The cache lives
# there because the figure scripts also use it.
_DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
_FIG_SCRIPTS = os.path.normpath(
    os.path.join(_DEMO_DIR, "..", "..", "figures", "scripts")
)
sys.path.insert(0, _FIG_SCRIPTS)

from zeros_cache import load_gammas, chebyshev_psi, smooth     # noqa: E402


# =====================================================================
# Core attention class
# =====================================================================

class RiemannAttention:
    """Single-layer, content-free RoPE attention with fixed Riemann-zero
    frequencies and Lorentzian value weights.

    Each conjugate-pair head is a complex oscillator at frequency
    gamma_n in log-position space.  The forward pass evaluates psi(x)
    as a sum over heads plus a small bias from the trivial zeros.
    """

    def __init__(self, gammas: np.ndarray):
        # gammas[n] = imaginary part of the n-th non-trivial zero.
        # These are the per-head RoPE frequencies.
        self.gammas = np.asarray(gammas, dtype=float)
        # Per-head value weight: 1 / (1/2 + i gamma_n).  Lorentzian
        # magnitude, complex phase.
        self.W_V = 1.0 / (0.5 + 1j * self.gammas)
        self.H = len(self.gammas)

    def forward(self, x: float) -> float:
        """psi(x) by direct evaluation of the explicit formula."""
        x = float(x)
        # 1. Position embed (the smooth side enters as residual + bias).
        residual = x
        # 2. RoPE rotation at log-position, per-head frequency.
        log_x = np.log(x)
        rope_rot = np.exp(1j * self.gammas * log_x)
        # 3. Apply value weight and amplitude scale.
        head_complex = np.sqrt(x) * rope_rot * self.W_V
        # 4. Output projection: -2 * Re[.] (doubling from conjugate
        # pair, sign from residue calculus).
        head_real = -2.0 * head_complex.real
        # 5. Sum across heads; add bias (trivial-zero correction).
        attention = head_real.sum()
        bias = -np.log(2 * np.pi)
        if x > 1:
            bias -= 0.5 * np.log(1 - x ** (-2))
        return residual + attention + bias

    def forward_batch(self, xs: np.ndarray) -> np.ndarray:
        """Vectorised forward pass over multiple positions."""
        xs = np.asarray(xs, dtype=float)
        log_x = np.log(xs)[:, None]              # (N, 1)
        sqrt_x = np.sqrt(xs)[:, None]            # (N, 1)
        g = self.gammas[None, :]                 # (1, H)
        rope_rot = np.exp(1j * g * log_x)        # (N, H)
        head_complex = sqrt_x * rope_rot * self.W_V[None, :]  # (N, H)
        head_real = -2.0 * head_complex.real
        attention = head_real.sum(axis=1)
        bias = -np.log(2 * np.pi)
        bias_arr = bias - 0.5 * np.log(1 - xs ** (-2))
        return xs + attention + bias_arr


# =====================================================================
# Demonstration
# =====================================================================

def main():
    print("=" * 64)
    print("  Riemann Attention - reference implementation")
    print("=" * 64)

    # ---------- 1. Load zeros and instantiate the model ----------
    H = 620
    print(f"\n[1/3]  Loading first {H} non-trivial zero pairs ...")
    gammas = load_gammas(H)
    print(f"       gamma range  [{gammas[0]:.4f},  {gammas[-1]:.4f}]")
    print(f"       mean spacing {np.mean(np.diff(gammas)):.4f}")

    model = RiemannAttention(gammas)

    # ---------- 2. Convergence to psi(x) ----------
    print(f"\n[2/3]  Convergence to psi(x):")
    print(f"       (we evaluate at half-integers to avoid the prime-power")
    print(f"        discontinuities of psi)")
    print(f"\n  {'x':>8}  {'psi(x)':>12}  {'model':>12}  {'|err|':>10}")
    print(f"  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*10}")

    test_xs = [10.5, 20.5, 50.5, 100.5, 150.5, 200.5, 500.5]
    for x in test_xs:
        psi_true = chebyshev_psi(x)
        psi_pred = model.forward(x)
        err = abs(psi_pred - psi_true)
        print(f"  {x:>8.1f}  {psi_true:>12.4f}  {psi_pred:>12.4f}"
              f"  {err:>10.2e}")

    # Headline number for the README:
    x0 = 100.5
    psi_true = chebyshev_psi(x0)
    psi_pred = model.forward(x0)
    err = abs(psi_pred - psi_true)
    print(f"\n  psi({x0}) = {psi_true:.4f},  model = {psi_pred:.4f},"
          f"  |error| = {err:.1e}  at H={H}")

    # ---------- 3. O(N * H) scaling timing ----------
    print(f"\n[3/3]  Empirical O(N * H) scaling  (median of 3 runs):")
    print(f"\n  {'N':>8}  {'H':>6}  {'wall-clock (ms)':>18}  {'ms / pair':>12}")
    print(f"  {'-'*8}  {'-'*6}  {'-'*18}  {'-'*12}")

    for (N, H_used) in [(100, 100), (100, 500), (1000, 100), (1000, 500),
                        (5000, 500), (10000, 500)]:
        xs = np.linspace(10.0, 10.0 + N - 1, N) + 0.5
        # Warm up
        model_used = RiemannAttention(gammas[:H_used])
        _ = model_used.forward_batch(xs[:8])
        t = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = model_used.forward_batch(xs)
            t.append(time.perf_counter() - t0)
        ms = 1000 * np.median(t)
        print(f"  {N:>8}  {H_used:>6}  {ms:>18.3f}  {ms / (N * H_used) * 1e6:>12.4f}")

    print(f"\n{'='*64}")
    print("  Done.")
    print(f"{'='*64}")


if __name__ == "__main__":
    main()
