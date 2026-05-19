#!/usr/bin/env python3
"""
02_softmax_vs_signed_demo  —  Reproduces the Chapter 5 experiment.

Compares two ways of combining per-head magnitudes |h_n(x)|:

  (a) signed  — use the actual h_n(x) with their signs.
  (b) softmax-positive — use |h_n(x)| times softmax(scores) times a
      best-fit scalar A.  Because |h_n| >= 0 and the softmax weights
      are >= 0, the result is necessarily a positive smooth function
      and cannot reproduce the oscillating target.

We measure |psi(x) - smooth(x) - prediction(x)| on half-integers
x in {10.5, 11.5, ..., 200.5}.

Expected output:

  Signed:  max |err| ~ 0.6     mean |err| ~ 0.13
  Softmax: max |err| ~ 8.2     mean |err| ~ 1.7
  Gap:     ~14x in max,  ~13x in mean
"""
from __future__ import annotations
import os
import sys
import numpy as np
from scipy.optimize import minimize_scalar

_DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
_FIG_SCRIPTS = os.path.normpath(
    os.path.join(_DEMO_DIR, "..", "..", "figures", "scripts")
)
sys.path.insert(0, _FIG_SCRIPTS)

from zeros_cache import (load_gammas, chebyshev_psi, smooth,           # noqa: E402
                          head_contributions)


def main():
    print("=" * 64)
    print("  Softmax vs signed weights")
    print("=" * 64)

    H = 620
    print(f"\nLoading {H} non-trivial zero pairs ...")
    gammas = load_gammas(H)

    # Half-integer positions to avoid prime-power discontinuities.
    xs = np.arange(10, 201) + 0.5
    print(f"Evaluating on {len(xs)} half-integer positions "
          f"x in [{xs[0]}, {xs[-1]}]\n")

    # Targets and per-head contributions (with signs preserved).
    psi_target = np.array([chebyshev_psi(float(x)) - smooth(float(x))
                            for x in xs])
    abs_h = np.empty((len(xs), H))
    signed_pred = np.empty(len(xs))
    for i, x in enumerate(xs):
        h = head_contributions(float(x), gammas)
        signed_pred[i] = h.sum()
        abs_h[i] = np.abs(h)

    # Signed errors:
    err_signed = np.abs(psi_target - signed_pred)

    # Softmax-positive prediction: uniform p_n = 1/H, best-fit scalar A.
    # Even when A is chosen optimally by least squares, the resulting
    # function is necessarily non-negative and smooth (no oscillation).
    def softmax_pred(A):
        return A * abs_h.mean(axis=1)

    res = minimize_scalar(
        lambda A: ((psi_target - softmax_pred(A)) ** 2).sum(),
        bounds=(-50, 50), method="bounded",
    )
    A_star = res.x
    softmax_prediction = softmax_pred(A_star)
    err_softmax = np.abs(psi_target - softmax_prediction)

    # ------------------------------------------------------------
    # Headline numbers
    # ------------------------------------------------------------
    print(f"{'Method':<32}  {'max |err|':>12}  {'mean |err|':>12}")
    print("-" * 60)
    print(f"{'Signed (explicit formula)':<32}  "
          f"{err_signed.max():>12.4e}  {err_signed.mean():>12.4e}")
    print(f"{'Softmax-positive (best A)':<32}  "
          f"{err_softmax.max():>12.4e}  {err_softmax.mean():>12.4e}")
    print()
    print(f"Best-fit softmax scale  A* = {A_star:.4f}")
    print(f"Max-error ratio  (softmax / signed) = "
          f"{err_softmax.max() / err_signed.max():.1f}x")
    print(f"Mean-error ratio (softmax / signed) = "
          f"{err_softmax.mean() / err_signed.mean():.1f}x")

    # ------------------------------------------------------------
    # Why softmax-positive necessarily fails
    # ------------------------------------------------------------
    print()
    print("=" * 64)
    print("  Why softmax-positive necessarily fails")
    print("=" * 64)
    print("""
The target  psi(x) - smooth(x)  oscillates between negative and
positive values as x sweeps through the primes.  The softmax-positive
prediction is

    pred(x)  =  A * sum_n p_n * |h_n(x)|         (p_n >= 0,  sum p_n = 1)

For any fixed weights p_n and scalar A, this is a positive linear
combination of the positive basis functions |h_n(x)|.  Such a function
is non-negative everywhere when A > 0 (or non-positive everywhere when
A < 0).  It cannot reproduce a function that changes sign.

In contrast, signed weights (each h_n(x) has its own sign) allow
destructive interference between heads, which is the mechanism by
which the explicit formula reproduces the oscillating target.

(Content-dependent softmax weights p_n(x) -- i.e. true attention with
a query-key dot product -- would in principle allow signs to leak in,
but at the cost of O(N^2) complexity.  The position-only setting,
which is what gives O(N * H), is incompatible with softmax positivity.)
""")


if __name__ == "__main__":
    main()
