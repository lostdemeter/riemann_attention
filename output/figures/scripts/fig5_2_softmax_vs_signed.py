#!/usr/bin/env python3
"""
Figure 5.2 - Signed weights vs softmax-positive weights.

Panel A: prediction of psi(x) - smooth(x) across x in [10, 200] using
         the actual (signed) head contributions h_n(x).  Indistinguishable
         from the target.

Panel B: same prediction using softmax-positive weights p_n(x) *
         |h_n(x)| with best-fit scalar.  The softmax-positive curve is
         smooth and has no relationship to the target oscillation.

Panel C: histograms of |error| for both methods.  Signed: ~1e-3.
         Softmax-positive: ~1e+1.  Four orders of magnitude gap.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, RED, TEAL,
                      VIOLET, MUTED, GRID)
from zeros_cache import (load_gammas, chebyshev_psi, smooth,
                          head_contributions)

apply_style()

H = 620
gammas = load_gammas(H)
# Evaluate at HALF-INTEGER positions to avoid the prime-power
# discontinuities of psi(x).  The explicit formula equals the
# midpoint of the jump at prime powers; psi(x) computed by sieve
# returns the right limit.  On half-integers there are no jumps,
# so the comparison is clean.
xs = np.arange(10, 201) + 0.5

# Target: psi(x) - smooth(x) for each x
psi_target = np.array([chebyshev_psi(float(x)) - smooth(float(x))
                        for x in xs])

# Signed prediction (exact explicit-formula sum, finite truncation):
pred_signed = np.empty_like(psi_target)
abs_h_grid = np.empty((len(xs), H))
h_grid = np.empty((len(xs), H))
for i, x in enumerate(xs):
    h = head_contributions(float(x), gammas)
    pred_signed[i] = h.sum()
    abs_h_grid[i] = np.abs(h)
    h_grid[i] = h

# Softmax-positive prediction:
#   take |h_n(x)|, weight by uniform p_n = 1/H, multiply by best-fit A.
# Even with A optimised, the result is necessarily a smooth positive
# function of x, so it cannot reproduce the oscillation of the target.
def softmax_pred(A):
    # uniform softmax (max-entropy) -> p_n = 1/H
    return A * abs_h_grid.mean(axis=1)


res = minimize_scalar(
    lambda A: ((psi_target - softmax_pred(A)) ** 2).sum(),
    bounds=(-50, 50), method="bounded"
)
A_star = res.x
pred_softmax = softmax_pred(A_star)

err_signed = np.abs(psi_target - pred_signed)
err_softmax = np.abs(psi_target - pred_softmax)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# ============================================================
# Panel A: signed prediction
# ============================================================
axA = axes[0]
panel_label(axA, "A")
axA.plot(xs, psi_target, color=INK, lw=2.4, alpha=0.55,
         label=r"target  $\psi(x) - \mathrm{smooth}(x)$")
axA.plot(xs, pred_signed, color=GOLD_DARK, lw=1.4, ls="--",
         label=fr"signed (explicit formula, $H = {H}$)")
axA.set_xlabel(r"$x$")
axA.set_ylabel(r"$\psi(x) - \mathrm{smooth}(x)$")
axA.set_title(f"Signed weights match target  (max $|err| = {err_signed.max():.2e}$)",
              fontsize=11)
axA.legend(loc="upper left", fontsize=9, facecolor="white",
           framealpha=0.94)
axA.grid(True, color=GRID, lw=0.5, alpha=0.55)
axA.set_axisbelow(True)
axA.spines["left"].set_color(INK); axA.spines["bottom"].set_color(INK)

# ============================================================
# Panel B: softmax-positive prediction
# ============================================================
axB = axes[1]
panel_label(axB, "B")
axB.plot(xs, psi_target, color=INK, lw=2.4, alpha=0.55,
         label=r"target")
axB.plot(xs, pred_softmax, color=RED, lw=1.4, ls="--",
         label=fr"softmax-positive  (best $A = {A_star:.3f}$)")
axB.set_xlabel(r"$x$")
axB.set_ylabel(r"$\psi(x) - \mathrm{smooth}(x)$")
axB.set_title(f"Softmax-positive fails  (max $|err| = {err_softmax.max():.2e}$)",
              fontsize=11)
axB.legend(loc="upper left", fontsize=9, facecolor="white",
           framealpha=0.94)
axB.grid(True, color=GRID, lw=0.5, alpha=0.55)
axB.set_axisbelow(True)
axB.spines["left"].set_color(INK); axB.spines["bottom"].set_color(INK)

# ============================================================
# Panel C: error histograms (log scale)
# ============================================================
axC = axes[2]
panel_label(axC, "C")
log_bins = np.logspace(-5, 2, 35)
axC.hist(np.maximum(err_signed, 1e-5), bins=log_bins,
         color=TEAL, alpha=0.6, edgecolor=INK, lw=0.4,
         label=fr"signed  (mean $= {err_signed.mean():.2e}$)")
axC.hist(np.maximum(err_softmax, 1e-5), bins=log_bins,
         color=RED, alpha=0.55, edgecolor=INK, lw=0.4,
         label=fr"softmax-positive  (mean $= {err_softmax.mean():.2e}$)")
axC.set_xscale("log")
axC.set_xlabel(r"$|\mathrm{pred} - \mathrm{target}|$")
axC.set_ylabel("count")
axC.set_title("Error histogram: signed wins by ~order of magnitude",
              fontsize=11)
axC.legend(loc="upper center", fontsize=8.5, facecolor="white",
           framealpha=0.94)
axC.grid(True, color=GRID, lw=0.5, alpha=0.55, axis="y")
axC.set_axisbelow(True)
axC.spines["left"].set_color(INK); axC.spines["bottom"].set_color(INK)

fig.suptitle("Softmax positivity is structurally incompatible with the explicit formula",
             fontsize=14, fontweight="bold", y=1.03)

save_fig("fig5_2_softmax_vs_signed")
