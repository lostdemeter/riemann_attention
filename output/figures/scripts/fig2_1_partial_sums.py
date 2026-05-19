#!/usr/bin/env python3
"""
Figure 2.1 - Partial sums of the explicit formula at x = 100.

Shows convergence of psi_N(x) = x + sum_{n=1..N} h_n(x) + bias
toward the true psi(100) = sum_{p^k <= 100} log p as N increases.

Demonstrates:
  - oscillation around the target (conditional convergence)
  - smooth approximation x - log(2 pi) - (1/2) log(1 - x^-2) is the N=0 baseline
  - error decays as N grows, reaching ~1e-3 at N=500
"""
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, RED, TEAL,
                      MUTED, GRID)
from zeros_cache import load_gammas, chebyshev_psi, smooth, head_contributions

apply_style()

X = 100.0
N_MAX = 500

gammas = load_gammas(N_MAX)
psi_true = chebyshev_psi(X)
smooth_x = smooth(X)
h = head_contributions(X, gammas)
partial = smooth_x + np.cumsum(h)
N_range = np.arange(1, N_MAX + 1)

fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.0),
                                gridspec_kw={"width_ratios": [1.6, 1.0]})

# ============================================================
# Panel A: partial sums vs N
# ============================================================
panel_label(axA, "A")

axA.plot(N_range, partial, color=GOLD_DARK, lw=1.4, alpha=0.85,
         label=r"$\psi_N(x) = x + \sum_{n=1}^{N} h_n(x) + \mathrm{bias}$")
axA.axhline(psi_true, color=INK, lw=1.6, ls="-",
            label=fr"$\psi(100) = {psi_true:.4f}$  (true)")
axA.axhline(smooth_x, color=MUTED, lw=1.0, ls=":",
            label=fr"smooth side = ${smooth_x:.2f}$  ($N = 0$ baseline)")

# shade the cancellation gap
axA.fill_between(N_range, partial, psi_true,
                 where=(partial >= psi_true), color=RED,
                 alpha=0.10, interpolate=True)
axA.fill_between(N_range, partial, psi_true,
                 where=(partial < psi_true), color=TEAL,
                 alpha=0.10, interpolate=True)

axA.set_xlabel(r"number of conjugate-pair heads  $N$")
axA.set_ylabel(r"partial sum  $\psi_N(100)$")
axA.set_title(r"Conditional convergence of the explicit formula at $x = 100$",
              fontsize=12)
axA.grid(True, color=GRID, lw=0.5, alpha=0.55)
axA.set_axisbelow(True)
axA.legend(loc="upper right", fontsize=9, facecolor="white",
           framealpha=0.94)
axA.spines["left"].set_color(INK); axA.spines["bottom"].set_color(INK)

# ============================================================
# Panel B: absolute error on log scale
# ============================================================
panel_label(axB, "B")

err = np.abs(partial - psi_true)
axB.semilogy(N_range, np.maximum(err, 1e-6), color=RED, lw=1.4)
axB.fill_between(N_range, np.maximum(err, 1e-6),
                 np.full_like(N_range, 1e-6, dtype=float),
                 color=RED, alpha=0.10)
axB.axhline(1e-3, color=INK_SOFT, ls="--", lw=0.8)
axB.text(N_MAX, 1.2e-3,
         r"$|err| = 10^{-3}$",
         ha="right", va="bottom", fontsize=8.5,
         color=INK_SOFT, style="italic")

axB.set_xlabel(r"$N$")
axB.set_ylabel(r"$|\psi_N(100) - \psi(100)|$")
axB.set_title(r"absolute error decays with $N$", fontsize=12)
axB.set_ylim(1e-5, 5)
axB.set_xlim(1, N_MAX)
axB.grid(True, color=GRID, lw=0.5, alpha=0.55, which="both")
axB.set_axisbelow(True)
axB.spines["left"].set_color(INK); axB.spines["bottom"].set_color(INK)

fig.suptitle("Partial sums converge to $\\psi(100)$ by destructive interference",
             fontsize=15, fontweight="bold", y=1.02)

save_fig("fig2_1_partial_sums")
