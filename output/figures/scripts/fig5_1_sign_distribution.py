#!/usr/bin/env python3
"""
Figure 5.1 - Sign distribution of head contributions.

Panel A: histogram of h_n(x) for the first 500 conjugate-pair heads
         at x = 100.  Roughly symmetric around zero; ~49/51 +/-
         split; mean ~ 0, mean |h| > 0.
Panel B: running sum sum_{n=1..N} h_n(x) as N increases.
         Oscillates with progressively smaller amplitude
         (destructive interference).
"""
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, RED, TEAL,
                      VIOLET, MUTED, GRID)
from zeros_cache import load_gammas, head_contributions

apply_style()

X = 100.0
N = 500
gammas = load_gammas(N)
h = head_contributions(X, gammas)

frac_pos = np.mean(h > 0)
frac_neg = np.mean(h < 0)
mean_h = h.mean()
mean_abs = np.abs(h).mean()

fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.0))

# ============================================================
# Panel A: histogram
# ============================================================
panel_label(axA, "A")

# Two-color histogram: positive vs negative
bins = np.linspace(-1.7, 1.7, 41)
neg_mask = h < 0
pos_mask = h > 0
axA.hist(h[neg_mask], bins=bins, color=RED, alpha=0.55,
         edgecolor=INK, linewidth=0.4,
         label=fr"$h_n < 0$  ({np.sum(neg_mask)} heads, "
               fr"{100*frac_neg:.1f}%)")
axA.hist(h[pos_mask], bins=bins, color=TEAL, alpha=0.55,
         edgecolor=INK, linewidth=0.4,
         label=fr"$h_n > 0$  ({np.sum(pos_mask)} heads, "
               fr"{100*frac_pos:.1f}%)")
axA.axvline(0.0, color=INK, lw=1.0, alpha=0.7)
axA.axvline(mean_h, color=GOLD_DARK, ls="--", lw=1.5,
            label=fr"mean = ${mean_h:+.4f}$")

axA.set_xlabel(r"head contribution  $h_n(100)$")
axA.set_ylabel("count")
axA.set_title(fr"Sign distribution: 49% positive, 51% negative",
              fontsize=12)
axA.legend(loc="upper right", fontsize=9, facecolor="white",
           framealpha=0.94)
axA.grid(True, color=GRID, lw=0.5, alpha=0.55, axis="y")
axA.set_axisbelow(True)
axA.spines["left"].set_color(INK); axA.spines["bottom"].set_color(INK)

# inline summary box
axA.text(0.02, 0.97,
         (fr"mean$\,h_n = {mean_h:+.4f}$" + "\n" +
          fr"mean$\,|h_n| = {mean_abs:.4f}$" + "\n" +
          fr"ratio $= {abs(mean_h)/mean_abs:.3f}$"),
         transform=axA.transAxes, fontsize=8.5, color=INK,
         va="top", ha="left",
         bbox=dict(boxstyle="round,pad=0.30",
                   fc="white", ec=INK_SOFT, lw=0.7))

# ============================================================
# Panel B: running sum
# ============================================================
panel_label(axB, "B")

running = np.cumsum(h)
target = -np.log(2*np.pi) - 0.5 * np.log(1 - X**(-2)) + 100 - 100 + 0  # 0
# Target: psi(100) - 100 + log(2 pi) + (1/2) log(...) =
#  the conjugate-pair sum should converge to psi - smooth = a finite value.
from zeros_cache import chebyshev_psi, smooth
psi_target = chebyshev_psi(X) - smooth(X)

axB.plot(np.arange(1, N+1), running, color=GOLD_DARK, lw=1.4)
axB.axhline(psi_target, color=INK, lw=1.4, ls="-",
            label=fr"$\psi(100) - \mathrm{{smooth}}(100) = {psi_target:+.4f}$")
axB.fill_between(np.arange(1, N+1), running, psi_target,
                 where=(running >= psi_target), color=RED, alpha=0.10,
                 interpolate=True)
axB.fill_between(np.arange(1, N+1), running, psi_target,
                 where=(running < psi_target), color=TEAL, alpha=0.10,
                 interpolate=True)
axB.set_xlabel(r"$N$")
axB.set_ylabel(r"$\sum_{n=1}^{N} h_n(100)$")
axB.set_title(r"Running sum oscillates and converges",
              fontsize=12)
axB.legend(loc="upper right", fontsize=9, facecolor="white",
           framealpha=0.94)
axB.grid(True, color=GRID, lw=0.5, alpha=0.55)
axB.set_axisbelow(True)
axB.spines["left"].set_color(INK); axB.spines["bottom"].set_color(INK)

fig.suptitle("Signed head contributions cancel by destructive interference",
             fontsize=15, fontweight="bold", y=1.02)

save_fig("fig5_1_sign_distribution")
