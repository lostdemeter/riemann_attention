#!/usr/bin/env python3
"""
Figure 6.1 - The complex per-head contributions in the complex plane.

At x = 100, plot f_n(x) = exp(i gamma_n log x) / (1/2 + i gamma_n) for
n = 1, ..., 500 as scatter points in the complex plane.

Overlay:
  - cumulative walk sum_{n=1..N} f_n
  - real-axis projection ("H" filter): sum of Re(f_n)
  - imaginary-axis projection ("V" filter): sum of Im(f_n)
  - 45-degree result (the doubled-real / conjugate-pair sum): 2 * sum Re(f_n)

The three readouts show the three-polarizer pedagogy concretely.
"""
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, RED, TEAL,
                      VIOLET, MUTED, GRID, PAPER)
from zeros_cache import load_gammas, complex_contributions

apply_style()

X = 100.0
N = 500
gammas = load_gammas(N)
f = complex_contributions(X, gammas)
walk = np.cumsum(f)

# Final readouts
sum_re = walk.real[-1]
sum_im = walk.imag[-1]
sum_45 = 2 * sum_re  # the conjugate-pair (doubled real) sum

fig, ax = plt.subplots(figsize=(10.5, 8.5))

# scatter points - color by n
n_arr = np.arange(1, N + 1)
sc = ax.scatter(f.real, f.imag, c=n_arr, cmap="viridis", s=14,
                alpha=0.55, edgecolors="none", zorder=3)

# axes through origin
ax.axhline(0, color=INK, lw=0.6, alpha=0.5)
ax.axvline(0, color=INK, lw=0.6, alpha=0.5)

# the cumulative walk
ax.plot(walk.real, walk.imag, color=GOLD_DARK, lw=1.6, alpha=0.75,
        label="cumulative walk  $\\sum_{n=1}^{N} f_n(x)$")

# Final readout
ax.scatter([sum_re], [sum_im], s=120, marker="*", color=GOLD_DARK,
           edgecolor=INK, lw=1.0, zorder=6,
           label=fr"final  $\sum = {sum_re:+.3f}{sum_im:+.3f}i$")

# Projection lines from final to axes
ax.plot([sum_re, sum_re], [0, sum_im], color=TEAL, ls=":", lw=1.4,
        alpha=0.8, zorder=4)
ax.plot([0, sum_re], [sum_im, sum_im], color=RED, ls=":", lw=1.4,
        alpha=0.8, zorder=4)

# Projection markers
ax.scatter([sum_re], [0], s=110, marker="|", color=RED, lw=2.4,
           zorder=5,
           label=fr"$|H\rangle$ projection  $= {sum_re:+.3f}$  (half signal)")
ax.scatter([0], [sum_im], s=110, marker="_", color=TEAL, lw=2.4,
           zorder=5,
           label=fr"$|V\rangle$ projection  $= {sum_im:+.3f}$")

# The 45-degree (conjugate-pair) readout: doubled real
ax.scatter([2 * sum_re], [0], s=180, marker="D", color=GOLD,
           edgecolor=INK, lw=1.0, zorder=6,
           label=fr"$|45\degree\rangle$ readout (doubled)  $= {sum_45:+.3f}$")
ax.annotate("", xy=(2 * sum_re, 0), xytext=(sum_re, 0),
            arrowprops=dict(arrowstyle="->", color=GOLD_DARK, lw=2.0),
            zorder=5)

# colorbar for head index
cb = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
cb.set_label("head index  $n$", fontsize=9.5)
cb.ax.tick_params(labelsize=8)

ax.set_xlabel(r"$\mathrm{Re}\,f_n(x)$  and  $\mathrm{Re}\,\sum f_n$")
ax.set_ylabel(r"$\mathrm{Im}\,f_n(x)$  and  $\mathrm{Im}\,\sum f_n$")
ax.set_title(r"Per-head complex contributions and the three polarizer projections",
             fontsize=13)
ax.set_aspect("equal")
ax.set_xlim(-0.30, 0.30)
ax.set_ylim(-0.30, 0.30)
ax.legend(loc="upper left", fontsize=8.5, facecolor="white",
          framealpha=0.94, ncol=1)
ax.grid(True, color=GRID, lw=0.5, alpha=0.55)
ax.set_axisbelow(True)
ax.spines["left"].set_color(INK); ax.spines["bottom"].set_color(INK)

# Caption-style sub-title
ax.text(0.5, -0.13,
        (r"$|H\rangle$ (real) captures half the signal; "
         r"$|V\rangle$ (imaginary) is harmless; "
         r"$|45\degree\rangle$ (conjugate pair $= 2\,\mathrm{Re}\,f$) gives the full signal"),
        transform=ax.transAxes,
        fontsize=10, color=INK_SOFT, style="italic",
        ha="center", va="top")

save_fig("fig6_1_polarizer_diagram")
