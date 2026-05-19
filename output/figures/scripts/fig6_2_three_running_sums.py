#!/usr/bin/env python3
"""
Figure 6.2 - Three running sums at x = 100.

Panel A: sum_{n=1..N} 2*Re[f_n(x)]   (the doubled-real / conjugate-pair sum)
         converges conditionally to psi(x) - smooth(x).
Panel B: sum_{n=1..N} Im[f_n(x)]     (imaginary projection)
         converges (each term ~ 1/gamma_n).
Panel C: sum_{n=1..N} gamma_n * Im[f_n(x)]    (gamma-weighted antisym)
         terms are O(1), running sum drifts O(sqrt(N)).

The point of this figure is to be precise: only the doubled-real sum
is in the actual explicit formula.  The other two are diagnostic sums
that conjugate pairing makes structurally irrelevant.
"""
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, RED, TEAL,
                      VIOLET, MUTED, GRID)
from zeros_cache import (load_gammas, complex_contributions,
                          chebyshev_psi, smooth)

apply_style()

X = 100.0
N = 620
gammas = load_gammas(N)
f = complex_contributions(X, gammas)
N_range = np.arange(1, N + 1)

sum_2re = np.cumsum(2.0 * f.real)
sum_im = np.cumsum(f.imag)
sum_gIm = np.cumsum(gammas * f.imag)

# Target for panel A:
# sum h_n = -2 sqrt(x) sum Re[f_n], and psi - smooth = -2 sqrt(x) * (sum 2 Re[f])/2
# So sum 2 Re[f] = - (psi - smooth) / sqrt(x).
sqrt_x = np.sqrt(X)
target_2re = -(chebyshev_psi(X) - smooth(X)) / sqrt_x

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# ============================================================
# Panel A: doubled-real (the formula's sum)
# ============================================================
axA = axes[0]
panel_label(axA, "A")
axA.plot(N_range, sum_2re, color=GOLD_DARK, lw=1.4)
axA.axhline(target_2re, color=INK, lw=1.4, ls="-",
            label=fr"$-(\psi - \mathrm{{smooth}})/\sqrt{{x}} = {target_2re:+.3f}$")
axA.fill_between(N_range, sum_2re, target_2re, alpha=0.10, color=GOLD)
axA.set_xlabel(r"$N$")
axA.set_ylabel(r"$\sum_{n=1}^{N} 2\,\mathrm{Re}[f_n(x)]$")
axA.set_title(r"the formula's sum: converges conditionally",
              fontsize=11)
axA.legend(loc="lower right", fontsize=9, facecolor="white",
           framealpha=0.94)
axA.grid(True, color=GRID, lw=0.5, alpha=0.55)
axA.set_axisbelow(True)
axA.spines["left"].set_color(INK); axA.spines["bottom"].set_color(INK)

# ============================================================
# Panel B: bare imaginary sum
# ============================================================
axB = axes[1]
panel_label(axB, "B")
axB.plot(N_range, sum_im, color=TEAL, lw=1.4)
axB.axhline(sum_im[-1], color=INK, lw=1.0, ls=":",
            label=fr"value at $N = {N}$: ${sum_im[-1]:+.3f}$")
axB.fill_between(N_range, sum_im, 0, alpha=0.10, color=TEAL)
axB.set_xlabel(r"$N$")
axB.set_ylabel(r"$\sum_{n=1}^{N} \mathrm{Im}[f_n(x)]$")
axB.set_title(r"imaginary projection: also converges",
              fontsize=11)
axB.legend(loc="lower right", fontsize=9, facecolor="white",
           framealpha=0.94)
axB.grid(True, color=GRID, lw=0.5, alpha=0.55)
axB.set_axisbelow(True)
axB.spines["left"].set_color(INK); axB.spines["bottom"].set_color(INK)

# ============================================================
# Panel C: gamma-weighted antisymmetric (drifts O(sqrt N))
# ============================================================
axC = axes[2]
panel_label(axC, "C")
axC.plot(N_range, sum_gIm, color=RED, lw=1.4)
# Reference sqrt(N) envelope (matched to one standard deviation of partials)
env = np.sqrt(N_range) * (np.std(gammas * f.imag) /
                          np.sqrt(np.mean((gammas*f.imag)**2)) *
                          np.sqrt(np.mean((gammas*f.imag)**2)))
# A cleaner reference: rms of running sum should grow as
# sigma * sqrt(N) where sigma = std of single-term distribution
sigma1 = np.std(gammas * f.imag)
axC.plot(N_range, +sigma1 * np.sqrt(N_range), ls="--", color=INK_SOFT,
         lw=1.0, alpha=0.8,
         label=fr"$\pm\sigma\sqrt{{N}}$ envelope  ($\sigma = {sigma1:.2f}$)")
axC.plot(N_range, -sigma1 * np.sqrt(N_range), ls="--", color=INK_SOFT,
         lw=1.0, alpha=0.8)
axC.fill_between(N_range, sum_gIm, 0, alpha=0.10, color=RED)
axC.set_xlabel(r"$N$")
axC.set_ylabel(r"$\sum_{n=1}^{N} \gamma_n \cdot \mathrm{Im}[f_n(x)]$")
axC.set_title(r"$\gamma$-weighted antisym: terms $O(1)$, drifts $\sim\sqrt{N}$",
              fontsize=11)
axC.legend(loc="lower right", fontsize=9, facecolor="white",
           framealpha=0.94)
axC.grid(True, color=GRID, lw=0.5, alpha=0.55)
axC.set_axisbelow(True)
axC.spines["left"].set_color(INK); axC.spines["bottom"].set_color(INK)

fig.suptitle(r"Three running sums: only (A) appears in the explicit formula",
             fontsize=14, fontweight="bold", y=1.02)

save_fig("fig6_2_three_running_sums")
