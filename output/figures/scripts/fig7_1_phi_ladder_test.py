#!/usr/bin/env python3
"""
Figure 7.1 - Design of the phi-ladder test.

Panel A: cumulative rotation Theta(N; x) = sum [gamma_n log x -
         arctan(2 gamma_n)] mod 2 pi, as N varies, for x = 100.
Panel B: psi error |psi_N(x) - psi(x)| as N varies, with the eight
         smallest local minima marked.
Panel C: at those local minima, cos(Theta_k) plotted against k
         (orange dots = the measurements).  Two reference curves:
            - phi-ladder hypothesis: phi^{-k}  (gold)
            - null (1/k decay)                 (grey)
         The test asks which reference the empirical points match
         when extended to many minima across many x values.

NOTE: this figure shows ONE position (x = 100) and a small number of
minima.  The text (Ch 7) is explicit that the proper test would
extend across many x and many k.  This figure is the *design* of the
test, not its conclusion.
"""
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, RED, TEAL,
                      VIOLET, MUTED, GRID, PHI)
from zeros_cache import (load_gammas, head_contributions, smooth,
                          chebyshev_psi)

apply_style()

X = 100.0
N = 620
gammas = load_gammas(N)

log_x = np.log(X)
intrinsic = gammas * log_x - np.arctan(2 * gammas)
Theta = np.cumsum(intrinsic)
Theta_mod = Theta % (2 * np.pi)

# psi error at each truncation
h = head_contributions(X, gammas)
partial_psi = smooth(X) + np.cumsum(h)
psi_true = chebyshev_psi(X)
err = np.abs(partial_psi - psi_true)

# Find local minima of err (strict local minima)
N_range = np.arange(1, N + 1)
is_local_min = np.zeros(N, dtype=bool)
is_local_min[1:-1] = (err[1:-1] < err[:-2]) & (err[1:-1] < err[2:])
mins_idx = np.where(is_local_min)[0]
# Sort by error magnitude, take the K smallest
K = 8
order = np.argsort(err[mins_idx])
top_K = sorted(mins_idx[order[:K]].tolist())   # ordered by N
top_K = np.array(top_K)

cos_thetas = np.cos(Theta_mod[top_K])

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

# ============================================================
# Panel A: cumulative rotation mod 2 pi
# ============================================================
axA = axes[0]
panel_label(axA, "A")
axA.plot(N_range, Theta_mod, color=VIOLET, lw=1.2, alpha=0.75)
# Mark pi/2 grid lines
for k in range(5):
    axA.axhline(k * np.pi/2, color=INK_SOFT, ls=":", lw=0.6, alpha=0.6)
axA.set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
axA.set_yticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
axA.set_xlabel(r"$N$")
axA.set_ylabel(r"$\Theta(N; x) \;\mathrm{mod}\; 2\pi$")
axA.set_title(r"Cumulative head rotation at $x = 100$",
              fontsize=11)
# mark top-K minima as vertical dotted lines
for n_min in top_K:
    axA.axvline(n_min + 1, color=GOLD_DARK, ls=":", lw=0.7, alpha=0.7)
axA.grid(True, color=GRID, lw=0.5, alpha=0.55, axis="x")
axA.set_axisbelow(True)
axA.spines["left"].set_color(INK); axA.spines["bottom"].set_color(INK)

# ============================================================
# Panel B: psi error with local minima marked
# ============================================================
axB = axes[1]
panel_label(axB, "B")
axB.semilogy(N_range, np.maximum(err, 1e-7), color=RED, lw=1.0, alpha=0.8)
axB.scatter(top_K + 1, np.maximum(err[top_K], 1e-7),
            s=70, marker="v", color=GOLD_DARK, edgecolor=INK,
            linewidth=1.0, zorder=5,
            label=fr"$K = {K}$ smallest local minima")
for k_ord, n_min in enumerate(top_K, start=1):
    axB.annotate(f"$N_{{{k_ord}}}^*$", (n_min + 1, err[n_min]),
                 textcoords="offset points", xytext=(2, -10),
                 fontsize=8, color=GOLD_DARK)
axB.set_xlabel(r"$N$")
axB.set_ylabel(r"$|\psi_N(x) - \psi(x)|$")
axB.set_title(r"$\psi$ error with local minima",
              fontsize=11)
axB.legend(loc="upper right", fontsize=9, facecolor="white",
           framealpha=0.94)
axB.grid(True, color=GRID, lw=0.5, alpha=0.55, which="both")
axB.set_axisbelow(True)
axB.spines["left"].set_color(INK); axB.spines["bottom"].set_color(INK)

# ============================================================
# Panel C: cos(Theta_k) vs k
# ============================================================
axC = axes[2]
panel_label(axC, "C")
k_arr = np.arange(1, K + 1)
phi_ref = PHI ** (-k_arr)
null_ref = 1.0 / k_arr

axC.plot(k_arr, phi_ref, "o-", color=GOLD_DARK, lw=2.0, ms=8,
         label=r"$\varphi$-ladder hypothesis  $\cos\theta_k = \varphi^{-k}$")
axC.plot(k_arr, null_ref, "s-", color=MUTED, lw=1.4, ms=6, alpha=0.7,
         label=r"null  $\cos\theta_k = 1/k$")
axC.scatter(k_arr, np.abs(cos_thetas), s=110, marker="X",
            color=RED, edgecolor=INK, linewidth=1.0, zorder=6,
            label=r"$|\cos\Theta(N_k^*)|$  (this $x$, this $N_{\max}$)")
axC.axhline(0.0, color=INK_SOFT, lw=0.6, ls=":")

axC.set_xlabel(r"local-minimum index  $k$")
axC.set_ylabel(r"$|\cos\Theta_k|$")
axC.set_title(r"$\varphi$-ladder test at one $x$  (full test: many $x$)",
              fontsize=11)
axC.legend(loc="upper right", fontsize=8.5, facecolor="white",
           framealpha=0.94)
axC.grid(True, color=GRID, lw=0.5, alpha=0.55)
axC.set_axisbelow(True)
axC.set_xticks(k_arr)
axC.spines["left"].set_color(INK); axC.spines["bottom"].set_color(INK)

# A clear "this is just the design" annotation
axC.text(0.5, -0.18,
         ("Single-x snapshot.  Full test (Ch 7 §7.3) requires many "
          "$x$, larger $K$, and a phase-unwrapping procedure."),
         transform=axC.transAxes,
         fontsize=8.5, color=INK_SOFT, style="italic",
         ha="center", va="top")

fig.suptitle(r"Designing the $\varphi$-ladder test (not yet run as a full experiment)",
             fontsize=14, fontweight="bold", y=1.02)

save_fig("fig7_1_phi_ladder_test")
