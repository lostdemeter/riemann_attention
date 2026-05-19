#!/usr/bin/env python3
"""
Figure 4.1 - Empirical scaling of Riemann attention.

Panel A: wall-clock time vs position count N at fixed H = 500
Panel B: wall-clock time vs head count H at fixed N = 1000

Both panels should be linear; the slope of A is per-position cost (prop H),
the slope of B is per-head cost (prop N).  A dashed reference line in
each panel shows the theoretical O(N*H) slope inferred from the
smallest data point.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, RED, TEAL,
                      VIOLET, MUTED, GRID)
from zeros_cache import load_gammas

apply_style()

gammas = load_gammas(500)


def forward_pass(xs: np.ndarray, gammas_used: np.ndarray) -> np.ndarray:
    """Vectorised Riemann attention forward pass over many positions."""
    # xs shape: (N,), gammas shape: (H,)
    log_x = np.log(xs)[:, None]                # (N, 1)
    sqrt_x = np.sqrt(xs)[:, None]              # (N, 1)
    g = gammas_used[None, :]                   # (1, H)
    f = np.exp(1j * g * log_x) / (0.5 + 1j * g)   # (N, H)
    head_real = -2.0 * sqrt_x * f.real         # (N, H)
    attention = head_real.sum(axis=1)          # (N,)
    bias = -np.log(2*np.pi) - 0.5 * np.log(1 - xs**(-2))
    return xs + attention + bias


def time_it(func, n_repeats=3):
    """Median wall-clock of func() over n_repeats runs."""
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


# warm up numpy
_ = forward_pass(np.linspace(10, 100, 64), gammas[:128])

# ============================================================
# Panel A: scaling with N, fixed H = 500
# ============================================================
H_fix = 500
Ns = np.array([100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000])
times_A = np.empty_like(Ns, dtype=float)
for i, N in enumerate(Ns):
    xs = np.linspace(10.0, 10.0 + N - 1, N)
    times_A[i] = time_it(lambda: forward_pass(xs, gammas[:H_fix]))

# ============================================================
# Panel B: scaling with H, fixed N = 1000
# ============================================================
N_fix = 1000
xs_fix = np.linspace(10.0, 1009.0, N_fix)
Hs = np.array([10, 20, 50, 100, 200, 500])
times_B = np.empty_like(Hs, dtype=float)
for i, H in enumerate(Hs):
    times_B[i] = time_it(lambda: forward_pass(xs_fix, gammas[:H]))

fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.0))

# ----- panel A -----
panel_label(axA, "A")
axA.loglog(Ns, times_A * 1000, "o-", color=GOLD_DARK, lw=1.8, ms=7,
           label=fr"empirical  ($H = {H_fix}$)")
# theoretical slope through smallest point
ref_ms = times_A[0] * 1000 * Ns / Ns[0]
axA.loglog(Ns, ref_ms, ls="--", color=INK_SOFT, lw=1.2,
           label=r"$O(N)$  (theoretical, $N \cdot H$)")
axA.set_xlabel(r"position count  $N$")
axA.set_ylabel(r"wall-clock time  (ms)")
axA.set_title("Panel A: scaling with $N$  ($H = 500$ heads)",
              fontsize=12)
axA.legend(loc="lower right", fontsize=9.5, facecolor="white",
           framealpha=0.94)
axA.grid(True, which="both", color=GRID, lw=0.5, alpha=0.55)
axA.set_axisbelow(True)
axA.spines["left"].set_color(INK); axA.spines["bottom"].set_color(INK)

# ----- panel B -----
panel_label(axB, "B")
axB.loglog(Hs, times_B * 1000, "o-", color=TEAL, lw=1.8, ms=7,
           label=fr"empirical  ($N = {N_fix}$)")
ref_ms = times_B[0] * 1000 * Hs / Hs[0]
axB.loglog(Hs, ref_ms, ls="--", color=INK_SOFT, lw=1.2,
           label=r"$O(H)$  (theoretical, $N \cdot H$)")
axB.set_xlabel(r"head count  $H$")
axB.set_ylabel(r"wall-clock time  (ms)")
axB.set_title("Panel B: scaling with $H$  ($N = 1000$ positions)",
              fontsize=12)
axB.legend(loc="lower right", fontsize=9.5, facecolor="white",
           framealpha=0.94)
axB.grid(True, which="both", color=GRID, lw=0.5, alpha=0.55)
axB.set_axisbelow(True)
axB.spines["left"].set_color(INK); axB.spines["bottom"].set_color(INK)

# Add inline annotation showing the slope match
slope_A = np.polyfit(np.log(Ns), np.log(times_A), 1)[0]
slope_B = np.polyfit(np.log(Hs), np.log(times_B), 1)[0]
axA.text(0.02, 0.94,
         fr"measured slope $= {slope_A:.2f}$ (target $1.00$)",
         transform=axA.transAxes, fontsize=9.5, color=INK_SOFT,
         style="italic", va="top",
         bbox=dict(boxstyle="round,pad=0.22", fc="white",
                   ec=INK_SOFT, lw=0.7))
axB.text(0.02, 0.94,
         fr"measured slope $= {slope_B:.2f}$ (target $1.00$)",
         transform=axB.transAxes, fontsize=9.5, color=INK_SOFT,
         style="italic", va="top",
         bbox=dict(boxstyle="round,pad=0.22", fc="white",
                   ec=INK_SOFT, lw=0.7))

fig.suptitle(r"Riemann attention scales as $O(N \cdot H)$",
             fontsize=15, fontweight="bold", y=1.02)

save_fig("fig4_1_complexity_scaling")
