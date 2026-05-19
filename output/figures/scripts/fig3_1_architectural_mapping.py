#!/usr/bin/env python3
"""
Figure 3.1 - Architectural mapping diagram.

Side-by-side schematic:
  Panel A: standard RoPE transformer attention head
  Panel B: explicit-formula head (Riemann attention)

Each box in B has a counterpart in A; the components of A with no
counterpart in B (Q.K dot product, softmax, FFN, layer composition)
are greyed out.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figstyle import (apply_style, save_fig, panel_label,
                      INK, INK_SOFT, GOLD, GOLD_DARK, GOLD_SOFT,
                      RED, TEAL, VIOLET, MUTED, GRID, PAPER)

apply_style()


def box(ax, x, y, w, h, text, color, fill_alpha=0.18, fontsize=9.5,
        text_color=None, lw=1.4, hatch=None, style="normal"):
    """Draw a labelled rounded box centred on (x, y)."""
    if text_color is None:
        text_color = INK
    fc = color
    ec = color
    if style == "greyed":
        fc = MUTED
        ec = MUTED
        text_color = INK_SOFT
        fill_alpha = 0.10
    patch = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        fc=fc, ec=ec, lw=lw, alpha=1.0,
    )
    patch.set_facecolor((*plt.matplotlib.colors.to_rgb(fc), fill_alpha))
    if hatch:
        patch.set_hatch(hatch)
    ax.add_patch(patch)
    weight = "normal" if style == "greyed" else "bold"
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, fontweight=weight,
            style=("italic" if style == "greyed" else "normal"))


def arrow(ax, xy_from, xy_to, color=None, lw=1.4, ls="-"):
    if color is None:
        color = INK_SOFT
    a = FancyArrowPatch(
        xy_from, xy_to, arrowstyle="->", color=color,
        lw=lw, ls=ls, mutation_scale=14,
        shrinkA=4, shrinkB=4,
    )
    ax.add_patch(a)


fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 8.5))

# Common bounds
for ax in (axA, axB):
    ax.set_xlim(0, 10); ax.set_ylim(0, 12)
    ax.set_aspect("equal"); ax.axis("off")

# ============================================================
# Panel A: standard RoPE transformer attention
# ============================================================
panel_label(axA, "A", x=0.0, y=1.02)
axA.text(5, 11.5, "Standard RoPE attention head",
         ha="center", va="center", fontsize=12.5, fontweight="bold",
         color=INK)

# Input: token embeddings
box(axA, 5, 10.0, 4.8, 0.8, r"token embeddings  $x_1, \dots, x_N$",
    INK, fill_alpha=0.85, text_color="white")

# Q, K, V projections
box(axA, 1.6, 8.5, 1.8, 0.7, r"$W_Q$", TEAL)
box(axA, 5.0, 8.5, 1.8, 0.7, r"$W_K$", TEAL)
box(axA, 8.4, 8.5, 1.8, 0.7, r"$W_V$", TEAL)
arrow(axA, (5-1.0, 9.6), (1.6, 8.85))
arrow(axA, (5, 9.6), (5.0, 8.85))
arrow(axA, (5+1.0, 9.6), (8.4, 8.85))

# RoPE on Q and K
box(axA, 1.6, 7.1, 2.1, 0.7, r"RoPE  $e^{i\theta m}$", GOLD)
box(axA, 5.0, 7.1, 2.1, 0.7, r"RoPE  $e^{i\theta m}$", GOLD)
arrow(axA, (1.6, 8.15), (1.6, 7.45))
arrow(axA, (5.0, 8.15), (5.0, 7.45))
arrow(axA, (8.4, 8.15), (8.4, 5.6))

# Q.K dot product - greyed (no analogue in Riemann)
box(axA, 3.3, 5.6, 2.8, 0.7,
    r"$q \cdot k$  (content scores)", RED,
    style="greyed", fill_alpha=0.10)
arrow(axA, (1.6, 6.75), (2.7, 5.95), color=MUTED, lw=1.0, ls="--")
arrow(axA, (5.0, 6.75), (3.9, 5.95), color=MUTED, lw=1.0, ls="--")

# Softmax - greyed
box(axA, 3.3, 4.2, 2.8, 0.7, "softmax", RED,
    style="greyed", fill_alpha=0.10)
arrow(axA, (3.3, 5.25), (3.3, 4.55), color=MUTED, lw=1.0, ls="--")

# Aggregate (sum over j: A_ij * v_j)
box(axA, 5.5, 2.8, 4.4, 0.7,
    r"$\sum_j A_{ij}\,v_j$  (aggregate)", VIOLET)
arrow(axA, (3.3, 3.85), (5.0, 3.15))
arrow(axA, (8.4, 5.6 - 0.35), (7.4, 3.15))

# FFN, residual, layer norm - greyed
box(axA, 2.5, 1.3, 3.6, 0.6, r"FFN + LayerNorm  (next layer)",
    INK, style="greyed", fill_alpha=0.10)
arrow(axA, (4.5, 2.45), (3.5, 1.6), color=MUTED, lw=1.0, ls="--")
box(axA, 7.5, 1.3, 3.5, 0.6, r"residual stream", INK,
    style="greyed", fill_alpha=0.10)
arrow(axA, (6.6, 2.45), (7.5, 1.6), color=MUTED, lw=1.0, ls="--")

# Caption legend
axA.text(5, 0.3,
         "Greyed boxes have no analogue in the explicit formula.",
         ha="center", va="center", fontsize=9, color=INK_SOFT,
         style="italic")

# ============================================================
# Panel B: explicit-formula head (Riemann attention)
# ============================================================
panel_label(axB, "B", x=0.0, y=1.02)
axB.text(5, 11.5, "Riemann attention head",
         ha="center", va="center", fontsize=12.5, fontweight="bold",
         color=INK)

# Input: position x
box(axB, 5, 10.0, 3.4, 0.8, r"position  $x \in \mathbb{R}^+$",
    INK, fill_alpha=0.85, text_color="white")

# log(x) embed
box(axB, 5, 8.6, 2.5, 0.7, r"$\log x$", TEAL)
arrow(axB, (5, 9.6), (5, 8.95))

# RoPE rotation at gamma_n
box(axB, 5, 7.2, 3.8, 0.7,
    r"$e^{i\gamma_n \log x}$  (RoPE rotation)", GOLD)
arrow(axB, (5, 8.25), (5, 7.55))

# Value weight Lorentzian
box(axB, 5, 5.8, 3.8, 0.7,
    r"$\times\,1/(\frac{1}{2} + i\gamma_n)$  (value weight)", VIOLET)
arrow(axB, (5, 6.85), (5, 6.15))

# Amplitude scaling sqrt(x)
box(axB, 5, 4.4, 3.8, 0.7,
    r"$\times\,\sqrt{x}$  (amplitude)", VIOLET)
arrow(axB, (5, 5.45), (5, 4.75))

# Output projection: -2 * Re[.]
box(axB, 5, 3.0, 4.2, 0.7,
    r"$-2\,\mathrm{Re}[\,\cdot\,]$  (output, conjugate pair)",
    GOLD_DARK)
arrow(axB, (5, 4.05), (5, 3.35))

# Sum across heads
box(axB, 5, 1.6, 4.4, 0.7,
    r"$\sum_n h_n(x) + x + \mathrm{bias}(x) = \psi(x)$",
    GOLD_DARK, fill_alpha=0.30)
arrow(axB, (5, 2.65), (5, 1.95))

axB.text(5, 0.3,
         "Every box maps to an analytic factor of the explicit formula.",
         ha="center", va="center", fontsize=9, color=INK_SOFT,
         style="italic")

fig.suptitle("Architectural mapping: RoPE transformer (A) vs Riemann attention (B)",
             fontsize=15, fontweight="bold", y=0.99)

save_fig("fig3_1_architectural_mapping")
