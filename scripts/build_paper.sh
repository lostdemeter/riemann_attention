#!/usr/bin/env bash
set -euo pipefail

# Build the Riemann Attention paper PDF from markdown source
# Usage: ./scripts/build_paper.sh [--skip-figures]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="$PROJECT_DIR/output"

echo "=== Building Riemann Attention Paper ==="

# Pick a Python with mpmath available for figure generation.
pick_fig_py() {
    if [ -n "${FIG_PY:-}" ] && "$FIG_PY" -c "import mpmath" 2>/dev/null; then
        echo "$FIG_PY"; return
    fi
    for cand in python3 \
                "$HOME/cleanup/srt_windsurf/.venv/bin/python3" \
                "$HOME/.venv/bin/python3" \
                "$PROJECT_DIR/.venv/bin/python3" \
                "$PROJECT_DIR/../venv/bin/python3"; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import mpmath" 2>/dev/null; then
            echo "$cand"; return
        fi
    done
    echo "python3"
}

# Step 1: Regenerate figures (optional, skip with --skip-figures)
if [ "${1:-}" != "--skip-figures" ]; then
    FIG_PY_RESOLVED="$(pick_fig_py)"
    if "$FIG_PY_RESOLVED" -c "import mpmath" 2>/dev/null; then
        echo "[1/4] Regenerating figures (using $FIG_PY_RESOLVED, mpmath OK)..."
    else
        echo "[1/4] Regenerating figures (using $FIG_PY_RESOLVED, no mpmath)..."
    fi
    cd "$OUTPUT_DIR/figures/scripts"
    for fig in fig*.py; do
        echo "  $fig"
        "$FIG_PY_RESOLVED" "$fig" 2>/dev/null
    done
    echo "  Done."
else
    echo "[1/4] Skipping figure regeneration."
fi

# Step 2: Code demos are self-contained
echo "[2/4] Code demos are self-contained (no build step)."

# Step 3: Concatenate chapters + add frontmatter
echo "[3/4] Compiling paper.md from chapters..."
cd "$OUTPUT_DIR"
python3 -c "
import re
files = [f'chapters/{i:02d}_{name}.md' for i, name in enumerate([
    'introduction',
    'explicit_formula',
    'position_only_attention',
    'complexity_and_independence',
    'signed_weights_no_softmax',
    'conjugate_pairing_third_filter',
    'open_questions',
], 1)]

header = '''---
title: \"Riemann Attention\"
subtitle: \"The Explicit Formula as a Worked Example of Position-Only Linear Attention\"
author: \"Lesley Gushurst\"
date: \"May 2026\"
subject: \"Number theory and transformer architectures\"
keywords: [\"Riemann zeta\", \"explicit formula\", \"transformer\", \"attention\", \"RoPE\", \"position encoding\", \"linear attention\"]
lang: en
documentclass: article
classoption:
  - twocolumn
  - 10pt
  - a4paper
titlepage: true
toc: true
listings-disable-line-numbers: true
---

'''

with open('paper.md', 'w') as out:
    out.write(header)
    for ch in files:
        with open(ch) as f:
            content = f.read()
        content = re.sub(r'^---\\n.*?---\\n', '', content, count=1, flags=re.DOTALL)
        content = content.replace('](../figures/', '](figures/')
        out.write(content)
        out.write('\\n\\n')

# Unicode cleanup
with open('paper.md', 'r') as f:
    content = f.read()

replacements = {
    '\u0283': '/sh/',
    '\u026a': '/ih/',
    '\u00e6': '/ae/',
    '\u250c': '+', '\u2500': '-', '\u2510': '+', '\u2502': '|',
    '\u2514': '+', '\u2518': '+',
}
for char, latex in replacements.items():
    content = content.replace(char, latex)

with open('paper.md', 'w') as f:
    f.write(content)
"
echo "  Done."

# Step 4: Compile PDF with pandoc + xelatex
echo "[4/4] Compiling paper.pdf..."
cd "$OUTPUT_DIR"

# 4a: pandoc -> .tex
# The auto_shrink_math.lua filter rewrites every DisplayMath node to
# \autoeq{...}, which the preamble defines as a thin wrapper around
# breqn's dmath* environment so display equations break across lines
# automatically when they exceed the column width.
pandoc paper.md \
    --from markdown \
    --to latex \
    --standalone \
    --lua-filter="$SCRIPT_DIR/auto_shrink_math.lua" \
    --include-in-header="$SCRIPT_DIR/preamble.tex" \
    -V mainfont="DejaVu Serif" \
    -V monofont="DejaVu Sans Mono" \
    -o paper.tex

# 4a.bis: replace pandoc's auto-emitted \usepackage{unicode-math} with
# plain \usepackage{fontspec}.  unicode-math's math-version setup
# (\mv@normal etc.) is incompatible with breqn's flexisym, which we
# need for the auto-line-breaking display math (see preamble.tex).
# The DejaVu Serif text font we use is loaded by babelfont and only
# requires fontspec, not unicode-math, so dropping unicode-math is
# safe; math symbols fall back to the Latin Modern Math defaults
# already loaded via \usepackage{lmodern}.
sed -i 's|^  \\usepackage{unicode-math} % this also loads fontspec$|  \\usepackage{fontspec} % unicode-math conflicts with breqn|' paper.tex

# 4b: rewrite longtable blocks for twocolumn compatibility
python3 - <<'PYFIX'
import re
src = open('paper.tex').read()

# Drop misplaced \bottomrule\noalign{} after \endhead
src = re.sub(
    r'(\\endhead\s*\n)\\bottomrule\\noalign\{\}\s*\n\\endlastfoot\s*\n',
    r'\1',
    src,
)

# Rewrite longtable -> tabularx
def _rewrite_longtable(m):
    inner = m.group(1)
    body = m.group(2)
    if 'p{' in inner or '>{' in inner or 'X' in inner:
        new_inner = inner.replace(r'\columnwidth', r'\linewidth')
    else:
        new_inner = re.sub(r'[lcr]', 'Y', inner)
    return (
        f'\\begin{{tsxtable}}\\begin{{tabularx}}{{\\linewidth}}'
        f'{{@{{}}{new_inner}@{{}}}}'
        f'{body}\\bottomrule\\noalign{{}}\n'
        f'\\end{{tabularx}}\\end{{tsxtable}}'
    )

src = re.sub(
    r'\\begin\{longtable\}\[\]\{@\{\}(.*?)@\{\}\}(.*?)\\end\{longtable\}',
    _rewrite_longtable,
    src,
    flags=re.DOTALL,
)

# Force title + TOC into single-column mode
src = re.sub(
    r'(\\begin\{document\}\s*\n)(\\maketitle\s*\n\s*\n\{\s*\n\\setcounter\{tocdepth\}\{\d+\}\s*\n\\tableofcontents\s*\n\})',
    r'\1\\onecolumn\n\2\n\\twocolumn',
    src,
)

# Promote every figure to span both columns
def _widen(m):
    block = m.group(0)
    block = block.replace(r'\begin{figure}', r'\begin{figure*}[!tbp]', 1)
    block = block.replace(r'\end{figure}', r'\end{figure*}', 1)
    return block

src = re.sub(
    r'\\begin\{figure\}.*?\\end\{figure\}',
    _widen,
    src,
    flags=re.DOTALL,
)

# Wrap long \texttt{...} in \seqsplit for column-break tolerance
def _split_long_texttt(m):
    body = m.group(1)
    if len(body) < 20:
        return m.group(0)
    if not any(c in body for c in '/_.'):
        return m.group(0)
    start = m.start()
    window = src[max(0, start - 400):start]
    last_tps = window.rfind(r'\texorpdfstring{')
    if last_tps != -1:
        tail = window[last_tps + len(r'\texorpdfstring{'):]
        depth = 1
        for c in tail:
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    break
        if depth > 0:
            return m.group(0)
    return r'\texttt{\seqsplit{' + body + r'}}'

src = re.sub(
    r'\\texttt\{([^{}]+)\}',
    _split_long_texttt,
    src,
)

# Strip redundant section-divider blocks adjacent to figure floats
src = re.sub(
    r'\\end\{figure\*?\}\s*\n\s*\n'
    r'\\begin\{center\}\\rule\{0\.5\\linewidth\}\{0\.5pt\}\\end\{center\}\s*\n',
    lambda m: m.group(0).split('\\begin{center}')[0],
    src,
)
src = re.sub(
    r'\\begin\{center\}\\rule\{0\.5\\linewidth\}\{0\.5pt\}\\end\{center\}\s*\n\s*\n'
    r'(\\begin\{figure\*?\})',
    r'\1',
    src,
)

# Insert \FloatBarrier before each top-level \section (chapter-level)
src = re.sub(
    r'(\n)(\\section\{[^}]+\}\\label\{[^}]*\})',
    r'\1\\FloatBarrier\n\2',
    src,
)

open('paper.tex', 'w').write(src)
PYFIX

# 4c: xelatex thrice for TOC convergence.
#
# Pass 1 writes paper.toc but renders an empty TOC (the .toc file
# does not exist yet when \tableofcontents is expanded), so the
# rendered Contents page occupies only one line.
# Pass 2 reads pass-1's paper.toc and renders entries; this pushes
# Chapter 1 onto a later page and writes a paper.toc with the new
# (shifted) page numbers.
# Pass 3 reads pass-2's paper.toc so the page numbers printed in
# the TOC actually match where each section lands in the PDF.
for i in 1 2 3; do
    xelatex -interaction=nonstopmode -halt-on-error paper.tex \
        > paper.xelatex.log 2>&1 || {
        echo "  xelatex pass $i failed -- see output/paper.xelatex.log"
        exit 1
    }
done

# Surface any equations that breqn could not fit on a line even after
# auto-breaking.  These appear as "Overfull \hbox" warnings inside a
# dmath* environment in the xelatex log.  In practice this is rare and
# usually means the equation contains a single unbreakable atom (e.g.
# a wide \boxed{...} or \frac{...}{...}) that exceeds \linewidth on
# its own.
overflow_count=$(grep -cE 'Overfull .hbox.* in alignment at lines' paper.xelatex.log || true)
if [ "$overflow_count" -gt 0 ]; then
    echo ""
    echo "  NOTE: $overflow_count display equation(s) still slightly overflow"
    echo "        the column after auto-breaking (likely an unbreakable atom"
    echo "        such as \\boxed{...} or a wide \\frac{...}).  Consider"
    echo "        manually wrapping the contents in \\begin{aligned}...\\end{aligned}."
fi

# Clean aux/log clutter
rm -f paper.aux paper.log paper.out paper.toc paper.xelatex.log

echo ""
echo "=== Build complete ==="
echo "PDF: $OUTPUT_DIR/paper.pdf ($(du -h "$OUTPUT_DIR/paper.pdf" | cut -f1))"
