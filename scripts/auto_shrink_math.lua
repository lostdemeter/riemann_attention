-- scripts/auto_shrink_math.lua
--
-- Pandoc Lua filter: route every DisplayMath element through the
-- preamble's \autoeq{...} macro so that overflowing equations are
-- auto-shrunk to the current \linewidth (column width in twocolumn
-- mode, cell width inside tables, full-width inside figure*).
--
-- Inline math ($...$) is left untouched: it flows with surrounding
-- text and rarely overflows, and auto-shrinking it would change font
-- sizes mid-paragraph.
--
-- Equations that already fit are rendered at normal size; only
-- overflowing ones are scaled down.  See the \autoeq definition in
-- scripts/preamble.tex for details.

function Math(elem)
  if elem.mathtype == "DisplayMath" then
    return pandoc.RawInline("latex", "\\autoeq{" .. elem.text .. "}")
  end
end
