"""Read-only geometry verification of the official Tekscan 4256E sensor map (sensor.png).

Derives, from the published figure only:
  - the 29x25 lattice partition,
  - the active (yellow) vs gap (blue) mask and its count,
  - the connected active regions and their bounding boxes,
  - the presRaw column index of every active cell under the hypothesis
        index = (25 - c_disp) * 29 + r      (column-major, manufacturer column counts right-to-left)

No network, no .mat access, no writes outside the output JSON.
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

ROWS, COLS = 29, 25
PNG = Path(sys.argv[1])
OUT = Path(sys.argv[2])

im = Image.open(PNG).convert("RGB")
a = np.asarray(im).astype(int)
h, w, _ = a.shape

# Yellow cells are high R, high G, low B; blue cells are low R, mid G, high B.
r, g, b = a[..., 0], a[..., 1], a[..., 2]
yellow = (r > 170) & (g > 170) & (b < 150)
blue = (b > 120) & (r < 110)
ink = (r < 120) & (g < 120) & (b < 120)

# The grid occupies the region containing the coloured cells.
ys, xs = np.where(yellow | blue)
top, bot, left, right = ys.min(), ys.max(), xs.min(), xs.max()
cell_h = (bot - top + 1) / ROWS
cell_w = (right - left + 1) / COLS

mask = np.zeros((ROWS, COLS), dtype=int)  # 1 active, 0 gap, -1 unknown
frac_y = np.zeros((ROWS, COLS))
for i in range(ROWS):
    for j in range(COLS):
        y0 = int(round(top + i * cell_h)) + 1
        y1 = int(round(top + (i + 1) * cell_h)) - 1
        x0 = int(round(left + j * cell_w)) + 1
        x1 = int(round(left + (j + 1) * cell_w)) - 1
        blk = np.s_[y0:y1, x0:x1]
        ny = yellow[blk].sum()
        nb = blue[blk].sum()
        tot = max(1, (y1 - y0) * (x1 - x0))
        frac_y[i, j] = ny / tot
        if ny / tot > 0.5:
            mask[i, j] = 1
        elif nb / tot > 0.5:
            mask[i, j] = 0

active = int((mask == 1).sum())
gaps = int((mask == 0).sum())
unknown = int((mask == -1).sum())

# 4-connected components over active cells
seen = np.zeros_like(mask, dtype=bool)
regions = []
for i in range(ROWS):
    for j in range(COLS):
        if mask[i, j] != 1 or seen[i, j]:
            continue
        q = deque([(i, j)])
        seen[i, j] = True
        cells = []
        while q:
            ci, cj = q.popleft()
            cells.append((ci, cj))
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = ci + di, cj + dj
                if 0 <= ni < ROWS and 0 <= nj < COLS and mask[ni, nj] == 1 and not seen[ni, nj]:
                    seen[ni, nj] = True
                    q.append((ni, nj))
        rs = [c[0] for c in cells]
        cs = [c[1] for c in cells]
        regions.append(
            {
                "n_cells": len(cells),
                "rows_1based": [min(rs) + 1, max(rs) + 1],
                "cols_display_left_to_right_1based": [min(cs) + 1, max(cs) + 1],
                "is_rectangle": len(cells) == (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1),
                "presRaw_columns": sorted(
                    (COLS - 1 - c) * ROWS + (r_ + 1) for r_, c in cells
                ),
            }
        )
regions.sort(key=lambda d: (d["rows_1based"][0], d["cols_display_left_to_right_1based"][0]))

# ASCII rendering of the derived mask
art = []
for i in range(ROWS):
    art.append("".join("#" if mask[i, j] == 1 else ("." if mask[i, j] == 0 else "?") for j in range(COLS)))
print("\n".join(art))

print(f"\nACTIVE_CELLS={active}  GAP_CELLS={gaps}  UNKNOWN_CELLS={unknown}")
print(f"CONNECTED_REGIONS={len(regions)}")
print("REGION_SIZES=", [d["n_cells"] for d in regions])
print("SUM_OF_REGION_SIZES=", sum(d["n_cells"] for d in regions))

active_cols = sorted(c for d in regions for c in d["presRaw_columns"])
print("N_ACTIVE_COLUMNS=", len(active_cols), "MIN=", active_cols[0], "MAX=", active_cols[-1])
print("COLUMNS_CONTIGUOUS_1_TO_361:", active_cols == list(range(1, len(active_cols) + 1)))
print("MAX_COLUMN_INDEX_IN_MAP:", (COLS - 1) * ROWS + ROWS)

OUT.write_text(
    json.dumps(
        {
            "source": str(PNG),
            "rows": ROWS,
            "cols": COLS,
            "active_cells": active,
            "gap_cells": gaps,
            "unlabeled_cells": unknown,
            "connected_regions": len(regions),
            "index_formula": "presRaw_column = (25 - c_display)*29 + row, c_display 1..25 left->right, row 1..29 top->bottom",
            "regions": regions,
            "ascii_map": art,
            "derived": "read-only derivation from the official sensor map figure; exact iColRegion membership must still be confirmed against dataset.mat",
        },
        indent=1,
    ),
    encoding="utf-8",
)
print("\nWROTE", OUT)
