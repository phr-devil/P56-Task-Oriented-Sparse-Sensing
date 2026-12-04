"""Recover the true sensing-region partition of the Tekscan 4256E map from sensor.png.

The coarse 4-connected labelling merges regions that are separated only by a thin
white rule (thinner than one cell), so adjacency is decided here by testing for a
white separator between neighbouring cell centres instead of by cell colour alone.

Read-only: derives geometry from the published figure only.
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
r, g, b = a[..., 0], a[..., 1], a[..., 2]
yellow = (r > 170) & (g > 170) & (b < 150)
blue = (b > 120) & (r < 110)

ys, xs = np.where(yellow | blue)
top, bot, left, right = ys.min(), ys.max(), xs.min(), xs.max()
cell_h = (bot - top + 1) / ROWS
cell_w = (right - left + 1) / COLS


def cx(j: int) -> int:
    return int(round(left + (j + 0.5) * cell_w))


def cy(i: int) -> int:
    return int(round(top + (i + 0.5) * cell_h))


mask = np.zeros((ROWS, COLS), dtype=int)
for i in range(ROWS):
    for j in range(COLS):
        y0, y1 = int(round(top + i * cell_h)) + 2, int(round(top + (i + 1) * cell_h)) - 2
        x0, x1 = int(round(left + j * cell_w)) + 2, int(round(left + (j + 1) * cell_w)) - 2
        blk = np.s_[y0:y1, x0:x1]
        ny = yellow[blk].sum()
        nb = blue[blk].sum()
        tot = max(1, (y1 - y0) * (x1 - x0))
        mask[i, j] = 1 if ny / tot > 0.5 else (0 if nb / tot > 0.5 else -1)


def white_between_h(i: int, j: int) -> bool:
    """Is there a white rule on the vertical boundary between (i,j) and (i,j+1)?"""
    xb = int(round(left + (j + 1) * cell_w))
    y0, y1 = int(round(top + i * cell_h)) + 3, int(round(top + (i + 1) * cell_h)) - 3
    strip = a[y0:y1, xb - 3 : xb + 4]
    rr, gg, bb = strip[..., 0], strip[..., 1], strip[..., 2]
    white = (rr > 195) & (gg > 195) & (bb > 195)
    return bool(white.mean() > 0.45)


def white_between_v(i: int, j: int) -> bool:
    """Is there a white rule on the horizontal boundary between (i,j) and (i+1,j)?"""
    yb = int(round(top + (i + 1) * cell_h))
    x0, x1 = int(round(left + j * cell_w)) + 3, int(round(left + (j + 1) * cell_w)) - 3
    strip = a[yb - 3 : yb + 4, x0:x1]
    rr, gg, bb = strip[..., 0], strip[..., 1], strip[..., 2]
    white = (rr > 195) & (gg > 195) & (bb > 195)
    return bool(white.mean() > 0.45)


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
            nbrs = []
            if cj + 1 < COLS and mask[ci, cj + 1] == 1 and not white_between_h(ci, cj):
                nbrs.append((ci, cj + 1))
            if cj - 1 >= 0 and mask[ci, cj - 1] == 1 and not white_between_h(ci, cj - 1):
                nbrs.append((ci, cj - 1))
            if ci + 1 < ROWS and mask[ci + 1, cj] == 1 and not white_between_v(ci, cj):
                nbrs.append((ci + 1, cj))
            if ci - 1 >= 0 and mask[ci - 1, cj] == 1 and not white_between_v(ci - 1, cj):
                nbrs.append((ci - 1, cj))
            for ni, nj in nbrs:
                if not seen[ni, nj]:
                    seen[ni, nj] = True
                    q.append((ni, nj))
        rs = [c[0] for c in cells]
        cs = [c[1] for c in cells]
        regions.append(
            {
                "n_cells": len(cells),
                "rows_1based": [min(rs) + 1, max(rs) + 1],
                "cols_left_to_right_1based": [min(cs) + 1, max(cs) + 1],
                "is_rectangle": len(cells) == (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1),
                "presRaw_columns": sorted((COLS - 1 - c) * ROWS + (r_ + 1) for r_, c in cells),
            }
        )
regions.sort(key=lambda d: (d["rows_1based"][0], d["cols_left_to_right_1based"][0]))

label = np.full((ROWS, COLS), ".", dtype="<U3")
for k, d in enumerate(regions, start=1):
    for r_, c in ((rr_, cc) for rr_ in range(ROWS) for cc in range(COLS)):
        pass
for k, d in enumerate(regions, start=1):
    for pr in d["presRaw_columns"]:
        pass
cell_to_reg = {}
for k, d in enumerate(regions, start=1):
    for i in range(ROWS):
        for j in range(COLS):
            if mask[i, j] == 1 and (COLS - 1 - j) * ROWS + (i + 1) in set(d["presRaw_columns"]):
                cell_to_reg[(i, j)] = k
for (i, j), k in cell_to_reg.items():
    label[i, j] = f"{k:>2}"
for i in range(ROWS):
    print("".join(label[i, j].rjust(3) if mask[i, j] == 1 else "  ." for j in range(COLS)))

print(f"\nACTIVE={int((mask==1).sum())} GAP={int((mask==0).sum())} UNKNOWN={int((mask==-1).sum())}")
print(f"REGIONS={len(regions)}")
print("SIZES=", [d["n_cells"] for d in regions])
print("SUM=", sum(d["n_cells"] for d in regions))
print("ALL_RECTANGULAR=", all(d["is_rectangle"] for d in regions))
print("COLS_UNIQUE=", len({c for d in regions for c in d["presRaw_columns"]}))

OUT.write_text(
    json.dumps(
        {
            "source": str(PNG),
            "method": "adjacency gated by white-rule detection between cell centres",
            "rows": ROWS,
            "cols": COLS,
            "active_cells": int((mask == 1).sum()),
            "gap_cells": int((mask == 0).sum()),
            "region_count": len(regions),
            "index_formula": "presRaw_column = (25 - c_left_to_right)*29 + row, row 1..29 top->bottom",
            "regions": [
                {**d, "region_id": k} for k, d in enumerate(regions, start=1)
            ],
        },
        indent=1,
    ),
    encoding="utf-8",
)
print("\nWROTE", OUT)
