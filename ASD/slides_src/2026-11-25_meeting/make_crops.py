# -*- coding: utf-8 -*-
"""thesis_fig/arch/out/fig_dwp.png 是 (a)(b) 兩格的一張圖（論文用）；投影片要分兩頁放，這裡切開：
→ models\\deck_charts\\1125_fig_dwp_a.png、1125_fig_dwp_b.png（去掉最下面的 (a)／(b) 字樣，其餘像素不動）
切法：找中間最寬的整欄空白當分界；每一格裁到內容的外框，最下面那一條獨立的小字列（(a)／(b)）去掉。
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SRC = os.path.join(ROOT, 'thesis_fig', 'arch', 'out', 'fig_dwp.png')
OUT = os.path.join(ROOT, 'models', 'deck_charts')
sys.stdout.reconfigure(encoding='utf-8')


def bands(mask):
    """mask：一維布林（True = 有內容）→ [(起, 迄)]，迄不含。"""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def crop(a, pad=12):
    ink = (a < 245).any(axis=2)
    rows = bands(ink.any(axis=1))
    # 最下面一條若很矮（(a)／(b) 字樣），而且上面隔一段空白，就去掉
    if len(rows) >= 2 and rows[-1][1] - rows[-1][0] < 0.06 * a.shape[0] and rows[-1][0] - rows[-2][1] > 20:
        rows = rows[:-1]
    y0, y1 = rows[0][0], rows[-1][1]
    cols = bands(ink[y0:y1].any(axis=0))
    x0, x1 = cols[0][0], cols[-1][1]
    return a[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]


def main():
    a = np.array(Image.open(SRC).convert('RGB'))
    h, w, _ = a.shape
    ink_col = (a < 245).any(axis=2).any(axis=0)
    gaps = [(s, e) for s, e in bands(~ink_col) if s > 0.3 * w and e < 0.6 * w]
    s, e = max(gaps, key=lambda g: g[1] - g[0])
    cut = (s + e) // 2
    for name, part in (('a', a[:, :cut]), ('b', a[:, cut:])):
        c = crop(part)
        p = os.path.join(OUT, '1125_fig_dwp_%s.png' % name)
        Image.fromarray(c).save(p, dpi=(600, 600))
        print('[OK]', p, c.shape[1], 'x', c.shape[0])


if __name__ == '__main__':
    main()
