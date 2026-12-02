# -*- coding: utf-8 -*-
"""12/9 簡報「複習 11/25 第 7 頁」用的圖（2026-12-02，使用者：老師可能沒看清楚 p7，再複習一次）。

只裁切，不重算：把 11/25 的 1125_v3_mask_box.png（make_v3.py 產生）左半「殘留」那一格切出來，
跟 1125_v3_dice_box.png 並排放在同一頁，讓「殘留差很多、30 個結構的 Dice 一樣」一眼看得出來。
→ models\\deck_charts\\1209_review_res_box.png
"""
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DC = os.path.join(HERE, '..', '..', '..', 'models', 'deck_charts')
SRC = os.path.join(DC, '1125_v3_mask_box.png')
OUT = os.path.join(DC, '1209_review_res_box.png')

im = Image.open(SRC).convert('RGB')
a = np.asarray(im.convert('L'))
dark = (a < 245).sum(axis=0)
# 兩格之間的空白欄：影像中段第一段全白、寬度 > 50 px 的欄，切在它的中間
w = a.shape[1]
gap, start = None, None
for i in range(w // 4, 3 * w // 4):
    if dark[i] == 0:
        start = i if start is None else start
    else:
        if start is not None and i - start > 50:
            gap = (start, i - 1)
            break
        start = None
if gap is None:
    raise SystemExit('找不到兩格之間的空白，1125_v3_mask_box.png 版面變了？')
cut = (gap[0] + gap[1]) // 2
im.crop((0, 0, cut, im.size[1])).save(OUT)
print('寫出', OUT, '（裁在 x =', cut, '）')
