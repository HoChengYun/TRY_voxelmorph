# -*- coding: utf-8 -*-
"""11/25 簡報 Part 1：分區名稱對照圖 → models\\deck_charts\\1125_v3_parcel_names.png

使用者 11-23：「怕老師看到 label 名稱和腦圖對不起來」。跟殘留差地圖（1125_v3_map_diff.png）同一個投影、同樣四個方向，
把有框的分區（實線 = 殘留較多之方法 Dice 較低，FDR q < 0.05；虛線 = 相反）塗色並標上名稱；其他皮質分區淡灰。
哪些區有框：讀 make_v3.py 寫出的 1125_v3_numbers.json（cross → freesurfer_synthstrip），不手打。
顏色只用來分開相鄰分區（避開地圖的紅、綠，免得被看成殘留差）。名稱放在腦的左右兩側，用細線指到該區。
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_v3 import J, OUT, INK, MUTED, PAPER, project, disp, VIEW_NAME   # noqa: E402

PAL = ['#5B8FC9', '#B08BC8', '#E3B861', '#6FB3AA', '#8C9FD9', '#C9A27E']   # 藍、紫、沙、青、靛、棕（不用紅綠）

seg = np.load(J('IXI', 'atlas_mni152_09c_v3_seg_aparc+aseg.npz'))['seg'].astype(np.int32)
V = json.load(open(os.path.join(OUT, '1125_v3_numbers.json'), encoding='utf-8'))
cr = V['cross']['freesurfer_synthstrip']
solid = [e['lab'] for e in cr if e['q'] is not None and e['r'] is not None and e['q'] < 0.05 and e['r'] < 0]
dashed = [e['lab'] for e in cr if e['q'] is not None and e['r'] is not None and e['q'] < 0.05 and e['r'] > 0]
labs = solid + dashed
print('實線 %d 區、虛線 %d 區' % (len(solid), len(dashed)))

VIEWS = ['L', 'R', 'S', 'I']
P = {v: project(seg, v) for v in VIEWS}
FW, FH = 13.0, 6.4                                   # 圖的大小（英吋）
LABEL_W = 1.95                                       # 每一側放名稱的寬度（英吋）
SHOW = 0.35                                          # 某個方向看得到的面積 ≥ 該區最大面積的 35% 才上色、標名字
area = {l: {v: int((P[v][0] == l).sum()) for v in VIEWS} for l in labs}
show = {v: [l for l in labs if area[l][v] >= SHOW * max(area[l].values())
            and not (v == 'L' and l >= 2000) and not (v == 'R' and l < 2000)] for v in VIEWS}
for l in labs:
    assert any(l in show[v] for v in VIEWS), l

# 顏色：同一種分區（左右同名）在每個方向都同一色；3D 相鄰的分區不同色
from scipy import ndimage as ndi     # noqa: E402
kinds = sorted({l % 1000 for l in labs})
near = {}
for k in kinds:
    mk = np.isin(seg, [1000 + k, 2000 + k])
    grown = ndi.binary_dilation(mk, iterations=2)
    near[k] = {j for j in kinds if j != k and (grown & np.isin(seg, [1000 + j, 2000 + j])).any()}
kcol = {}
for k in sorted(kinds, key=lambda k: -len(near[k])):
    used = {kcol[j] for j in near[k] if j in kcol}
    kcol[k] = next(c for c in PAL if c not in used)

fig = plt.figure(figsize=(FW, FH))
# 2 × 2：左上 左側、右上 右側、左下 上方、右下 下方；每格中間是腦、兩側各留 LABEL_W 放名稱
cells = {'L': (0.0, 0.52), 'R': (0.5, 0.52), 'S': (0.0, 0.05), 'I': (0.5, 0.05)}
CW, CH = 0.5, 0.43                                   # 格子大小（佔整張圖的比例）
for v in VIEWS:
    lab, dep = P[v]
    x0, y0 = cells[v]
    H, W = lab.shape
    max_w = CW * FW - 2 * LABEL_W - 0.2              # 腦最多可以多寬（英吋）
    max_h = CH * FH * 0.78
    s = min(max_w / W, max_h / H)                    # 每個 voxel 幾英吋
    bw, bh = W * s / FW, H * s / FH                  # 換成整張圖的比例
    bx, by = x0 + (CW - bw) / 2, y0 + (CH * 0.82 - bh) / 2
    ax = fig.add_axes([bx, by, bw, bh])
    rgb = np.ones(lab.shape + (3,))
    m = lab > 0
    d = dep[m]
    shade = np.ones(lab.shape)
    shade[m] = 0.62 + 0.38 * (1 - (d - d.min()) / max(np.ptp(d), 1))
    for u in np.unique(lab[m]):
        if u in show[v]:
            c = np.array(matplotlib.colors.to_rgb(kcol[u % 1000]))
        elif 1000 < u < 3000:
            c = np.array([0.86, 0.86, 0.84])
        else:
            c = np.array([0.93, 0.93, 0.91])
        rgb[lab == u] = c
    rgb[m] *= shade[m, None]
    ax.imshow(rgb, interpolation='nearest')
    for u in np.unique(lab[m]):                      # 所有皮質分區的邊界（細白線）
        if 1000 < u < 3000:
            ax.contour((lab == u).astype(float), levels=[0.5], colors='w', linewidths=0.35)
    for l in show[v]:
        ls = '-' if l in solid else (0, (2.5, 1.5))
        ax.contour((lab == l).astype(float), levels=[0.5], colors=INK, linewidths=0.9, linestyles=[ls])
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-0.5, W - 0.5), ax.set_ylim(H - 0.5, -0.5)
    fig.text(x0 + 0.012, y0 + CH * 0.98, VIEW_NAME[v], ha='left', va='top', fontsize=12.5, color=MUTED)
    # 名稱：每一區取區內離重心最近的點；重心在左半的放左邊、右半的放右邊，各自依高度排開（不交叉）
    tags = []
    for l in show[v]:
        yy, xx = np.nonzero(lab == l)
        k = np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)
        tags.append((l, yy[k], xx[k]))
    mid = [t for t in tags if abs(t[2] - W / 2) < 0.07 * W]          # 點在圖正中間的（paracentral、medial orbitofrontal、左側圖的 postcentral）：名字放腦的正上方，免得指引線交叉
    for i, (l, py, px) in enumerate(sorted(mid, key=lambda t: t[2])):
        left = (i == 0 and len(mid) > 1) or (len(mid) == 1 and px < W / 2)
        name = disp(l) + ('' if l in solid else '（虛線）')
        tx = W / 2 - 0.05 * W if left else W / 2 + 0.05 * W
        ax.annotate(name, xy=(px, py), xytext=(tx, -0.10 * H), ha='right' if left else 'left', va='center',
                    fontsize=10.5, color=INK, annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', color=INK, lw=0.7, shrinkA=2, shrinkB=0,
                                    connectionstyle='angle,angleA=0,angleB=90,rad=0'))
        ax.plot(px, py, 'o', ms=3.2, mfc='w', mec=INK, mew=0.7, clip_on=False)
    tags = [t for t in tags if t not in mid]
    for side in ('left', 'right'):
        grp = sorted([t for t in tags if (t[2] < W / 2) == (side == 'left')], key=lambda t: t[1])
        if not grp:
            continue
        ys = [float(t[1]) for t in grp]
        gap = 0.27 / (bh * FH) * H                   # 名稱之間至少隔 0.27 英吋（換成 voxel）
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        over = ys[-1] - (H - 1)
        if over > 0:
            ys = [y - over for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
        tx = -0.15 / (bw * FW) * W if side == 'left' else W - 1 + 0.15 / (bw * FW) * W
        for (l, py, px), ty in zip(grp, ys):
            name = disp(l) + ('' if l in solid else '（虛線）')
            ax.annotate(name, xy=(px, py), xytext=(tx, ty), ha='right' if side == 'left' else 'left',
                        va='center', fontsize=10.5, color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', color=INK, lw=0.7, shrinkA=2, shrinkB=0))
            ax.plot(px, py, 'o', ms=3.2, mfc='w', mec=INK, mew=0.7, clip_on=False)
fig.text(0.01, 0.008, '左側圖、右側圖：前方朝外（左側圖前方在左）；上方圖、下方圖：前方朝上。實線框、虛線框與殘留差地圖相同；'
         '左右同名之分區同色，顏色僅用於區分相鄰分區', fontsize=10, color=MUTED, va='bottom')
p = os.path.join(OUT, '1125_v3_parcel_names.png')
fig.savefig(p, dpi=200, facecolor=PAPER)
print('[OK]', p)
for v in VIEWS:
    print('  %s：%s' % (VIEW_NAME[v], '、'.join(disp(l) for l in show[v])))
