# -*- coding: utf-8 -*-
"""11/25 簡報 Part 1：DK 分區（aparc+aseg 皮質 34 區）＋看得到的非皮質結構，全部標名字的對照圖 → models\\deck_charts\\1125_v3_dk_atlas.png

使用者 11-23：「怕老師看到 label 名稱和腦圖對不起來」→ 先畫了只標 15 個有框分區的 1125_v3_parcel_names.png，
使用者：「很多區都沒有畫出來」→ 改成 34 區全部上色、全部標名字。
使用者 11-24：「中間都灰色的都沒有 label 嗎」「也要把灰色部分的結構放進去圖」→ 非皮質結構也上色（FreeSurfer 標準配色）、以字母標示，
  左右同名者（如左右小腦皮質）、胼胝體 5 段（251～255）各併成一種。
- MNI152 atlas 的 aparc+aseg（訓練、評估用的同一份），跟殘留差地圖同一個投影（make_v3.project：沿視線第一個有標 voxel，深淺 = 遠近）
- 只畫左半腦（DK 左右分區相同，右半腦名稱前加 R）：外側面 = 從左邊看；內側面 = 只留左半腦的標籤、從右邊看（從中線往外看）
- 顏色 = FreeSurferColorLUT（FreeSurfer 官方配色）；皮質分區標數字（圓圈），非皮質結構標字母（圓角方框）
- 某一區在某一面看得到的面積 ≥ 該區兩面中較大者的 35% 才標名字（兩面都夠大就兩面都標）
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), '2026-11-11_meeting'))
from make_v3 import J, OUT, INK, MUTED, PAPER, project, DK_DISP, DK_NUM   # noqa: E402
from style import load_lut                                           # noqa: E402

LUT = load_lut()
seg = np.load(J('IXI', 'atlas_mni152_09c_v3_seg_aparc+aseg.npz'))['seg'].astype(np.int32)

# 左半腦：皮質 1001～1035 ＋ FreeSurfer 左側皮質下（白質、腦室、基底核、海馬、杏仁核等）；中線結構只留中線左邊
LEFT_SUB = [2, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 26, 28, 30, 31]
MIDLINE = [14, 15, 16, 24, 72, 77, 85, 251, 252, 253, 254, 255]
xs_l = np.nonzero((seg >= 1000) & (seg < 2000))[0].mean()
xs_r = np.nonzero((seg >= 2000) & (seg < 3000))[0].mean()
cx = int(round((xs_l + xs_r) / 2))
left = np.where(np.isin(seg, LEFT_SUB) | ((seg > 1000) & (seg < 2000)), seg, 0)
mid = np.where(np.isin(seg, MIDLINE), seg, 0)
mid[cx:] = 0 if xs_l < xs_r else mid[cx:]
if xs_l > xs_r:
    mid[:cx] = 0
left = np.where(left > 0, left, mid)

PANELS = [('外側面（從左邊看，前方在左）', project(seg, 'L')),
          ('內側面（左半腦，從中線看，前方在右）', project(left, 'R'))]


def is_ctx(l):
    return 1000 < l < 3000


# 非皮質結構：顯示名稱 → FreeSurfer 標籤（左右同名者併成一種；胼胝體 5 段併成一種）
NC = {'amygdala': [18, 54], 'brainstem': [16], 'cerebellum cortex': [8, 47], 'cerebellum white matter': [7, 46],
      'cerebral white matter': [2, 41], 'choroid plexus': [31, 63], 'corpus callosum': [251, 252, 253, 254, 255],
      'CSF': [24], 'fourth ventricle': [15], 'hippocampus': [17, 53], 'lateral ventricle': [4, 43],
      'optic chiasm': [85], 'thalamus': [10, 49], 'third ventricle': [14], 'ventral DC': [28, 60],
      'caudate': [11, 50], 'putamen': [12, 51], 'pallidum': [13, 52], 'accumbens': [26, 58],
      'inferior lateral ventricle': [5, 44], 'vessel': [30, 62], 'fifth ventricle': [72],
      'WM hypointensities': [77]}
NC_ID = {name: 10000 + i for i, name in enumerate(NC)}            # 非皮質的「群組編號」，皮質分區用自己的標籤
GROUP = {l: NC_ID[name] for name, ls in NC.items() for l in ls}
for _, (lab, _) in PANELS:
    odd = sorted(set(int(u) for u in np.unique(lab)) - {0} - set(GROUP) - {u for u in np.unique(lab) if is_ctx(u)})
    assert not odd, '看得到但沒有名稱的標籤：%s' % odd


def to_group(lab):
    g = lab.copy()
    for l, gid in GROUP.items():
        g[lab == l] = gid
    return g


GP = [to_group(lab) for _, (lab, _) in PANELS]
DK = sorted(l for l in np.unique(seg) if 1000 < l < 2000)
NC_SEEN = sorted({int(g) for gp in GP for g in np.unique(gp) if g >= 10000},
                 key=lambda gid: [n for n, i in NC_ID.items() if i == gid][0].lower())
NC_NAME = {i: n for n, i in NC_ID.items()}
GROUPS = DK + NC_SEEN
area = {g: [int((gp == g).sum()) for gp in GP] for g in GROUPS}
unseen = [l for l in DK if max(area[l]) == 0]
show = [[g for g in GROUPS if area[g][i] > 0 and (area[g][i] >= 0.35 * max(area[g]) or area[g][i] >= 600
                                                  or (g >= 10000 and area[g][i] >= 300))] for i in range(2)]   # 夠大塊（≥ 600 voxel；非皮質 ≥ 300，外側面的腦幹）就兩面都標
print('看不到的分區：', [DK_DISP[l % 1000] for l in unseen])

# 編號：34 區依英文名稱排序，1～34；粗體 = 殘留差地圖上有框的分區（實線或虛線，左右任一邊；讀 1125_v3_numbers.json）
# 非皮質：看得到的結構依英文名稱排序，A、B、C…
import json                                                          # noqa: E402
TAG = {l: str(DK_NUM[l % 1000]) for l in DK}          # 編號規則在 make_v3.py（12 區小圖的標題用同一份）
assert sorted(int(v) for v in TAG.values()) == list(range(1, len(DK) + 1))
TAG.update({g: chr(ord('A') + k) for k, g in enumerate(NC_SEEN)})
V = json.load(open(os.path.join(OUT, '1125_v3_numbers.json'), encoding='utf-8'))
framed = {e['lab'] % 1000 for e in V['cross']['freesurfer_synthstrip']
          if e['q'] is not None and e['r'] is not None and e['q'] < 0.05}

FW = 13.0
BRAIN_W = 4.15                                       # 每顆腦的寬度（英吋）
TOP = 0.55                                           # 腦上緣離圖上緣
ROW = 0.235                                          # 名稱表每列高度
NC_COLS = 4
nc_rows = -(-len(NC_SEEN) // NC_COLS)
brain_h = max(lab.shape[0] * BRAIN_W / lab.shape[1] for _, (lab, _) in PANELS)
NC_Y0 = TOP + brain_h + 0.15                         # 非皮質名稱表的標題（離圖上緣）
FH = NC_Y0 + 0.45 + (nc_rows - 1) * ROW + 0.2
fig = plt.figure(figsize=(FW, FH))
for i, (title, (lab, dep)) in enumerate(PANELS):
    gp = GP[i]
    H, W = lab.shape
    s = BRAIN_W / W
    bw, bh = W * s / FW, H * s / FH
    bx = (0.1 + i * (BRAIN_W + 0.35)) / FW
    by = (FH - TOP - H * s) / FH
    ax = fig.add_axes([bx, by, bw, bh])
    rgb = np.ones(lab.shape + (3,))
    m = lab > 0
    d = dep[m]
    shade = np.ones(lab.shape)
    shade[m] = 0.70 + 0.30 * (1 - (d - d.min()) / max(np.ptp(d), 1))
    for u in np.unique(lab[m]):
        rgb[lab == u] = np.array(LUT.get(int(u), (0.6, 0.6, 0.6)))
    rgb[m] *= shade[m, None]
    ax.imshow(rgb, interpolation='nearest')
    for g in np.unique(gp[m]):
        ax.contour((gp == g).astype(float), levels=[0.5], colors='w', linewidths=0.5)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-0.5, W - 0.5), ax.set_ylim(H - 0.5, -0.5)
    fig.text(bx, (FH - 0.12) / FH, title, ha='left', va='top', fontsize=12, color=MUTED)
    # 每一區的點：最大的那一塊（投影後可能碎成好幾塊）裡，離重心最近的 voxel
    pts = []
    for g in show[i]:
        cc, n = ndi.label(gp == g)
        big = cc == (1 + int(np.argmax(ndi.sum(np.ones_like(cc), cc, range(1, n + 1)))))
        yy, xx = np.nonzero(big)
        k = np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)
        pts.append([g, float(yy[k]), float(xx[k])])
    # 標號互相推開（直徑約 0.2 英吋）；被推離原位的畫一條細線指回去
    pos = np.array([[p[1], p[2]] for p in pts])
    need = 0.21 / s                                  # 兩個標號中心至少隔多少 voxel
    for _ in range(200):
        moved = False
        for a_ in range(len(pos)):
            for b_ in range(a_ + 1, len(pos)):
                dv = pos[b_] - pos[a_]
                dist = np.hypot(*dv)
                if dist < need:
                    u_ = dv / dist if dist > 1e-6 else np.array([1.0, 0.0])
                    push = (need - dist) / 2 + 0.01
                    pos[a_] -= u_ * push
                    pos[b_] += u_ * push
                    moved = True
        if not moved:
            break
    for (g, py, px), (qy, qx) in zip(pts, pos):
        if np.hypot(qy - py, qx - px) > 0.06 / s:
            ax.plot([px, qx], [py, qy], color=INK, lw=0.6, zorder=3, clip_on=False)
            ax.plot(px, py, 'o', ms=2.2, color=INK, zorder=3, clip_on=False)
        ctx = g < 10000
        ax.text(qx, qy, TAG[g], ha='center', va='center', fontsize=8.5, color=INK, zorder=4, clip_on=False,
                fontweight='bold' if ctx and g % 1000 in framed else 'normal',
                bbox=dict(boxstyle='circle,pad=0.18' if ctx else 'round,pad=0.25,rounding_size=0.15',
                          fc='w', ec=INK, lw=0.6))
# 皮質名稱表：兩欄，依編號
ordered = sorted(DK, key=lambda l: int(TAG[l]))
half = (len(ordered) + 1) // 2
lx0 = (0.1 + 2 * (BRAIN_W + 0.35)) / FW
fig.text(lx0, (FH - 0.12) / FH, '皮質分區（數字；粗體：殘留差地圖上有框之分區）', ha='left', va='top', fontsize=11, color=MUTED)
for k, l in enumerate(ordered):
    col, row = divmod(k, half)
    x = lx0 + col * 2.0 / FW
    y = (FH - 0.6 - row * ROW) / FH
    bold = 'bold' if l % 1000 in framed else 'normal'
    fig.text(x, y, TAG[l], ha='right', va='center', fontsize=10, color=INK, fontweight=bold)
    fig.text(x + 0.08 / FW, y, DK_DISP[l % 1000], ha='left', va='center', fontsize=10, color=INK, fontweight=bold)
# 非皮質名稱表：在兩顆腦下方，NC_COLS 欄，依字母
fig.text(0.1 / FW, (FH - NC_Y0) / FH, '非皮質結構（字母；左右同名者、胼胝體 5 段各併為一種）', ha='left', va='top', fontsize=11, color=MUTED)
col_w = (2 * BRAIN_W + 0.35) / NC_COLS
for k, g in enumerate(NC_SEEN):
    col, row = divmod(k, nc_rows)
    x = (0.1 + 0.25 + col * col_w) / FW
    y = (FH - NC_Y0 - 0.45 - row * ROW) / FH
    fig.text(x, y, TAG[g], ha='right', va='center', fontsize=10, color=INK)
    fig.text(x + 0.08 / FW, y, NC_NAME[g], ha='left', va='center', fontsize=10, color=INK)
# 圖下的說明（以左半腦為例、配色等）寫在投影片上（build.js 第 5 頁），圖裡不重複
p = os.path.join(OUT, '1125_v3_dk_atlas.png')
fig.savefig(p, dpi=200, facecolor=PAPER)
print('[OK]', p, '（%.1f × %.2f 英吋）' % (FW, FH))
print('外側面標 %d 個、內側面標 %d 個；粗體 %d 種：%s' % (len(show[0]), len(show[1]), len(framed),
      '、'.join(DK_DISP[k] for k in sorted(framed))))
print('非皮質：', '、'.join('%s %s（外 %d／內 %d）' % (TAG[g], NC_NAME[g], *area[g]) for g in NC_SEEN))
missing = [g for g in GROUPS if not any(g in s_ for s_ in show)]
assert not missing, missing
