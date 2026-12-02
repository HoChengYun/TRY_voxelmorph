# -*- coding: utf-8 -*-
"""11/25 簡報 Part 1：「某區旁之殘留」怎麼算的示意圖 → models\\deck_charts\\1125_v3_residue_demo.png

使用者 11-23 要看（幫老師看懂殘留差地圖那一頁）。算法跟 ASD\\v3_parcel_residue.py 的 residue() 完全相同（直接 import）：
  ① 球 B = aparc+aseg > 0 做半徑 5 mm 的 closing 再補洞
  ② 殘留 = 影像 > 0 且在 B 外
  ③ 每一個殘留 voxel 歸給離它最近的有標 voxel 的標籤；「某區旁之殘留」= 歸給該區的殘留 voxel 數（全腦 3D 加總，1 voxel = 1 mm³）
受試者：test 131 位中 L superior parietal 旁殘留 FreeSurfer − SynthStrip 差最多的一位（從 <工具>_mask.csv 挑，不手選）；
FreeSurfer 去頭殼、affine 後的 atlas 空間（RAS），冠狀面取該區殘留最多的那一片。顏色 = FreeSurferColorLUT。
"""
import csv
import os
import sys

import numpy as np
from scipy import ndimage as ndi

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
J = lambda *p: os.path.join(ROOT, *p)      # noqa: E731
sys.path.insert(0, J('ASD'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), '2026-11-11_meeting'))
from v3_parcel_residue import CLOSE_R, DATA_ROOT     # noqa: E402
from style import load_lut                          # noqa: E402
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding='utf-8', errors='replace')

OUT = J('models', 'deck_charts')
PARCELS = J('models', 'skullstrip_check', 'v3_parcels')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
INK, MUTED, PAPER = '#141A1D', '#5F6A6B', '#FFFFFF'
RED, BALL = '#E0301E', '#F2C230'
LAB = 1029                                  # L superior parietal
LUT = load_lut()

# ── 受試者：L superior parietal 旁殘留 FreeSurfer − SynthStrip 最大 ──
rd = lambda t: {r['file']: float(r['r_%d' % LAB]) for r in csv.DictReader(open(os.path.join(PARCELS, t + '_mask.csv'), encoding='utf-8'))}  # noqa: E731
fs, ss = rd('freesurfer'), rd('synthstrip')
subj = max(fs, key=lambda f: fs[f] - ss[f])
print('受試者', subj, 'FS %.1f cm³、SS %.1f cm³' % (fs[subj] / 1000, ss[subj] / 1000))

z = np.load(os.path.join(DATA_ROOT, 'v3_freesurfer_preprocessed', 'test', subj))
vol, seg = z['vol'], z['seg'].astype(np.int32)
# 同 v3_parcel_residue.residue()（那支只回傳計數，這裡要每個 voxel 的結果，所以照抄四行）
brain = seg > 0
dist_b, ind_b = ndi.distance_transform_edt(~brain, return_indices=True)
ball = ndi.binary_fill_holes((ndi.distance_transform_edt(dist_b <= CLOSE_R) > CLOSE_R) | brain)
res = (~ball) & (vol > 0)
owner = np.zeros_like(seg)
owner[res] = seg[tuple(ind_b[:, res])]
n_lab = int((owner == LAB).sum())
assert abs(n_lab - fs[subj]) < 0.5, (n_lab, fs[subj])      # 跟 CSV 對答案
print('歸給 L superior parietal 的殘留 %d voxel（CSV %.0f）' % (n_lab, fs[subj]))

y = int(np.argmax((owner == LAB).sum(axis=(0, 2))))       # 冠狀面：該區殘留最多的一片
view = lambda a: a[:, y, :].T                              # noqa: E731  橫 = 左→右、縱 = 下→上（origin lower）
V, S, B, R, O = view(vol), view(seg), view(ball), view(res), view(owner)


def rgba_of(lab_img, alpha):
    out = np.zeros(lab_img.shape + (4,))
    for v in np.unique(lab_img):
        if v:
            m = lab_img == v
            out[m, :3] = LUT.get(int(v), (0.5, 0.5, 0.5))
            out[m, 3] = alpha
    return out


# 放大框：這一片裡歸給 L superior parietal 的殘留外接框，往外 14 格、取正方形
yy, xx = np.nonzero(O == LAB)
cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
half = max(xx.max() - xx.min(), yy.max() - yy.min()) / 2 + 14
x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half

W, H = 13.0, 4.9
fig, axs = plt.subplots(1, 3, figsize=(W, H), gridspec_kw={'width_ratios': [1, 1, 1]})
for a in axs:
    a.imshow(V, cmap='gray', vmin=0, vmax=1.0, origin='lower', interpolation='nearest')
    a.set_xticks([]), a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)

# ① 球
a = axs[0]
a.contour(B.astype(float), levels=[0.5], colors=[BALL], linewidths=1.6, origin='lower')
a.set_title('① 標籤補成之「球」B', fontsize=15, color=INK, loc='left', pad=8)
a.text(0.0, -0.06, '黃線：aparc+aseg 經半徑 5 mm closing 並補洞之邊界', transform=a.transAxes, fontsize=10.5, color=MUTED, va='top')
a.text(0.02, 0.97, 'L', transform=a.transAxes, color='w', fontsize=12, va='top')
a.text(0.98, 0.97, 'R', transform=a.transAxes, color='w', fontsize=12, va='top', ha='right')

# ② 殘留
a = axs[1]
ov = np.zeros(R.shape + (4,))
ov[R] = matplotlib.colors.to_rgba(RED, 1.0)
a.imshow(ov, origin='lower', interpolation='nearest')
a.contour(B.astype(float), levels=[0.5], colors=[BALL], linewidths=1.0, origin='lower')
a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='w', lw=1.4, ls='--'))
a.set_title('② 殘留：影像 > 0 且位於 B 外', fontsize=15, color=INK, loc='left', pad=8)
a.text(0.0, -0.06, '紅色：殘留 voxel（白框為右圖放大之範圍）', transform=a.transAxes, fontsize=10.5, color=MUTED, va='top')

# ③ 歸給最近之有標分區（放大）
a = axs[2]
ctx = np.where((S >= 1000) & (S < 3000), S, 0)            # 只上色皮質分區
a.imshow(rgba_of(ctx, 0.5), origin='lower', interpolation='nearest')
a.imshow(rgba_of(O, 1.0), origin='lower', interpolation='nearest')
a.contour(B.astype(float), levels=[0.5], colors=[BALL], linewidths=1.0, origin='lower')
a.set_xlim(x0, x1), a.set_ylim(y0, y1)
# 分區名稱：放在該區在放大框內的重心
names = {1029: 'L superior parietal', 1022: 'L postcentral', 1031: 'L supramarginal', 1025: 'L precuneus',
         1008: 'L inferior parietal', 1024: 'L precentral', 1017: 'L paracentral'}
for lab_, nm in names.items():
    m = (S == lab_)
    m[:, :int(max(x0, 0))] = False
    m[:, int(min(x1, m.shape[1])):] = False
    m[:int(max(y0, 0)), :] = False
    m[int(min(y1, m.shape[0])):, :] = False
    if m.sum() > 40:
        r_, c_ = np.argwhere(m).mean(axis=0)
        a.text(c_, r_, nm, fontsize=10, color=INK, ha='center', va='center',
               bbox=dict(boxstyle='round,pad=0.15', fc='w', ec='none', alpha=0.85))
a.set_title('③ 每一殘留 voxel 歸給最近之有標分區', fontsize=15, color=INK, loc='left', pad=8)
a.text(0.0, -0.06, '淺色：分區本身；深色：歸給該分區之殘留\n（最近以 3D 距離判定，最近點可能位於相鄰切片）', transform=a.transAxes, fontsize=10.5, color=MUTED, va='top')
for s in a.spines.values():
    s.set_visible(True), s.set_color('w'), s.set_linestyle('--'), s.set_linewidth(1.4)

fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.14, wspace=0.08)
p = os.path.join(OUT, '1125_v3_residue_demo.png')
fig.savefig(p, dpi=200, facecolor=PAPER)
print('[OK]', p, '冠狀面第 %d 片' % y)
# 給簡報的數字（build.js 讀；不手打）
import json   # noqa: E402
info = {'subj': subj.replace('.npz', ''), 'slice_y': y, 'fs': fs[subj] / 1000, 'ss': ss[subj] / 1000,
        'fs_med': float(np.median(list(fs.values()))) / 1000, 'ss_med': float(np.median(list(ss.values()))) / 1000,
        'n': len(fs)}
json.dump(info, open(os.path.join(OUT, '1125_v3_residue_demo.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(info)
