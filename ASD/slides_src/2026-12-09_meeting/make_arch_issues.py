"""12/9 簡報 Part 4（架構線之問題與下一步）的兩張圖與數字 → models\\deck_charts\\

使用者 12-09：「去說架構線遇到的問題，以及接著往其他方向去豐富我們合併版的模型」「就把各項數據好好說」
（問題整理見 thesis/methods/arch_methods.md H1、H8）。只讀 CSV，不跑模型。
- 1209_arch_2x2_box.png：2 × 2 四個模型，test 131 位的 Dice、HD95、SDlogJ、folding（cascade 單獨還沒結果就留空；coarse-to-fine 與合併之間每位一條線＋p）
- 1209_arch_valcurve.png：原版、coarse-to-fine、合併的 val Dice 對 epoch（每 5 輪一點），標出 val 最高那輪
- 1209_arch_issues.json：各指標平均、中位數、配對 Wilcoxon p、val 最高那輪
epoch、folding 的換算同 make_arch2x2.py。

用法：vxm_env\\Scripts\\python ASD\\slides_src\\2026-12-09_meeting\\make_arch_issues.py
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
MODELS = os.path.join(ROOT, 'models')
CHARTS = os.path.join(MODELS, 'deck_charts')
FG_VOX = 1867705            # MNI152 atlas 非背景 voxel 數（同 make_arch2x2.py）

RUNS = {   # 鍵 → (實驗名, test 用的 epoch＝val 最高那輪, 圖上名稱, 顏色)
    'base': ('v3_freesurfer_exp6', 430, 'VoxelMorph（原版）', '#9A9A93'),
    'pyr': ('v3_freesurfer_pyramid', 380, 'Coarse-to-fine', '#00897B'),
    'comb': ('v3_freesurfer_cascade_pyramid_rcn', 255, '合併', '#B03A2E'),
    # cascade 單獨（8-B）：5060ti 還在評估；CSV 拿回來後把 None 改成 val 最高那輪（同 make_arch2x2.py）重跑
    'casc': ('v3_freesurfer_cascade_rcn', None, 'Cascade', '#B8741A'),
}
ORDER = ['base', 'casc', 'pyr', 'comb']          # 2 × 2 的順序（同第 15 頁的表）
SHORT = {'base': '原版', 'casc': 'Cascade', 'pyr': 'Coarse-\nto-fine', 'comb': '合併'}
METRICS = [   # (CSV 欄, 圖上名稱, 倍率)
    ('dice_mean', 'Dice（30 個結構）', 1.0),
    ('hd95_mean', 'HD95（mm）', 1.0),
    ('sdlogj', 'SDlogJ（腦內）', 1.0),
    ('jneg_fg_pct', 'Folding（腦內 voxel／位）', FG_VOX / 100),
]
INK, MUTED, RULE, GRAY = '#141A1D', '#5F6A6B', '#D9D9D2', '#9A9A93'
FS = 11.5


def read_test(run, ep):
    with open(os.path.join(MODELS, run, 'surface_%04d.csv' % ep), encoding='utf-8') as f:
        return {r['file']: r for r in csv.DictReader(f)}


def read_val(run):
    with open(os.path.join(MODELS, run, 'dice_curve_val.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r['epoch']) for r in rows]), np.array([float(r['dice_mean']) for r in rows])


def style(ax):
    ax.grid(axis='y', color=RULE, lw=0.6, zorder=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=FS - 1)


def pstr(p):
    return 'p < 0.001' if p < 0.001 else 'p = %.2f' % p


def count_params():
    """加 correlation 前後的參數量：照 ASD/verify_corr_seed.py 建模型（參數量跟影像大小無關，用 32³ 就好），
    不加 correlation 的兩顆要等於 1209_arch2x2.json 的數（確認建法跟訓練時一樣）"""
    sys.path.insert(0, os.path.join(ROOT, 'ASD'))
    import arch                                     # noqa: E402
    npar = lambda m: int(sum(p.numel() for p in m.parameters()))
    sh = (32, 32, 32)
    casc = lambda r: arch.VxmCascade(sh, n_cascades=2, int_downsize=1, stage='pyramid', flow_mult=0.5, border=True, corr_radius=r)
    o = {'pyr': npar(arch.VxmPyramid(sh)), 'pyr_corr': npar(arch.VxmPyramid(sh, corr_radius=1)),
         'comb': npar(casc(0)), 'comb_corr': npar(casc(1))}
    ref = json.load(open(os.path.join(CHARTS, '1209_arch2x2.json'), encoding='utf-8'))['cells']
    assert o['pyr'] == ref['pyr']['params'] and o['comb'] == ref['comb']['params'], (o, ref['pyr']['params'], ref['comb']['params'])
    return o


def main():
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    out = {'test': {}, 'val': {}}

    # ── 圖 1：2 × 2 四個模型（test）；使用者 12-09：「p18 可以把 2 × 2 全部放」→ 每格放原版、cascade、coarse-to-fine、合併
    #    cascade 單獨（RUNS 的 epoch 為 None）還沒結果就留空位；coarse-to-fine 與合併之間畫每位受試者的配對細線與 p
    D = {k: read_test(*RUNS[k][:2]) for k in ORDER if RUNS[k][1] is not None}
    files = sorted(D['pyr'])
    for k in D:
        assert sorted(D[k]) == files, '%s 的受試者跟 coarse-to-fine 不同' % k
    out['n'] = len(files)
    fig, axs = plt.subplots(1, 4, figsize=(11.0, 3.7))
    for ax, (col, name, k) in zip(axs, METRICS):
        v = {key: np.array([float(D[key][f][col]) * k for f in files]) for key in D}
        x, y = v['pyr'], v['comb']
        p = float(wilcoxon(x, y).pvalue)
        out['test'][col] = {'p': p}
        for key in D:
            out['test'][col][key + '_mean'] = float(v[key].mean())
            out['test'][col][key + '_median'] = float(np.median(v[key]))
        pos = {key: i for i, key in enumerate(ORDER)}
        for xi, yi in zip(x, y):
            ax.plot([pos['pyr'], pos['comb']], [xi, yi], color=GRAY, lw=0.5, alpha=0.35, zorder=1)
        keys = [key for key in ORDER if key in v]
        bp = ax.boxplot([v[key] for key in keys], positions=[pos[key] for key in keys], widths=0.55, showfliers=False,
                        patch_artist=True, zorder=2, medianprops=dict(color=INK, lw=1.4),
                        whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        for patch, key in zip(bp['boxes'], keys):
            patch.set(facecolor=RUNS[key][3], alpha=0.35, edgecolor=RUNS[key][3], lw=1.2)
        for key in keys:
            ax.scatter([pos[key]], [v[key].mean()], marker='D', s=30, color=RUNS[key][3], edgecolor='white', lw=1, zorder=4)
        if col == 'jneg_fg_pct':
            ax.set_yscale('symlog', linthresh=1)
            ax.set_ylim(0, 400)
            ax.set_yticks([0, 1, 10, 100])
            ax.set_yticklabels(['0', '1', '10', '100'])
            ax.set_ylabel('對數刻度', fontsize=FS - 1, color=MUTED)
        lo, hi = ax.get_ylim()
        for key in ORDER:          # 還沒結果的格
            if key not in v:
                ax.text(pos[key], lo + (hi - lo) * 0.5 if col != 'jneg_fg_pct' else 3, '評估中', rotation=90,
                        ha='center', va='center', fontsize=FS - 1, color=GRAY)
        # coarse-to-fine vs 合併的 p：括號畫在兩者上方
        top = max(np.percentile(x, 100), np.percentile(y, 100))
        yb = top * 1.8 if col == 'jneg_fg_pct' else top + (hi - lo) * 0.04
        yt = yb * 1.25 if col == 'jneg_fg_pct' else yb + (hi - lo) * 0.025
        ax.plot([pos['pyr'], pos['pyr'], pos['comb'], pos['comb']], [yb, yt, yt, yb], color=MUTED, lw=0.9)
        ax.text((pos['pyr'] + pos['comb']) / 2, yt, pstr(p), ha='center', va='bottom', fontsize=FS - 1.5, color=INK)
        ax.set_ylim(lo, yt * 3 if col == 'jneg_fg_pct' else yt + (hi - lo) * 0.12)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([])          # 模型名稱寫在圖上方的圖例（四個寫在軸下會擠在一起）
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.set_title(name, fontsize=FS, color=INK, pad=6)
        style(ax)
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=RUNS[key][3], alpha=0.5 if key in D else 0.15, edgecolor=RUNS[key][3]) for key in ORDER],
               [RUNS[key][2] + ('' if key in D else '（評估中）') for key in ORDER], loc='upper center', ncol=4, frameon=False,
               fontsize=FS, labelcolor=INK, bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=2.2)
    fig.tight_layout(w_pad=1.4, rect=(0, 0, 1, 0.9))
    p1 = os.path.join(CHARTS, '1209_arch_2x2_box.png')
    fig.savefig(p1, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', p1)

    # ── 圖 2：val 曲線
    fig, ax = plt.subplots(figsize=(11.0, 3.9))
    for key in ('base', 'pyr', 'comb'):
        run, ep, name, c = RUNS[key]
        e, d = read_val(run)
        i = int(np.argmax(d))
        assert e[i] == ep, '%s：val 最高在第 %d 輪，跟 test 用的第 %d 輪不同' % (run, e[i], ep)
        out['val'][key] = {'best_epoch': int(e[i]), 'best_dice': float(d[i]), 'last_epoch': int(e[-1]), 'last_dice': float(d[-1]),
                           # 第一次到達「最高值 − 0.001」的那輪（收斂快慢的粗略指標，只寫講稿）
                           'first_within_0001': int(e[np.argmax(d >= d[i] - 0.001)])}
        ax.plot(e, d, color=c, lw=1.8 if key != 'base' else 1.4, label=name, zorder=3)
        ax.scatter([e[i]], [d[i]], s=55, color=c, edgecolor='white', lw=1.3, zorder=5)
        below = key == 'base'      # 原版那條上方貼著別的線 → 標籤放下面
        ax.annotate('第 %d 輪 %.4f' % (e[i], d[i]), (e[i], d[i]), xytext=(0, -10 if below else 9), textcoords='offset points',
                    ha='center', va='top' if below else 'bottom', fontsize=FS - 0.5, color=c, fontweight='bold',
                    bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none') if below else None)
    ax.set_ylim(0.790, 0.828)
    ax.set_xlim(0, 505)
    ax.set_xlabel('Epoch', fontsize=FS, color=MUTED)
    ax.set_ylabel('Val Dice（30 個結構）', fontsize=FS, color=MUTED)
    ax.legend(loc='lower right', frameon=False, fontsize=FS, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    p2 = os.path.join(CHARTS, '1209_arch_valcurve.png')
    fig.savefig(p2, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', p2)

    out['params'] = count_params()

    p3 = os.path.join(CHARTS, '1209_arch_issues.json')
    json.dump(out, open(p3, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
