# -*- coding: utf-8 -*-
"""12/9 meeting：10/29 會議 p15 紅字「加上 parameter 的大小」→ 多項指標＋參數量

輸出（不手打，全部從檔案算）：
- models\\deck_charts\\1209_params.json：每個模型 test 51 位之 Dice、HD95、SDlogJ、folding、參數量＋合併模型逐人配對比較
- models\\deck_charts\\1209_params_scatter.png：參數量（對數）vs Dice

來源：
- Dice、folding：dice_<epoch>.csv；HD95、SDlogJ、folding：surface_<epoch>.csv（test_dice.py --surface；eval_repro.py、
  TransMorph 專案 eval_mixv2.py 同算法同格式）。folding = jneg_fg_pct × MNI152 腦內 voxel 數（同 10/28 make_arch_res.py）
- 參數量：models\\model_params.csv（2026-12-02 數的：讀 .pt 建模型後 sum(p.numel())；TransMorph 兩顆、DWP 重現取訓練 log 印的同一個數）
- ANTs SyN：models\\ants_syn\\dice_syn_test.csv（沒有算 HD95、SDlogJ；沒有可學習參數）
- epoch 都是 val 挑的（同 CLAUDE.md 表）
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
J = lambda *p: os.path.join(ROOT, *p)                 # noqa: E731
sys.stdout.reconfigure(encoding='utf-8')
FG_VOX = 1867705            # MNI152 atlas 非背景 voxel 數（jneg_fg_pct 之分母）

# (key, models 子資料夾, epoch, 表上名稱, 類別)；類別順序 = 表上分組順序
RUNS = [
    ('vxm_disp', 'mix_exp3', '0240', 'VoxelMorph（disp.，論文設定）', 'ours'),
    ('vxm_svf', 'mix_exp6', '0190', 'VoxelMorph（SVF）', 'ours'),
    ('wide', 'mix_wide_vel', '0240', '2× width（SVF）', 'ours'),
    ('casc', 'mix_cascade_rcn', '0195', 'Cascade（2 級，依 RCN）', 'ours'),
    ('pyr', 'mix_pyramid_dwp', '0205', 'Coarse-to-fine（依 DWP）', 'ours'),
    ('comb', 'mix_cascade_pyramid_rcn', '0200', '合併（本研究）', 'comb'),
    ('rcn_orig', 'orig_rcn_vtn3', '023000', 'RCN 原作程式（VTN × 3）', 'orig'),
    ('dwp_orig', 'orig_dwp', '0032', 'DWP 原作程式', 'orig'),
    ('tm', 'tm_mixv2', '0205', 'TransMorph（disp.）', 'tm'),
    ('tm_diff', 'tm_diff_mixv2', '0075', 'TransMorph-diff（SVF，MSE）', 'tm'),
    ('semi05', 'mix_exp8', '0250', '半監督 γ = 0.5 *', 'semi'),
    ('semi5', 'mix_exp9', '0245', '半監督 γ = 5 *', 'semi'),
]


def rd(p):
    with open(p, encoding='utf-8') as fh:
        return {r['file']: r for r in csv.DictReader(fh)}


def main():
    params = {r['model']: r['params'] for r in csv.DictReader(open(J('models', 'model_params.csv'), encoding='utf-8'))}
    base = rd(J('models', 'mix_exp2', 'dice_baseline.csv'))
    files = sorted(base)
    col = lambda tab, k, s=1.0: np.array([float(tab[f][k]) * s for f in files])       # noqa: E731
    per, out = {}, {'n': len(files), 'models': {}}

    sb = rd(J('models', 'mix_exp2', 'surface_baseline.csv'))
    out['affine'] = {'dice': float(col(base, 'dice_mean').mean()), 'hd95': float(col(sb, 'hd95_mean').mean())}
    syn = rd(J('models', 'ants_syn', 'dice_syn_test.csv'))
    assert sorted(syn) == files, 'ANTs 的受試者跟 test 對不上'
    out['ants'] = {'dice': float(col(syn, 'dice_mean').mean()), 'fold_vox': float(col(syn, 'jneg_fg_pct', FG_VOX / 100).mean()),
                   'min_per_subject': float(col(syn, 'sec').mean() / 60)}
    per['ants'] = col(syn, 'dice_mean')

    for key, run, ep, name, grp in RUNS:
        d, s = rd(J('models', run, 'dice_%s.csv' % ep)), rd(J('models', run, 'surface_%s.csv' % ep))
        assert sorted(d) == files and sorted(s) == files, run
        dice = col(d, 'dice_mean')
        assert np.abs(dice - col(s, 'dice_mean')).max() < 5e-4, run        # surface 重算的 Dice 要跟 test CSV 一致（同 11-25 make_numbers.py）
        per[key] = dice
        # folding：dice CSV 有 jneg_fg_pct 就用它，沒有（10-07 以前的 CSV，如 mix_exp3、mix_exp6）才讀 surface CSV 同名欄（同 11-25 make_numbers.py）
        src = d if 'jneg_fg_pct' in d[files[0]] else s
        out['models'][key] = {'run': run, 'epoch': int(ep), 'name': name, 'group': grp, 'dice': float(dice.mean()),
                              'hd95': float(col(s, 'hd95_mean').mean()), 'sdlogj': float(col(s, 'sdlogj').mean()),
                              'fold_vox': float(col(src, 'jneg_fg_pct', FG_VOX / 100).mean()), 'params': int(params[run])}
        o = out['models'][key]
        print('%-9s %-26s Dice %.4f  HD95 %.2f  SDlogJ %.3f  folding %9.1f  params %11s'
              % (key, run, o['dice'], o['hd95'], o['sdlogj'], o['fold_vox'], '{:,}'.format(o['params'])))
    print('affine Dice %.4f HD95 %.2f；ANTs Dice %.4f folding %.1f'
          % (out['affine']['dice'], out['affine']['hd95'], out['ants']['dice'], out['ants']['fold_vox']))

    # 合併模型 vs 其他每一顆（逐人配對；半監督不比）
    out['comb_vs'] = {}
    for k in [k for k, *_ in RUNS if k not in ('comb', 'semi05', 'semi5')] + ['ants']:
        x, y = per['comb'], per[k]
        out['comb_vs'][k] = {'n_higher': int((x > y).sum()), 'p': float(wilcoxon(x, y).pvalue), 'diff': float((x - y).mean())}
        print('合併 vs %-9s 高 %2d/%d  p = %.3g  差 %+.4f' % (k, out['comb_vs'][k]['n_higher'], len(files),
                                                       out['comb_vs'][k]['p'], out['comb_vs'][k]['diff']))
    p = J('models', 'deck_charts', '1209_params.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)
    scatter(out)


# 配色：dataviz 驗證過（validate_palette.js "#00897B,#B8741A,#2F6DB5,#B03A2E" --mode light，五項皆 PASS）
INK, MUTED, RULE, GRAY = '#141A1D', '#5F6A6B', '#D9D9D2', '#9A9A93'
FS = 11.5                       # 點的標籤字級（圖放進投影片約縮成 0.95 倍）
GRP = {'ours': ('VoxelMorph 為底（本研究之實作）', '#00897B'), 'orig': ('原作程式重現', '#B8741A'),
       'tm': ('Transformer（TransMorph）', '#2F6DB5'), 'comb': ('合併（本研究）', '#B03A2E')}
# 標籤位置（offset points 之 dx、dy、水平對齊、垂直對齊、名稱）：點在 log 軸上擠在 0.3～1.9 M，逐一擺免得疊字
LAB = {'vxm_disp': (7, 2, 'left', 'bottom', 'VoxelMorph（disp.）'), 'vxm_svf': (7, -2, 'left', 'top', 'VoxelMorph（SVF）'),
       'pyr': (5, -6, 'left', 'top', 'Coarse-to-fine'), 'casc': (0, 7, 'center', 'bottom', 'Cascade'),
       'comb': (0, 8, 'center', 'bottom', '合併（本研究）'), 'wide': (0, 7, 'center', 'bottom', '2× width'),
       'dwp_orig': (8, 0, 'left', 'center', 'DWP 原作程式'), 'tm': (-8, 0, 'right', 'center', 'TransMorph'),
       'tm_diff': (-8, 4, 'right', 'bottom', 'TransMorph-diff'), 'rcn_orig': (8, 4, 'left', 'bottom', 'RCN 原作程式（VTN × 3）')}
YLO, YHI = 0.800, 0.824          # 縱軸範圍；超出者（TransMorph-diff、RCN 原作）畫在下緣、以 ▼ 標示（同 10/28 多項指標圖）


def scatter(out):
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    M = out['models']
    ax.axhline(out['ants']['dice'], color=GRAY, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(3.8e8, out['ants']['dice'] + 0.0003, 'ANTs SyN %.4f（無可學習參數）' % out['ants']['dice'],
            fontsize=FS - 0.5, color=MUTED, va='bottom', ha='right')
    box = dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.9)
    for k, o in M.items():
        if o['group'] == 'semi':
            continue
        c = GRP[o['group']][1]
        big = o['group'] == 'comb'
        low = o['dice'] < YLO
        y = YLO + 0.0004 if low else o['dice']
        ax.scatter(o['params'], y, s=80 if big else 90 if low else 46, marker='v' if low else 'o', color=c, edgecolor='white', lw=1.5,
                   zorder=4, clip_on=False)
        dx, dy, ha, va, nm = LAB[k]
        ax.annotate('%s %.4f%s' % (nm, o['dice'], '（範圍外）' if low else ''), (o['params'], y), xytext=(dx, dy),
                    textcoords='offset points', fontsize=FS + 0.8 if big else FS, color=INK, ha=ha, va=va,
                    fontweight='bold' if big else 'normal', zorder=5, bbox=box)
    ax.set_xscale('log')
    ax.set_xlim(2e5, 4e8)
    ax.set_ylim(YLO, YHI)
    ax.set_xticks([3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8])
    ax.set_xticklabels(['0.3 M', '1 M', '3 M', '10 M', '30 M', '100 M', '300 M'])
    ax.minorticks_off()
    ax.set_xlabel('參數量（對數刻度）', fontsize=FS, color=MUTED)
    ax.set_ylabel('Dice（30 結構）', fontsize=FS, color=MUTED)
    ax.grid(axis='y', color=RULE, lw=0.6, zorder=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=FS - 1)
    ax.legend([Line2D([0], [0], marker='o', lw=0, color=c, mec='white', ms=9) for _, c in GRP.values()],
              [n for n, _ in GRP.values()], loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=4, frameon=False,
              fontsize=FS, labelcolor=INK, handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout()
    p = J('models', 'deck_charts', '1209_params_scatter.png')
    fig.savefig(p, dpi=200, facecolor='white')
    print('[OK]', p)


if __name__ == '__main__':
    main()
