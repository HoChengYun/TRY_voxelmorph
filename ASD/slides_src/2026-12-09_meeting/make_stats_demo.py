# -*- coding: utf-8 -*-
"""12/9 簡報「統計方法」五頁的圖（使用者 12-02：老師對這些統計不熟，要加幾頁解釋原理）

每張圖：示意（虛構數值，用來講原理）＋實際資料（v3 三種去頭殼、VoxelMorph SVF、test 131 位）。
  1209_stat_within.png   受試者內比較：L superior parietal 原始 Dice vs 扣除各受試者平均（一般 CI vs 受試者內 CI）
  1209_stat_wilcoxon.png 配對 Wilcoxon：示意 5 位之秩次、H0 下 W+ 之分布、實際 FreeSurfer − SynthStrip（30 個結構）
  1209_stat_beta.png     受試者內斜率：示意（合併迴歸可反號）、實際 32 區合併 β 之重抽分布
  1209_stat_fdr.png      多重比較：68 區 p 值由小到大＋未校正／BH／Bonferroni 門檻、挑區規則（幾對方法顯著）
  1209_stat_robust.png   穩健方法：示意 5 位（一位極端值）之 OLS vs Theil–Sen、秩次（Spearman）、10 個兩點斜率
數字另存 1209_stat_demo.json 給 build.js 讀（不手打）。
實際資料的算法與 ASD/v3_surface_slopes.py、ASD/v3_effect_regions.py 相同（重抽用同一個 seed，β 與 CI 會跟 1209_surface_slopes.json 對一次）；
不改任何既有的程式與資料。用法：python ASD\\slides_src\\2026-12-09_meeting\\make_stats_demo.py
"""
import csv
import json
import os
import sys
from itertools import combinations

import numpy as np
from scipy.stats import linregress, pearsonr, spearmanr, theilslopes, wilcoxon
from scipy.stats import t as t_dist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'ASD'))
import v3_ba_deep as B                                       # noqa: E402  （backend Agg、字型設定在這裡）
import v3_surface_slopes as SS                               # noqa: E402
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402
from matplotlib.patches import Patch                         # noqa: E402

plt.rcParams['axes.unicode_minus'] = True                    # 負號用 U+2212（DejaVu Sans 補字）
CH = os.path.join(ROOT, 'models', 'deck_charts')
INK, MUTED, RULE, GRAY = SS.INK, SS.MUTED, SS.RULE, SS.GRAY
C_MAIN, C_POS = SS.C_MAIN, SS.C_POS
TC, TM = SS.TC, SS.TM
TOOLS = ['freesurfer', 'synthstrip', 'tigerbx']
TNAME = ['FreeSurfer', 'SynthStrip', 'tigerbx']
FS = 10.0
FW, FH = 12.13, 3.15                                         # 圖寬＝投影片內容寬（吋），高度留給方程式與條列
SP_LAB = 1029                                                # L superior parietal


def style(ax, grid='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=FS - 1.6, length=2.5)
    if grid:
        ax.grid(axis=grid, color=RULE, lw=0.6, zorder=0)


def title(ax, s):
    ax.set_title(s, fontsize=FS + 0.4, color=INK, loc='left', pad=6)


def note(ax, s, x=0.98, y=0.96, ha='right', va='top', color=INK):
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=FS - 0.8, color=color,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))


def save(fig, name):
    p = os.path.join(CH, name)
    fig.savefig(p, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', p)


def ci_plain(Z):
    n = Z.shape[0]
    return (t_dist.ppf(0.975, n - 1) * Z.std(0, ddof=1) / np.sqrt(n)).tolist()


def main():
    D = {t: B.load(t) for t in TOOLS}
    files = D['freesurfer']['files']
    assert all(D[t]['files'] == files for t in TOOLS)
    n = len(files)
    out = {'n': n}

    # ═════════════════ 1. 受試者內比較（L superior parietal）
    Y = np.stack([D[t]['d_%d' % SP_LAB] for t in TOOLS], 1)          # n × 3
    Yc = Y - Y.mean(1, keepdims=True) + Y.mean()                    # 式 (1)
    sd_between = float(Y.mean(1).std(ddof=1))                        # 受試者平均之 SD
    sd_within = float((Y - Y.mean(1, keepdims=True)).std(ddof=1))     # 扣除受試者平均後之 SD
    ci_raw, ci_ws = ci_plain(Y), SS.ws_ci(Y)
    tb_gt_fs = int((Y[:, 2] > Y[:, 0]).sum())
    out['within'] = {'region': 'L superior parietal', 'sd_between': sd_between, 'sd_within': sd_within,
                     'mean': Y.mean(0).tolist(), 'ci_raw': ci_raw, 'ci_ws': ci_ws, 'tb_gt_fs': tb_gt_fs,
                     'min': float(Y.min()), 'max': float(Y.max())}
    fig, axs = plt.subplots(1, 2, figsize=(FW, FH))
    for ax, Z, ci, ttl, sd, lab, cil in ((axs[0], Y, ci_raw, '(a) 原始 Dice（每條線為一位受試者）', sd_between, '受試者間 SD', '一般 95% CI'),
                                         (axs[1], Yc, ci_ws, '(b) 扣除各受試者之平均後（式 1）', sd_within, '受試者內 SD',
                                          '受試者內 95% CI（式 2）')):
        for row in Z:
            ax.plot([0, 1, 2], row, color=GRAY, lw=0.5, alpha=0.28, zorder=1)
        for j in range(3):   # 平均畫在線上（x = 0、1、2），疊在灰線上面（12-03：以前往右挪 0.13，點跟線對不上）
            ax.errorbar(j, Z[:, j].mean(), yerr=ci[j], fmt=TM[j], color=TC[j], mec='white', mew=0.8, ms=8,
                        elinewidth=2.0, capsize=4, capthick=1.6, zorder=3)
            # 12-04 使用者：點旁標平均值。(a)(b) 縱軸範圍不同、(b) 的線密處偏離平均，看起來像兩格平均不同；標數字一看就知道相同
            ax.text(j + 0.1, Z[:, j].mean(), '%.3f' % Z[:, j].mean(), ha='left', va='center', fontsize=FS - 0.6, color=INK, zorder=4,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9))
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(TNAME, fontsize=FS - 0.6, color=INK)
        ax.set_xlim(-0.3, 3.7)   # 右邊留空白放說明，不蓋到任何一條線（12-03：以前放左上角，白底蓋住線的左半段）
        style(ax)
        title(ax, ttl)
        ax.text(2.25, 0.96, '%s = %.3f\n誤差線：\n%s' % (lab, sd, cil), transform=ax.get_xaxis_transform(), ha='left', va='top',
                fontsize=FS - 0.8, color=INK, linespacing=1.4, bbox=dict(boxstyle='square,pad=0.2', fc='white', ec='none'))
    # (b) 縱軸用自動範圍，131 條線全部畫得到（12-03：以前只取 1～99 百分位，切掉 2 條）
    axs[0].set_ylabel('Dice（L superior parietal）', fontsize=FS - 0.6, color=MUTED)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.1, wspace=0.16)
    save(fig, '1209_stat_within.png')

    # ═════════════════ 2. 配對 Wilcoxon
    d_toy = np.array([0.002, -0.001, 0.005, -0.003, 0.004])
    rk = np.argsort(np.argsort(np.abs(d_toy))) + 1
    w_obs = int(rk[d_toy > 0].sum())
    m5 = len(d_toy)
    null = np.zeros(m5 * (m5 + 1) // 2 + 1, int)
    for signs in range(2 ** m5):
        null[sum(r for k, r in enumerate(range(1, m5 + 1)) if signs >> k & 1)] += 1
    mu = m5 * (m5 + 1) / 4
    extreme = np.array([abs(w - mu) >= abs(w_obs - mu) for w in range(len(null))])
    p_toy = float(null[extreme].sum() / 2 ** m5)
    assert abs(p_toy - wilcoxon(d_toy, method='exact').pvalue) < 1e-12
    dr = D['freesurfer']['dice30'] - D['synthstrip']['dice30']
    p_real = float(wilcoxon(D['freesurfer']['dice30'], D['synthstrip']['dice30']).pvalue)
    out['wilcoxon'] = {'toy_d': d_toy.tolist(), 'toy_rank': rk.tolist(), 'toy_w': w_obs, 'toy_n_extreme': int(null[extreme].sum()),
                       'toy_p': p_toy, 'real_n_pos': int((dr > 0).sum()), 'real_p': p_real, 'real_mean': float(dr.mean())}
    fig, axs = plt.subplots(1, 3, figsize=(FW, FH), gridspec_kw={'width_ratios': [1, 1.15, 1.15]})
    ax = axs[0]
    cols = [C_MAIN if v > 0 else C_POS for v in d_toy]
    ax.bar(range(1, 6), d_toy * 1000, color=cols, width=0.6, zorder=2)
    for i, (v, r) in enumerate(zip(d_toy, rk)):
        ax.text(i + 1, v * 1000 + (0.35 if v > 0 else -0.35), 'R=%d' % r, ha='center', va='bottom' if v > 0 else 'top',
                fontsize=FS - 1.2, color=INK)
    ax.axhline(0, color=GRAY, lw=0.9)
    ax.set_ylim(-4.6, 6.6)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel('受試者 i', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('Δy（× 10⁻³）', fontsize=FS - 0.8, color=MUTED)
    style(ax)
    title(ax, '(a) 示意：5 位之 Δy 與秩次 R')
    note(ax, 'W⁺ = 2 + 5 + 4 = %d' % w_obs, x=0.03, y=0.05, ha='left', va='bottom')
    ax = axs[1]
    ax.bar(range(len(null)), null, color=[C_POS if e else '#C9CDCD' for e in extreme], width=0.75, zorder=2)
    ax.axvline(w_obs, color=INK, lw=1.0, ls=(0, (3, 2)))
    ax.set_xlabel('W⁺', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('組合數', fontsize=FS - 0.8, color=MUTED)
    ax.set_xticks([0, 4, 7.5, 11, 15])
    ax.set_xticklabels(['0', '4', '7.5', '11', '15'])
    ax.yaxis.set_major_locator(plt.MultipleLocator(1))
    ax.set_ylim(0, 3.9)
    style(ax)
    title(ax, '(b) H₀ 下 W⁺ 之分布（2⁵ = 32 種正負組合）')
    note(ax, '橘色：與 11 同等或更極端\np = %d/32 = %.2f' % (null[extreme].sum(), p_toy), x=0.03, ha='left')
    ax = axs[2]
    bins = np.linspace(-0.02, 0.02, 33)
    ax.hist(np.clip(dr, bins[0], bins[-1] - 1e-9), bins=bins, color='#C9CDCD', edgecolor='white', zorder=2)
    ax.hist(np.clip(dr[dr > 0], bins[0], bins[-1] - 1e-9), bins=bins, color=C_MAIN, edgecolor='white', zorder=3)
    ax.axvline(0, color=INK, lw=1.0)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.01))
    ax.set_xlabel('Δy＝FreeSurfer − SynthStrip（Dice，30 個結構）', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('人數', fontsize=FS - 0.8, color=MUTED)
    style(ax)
    title(ax, '(c) 實際資料（%d 位）' % n)
    note(ax, 'Δy > 0（藍）：%d/%d 位\np = %.2f' % ((dr > 0).sum(), n, p_real))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.17, wspace=0.27)
    save(fig, '1209_stat_wilcoxon.png')

    # ═════════════════ 3. 受試者內斜率 β
    Xt = np.array([[15, 11, 7], [13, 9, 5.]])
    Yt = np.array([[.600, .605, .610], [.480, .485, .490]])
    b_pool_toy = float(linregress(Xt.ravel(), Yt.ravel()).slope)
    Ut, Vt = Xt - Xt.mean(1, keepdims=True), Yt - Yt.mean(1, keepdims=True)
    b_ws_toy = float((Ut * Vt).sum() / (Ut * Ut).sum())
    # 實際：32 區合併（只扣受試者效應），同 v3_surface_slopes.py（同 seed、同重抽矩陣）
    surf = [p['lab'] for p in json.load(open(os.path.join(CH, '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']]
    rng = np.random.default_rng(SS.SEED)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(SS.NB)])
    num = den = 0
    for l in surf:
        X = np.stack([D[t]['r_%d' % l] / 1000 for t in TOOLS], 1)
        Yl = np.stack([D[t]['d_%d' % l] for t in TOOLS], 1)
        a, b = SS.fe_parts(X - X.mean(1, keepdims=True), Yl - Yl.mean(1, keepdims=True), W, False)
        num, den = num + a, den + b
    bb = num / den
    ci = np.percentile(bb[1:], [2.5, 97.5])
    ref = json.load(open(os.path.join(CH, '1209_surface_slopes.json'), encoding='utf-8'))['pooled']['subj']['all']
    assert abs(bb[0] - ref['beta']) < 1e-12 and np.allclose(ci, ref['ci'], atol=1e-12), '跟 1209_surface_slopes.json 對不上'
    out['beta'] = {'toy_pool': b_pool_toy, 'toy_within': b_ws_toy, 'beta': float(bb[0]), 'ci': ci.tolist(),
                   'nb': SS.NB, 'n_ge0': int((bb[1:] >= 0).sum()), 'n_regions': len(surf)}
    fig, axs = plt.subplots(1, 2, figsize=(FW, FH), gridspec_kw={'width_ratios': [1, 1.25]})
    ax = axs[0]
    xs = np.array([3.5, 16.5])
    ax.plot(xs, Yt.mean() + b_pool_toy * (xs - Xt.mean()), color=C_POS, lw=1.8, zorder=2)
    for s_, nm in enumerate(('A', 'B')):
        xx = np.array([Xt[s_].min() - 1.2, Xt[s_].max() + 1.2])
        ax.plot(xx, Yt[s_].mean() + b_ws_toy * (xx - Xt[s_].mean()), color=C_MAIN, lw=1.8, ls=(0, (4, 2)), zorder=2)
        for j in range(3):
            ax.scatter(Xt[s_, j], Yt[s_, j], s=46, marker=TM[j], color=TC[j], edgecolor='white', lw=0.8, zorder=3)
        ax.text(Xt[s_].max() + 1.5, Yt[s_].min() - 0.004, '受試者 ' + nm, fontsize=FS - 1.0, color=INK, va='top')
    ax.set_xlim(2.5, 20.5)
    ax.set_ylim(0.455, 0.635)
    ax.set_xlabel('殘留 r（cm³）', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('Dice y', fontsize=FS - 0.8, color=MUTED)
    style(ax, grid='both')
    title(ax, '(a) 示意：合併迴歸 vs 受試者內迴歸')
    ax.legend([Line2D([0], [0], color=C_POS, lw=1.8), Line2D([0], [0], color=C_MAIN, lw=1.8, ls=(0, (4, 2)))],
              [('合併所有點：斜率 %+.3f' % b_pool_toy).replace('-', '−'), ('受試者內：斜率 %+.5f' % b_ws_toy).replace('-', '−')],
              loc='center right', bbox_to_anchor=(1.0, 0.31), frameon=False, fontsize=FS - 1.2, labelcolor=INK)
    ax = axs[1]
    lo_, hi_ = bb[1:].min(), bb[1:].max()
    bins = np.linspace(lo_ - 0.00005, hi_ + 0.00005, 41)
    inside = (bb[1:] >= ci[0]) & (bb[1:] <= ci[1])
    ax.hist(bb[1:][inside], bins=bins, color=C_MAIN, alpha=0.85, edgecolor='white', zorder=2)
    ax.hist(bb[1:][~inside], bins=bins, color='#C9CDCD', edgecolor='white', zorder=2)
    ax.axvline(bb[0], color=INK, lw=1.4)
    ax.axvline(0, color=C_POS, lw=1.4, ls=(0, (3, 2)))
    ax.set_xlim(min(lo_, ci[0]) - 0.0002, 0.00012)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: ('%.4f' % v).replace('-', '−') if abs(v) > 1e-12 else '0'))
    ax.set_xlabel('32 區合併之 β（Dice／cm³）', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('次數', fontsize=FS - 0.8, color=MUTED)
    style(ax)
    title(ax, '(b) 實際資料：以受試者為單位重抽 %s 次' % format(SS.NB, ','))
    note(ax, ('β = %.4f\n95%% CI %.4f～%.4f\n≥ 0：%d/%s 次' % (bb[0], ci[0], ci[1], (bb[1:] >= 0).sum(), format(SS.NB, ','))).replace('-', '−'),
         x=0.87)
    ax.legend([Patch(color=C_MAIN, alpha=0.85), Patch(color='#C9CDCD'), Line2D([0], [0], color=INK, lw=1.4),
               Line2D([0], [0], color=C_POS, lw=1.4, ls=(0, (3, 2)))],
              ['中間 95%（＝95% CI）', '兩端各 2.5%', '原始資料之 β', 'β = 0'], loc='center right', bbox_to_anchor=(0.87, 0.38),
              frameon=False, fontsize=FS - 1.2, labelcolor=INK)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.17, wspace=0.2)
    save(fig, '1209_stat_beta.png')

    # ═════════════════ 4. 多重比較（FDR）與挑區規則
    sel = list(csv.DictReader(open(os.path.join(ROOT, 'models', 'skullstrip_check', 'v3_effect_regions', 'selection.csv'),
                                   encoding='utf-8')))
    m = len(sel)
    pr = 'FS-SS'
    ps = np.array([1.0 if r['p_' + pr] in ('', 'nan') else float(r['p_' + pr]) for r in sel])
    qs = np.array([1.0 if r['q_' + pr] in ('', 'nan') else float(r['q_' + pr]) for r in sel])
    order = np.argsort(ps)
    p_sorted, q_sorted = ps[order], qs[order]
    i = np.arange(1, m + 1)
    n_unc, n_bh, n_bon = int((ps < 0.05).sum()), int((qs < 0.05).sum()), int((ps < 0.05 / m).sum())
    nsig = np.array([int(r['n_sig_neg']) for r in sel])
    n_by = [int((nsig == k).sum()) for k in range(4)]
    n_sel = int(sum(r['selected'] == '1' for r in sel))
    assert n_sel == n_by[2] + n_by[3]
    out['fdr'] = {'pair': 'FreeSurfer vs SynthStrip', 'm': m, 'n_unc': n_unc, 'n_bh': n_bh, 'n_bon': n_bon,
                  'expected_fp': m * 0.05, 'n_by_pairs': n_by, 'n_selected': n_sel}
    fig, axs = plt.subplots(1, 2, figsize=(FW, FH), gridspec_kw={'width_ratios': [2.1, 1]})
    ax = axs[0]
    show = 40                                                       # 只畫前 40 名，後面都是大 p
    k = np.arange(1, show + 1)
    c = [C_MAIN if q < 0.05 else (C_POS if p < 0.05 else 'white') for p, q in zip(p_sorted[:show], q_sorted[:show])]
    ax.plot(k, np.full(show, 0.05), color=C_POS, lw=1.2, ls=(0, (3, 2)), zorder=1)
    ax.plot(k, k / m * 0.05, color=C_MAIN, lw=1.4, zorder=1)
    ax.plot(k, np.full(show, 0.05 / m), color=GRAY, lw=1.2, ls=(0, (1, 1.5)), zorder=1)
    ax.scatter(k, np.maximum(p_sorted[:show], 1e-30), s=22, color=c, edgecolor=[x if x != 'white' else GRAY for x in c], lw=0.9, zorder=3)
    ax.set_yscale('log')
    ax.set_ylim(1e-12, 1.5)
    ax.yaxis.set_major_locator(plt.FixedLocator([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1]))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '1' if v >= 1 else '10⁻%d' % round(-np.log10(v))))
    ax.set_xlim(0, show + 1)
    ax.set_xlabel('名次 i（p 由小到大；只畫前 %d 名，共 %d 區）' % (show, m), fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('p 值（對數刻度）', fontsize=FS - 0.8, color=MUTED)
    style(ax, grid='y')
    title(ax, '(a) 皮質 %d 區之 p 值（FreeSurfer vs SynthStrip，殘留差 vs Dice 差之 Spearman）' % m)
    ax.legend([Line2D([0], [0], color=C_POS, lw=1.2, ls=(0, (3, 2))), Line2D([0], [0], color=C_MAIN, lw=1.4),
               Line2D([0], [0], color=GRAY, lw=1.2, ls=(0, (1, 1.5)))],
              ['未校正 p < 0.05：%d 區' % n_unc, 'FDR（式 8）：%d 區' % n_bh, 'Bonferroni p < 0.05/%d：%d 區' % (m, n_bon)],
              loc='lower right', frameon=True, framealpha=0.9, edgecolor='none', fontsize=FS - 1.2, labelcolor=INK)
    ax = axs[1]
    ax.bar(range(4), n_by, color=['#C9CDCD', '#C9CDCD', C_MAIN, C_MAIN], width=0.62, zorder=2)
    for k_, v in enumerate(n_by):
        ax.text(k_, v + 0.8, str(v), ha='center', va='bottom', fontsize=FS - 0.8, color=INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['0', '1', '2', '3'])
    ax.set_ylim(0, max(n_by) * 1.18)
    ax.set_xlabel('三對方法中，r < 0 且 q < 0.05 之對數', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('區數', fontsize=FS - 0.8, color=MUTED)
    style(ax)
    title(ax, '(b) 挑區規則（事先訂定）：≥ 2 對 → %d 區' % n_sel)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.17, wspace=0.2)
    save(fig, '1209_stat_fdr.png')

    # ═════════════════ 5. 穩健方法：Spearman、Theil–Sen
    x = np.array([2, 5, 8, 12, 30.])
    y = np.array([-.005, -.010, -.012, -.020, -.015])
    ols5, ols4 = linregress(x, y), linregress(x[:4], y[:4])
    ts5, ts4 = theilslopes(y, x), theilslopes(y[:4], x[:4])
    r_p, r_s = float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])
    prs = list(combinations(range(5), 2))
    sl = np.array([((y[j] - y[i_]) / (x[j] - x[i_])) for i_, j in prs])
    with_out = np.array([j == 4 for _, j in prs])                     # 含極端值（第 5 位）之兩點
    out['robust'] = {'pearson': r_p, 'spearman': r_s, 'ols5': float(ols5.slope), 'ols4': float(ols4.slope),
                     'ts5': float(ts5[0]), 'ts4': float(ts4[0]), 'n_pairs_131': n * (n - 1) // 2}
    fig, axs = plt.subplots(1, 3, figsize=(FW, FH), gridspec_kw={'width_ratios': [1.25, 0.85, 1.2]})
    ax = axs[0]
    xx = np.array([0, 32.])
    ax.plot(xx, ols5.intercept + ols5.slope * xx, color=C_POS, lw=1.8, zorder=2)
    ax.plot(xx, ols4.intercept + ols4.slope * xx, color=GRAY, lw=1.4, ls=(0, (1, 1.5)), zorder=2)
    ax.plot(xx, ts5[1] + ts5[0] * xx, color=C_MAIN, lw=1.8, ls=(0, (4, 2)), zorder=2)
    ax.scatter(x[:4], y[:4], s=40, color=INK, zorder=3)
    ax.scatter(x[4:], y[4:], s=60, facecolor='white', edgecolor=C_POS, lw=1.6, zorder=3)
    ax.annotate('極端值', (x[4], y[4]), xytext=(x[4] - 3, y[4] - 0.006), fontsize=FS - 1.0, color=C_POS,
                arrowprops=dict(arrowstyle='-', color=C_POS, lw=0.8))
    ax.set_xlabel('Δr（cm³）', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('Δy（Dice）', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylim(-0.026, 0.0)
    style(ax, grid='both')
    title(ax, '(a) 示意：5 位，其中一位為極端值')
    fmt = lambda v: ('%+.4f' % v).replace('-', '−')                                         # noqa: E731
    ax.legend([Line2D([0], [0], color=C_POS, lw=1.8), Line2D([0], [0], color=GRAY, lw=1.4, ls=(0, (1, 1.5))),
               Line2D([0], [0], color=C_MAIN, lw=1.8, ls=(0, (4, 2)))],
              ['最小平方法（5 位）：%s' % fmt(ols5.slope), '最小平方法（去除極端值）：%s' % fmt(ols4.slope),
               'Theil–Sen（5 位）：%s' % fmt(ts5[0])],
              loc='upper right', frameon=True, framealpha=0.9, edgecolor='none', fontsize=FS - 1.6, labelcolor=INK)
    ax = axs[1]
    rx, ry = np.argsort(np.argsort(x)) + 1, np.argsort(np.argsort(y)) + 1
    ax.scatter(rx[:4], ry[:4], s=40, color=INK, zorder=3)
    ax.scatter(rx[4:], ry[4:], s=60, facecolor='white', edgecolor=C_POS, lw=1.6, zorder=3)
    ax.set_xticks(range(1, 6))
    ax.set_yticks(range(1, 6))
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(0.4, 5.6)
    ax.set_xlabel('rank(Δr)', fontsize=FS - 0.8, color=MUTED)
    ax.set_ylabel('rank(Δy)', fontsize=FS - 0.8, color=MUTED)
    style(ax, grid='both')
    title(ax, '(b) Spearman：先轉為秩次')
    note(ax, ('Pearson r = %.2f\nSpearman ρ = %.2f' % (r_p, r_s)).replace('-', '−'))
    ax = axs[2]
    ax.scatter(sl[~with_out], np.zeros((~with_out).sum()), s=44, color=INK, zorder=3)
    ax.scatter(sl[with_out], np.zeros(with_out.sum()), s=56, facecolor='white', edgecolor=C_POS, lw=1.6, zorder=3)
    ax.axvline(np.median(sl), color=C_MAIN, lw=1.8, ls=(0, (4, 2)))
    ax.axvline(0, color=GRAY, lw=0.9)
    ax.set_yticks([])
    ax.set_ylim(-1, 1)
    ax.spines['left'].set_visible(False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: ('%.4f' % v).replace('-', '−') if abs(v) > 1e-12 else '0'))
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.001))
    ax.set_xlabel('兩點之斜率（Dice／cm³）', fontsize=FS - 0.8, color=MUTED)
    style(ax, grid='x')
    title(ax, '(c) Theil–Sen：10 個兩點斜率之中位數')
    note(ax, ('中位數 = %.5f' % np.median(sl)).replace('-', '−') + '\n橘圈：含極端值之 4 個斜率', x=0.03, y=0.05, ha='left', va='bottom')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.17, wspace=0.28)
    save(fig, '1209_stat_robust.png')

    p = os.path.join(CH, '1209_stat_demo.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:2500])


if __name__ == '__main__':
    main()
