# -*- coding: utf-8 -*-
"""v3 三種去頭殼：Bland–Altman 圖與深層灰質（老師 11/25 紅字，2026-11-27）→ models\\skullstrip_check\\v3_ba\\

老師寫的：p1「BA Plot」；p12「不要用人數比」「也可以去看深層區」。
11/25 簡報第 12 頁是「131 位中，各方法殘留最多、Dice 最高各幾位」（數人頭）→ 改成看差多少：
  - 同一位受試者兩套比：差 = A − B（Dice 或殘留）；BA 圖橫軸 = (A + B) / 2、縱軸 = A − B，
    虛線 = 平均差（bias）、上下兩條 = 平均差 ± 1.96 SD（limits of agreement，約 95% 的人落在裡面）
  - 每一區：131 位的平均差與其 95% 信賴區間（t 分布），配對 Wilcoxon 檢定、FDR
深層灰質：論文 30 個結構裡的 7 對（視丘、尾核、殼核、蒼白球、海馬、杏仁核、ventral DC；accumbens 不在 30 個結構裡，沒算）。
  離殘留很遠：若三套在這裡也有差，就不是殘留在附近造成的（比較可能是各套自己的 affine 不同）。

資料（都是現成的 CSV，不跑模型）：
  - 30 個結構與每個結構：models\\v3_<工具>_exp6\\dice_<epoch>.csv（配準後）、dice_baseline.csv（affine）；epoch = val 最高
  - 皮質 68 區的 Dice、每一區旁的殘留：models\\skullstrip_check\\v3_parcels\\<工具>.csv（ASD\\v3_parcel_residue.py）
  - 表面 32 區：11/25 簡報同一組（models\\deck_charts\\1125_v3_numbers.json 的 surface；只看 atlas 外側面面積選的，不看 Dice）

用法：python ASD\\v3_ba_deep.py
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon, false_discovery_control, t as tdist

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
J = lambda *p: os.path.join(ROOT, *p)      # noqa: E731
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding='utf-8', errors='replace')

OUT = J('models', 'skullstrip_check', 'v3_ba')
PARCELS = J('models', 'skullstrip_check', 'v3_parcels')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'cm'
INK, MUTED, PAPER, RULE, GRAY = '#141A1D', '#5F6A6B', '#FFFFFF', '#D9D9D2', '#9A9A93'
plt.rcParams['figure.facecolor'] = PAPER
plt.rcParams['axes.facecolor'] = PAPER
# 同 11/25 簡報（make_v3.py）：FreeSurfer 紅、SynthStrip 綠、tigerbx 藍
TOOLS = [('freesurfer', 'FreeSurfer', '#C8372D'), ('synthstrip', 'SynthStrip', '#2E8B3E'), ('tigerbx', 'tigerbx', '#2F6DB5')]
DISP = {t: d for t, d, _ in TOOLS}
PAIRS = [('freesurfer', 'synthstrip'), ('freesurfer', 'tigerbx'), ('synthstrip', 'tigerbx')]
DEEP = [(10, 49, 'thalamus'), (11, 50, 'caudate'), (12, 51, 'putamen'), (13, 52, 'pallidum'),
        (17, 53, 'hippocampus'), (18, 54, 'amygdala'), (28, 60, 'ventral DC')]
DEEP_LABS = [l for a, b, _ in DEEP for l in (a, b)]
DK_DISP = {1: 'banks of STS', 2: 'caudal anterior cingulate', 3: 'caudal middle frontal', 5: 'cuneus', 6: 'entorhinal',
           7: 'fusiform', 8: 'inferior parietal', 9: 'inferior temporal', 10: 'isthmus cingulate', 11: 'lateral occipital',
           12: 'lateral orbitofrontal', 13: 'lingual', 14: 'medial orbitofrontal', 15: 'middle temporal',
           16: 'parahippocampal', 17: 'paracentral', 18: 'pars opercularis', 19: 'pars orbitalis', 20: 'pars triangularis',
           21: 'pericalcarine', 22: 'postcentral', 23: 'posterior cingulate', 24: 'precentral', 25: 'precuneus',
           26: 'rostral anterior cingulate', 27: 'rostral middle frontal', 28: 'superior frontal', 29: 'superior parietal',
           30: 'superior temporal', 31: 'supramarginal', 32: 'frontal pole', 33: 'temporal pole', 34: 'transverse temporal',
           35: 'insula'}


def read_rows(p):
    return list(csv.DictReader(open(p, encoding='utf-8')))


def best_epoch(exp):
    rows = read_rows(J('models', exp, 'dice_curve_val.csv'))
    return '%04d' % int(max(rows, key=lambda x: float(x['dice_mean']))['epoch'])


def load(tool):
    exp = 'v3_%s_exp6' % tool
    ep = best_epoch(exp)
    reg = {r['file']: r for r in read_rows(J('models', exp, 'dice_%s.csv' % ep))}
    aff = {r['file']: r for r in read_rows(J('models', exp, 'dice_baseline.csv'))}
    par = {r['file']: r for r in read_rows(os.path.join(PARCELS, tool + '.csv'))}
    files = sorted(reg)
    assert files == sorted(aff) == sorted(par), tool
    g = lambda src, k: np.array([float(src[f][k]) for f in files])     # noqa: E731
    o = {'epoch': int(ep), 'files': files, 'dice30': g(reg, 'dice_mean'), 'dice30_aff': g(aff, 'dice_mean'),
         'res_total': g(par, 'res_total') / 1000}
    for l in DEEP_LABS:
        o['reg_%d' % l], o['aff_%d' % l] = g(reg, 'label_%d' % l), g(aff, 'label_%d' % l)
    for k in par[files[0]]:
        if k[:2] in ('d_', 'a_', 'r_'):
            o[k] = g(par, k)
    # v3_parcel_residue.py 自己重算的 30 結構要跟 test_dice.py 一致（不同 GPU 每位最多差約 1e-4）
    assert np.abs(g(par, 'dice30') - o['dice30']).max() < 5e-4, tool
    return o


def load_ants(tool):
    """12-04 新增（12/9 簡報的 ANTs 版各頁用）：格式同 load()，殘留（r_）、affine（dice30_aff、aff_）照 load()（同一份前處理），
    Dice 換成 ANTs SyN：30 個結構（dice30）與深層（reg_）＝ models\\ants_syn_v3\\<工具>\\dice_syn_test.csv（ants_syn_baseline.py --merge-cortex），
    皮質 68 區（d_）＝ v3_parcels\\<工具>_ants.csv（v3_ants_residue.py 算的）。load() 不動"""
    o = dict(load(tool))
    files = o['files']
    syn = {r['file']: r for r in read_rows(J('models', 'ants_syn_v3', tool, 'dice_syn_test.csv'))}
    par = {r['file']: r for r in read_rows(os.path.join(PARCELS, tool + '_ants.csv'))}
    assert sorted(syn) == sorted(par) == files, tool
    g = lambda src, k: np.array([float(src[f][k]) for f in files])     # noqa: E731
    o['epoch'] = None
    o['dice30'] = g(syn, 'dice_mean')
    for l in DEEP_LABS:
        o['reg_%d' % l] = g(syn, 'label_%d' % l)
    dk = [k for k in par[files[0]] if k.startswith('d_')]
    assert sorted(dk) == sorted(k for k in o if k.startswith('d_')), tool      # 皮質區跟 VoxelMorph 那份同一組
    for k in dk:
        o[k] = g(par, k)
    assert np.abs(g(par, 'dice30') - o['dice30']).max() < 5e-4, tool
    return o


def paired(x, y):
    """A − B 的平均差、95% CI（t）、bias ± 1.96 SD、Wilcoxon p、A 較高的人數。"""
    d = x - y
    n = len(d)
    m, sd = float(d.mean()), float(d.std(ddof=1))
    h = float(tdist.ppf(0.975, n - 1) * sd / np.sqrt(n))
    p = float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0
    return {'mean': m, 'ci': [m - h, m + h], 'sd': sd, 'loa': [m - 1.96 * sd, m + 1.96 * sd], 'p': p,
            'n_a_higher': int(np.sum(d > 0)), 'n': n}


def ptxt(p):
    return 'p < 0.001' if p < 0.001 else 'p = %.3f' % p if p < 0.1 else 'p = %.2f' % p


def clean(ax, grid='both'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=MUTED, labelsize=9)
    if grid:
        ax.grid(axis=grid, color=RULE, lw=0.6)
        ax.set_axisbelow(True)


def save(fig, name, dpi=200):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=dpi, facecolor=PAPER)
    plt.close(fig)
    print('[OK]', p)


def ba(ax, x, y, c=None, norm=None, cmap='RdBu_r'):
    """Bland–Altman：橫軸 (A + B) / 2、縱軸 A − B。c 給了就依 c 上色（例如殘留差）。回傳 paired() 的結果。"""
    st = paired(x, y)
    mx, d = (x + y) / 2, x - y
    if c is None:
        ax.scatter(mx, d, s=12, color=INK, alpha=0.55, lw=0, zorder=3)
        sc = None
    else:
        sc = ax.scatter(mx, d, s=14, c=c, cmap=cmap, norm=norm, lw=0.3, edgecolor='#7A7A74', zorder=3)
    ax.axhline(0, color=GRAY, lw=0.9, zorder=1)
    ax.axhline(st['mean'], color=INK, lw=1.4, ls='--', zorder=2)
    for v in st['loa']:
        ax.axhline(v, color=INK, lw=0.9, ls=':', zorder=2)
    lim = max(abs(d).max(), abs(st['loa'][0]), abs(st['loa'][1])) * 1.15
    ax.set_ylim(-lim, lim)
    clean(ax)
    ax.text(0.02, 0.97, '平均差 %+.4f（95%% CI %+.4f～%+.4f）\n±1.96 SD：%+.4f～%+.4f\n%s；A 較高 %d/%d 位'
            % (st['mean'], st['ci'][0], st['ci'][1], st['loa'][0], st['loa'][1], ptxt(st['p']), st['n_a_higher'], st['n']),
            transform=ax.transAxes, ha='left', va='top', fontsize=8.2, color=INK,
            bbox=dict(boxstyle='round,pad=0.25', fc='w', ec='none', alpha=0.85), zorder=5)
    return st, sc


def group_mean(o, labs, pre):
    return np.nanmean(np.stack([o['%s%d' % (pre, l)] for l in labs]), axis=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    D = {t: load(t) for t, _, _ in TOOLS}
    files = D['freesurfer']['files']
    assert all(D[t]['files'] == files for t in D)
    num = {'epoch': {t: D[t]['epoch'] for t in D}, 'n': len(files)}

    dk = sorted(int(k[2:]) for k in D['freesurfer'] if k.startswith('d_'))
    assert len(dk) == 68
    surf = [p['lab'] for p in json.load(open(J('models', 'deck_charts', '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']]
    assert len(surf) == 32 and set(surf) <= set(dk)
    other = [l for l in dk if l not in surf]
    groups = [('表面 32 區（11/25 那一組）', surf, 'd_', surf), ('其他皮質 36 區', other, 'd_', other),
              ('深層灰質 14 個結構', DEEP_LABS, 'reg_', DEEP_LABS)]

    # ── 1. 30 個結構：BA 圖（affine、配準後 × 三組配對）
    fig, axs = plt.subplots(2, 3, figsize=(12.6, 7.4), squeeze=False)
    num['ba_dice30'] = {}
    for i, (key, name) in enumerate((('dice30_aff', 'affine'), ('dice30', '配準後'))):
        for j, (a, b) in enumerate(PAIRS):
            ax = axs[i][j]
            st, _ = ba(ax, D[a][key], D[b][key])
            num['ba_dice30']['%s_%s_%s' % (key, a, b)] = st
            ax.set_title('%s − %s（%s）' % (DISP[a], DISP[b], name), fontsize=11, color=INK, loc='left')
            ax.set_xlabel('兩者之平均 Dice', fontsize=9.5, color=MUTED)
            ax.set_ylabel('Dice 差（A − B）', fontsize=9.5, color=MUTED)
    fig.text(0.01, 0.995, '30 個結構平均 Dice 之 Bland–Altman 圖（test 131 位；每點 = 1 位）　虛線 = 平均差、點線 = 平均差 ± 1.96 SD',
             ha='left', va='top', fontsize=10.5, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.08, hspace=0.42, wspace=0.3)
    save(fig, 'v3_ba_dice30.png')

    # ── 2. 三群區域的平均 Dice：BA 圖，點的顏色 = 該群旁之殘留差（A − B，cm³）
    fig, axs = plt.subplots(3, 3, figsize=(13.4, 11.0), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.88, top=0.94, bottom=0.05, hspace=0.42, wspace=0.28)
    num['ba_groups'] = {}
    num['residue_group'] = {}
    for i, (gname, labs, pre, rlabs) in enumerate(groups):
        res = {t: np.sum(np.stack([D[t]['r_%d' % l] for l in rlabs]), axis=0) / 1000 for t in D}
        num['residue_group'][gname] = {t: {'median_cm3': float(np.median(res[t])), 'mean_cm3': float(res[t].mean())} for t in D}
        diffs = [res[a] - res[b] for a, b in PAIRS]
        vmax = max(float(np.percentile(np.abs(np.concatenate(diffs)), 98)), 0.05)
        norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
        for j, (a, b) in enumerate(PAIRS):
            ax = axs[i][j]
            st, sc = ba(ax, group_mean(D[a], labs, pre), group_mean(D[b], labs, pre), c=res[a] - res[b], norm=norm)
            st['res_diff_mean_cm3'] = float(np.mean(res[a] - res[b]))
            num['ba_groups']['%s｜%s_%s' % (gname, a, b)] = st
            ax.set_title('%s − %s' % (DISP[a], DISP[b]), fontsize=11, color=INK, loc='left')
            ax.set_xlabel('兩者之平均 Dice', fontsize=9.5, color=MUTED)
            if j == 0:
                ax.set_ylabel('%s\nDice 差（A − B）' % gname, fontsize=10, color=INK)
        pos = axs[i][2].get_position()
        cb = fig.colorbar(sc, cax=fig.add_axes([0.9, pos.y0, 0.012, pos.height]))
        cb.set_label('殘留差 A − B（cm³）', fontsize=9, color=MUTED)
        cb.ax.tick_params(labelsize=8, colors=MUTED)
    fig.text(0.01, 0.995, '各群區域之平均 Dice（配準後）之 Bland–Altman 圖；顏色 = 該群旁之殘留差（紅 = A 殘留較多、藍 = B 殘留較多）',
             ha='left', va='top', fontsize=10.5, color=MUTED)
    save(fig, 'v3_ba_groups.png')

    # ── 3. 每一區的平均差與 95% CI（取代「人數比」）：表面 32 區＋深層灰質 14 個，三組配對各一欄
    rows = []
    for l in surf:
        rows.append(('表面', l, ('L ' if l < 2000 else 'R ') + DK_DISP[l % 1000], 'd_%d' % l, 'r_%d' % l))
    for a_, b_, nm in DEEP:
        for l, side in ((a_, 'L '), (b_, 'R ')):
            rows.append(('深層', l, side + nm, 'reg_%d' % l, 'r_%d' % l))
    stats = {pr: [paired(D[pr[0]][k], D[pr[1]][k]) for _, _, _, k, _ in rows] for pr in PAIRS}
    for pr in PAIRS:
        qs = false_discovery_control([s['p'] for s in stats[pr]])
        for s, q in zip(stats[pr], qs):
            s['q'] = float(q)
    n_r = len(rows)
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 0.205 * n_r + 1.6), sharey=True, sharex=True)
    ys = np.arange(n_r)[::-1].astype(float)
    ys[[k for k, r in enumerate(rows) if r[0] == '深層']] -= 1.0          # 兩群之間空一列
    for ax, pr in zip(axs, PAIRS):
        a, b = pr
        for y, (kind, l, nm, k, rk), s in zip(ys, rows, stats[pr]):
            rdiff = float(np.mean(D[a][rk] - D[b][rk])) / 1000
            col = '#B03A2E' if rdiff > 0.02 else '#2F5D9E' if rdiff < -0.02 else INK
            ax.plot(s['ci'], [y, y], color=col, lw=1.4, solid_capstyle='round')
            ax.scatter(s['mean'], y, s=22, color=col if s['q'] < 0.05 else 'w', edgecolor=col, lw=1.1, zorder=3)
        ax.axvline(0, color=GRAY, lw=0.9)
        clean(ax, grid='x')
        ax.set_title('%s − %s' % (DISP[a], DISP[b]), fontsize=11.5, color=INK)
        ax.set_xlabel('Dice 差（A − B），131 位平均與 95% CI', fontsize=9.5, color=MUTED)
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels([r[2] for r in rows], fontsize=8.6, color=INK)
    axs[0].set_ylim(ys.min() - 0.8, ys.max() + 0.8)
    yd = ys[[k for k, r in enumerate(rows) if r[0] == '深層']]
    for ax in axs:
        ax.axhline(yd.max() + 1.0, color=RULE, lw=0.8)
    fig.legend([Line2D([0], [0], color='#B03A2E', marker='o', lw=1.4), Line2D([0], [0], color='#2F5D9E', marker='o', lw=1.4),
                Line2D([0], [0], color=INK, marker='o', lw=1.4),
                Line2D([0], [0], color=INK, marker='o', lw=0, mfc='w')],
               ['該區旁 A 殘留較多（平均差 > 0.02 cm³）', 'B 殘留較多', '殘留差 ≤ 0.02 cm³', '空心 = FDR q ≥ 0.05'],
               loc='upper center', ncol=4, frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.17, right=0.99, top=1 - 0.75 / (0.205 * n_r + 1.6), bottom=0.6 / (0.205 * n_r + 1.6), wspace=0.12)
    save(fig, 'v3_forest_regions.png')
    num['regions'] = [{'kind': r[0], 'lab': r[1], 'disp': r[2],
                       **{'%s_%s' % pr: stats[pr][k] for pr in PAIRS},
                       'res_mean_cm3': {t: float(D[t][r[4]].mean()) / 1000 for t in D}} for k, r in enumerate(rows)]

    # ── 4. 深層灰質：各結構三套之平均 Dice（affine → 配準後）
    num['deep'] = {}
    print('\n深層灰質（131 位平均 Dice，affine → 配準後；旁邊的殘留平均 cm³）')
    for a_, b_, nm in DEEP:
        for l, side in ((a_, 'L'), (b_, 'R')):
            e = {t: {'aff': float(D[t]['aff_%d' % l].mean()), 'reg': float(D[t]['reg_%d' % l].mean()),
                     'res_cm3': float(D[t]['r_%d' % l].mean()) / 1000} for t in D}
            num['deep']['%s %s' % (side, nm)] = e
            print('  %-15s ' % ('%s %s' % (side, nm)) + '  '.join('%s %.3f→%.3f（殘留 %.3f）' % (DISP[t], e[t]['aff'], e[t]['reg'], e[t]['res_cm3']) for t in D))

    print('\n30 個結構 BA：')
    for k, s in num['ba_dice30'].items():
        print('  %-36s 平均差 %+.4f [%+.4f, %+.4f]  LoA %+.4f～%+.4f  %s  A 高 %d/%d' % (k, s['mean'], *s['ci'], *s['loa'], ptxt(s['p']), s['n_a_higher'], s['n']))
    print('\n三群區域 BA（配準後；殘留差 = 該群旁平均 A − B）：')
    for k, s in num['ba_groups'].items():
        print('  %-40s 平均差 %+.4f [%+.4f, %+.4f]  %s  A 高 %d/%d  殘留差 %+.1f cm³' % (k, s['mean'], *s['ci'], ptxt(s['p']), s['n_a_higher'], s['n'], s['res_diff_mean_cm3']))
    print('\n每群旁之殘留（中位數 cm³）：', {g: {DISP[t]: round(v['median_cm3'], 2) for t, v in d.items()} for g, d in num['residue_group'].items()})
    for pr in PAIRS:
        sig = [(r[2], s['mean']) for r, s in zip(rows, stats[pr]) if s['q'] < 0.05]
        print('%s − %s：FDR 顯著 %d/%d 區（表面 %d、深層 %d）' % (DISP[pr[0]], DISP[pr[1]], len(sig), n_r,
              sum(1 for r, s in zip(rows, stats[pr]) if s['q'] < 0.05 and r[0] == '表面'),
              sum(1 for r, s in zip(rows, stats[pr]) if s['q'] < 0.05 and r[0] == '深層')))
    json.dump(num, open(os.path.join(OUT, 'v3_ba_numbers.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', os.path.join(OUT, 'v3_ba_numbers.json'))


if __name__ == '__main__':
    main()
