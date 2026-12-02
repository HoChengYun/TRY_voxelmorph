# -*- coding: utf-8 -*-
"""v3 三種去頭殼：挑「殘留多寡對 Dice 影響明顯」的腦區來分析（老師 11/25 口頭；使用者 12-02 轉述）

🔴 挑區規則是事先定的（使用者 12-02 選「至少兩組顯著」），程式照規則自己挑，不手打區名：
  皮質 68 區，每一區、每一對方法（FS−SS、FS−TB、SS−TB）：同一位受試者兩套的「殘留差 vs Dice 差」Spearman r，
  每一對方法各自對 68 區做 FDR（Benjamini–Hochberg）→ q。三對中至少兩對「r < 0 且 q < 0.05」的區入選。
  （12-02 用 VoxelMorph 算出 11 區。挑區與分析用同一批資料，屬描述性分析，簡報要寫明。）
挑區永遠用 VoxelMorph；--ants 只是把同樣那幾區的 Dice 換成 ANTs SyN 的（殘留是前處理的性質，兩種配準共用），看是否同方向。

每一入選區、每一對方法：
- Spearman r、q（同上）
- Theil–Sen 斜率（每多 1 cm³ 殘留，Dice 之變化；95% CI）：對離群值穩健，比最小平方適合這種有幾位極端殘留的資料
- 平均殘留差（cm³）、平均 Dice 差、斜率 × 平均殘留差（＝平均殘留差可解釋的 Dice 差）

輸出（models\\skullstrip_check\\v3_effect_regions\\）：
- selection.csv：68 區全部的 r、p、q 與是否入選（給人檢查挑區）
- effect_vxm.csv（--ants：effect_ants.csv）：入選區 × 三對
- models\\deck_charts\\1209_effect_forest.png、1209_effect_scatter.png、1209_effect_regions.json（--ants 加 _ants）

用法：python ASD\\v3_effect_regions.py [--ants]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import false_discovery_control, spearmanr, theilslopes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import v3_ba_deep as B                                       # noqa: E402  （backend 已設成 Agg；load() 不改）
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402

J = B.J
OUT = J('models', 'skullstrip_check', 'v3_effect_regions')
CHARTS = J('models', 'deck_charts')
TOOLS = [t for t, _, _ in B.TOOLS]
SHORT = {'freesurfer': 'FS', 'synthstrip': 'SS', 'tigerbx': 'TB'}
PAIRS = B.PAIRS                                              # (FS, SS)、(FS, TB)、(SS, TB)；差 = 前 − 後
PN = ['%s − %s' % (SHORT[a], SHORT[b]) for a, b in PAIRS]
# 三對的顏色：validate_palette.js "#7E4FB0,#C47A12,#3E6FC2" --mode light 五項皆 PASS；另用形狀區分
PC = ['#7E4FB0', '#C47A12', '#3E6FC2']
PM = ['o', 's', 'D']
INK, MUTED, RULE, GRAY = '#141A1D', '#5F6A6B', '#D9D9D2', '#9A9A93'
FS = 9.6
Q = 0.05
MIN_PAIRS = 2


def name(l):
    return ('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000]


def ants_dice(tool, files):
    """v3_ants_residue.py 存的 ANTs 皮質 68 區 Dice（v3_parcels\\<工具>_ants.csv）；沒有就回 None"""
    p = os.path.join(B.PARCELS, tool + '_ants.csv')
    if not os.path.exists(p):
        return None
    rows = {r['file']: r for r in B.read_rows(p)}
    if sorted(rows) != files:
        print('[!] %s 的 ANTs 受試者跟 VoxelMorph 對不上，跳過' % tool)
        return None
    return {k: np.array([float(rows[f][k]) for f in files]) for k in rows[files[0]] if k.startswith('d_')}


def corr(D, labs, dice):
    """每區每對：Spearman r、p；每對各自 FDR → q。dice[t]['d_%d'] 是 Dice、D[t]['r_%d'] 是殘留（mm³）"""
    out = {l: {'r': [], 'p': []} for l in labs}
    for a, b in PAIRS:
        for l in labs:
            if dice.get(a) is None or dice.get(b) is None:
                r, p = np.nan, np.nan
            else:
                dr = D[a]['r_%d' % l] - D[b]['r_%d' % l]
                dd = dice[a]['d_%d' % l] - dice[b]['d_%d' % l]
                r, p = spearmanr(dr, dd) if np.ptp(dr) > 0 else (np.nan, np.nan)
            out[l]['r'].append(float(r))
            out[l]['p'].append(float(p))
    for j in range(len(PAIRS)):
        ps = [out[l]['p'][j] for l in labs]
        if all(np.isnan(ps)):
            for l in labs:
                out[l].setdefault('q', []).append(np.nan)
            continue
        q = false_discovery_control([1.0 if np.isnan(x) else x for x in ps])     # 定義不出 r 的（殘留全 0）當 p = 1
        for l, qq in zip(labs, q):
            out[l].setdefault('q', []).append(float(qq) if not np.isnan(out[l]['p'][j]) else np.nan)
    return out


def effect(D, dice, l):
    """一區三對的斜率等"""
    res = []
    for a, b in PAIRS:
        if dice.get(a) is None or dice.get(b) is None:
            res.append(None)
            continue
        dr = (D[a]['r_%d' % l] - D[b]['r_%d' % l]) / 1000         # cm³
        dd = dice[a]['d_%d' % l] - dice[b]['d_%d' % l]
        s, ic, lo, hi = theilslopes(dd, dr, alpha=0.95)
        res.append({'slope': float(s), 'intercept': float(ic), 'ci': [float(lo), float(hi)], 'res_diff': float(dr.mean()),
                    'dice_diff': float(dd.mean()), 'explained': float(s * dr.mean()), 'x': dr, 'y': dd})
    return res


def style_ax(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=FS - 1.4)


def pair_legend(fig, y, fs):
    fig.legend([Line2D([0], [0], marker=PM[j], lw=0, color=PC[j], mec='white', ms=8) for j in range(3)],
               PN,
               loc='upper center', bbox_to_anchor=(0.5, y), ncol=3, frameon=False, fontsize=fs, labelcolor=INK,
               handletextpad=0.3, columnspacing=2.0)


def forest(sel, C, E, path, title_method):
    """入選區：左 Spearman r、中 Theil–Sen 斜率（95% CI）、右 平均殘留／Dice（三種方法）"""
    FW, FH = 12.13, 4.85
    fig = plt.figure(figsize=(FW, FH))
    ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])       # noqa: E731
    n = len(sel)
    Y0, PH = 0.62, 3.55
    a1, a2 = ax_in(2.0, Y0, 3.0, PH), ax_in(5.5, Y0, 3.45, PH)
    off = [0.25, 0, -0.25]
    for i, l in enumerate(sel):
        y = n - 1 - i
        for j in range(3):
            r, q = C[l]['r'][j], C[l]['q'][j]
            if np.isnan(r):
                continue
            sig = q < Q
            a1.scatter(r, y + off[j], s=30, marker=PM[j], color=PC[j] if sig else 'white', edgecolor=PC[j], lw=1.2, zorder=3)
            e = E[l][j]
            a2.plot(e['ci'], [y + off[j]] * 2, color=PC[j], lw=1.4, solid_capstyle='round', zorder=2)
            a2.scatter(e['slope'], y + off[j], s=26, marker=PM[j], color=PC[j], edgecolor='white', lw=0.6, zorder=3)
        if i % 2 == 0:
            for ax in (a1, a2):
                ax.axhspan(y - 0.48, y + 0.48, color='#F4F4F0', zorder=0, lw=0)
    for ax in (a1, a2):
        ax.axvline(0, color=GRAY, lw=0.9, zorder=1)
        ax.set_ylim(-0.55, n - 0.45)
        ax.set_yticks(range(n))
        ax.tick_params(axis='y', length=0)
        style_ax(ax)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color=RULE, lw=0.6, zorder=0)
    a1.set_yticklabels([name(l) for l in sel][::-1], fontsize=FS, color=INK)
    a2.set_yticklabels([])
    a1.set_xlim(-0.85, 0.15)
    a1.set_title('Spearman r（實心：q < 0.05）', fontsize=FS + 0.6, color=INK, loc='left', pad=5)
    a1.set_xlabel('殘留差 vs Dice 差', fontsize=FS - 0.4, color=MUTED, labelpad=2)
    a2.set_title('斜率：殘留每多 1 cm³，Dice 之變化（95% CI）', fontsize=FS + 0.6, color=INK, loc='left', pad=5)
    a2.set_xlabel('Theil–Sen 斜率（Dice／cm³）', fontsize=FS - 0.4, color=MUTED, labelpad=2)
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%.3f' % v if v else '0'))
    # 右欄：三種方法之平均殘留、平均 Dice（同 1209_region_dice）
    tx = 9.2 / FW
    for i, l in enumerate(sel):
        y = n - 1 - i
        yy = (Y0 + (y + 0.55) / n * PH) / FH
        fig.text(tx, yy, '%4.1f / %4.1f / %4.1f' % tuple(C[l]['res'][t] for t in TOOLS), fontsize=FS - 0.6, color=MUTED, va='center')
        fig.text(tx + 1.3 / FW, yy, '%.3f / %.3f / %.3f' % tuple(C[l]['dice'][t] for t in TOOLS), fontsize=FS - 0.6,
                 color=MUTED, va='center')
    fig.text(tx, (Y0 + PH + 0.08) / FH, '殘留（cm³）\nFS / SS / TB', fontsize=FS - 0.8, color=MUTED, va='bottom', linespacing=1.15)
    fig.text(tx + 1.3 / FW, (Y0 + PH + 0.08) / FH, 'Dice（%s）\nFS / SS / TB' % title_method, fontsize=FS - 0.8, color=MUTED,
             va='bottom', linespacing=1.15)
    pair_legend(fig, 1.0, FS)
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', path)


def scatter(sel, C, E, path):
    """入選區小圖：x = 殘留差（cm³）、y = Dice 差，三對疊在一起＋Theil–Sen 線"""
    FW, FH = 12.13, 4.85
    nc = 4
    nr = int(np.ceil((len(sel) + 1) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(FW, FH))
    axs = axs.ravel()
    for i, l in enumerate(sel):
        ax = axs[i]
        for j in range(3):
            e = E[l][j]
            if e is None:
                continue
            ax.scatter(e['x'], e['y'], s=5, color=PC[j], alpha=0.35, lw=0, marker=PM[j], zorder=2)
            xs = np.array([np.percentile(e['x'], 2), np.percentile(e['x'], 98)])
            ax.plot(xs, e['intercept'] + e['slope'] * xs, color=PC[j], lw=1.6, zorder=3)
        ax.axhline(0, color=GRAY, lw=0.7, zorder=1)
        ax.axvline(0, color=GRAY, lw=0.7, zorder=1)
        allx = np.concatenate([E[l][j]['x'] for j in range(3) if E[l][j] is not None])
        ally = np.concatenate([E[l][j]['y'] for j in range(3) if E[l][j] is not None])
        ax.set_xlim(*np.percentile(allx, [0.5, 99.5]) * 1.08)
        ax.set_ylim(*np.percentile(ally, [0.5, 99.5]) * 1.08)
        ax.set_title(name(l), fontsize=FS, color=INK, loc='left', pad=3)
        style_ax(ax)
    for ax in axs[len(sel):]:
        ax.axis('off')
    k = axs[len(sel)]
    k.text(0.0, 0.95, '每點 = 1 位受試者、1 對方法\nx：殘留差（cm³，前者 − 後者）\ny：Dice 差（前者 − 後者）\n線：Theil–Sen 迴歸\n各區之 r、斜率見前一頁',
           transform=k.transAxes, fontsize=FS - 0.8, color=MUTED, va='top', linespacing=1.35)
    fig.legend([Line2D([0], [0], marker=PM[j], lw=1.6, color=PC[j], mec='white', ms=6) for j in range(3)], PN,
               loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=FS, labelcolor=INK,
               handletextpad=0.4, columnspacing=2.0)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.88, bottom=0.06, hspace=0.55, wspace=0.24)
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ants', action='store_true', help='同樣那幾區（照 VoxelMorph 挑的）改看 ANTs SyN 的 Dice')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    D = {t: B.load(t) for t in TOOLS}
    files = D['freesurfer']['files']
    assert all(D[t]['files'] == files for t in TOOLS)
    labs = sorted(int(k[2:]) for k in D['freesurfer'] if k.startswith('d_'))
    assert len(labs) == 68, len(labs)
    surf = {p['lab'] for p in json.load(open(J('models', 'deck_charts', '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']}

    # ── 挑區：永遠用 VoxelMorph
    vx = {t: D[t] for t in TOOLS}
    C = corr(D, labs, vx)
    for l in labs:
        C[l]['n_sig'] = int(sum(r < 0 and q < Q for r, q in zip(C[l]['r'], C[l]['q'])))
    sel = sorted([l for l in labs if C[l]['n_sig'] >= MIN_PAIRS], key=lambda l: np.mean(C[l]['r']))
    with open(os.path.join(OUT, 'selection.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['label', 'name', 'surface32'] + ['%s_%s' % (k, p.replace(' − ', '-')) for k in ('r', 'p', 'q') for p in PN]
                   + ['n_sig_neg', 'selected'])
        for l in sorted(labs, key=lambda l: np.nanmean(C[l]['r'])):
            w.writerow([l, name(l), int(l in surf)] + ['%.4g' % C[l][k][j] for k in ('r', 'p', 'q') for j in range(3)]
                       + [C[l]['n_sig'], int(l in sel)])
    print('入選 %d 區（三對中至少 %d 對 r < 0 且 q < %.2f）：' % (len(sel), MIN_PAIRS, Q))
    for l in sel:
        print('  %-26s r = %s  （顯著 %d 對）' % (name(l), ' / '.join('%+.2f' % r for r in C[l]['r']), C[l]['n_sig']))

    # ── 分析：VoxelMorph 或 ANTs 的 Dice
    if args.ants:
        dice = {t: ants_dice(t, files) for t in TOOLS}
        have = [t for t in TOOLS if dice[t] is not None]
        print('ANTs 有的組：', have)
        CA = corr(D, labs, dice)                    # ANTs 自己的 r、q（同樣每對對 68 區做 FDR）
        Cuse, tag, mname = CA, '_ants', 'ANTs'
    else:
        dice, Cuse, tag, mname = vx, C, '', 'VoxelMorph'
    for l in sel:
        Cuse[l]['res'] = {t: float(D[t]['r_%d' % l].mean() / 1000) for t in TOOLS}
        Cuse[l]['dice'] = {t: (float(dice[t]['d_%d' % l].mean()) if dice.get(t) is not None else float('nan')) for t in TOOLS}
    E = {l: effect(D, dice, l) for l in sel}

    with open(os.path.join(OUT, 'effect%s.csv' % (tag or '_vxm')), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['label', 'name', 'pair', 'spearman_r', 'q', 'slope_dice_per_cm3', 'ci_lo', 'ci_hi', 'mean_res_diff_cm3',
                    'mean_dice_diff', 'slope_x_mean_res_diff'])
        for l in sel:
            for j, e in enumerate(E[l]):
                if e is None:
                    continue
                w.writerow([l, name(l), PN[j], '%.4f' % Cuse[l]['r'][j], '%.4g' % Cuse[l]['q'][j], '%.6f' % e['slope'],
                            '%.6f' % e['ci'][0], '%.6f' % e['ci'][1], '%.3f' % e['res_diff'], '%.5f' % e['dice_diff'],
                            '%.5f' % e['explained']])
    print('[OK]', os.path.join(OUT, 'effect%s.csv' % (tag or '_vxm')))

    js = {'method': mname, 'n': len(files), 'rule': {'q': Q, 'min_pairs': MIN_PAIRS, 'selected_by': 'VoxelMorph'}, 'pairs': PN,
          'regions': []}
    for l in sel:
        js['regions'].append({'label': l, 'name': name(l), 'surface32': l in surf, 'r': Cuse[l]['r'], 'q': Cuse[l]['q'],
                              'res': Cuse[l]['res'], 'dice': Cuse[l]['dice'],
                              'effect': [None if e is None else {k: v for k, v in e.items() if k not in ('x', 'y')} for e in E[l]]})
    slopes = [e['slope'] for l in sel for e in E[l] if e is not None]
    js['summary'] = {'n_selected': len(sel), 'n_surface32': int(sum(l in surf for l in sel)),
                     'slope_median': float(np.median(slopes)), 'slope_range': [float(min(slopes)), float(max(slopes))],
                     'n_slope_ci_below0': int(sum(e['ci'][1] < 0 for l in sel for e in E[l] if e is not None)),
                     'n_slope': len(slopes)}
    p = os.path.join(CHARTS, '1209_effect_regions%s.json' % tag)
    json.dump(js, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)
    s = js['summary']
    print('斜率中位數 %.4f Dice／cm³（%.4f ～ %.4f）；95%% CI 整段 < 0：%d / %d'
          % (s['slope_median'], *s['slope_range'], s['n_slope_ci_below0'], s['n_slope']))
    for l in sel:
        print('  %-26s ' % name(l) + ' | '.join('%s 斜率 %+.4f [%+.4f, %+.4f] 殘留差 %+.1f → %+.4f（實際 Dice 差 %+.4f）'
                                                % (PN[j], e['slope'], *e['ci'], e['res_diff'], e['explained'], e['dice_diff'])
                                                for j, e in enumerate(E[l]) if e is not None))

    forest(sel, Cuse, E, os.path.join(CHARTS, '1209_effect_forest%s.png' % tag), mname)
    scatter(sel, Cuse, E, os.path.join(CHARTS, '1209_effect_scatter%s.png' % tag))


if __name__ == '__main__':
    main()
