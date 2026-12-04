# -*- coding: utf-8 -*-
"""v3 三種去頭殼：把 VoxelMorph 換成傳統方法 ANTs SyN，看配準會不會被殘留影響（老師 11/25 紅字 p7，2026-12-02）
→ models\\skullstrip_check\\v3_ants\\

老師寫的（11/25 p7）：「把 voxelmorph 換成傳統方法，去看看會不會被殘留體積影響，可以用 SyN、SPM」。

做法：跟 VoxelMorph 那次（11-22 v3_parcel_residue.py、11-27 v3_ba_deep.py）一模一樣，只把「搬過去的標籤」換成 ANTs SyN 的。
  - ANTs 搬過去的標籤：models\\ants_syn_v3\\<工具>\\seg\\<受試者>.npz（seg_warped，aparc+aseg 不併皮質；ASD\\ants_syn_baseline.py --save-seg-dir）
    30 個結構的 Dice、每個結構：models\\ants_syn_v3\\<工具>\\dice_syn_test.csv（--merge-cortex，算法同 test_dice.py）
  - 殘留：沿用 models\\skullstrip_check\\v3_parcels\\<工具>.csv 的 r_<標籤>（同一份 test 資料，殘留跟配準方法無關）
  - affine 起點：models\\v3_<工具>_exp6\\dice_baseline.csv（兩種方法同一份 affine 後的資料）
  - VoxelMorph：v3_parcels\\<工具>.csv（皮質 68 區）、models\\v3_<工具>_exp6\\dice_<epoch>.csv（30 個結構，epoch = val 最高）
每一組（兩套工具）、每一種方法都算：
  1. 30 個結構平均 Dice：A − B 的平均差、95% CI、配對 Wilcoxon、A 較高幾位；ANTs 另畫 BA 圖
  2. 皮質 68 區：同一位受試者「該區旁的殘留差（A − B）」vs「該區 Dice 差（A − B）」的 Spearman r、FDR（同 11/25 簡報的做法）
     → 兩種方法的 r 畫在同一張散佈圖（橫 VoxelMorph、縱 ANTs），看是不是同一批區受影響
  3. 三群區域（表面 32 區＝11/25 那一組、其他皮質 36 區、深層灰質 14 個）：平均 Dice 差與 95% CI，兩種方法並排
先做完的工具先跑；某一套的 ANTs 還沒做完（seg 不到 test 的人數）就跳過，做完再跑一次。

ANTs 皮質 68 區的 Dice 第一次算完存成 v3_parcels\\<工具>_ants.csv（file、dice30、d_<區>），30 結構平均會跟 dice_syn_test.csv 對答案。

用法：python ASD\\v3_ants_residue.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, false_discovery_control

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from v3_parcel_residue import merge, dice_all, ATLAS_SEG, LABELS30, DATA_ROOT        # noqa: E402  同一個 Dice 算法
from v3_ba_deep import (paired, ptxt, clean, ba, best_epoch, read_rows, DEEP, DEEP_LABS, DK_DISP,   # noqa: E402
                        TOOLS, DISP, PAIRS, INK, MUTED, RULE, GRAY, PAPER, J)
import matplotlib.pyplot as plt                                                       # noqa: E402  （backend 已在 v3_ba_deep 設成 Agg）
from matplotlib.colors import TwoSlopeNorm                                            # noqa: E402
from matplotlib.lines import Line2D                                                   # noqa: E402

OUT = J('models', 'skullstrip_check', 'v3_ants')
PARCELS = J('models', 'skullstrip_check', 'v3_parcels')
ANTS = J('models', 'ants_syn_v3')
METHODS = [('vxm', 'VoxelMorph'), ('ants', 'ANTs SyN')]
def place_labels(fig, ax, items, pts_xy, avoid=()):
    """region_r 圖的區名：最強的幾區擠在左下角，直接寫名字一定疊在一起 → 點旁只放編號（依 ANTs 的 r 由小到大），
    區名列在圖框右下角的空白。編號試點周圍一圈圈的位置，挑第一個不跟任何一點、已放的編號、avoid 的框重疊的。
    items = [(字, x, y)]，pts_xy = 圖上所有點。只影響字放哪，不影響數字。"""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    if not items:
        return
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(rend)
    rad_px = 3.4 * fig.dpi / 72                                    # 點（s = 26）的半徑，換成 px
    obst = [Bbox.from_extents(px - rad_px, py - rad_px, px + rad_px, py + rad_px)
            for px, py in ax.transData.transform(np.asarray(pts_xy, float))]
    items = sorted(items, key=lambda t: t[2])                      # 依 ANTs 的 r（縱軸）
    key = ax.text(0.985, 0.03, '\n'.join('%d  %s' % (i + 1, t[0]) for i, t in enumerate(items)),
                  transform=ax.transAxes, ha='right', va='bottom', multialignment='left', fontsize=7.6, color=INK, linespacing=1.35,
                  bbox=dict(boxstyle='round,pad=0.3', fc='w', ec=RULE, lw=0.6, alpha=0.9), zorder=5)
    placed = [Text.get_window_extent(a, rend).expanded(1.04, 1.1) for a in list(avoid) + [key]]
    kb = placed[-1]
    if any(kb.overlaps(o) for o in obst):
        print('  [!] region_r：區名清單蓋到點')
    angs = [0, 180, -45, -135, 45, 135, -90, 90, -20, -160, 20, 160, -70, -110, 70, 110]
    cands = [(r * np.cos(np.radians(g)), r * np.sin(np.radians(g))) for r in (4.5, 7, 10, 14, 19) for g in angs]
    for i, (text, x, y) in enumerate(items):
        chosen = None
        for dx, dy in cands:
            t = ax.annotate(str(i + 1), (x, y), xytext=(dx, dy), textcoords='offset points',
                            ha='left' if dx > 0.5 else 'right' if dx < -0.5 else 'center', va='center',
                            fontsize=7.6, color=INK, fontweight='bold', zorder=4)
            bb = t.get_window_extent(rend).expanded(1.1, 1.1)
            if (axbox.contains(bb.x0, bb.y0) and axbox.contains(bb.x1, bb.y1)
                    and not any(bb.overlaps(o) for o in obst) and not any(bb.overlaps(o) for o in placed)):
                chosen = bb
                break
            t.remove()
        if chosen is None:
            print('  [!] region_r：%d（%s）找不到不重疊的位置' % (i + 1, text))
            t = ax.annotate(str(i + 1), (x, y), xytext=(4.5, 0), textcoords='offset points', ha='left', va='center',
                            fontsize=7.6, color=INK, fontweight='bold', zorder=4)
            chosen = t.get_window_extent(rend)
        placed.append(chosen)


def save(fig, name, dpi=200):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=dpi, facecolor=PAPER)
    plt.close(fig)
    print('[OK]', p)


def disp(l):
    return ('L ' if l < 2000 else 'R ') + DK_DISP[l % 1000]


def ants_parcels(tool, files, dk, atlas_seg, atlas30, l30):
    """ANTs 搬過去的標籤 → 皮質 68 區 Dice（存 <工具>_ants.csv，有了就直接讀）。"""
    out = os.path.join(PARCELS, tool + '_ants.csv')
    ref = {r['file']: float(r['dice_mean']) for r in read_rows(os.path.join(ANTS, tool, 'dice_syn_test.csv'))}
    if os.path.exists(out):
        rows = {r['file']: r for r in read_rows(out)}
        if sorted(rows) == files:
            print('  %s：讀現成的 %s' % (tool, out))
            return rows
    rows = {}
    for i, f in enumerate(files):
        sw = np.load(os.path.join(ANTS, tool, 'seg', f))['seg_warped'].astype(np.int32)
        r = {'file': f, 'dice30': float(np.nanmean(dice_all(merge(sw), atlas30, l30)))}
        if abs(r['dice30'] - ref[f]) > 1e-4:
            sys.exit('[X] %s %s：30 結構 %.6f 跟 dice_syn_test.csv 的 %.6f 不同' % (tool, f, r['dice30'], ref[f]))
        for lab, v in zip(dk, dice_all(sw, atlas_seg, dk)):
            r['d_%d' % lab] = float(v)
        rows[f] = r
        if (i + 1) % 30 == 0:
            print('  %s ANTs 皮質 68 區 %d/%d' % (tool, i + 1, len(files)), flush=True)
    with open(out, 'w', newline='', encoding='utf-8') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[files[0]]))
        w.writeheader()
        w.writerows(rows[f] for f in files)
    print('  %s：ANTs 皮質 68 區 -> %s（30 結構平均跟 dice_syn_test.csv 每位差 ≤ 1e-4）' % (tool, out))
    return rows


def load(tool, files, dk, atlas_seg, atlas30, l30):
    """兩種方法的 30 結構、深層灰質、皮質 68 區 Dice，加上殘留（沿用 VoxelMorph 那次算的，跟方法無關）。"""
    exp = 'v3_%s_exp6' % tool
    ep = best_epoch(exp)
    par = {r['file']: r for r in read_rows(os.path.join(PARCELS, tool + '.csv'))}
    reg = {'vxm': {r['file']: r for r in read_rows(J('models', exp, 'dice_%s.csv' % ep))},
           'ants': {r['file']: r for r in read_rows(os.path.join(ANTS, tool, 'dice_syn_test.csv'))}}
    aff = {r['file']: r for r in read_rows(J('models', exp, 'dice_baseline.csv'))}
    apar = ants_parcels(tool, files, dk, atlas_seg, atlas30, l30)
    for src in (par, reg['vxm'], reg['ants'], aff, apar):
        assert sorted(src) == files, tool
    g = lambda src, k: np.array([float(src[f][k]) for f in files])     # noqa: E731
    o = {'epoch': int(ep), 'aff30': g(aff, 'dice_mean'), 'res_total': g(par, 'res_total') / 1000}
    for k in par[files[0]]:
        if k.startswith('r_'):
            o[k] = g(par, k)
    for m in ('vxm', 'ants'):
        o[m] = {'dice30': g(reg[m], 'dice_mean')}
        for l in DEEP_LABS:
            o[m]['reg_%d' % l] = g(reg[m], 'label_%d' % l)
        src = par if m == 'vxm' else apar
        for l in dk:
            o[m]['d_%d' % l] = g(src, 'd_%d' % l)
    o['ants']['sec'] = g(reg['ants'], 'sec')
    return o


def group_mean(om, labs, pre):
    return np.nanmean(np.stack([om['%s%d' % (pre, l)] for l in labs]), axis=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    atlas_seg = np.load(ATLAS_SEG)['seg'].astype(np.int32)
    atlas30 = merge(atlas_seg)
    l30 = np.load(LABELS30)['labels'].astype(int)
    dk = [int(x) for x in np.unique(atlas_seg) if 1000 < x < 3000 and x % 1000]
    assert len(dk) == 68
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(DATA_ROOT, 'v3_freesurfer_preprocessed', 'test', '*.npz')))
    n = len(files)

    ready = []
    for t, _, _ in TOOLS:
        sd = os.path.join(ANTS, t, 'seg')
        k = len(glob.glob(os.path.join(sd, '*.npz'))) if os.path.isdir(sd) else 0
        print('ANTs %-10s %3d/%d 位%s' % (t, k, n, '' if k == n else '（還沒做完，這次跳過）'))
        if k == n:
            ready.append(t)
    D = {t: load(t, files, dk, atlas_seg, atlas30, l30) for t in ready}
    pairs = [(a, b) for a, b in PAIRS if a in D and b in D]
    if not pairs:
        sys.exit('[X] 至少要兩套工具的 ANTs 做完')
    surf = [p['lab'] for p in json.load(open(J('models', 'deck_charts', '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']]
    assert len(surf) == 32 and set(surf) <= set(dk)
    other = [l for l in dk if l not in surf]
    groups = [('表面 32 區', surf, 'd_'), ('其他皮質 36 區', other, 'd_'), ('深層灰質 14 個', DEEP_LABS, 'reg_')]

    num = {'n': n, 'tools': ready, 'pairs': ['%s_%s' % p for p in pairs], 'tool': {}, 'dice30': {}, 'cross': {}, 'groups': {}}
    # ── 每套工具：affine、VoxelMorph、ANTs 的 30 結構平均 ──
    print('\n30 個結構平均 Dice（test %d 位）' % n)
    for t in ready:
        o = D[t]
        e = {'aff': float(o['aff30'].mean()), 'vxm': float(o['vxm']['dice30'].mean()), 'ants': float(o['ants']['dice30'].mean()),
             'vxm_epoch': o['epoch'], 'ants_min_per_subject': float(o['ants']['sec'].mean() / 60),
             'ants_minus_vxm': paired(o['ants']['dice30'], o['vxm']['dice30'])}
        num['tool'][t] = e
        print('  %-10s affine %.4f → VoxelMorph %.4f／ANTs %.4f（ANTs − VoxelMorph %+.4f，ANTs 較高 %d/%d，%s；ANTs 每位 %.0f 分鐘）'
              % (DISP[t], e['aff'], e['vxm'], e['ants'], e['ants_minus_vxm']['mean'], e['ants_minus_vxm']['n_a_higher'], n,
                 ptxt(e['ants_minus_vxm']['p']), e['ants_min_per_subject']))

    # ── 1. 30 個結構：兩套之間的差（兩種方法）＋ ANTs 的 BA 圖 ──
    fig, axs = plt.subplots(1, len(pairs), figsize=(4.3 * len(pairs) + 0.6, 3.9), squeeze=False)
    for j, (a, b) in enumerate(pairs):
        k = '%s_%s' % (a, b)
        num['dice30'][k] = {'aff': paired(D[a]['aff30'], D[b]['aff30'])}
        for m, mn in METHODS:
            num['dice30'][k][m] = paired(D[a][m]['dice30'], D[b][m]['dice30'])
        ax = axs[0][j]
        ba(ax, D[a]['ants']['dice30'], D[b]['ants']['dice30'])
        ax.set_title('%s − %s（ANTs SyN）' % (DISP[a], DISP[b]), fontsize=11, color=INK, loc='left')
        ax.set_xlabel('兩者之平均 Dice', fontsize=9.5, color=MUTED)
        ax.set_ylabel('Dice 差（A − B）', fontsize=9.5, color=MUTED)
        s = num['dice30'][k]
        print('\n%s − %s，30 結構平均差：affine %+.4f（%s）；VoxelMorph %+.4f [%+.4f, %+.4f]（%s，A 高 %d/%d）；ANTs %+.4f [%+.4f, %+.4f]（%s，A 高 %d/%d）'
              % (DISP[a], DISP[b], s['aff']['mean'], ptxt(s['aff']['p']),
                 s['vxm']['mean'], *s['vxm']['ci'], ptxt(s['vxm']['p']), s['vxm']['n_a_higher'], n,
                 s['ants']['mean'], *s['ants']['ci'], ptxt(s['ants']['p']), s['ants']['n_a_higher'], n))
    fig.text(0.01, 0.995, '30 個結構平均 Dice 之 Bland–Altman 圖（ANTs SyN；test %d 位）　虛線 = 平均差、點線 = 平均差 ± 1.96 SD' % n,
             ha='left', va='top', fontsize=10, color=MUTED)
    fig.subplots_adjust(left=0.1 if len(pairs) == 1 else 0.07, right=0.98, top=0.82, bottom=0.15, wspace=0.3)
    save(fig, 'v3_ants_ba_dice30.png')

    # ── 2. 皮質 68 區：同一位受試者「殘留差 vs Dice 差」的 Spearman r，兩種方法 ──
    fig, axs = plt.subplots(1, len(pairs), figsize=(6.0 * len(pairs) + 0.4, 6.4), squeeze=False)
    to_label = []
    for j, (a, b) in enumerate(pairs):
        k = '%s_%s' % (a, b)
        res = []
        for l in dk:
            dr = (D[a]['r_%d' % l] - D[b]['r_%d' % l]) / 1000
            e = {'lab': l, 'disp': disp(l), 'res_diff_cm3': float(dr.mean())}
            for m, _ in METHODS:
                dd = D[a][m]['d_%d' % l] - D[b][m]['d_%d' % l]
                ok = ~np.isnan(dd)
                r, p = spearmanr(dr[ok], dd[ok]) if np.ptp(dr[ok]) > 0 else (np.nan, np.nan)
                # 斜率（Dice 差 / 殘留差 cm³，最小平方法）：每多 1 cm³ 殘留，該區 Dice 差多少
                slope = float(np.polyfit(dr[ok], dd[ok], 1)[0]) if np.ptp(dr[ok]) > 0 else np.nan
                e[m] = {'r': float(r), 'p': float(p), 'slope_per_cm3': slope, 'dice_diff': float(np.nanmean(dd))}
            res.append(e)
        for m, _ in METHODS:
            ps = np.array([e[m]['p'] for e in res])
            ok = ~np.isnan(ps)
            qs = np.full(len(ps), np.nan)
            qs[ok] = false_discovery_control(ps[ok])
            for e, q in zip(res, qs):
                e[m]['q'] = float(q)
        num['cross'][k] = res
        sig = {m: {e['lab'] for e in res if e[m]['q'] < 0.05 and e[m]['r'] < 0} for m, _ in METHODS}
        sigp = {m: {e['lab'] for e in res if e[m]['q'] < 0.05 and e[m]['r'] > 0} for m, _ in METHODS}
        rv = np.array([e['vxm']['r'] for e in res])
        ra = np.array([e['ants']['r'] for e in res])
        okr = ~np.isnan(rv) & ~np.isnan(ra)
        agree = spearmanr(rv[okr], ra[okr])
        num['cross_summary_%s' % k] = {
            'neg_sig': {m: len(sig[m]) for m in sig}, 'pos_sig': {m: len(sigp[m]) for m in sigp},
            'neg_sig_both': len(sig['vxm'] & sig['ants']), 'r_vxm_vs_ants': float(agree[0]), 'p_vxm_vs_ants': float(agree[1]),
            'median_r': {m: float(np.nanmedian([e[m]['r'] for e in res])) for m, _ in METHODS},
            'n_r_negative': {m: int(np.sum(np.array([e[m]['r'] for e in res]) < 0)) for m, _ in METHODS}}
        cs = num['cross_summary_%s' % k]
        print('\n%s − %s：皮質 68 區「殘留差 vs Dice 差」（同一位受試者，Spearman）' % (DISP[a], DISP[b]))
        for m, mn in METHODS:
            print('  %-10s r < 0 的區 %d/68，中位數 r %+.3f；FDR 顯著負相關 %d 區、正相關 %d 區'
                  % (mn, cs['n_r_negative'][m], cs['median_r'][m], cs['neg_sig'][m], cs['pos_sig'][m]))
        print('  兩種方法都顯著負相關 %d 區；68 區的 r 兩種方法之間 Spearman %+.2f（%s）'
              % (cs['neg_sig_both'], cs['r_vxm_vs_ants'], ptxt(cs['p_vxm_vs_ants'])))
        for e in sorted(res, key=lambda e: (np.isnan(e['ants']['r']), e['ants']['r']))[:12]:   # 算不出 r 的（殘留差全是 0）排最後
            print('    %-26s 殘留差 %+.2f cm³ | VoxelMorph r %+.2f q %.2g 斜率 %+.4f/cm³ | ANTs r %+.2f q %.2g 斜率 %+.4f/cm³'
                  % (e['disp'], e['res_diff_cm3'], e['vxm']['r'], e['vxm']['q'], e['vxm']['slope_per_cm3'],
                     e['ants']['r'], e['ants']['q'], e['ants']['slope_per_cm3']))

        ax = axs[0][j]
        lim = max(0.15, float(np.nanmax(np.abs(np.r_[rv, ra]))) * 1.12)
        ax.plot([-lim, lim], [-lim, lim], color=RULE, lw=0.9, zorder=1)
        ax.axhline(0, color=GRAY, lw=0.8, zorder=1)
        ax.axvline(0, color=GRAY, lw=0.8, zorder=1)
        kinds = [('兩種方法都顯著', '#141A1D', True), ('只有 VoxelMorph 顯著', '#2F6DB5', True),
                 ('只有 ANTs 顯著', '#B03A2E', True), ('都不顯著', '#9A9A93', False)]
        labs = []
        for e, x, y in zip(res, rv, ra):
            sv, sa = e['vxm']['q'] < 0.05, e['ants']['q'] < 0.05
            name, col, fill = kinds[0] if sv and sa else kinds[1] if sv else kinds[2] if sa else kinds[3]
            ax.scatter(x, y, s=26, color=col if fill else 'w', edgecolor=col, lw=1.0, zorder=3)
            if (sv or sa) and (min(x, y) < -0.45):        # 只標最強的幾區（位置等版面定了再用 place_labels 排）
                labs.append((e['disp'], x, y))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        clean(ax, grid=None)
        ax.set_title('%s − %s' % (DISP[a], DISP[b]), fontsize=11.5, color=INK, loc='left')
        ax.set_xlabel('VoxelMorph：Spearman r（殘留差 vs Dice 差）', fontsize=9.5, color=MUTED)
        ax.set_ylabel('ANTs SyN：Spearman r', fontsize=9.5, color=MUTED)
        info = ax.text(0.03, 0.97, '68 區之 r，兩方法間 Spearman %+.2f\n顯著負相關：VoxelMorph %d 區、ANTs %d 區、兩者皆 %d 區'
                       % (cs['r_vxm_vs_ants'], cs['neg_sig']['vxm'], cs['neg_sig']['ants'], cs['neg_sig_both']),
                       transform=ax.transAxes, ha='left', va='top', fontsize=8.3, color=INK,
                       bbox=dict(boxstyle='round,pad=0.25', fc='w', ec='none', alpha=0.85))
        to_label.append((ax, labs, np.c_[rv[okr], ra[okr]], info))
    fig.legend([Line2D([0], [0], marker='o', lw=0, color=c, mfc=c if f else 'w') for _, c, f in kinds], [k for k, _, _ in kinds],
               loc='upper center', ncol=2, frameon=False, fontsize=9.2)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.84, bottom=0.09, wspace=0.28)
    for ax, labs, pts_xy, info in to_label:              # 版面定了才排字，位置才準
        place_labels(fig, ax, labs, pts_xy, avoid=(info,))
    save(fig, 'v3_ants_region_r.png')

    # ── 3. 三群區域：平均 Dice 差與 95% CI，兩種方法並排；BA 圖（ANTs，點的顏色 = 殘留差） ──
    fig, axs = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs) + 0.6, 3.4), squeeze=False, sharex=True)
    fig2, axs2 = plt.subplots(len(groups), len(pairs), figsize=(4.5 * len(pairs) + 1.4, 3.3 * len(groups)), squeeze=False)
    fig2.subplots_adjust(left=0.16 if len(pairs) == 1 else 0.09, right=0.84 if len(pairs) == 1 else 0.88,
                         top=0.93, bottom=0.06, hspace=0.45, wspace=0.28)
    for j, (a, b) in enumerate(pairs):
        k = '%s_%s' % (a, b)
        num['groups'][k] = {}
        ax = axs[0][j]
        ylab = []
        for i, (gname, labs, pre) in enumerate(groups):
            rd = np.sum(np.stack([D[a]['r_%d' % l] - D[b]['r_%d' % l] for l in labs]), axis=0) / 1000
            num['groups'][k][gname] = {'res_diff_cm3': float(rd.mean())}
            for mi, (m, mn) in enumerate(METHODS):
                st = paired(group_mean(D[a][m], labs, pre), group_mean(D[b][m], labs, pre))
                st['spearman_res_diff'] = float(spearmanr(rd, group_mean(D[a][m], labs, pre) - group_mean(D[b][m], labs, pre))[0])
                num['groups'][k][gname][m] = st
                y = -(i * 3 + mi)
                col = '#2F6DB5' if m == 'vxm' else '#B03A2E'
                ax.plot(st['ci'], [y, y], color=col, lw=1.6, solid_capstyle='round')
                ax.scatter(st['mean'], y, s=26, color=col if st['p'] < 0.05 else 'w', edgecolor=col, lw=1.2, zorder=3)
            ylab.append((-(i * 3 + 0.5), '%s\n殘留差 %+.1f cm³' % (gname, rd.mean())))
            print('  %s − %s %-12s 殘留差 %+.1f cm³ | VoxelMorph %+.4f [%+.4f, %+.4f] %s | ANTs %+.4f [%+.4f, %+.4f] %s'
                  % (DISP[a], DISP[b], gname, rd.mean(),
                     num['groups'][k][gname]['vxm']['mean'], *num['groups'][k][gname]['vxm']['ci'], ptxt(num['groups'][k][gname]['vxm']['p']),
                     num['groups'][k][gname]['ants']['mean'], *num['groups'][k][gname]['ants']['ci'], ptxt(num['groups'][k][gname]['ants']['p'])))
            # BA（ANTs）
            axb = axs2[i][j]
            vmax = max(float(np.percentile(np.abs(rd), 98)), 0.05)
            norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
            _, sc = ba(axb, group_mean(D[a]['ants'], labs, pre), group_mean(D[b]['ants'], labs, pre), c=rd, norm=norm)
            axb.set_title('%s − %s（ANTs SyN）' % (DISP[a], DISP[b]), fontsize=10.5, color=INK, loc='left')
            axb.set_xlabel('兩者之平均 Dice', fontsize=9, color=MUTED)
            if j == 0:
                axb.set_ylabel('%s\nDice 差（A − B）' % gname, fontsize=9.5, color=INK)
            if j == len(pairs) - 1:
                pos = axb.get_position()
                cb = fig2.colorbar(sc, cax=fig2.add_axes([pos.x1 + 0.02, pos.y0, 0.012, pos.height]))
                cb.set_label('殘留差 A − B（cm³）', fontsize=8.5, color=MUTED)
                cb.ax.tick_params(labelsize=7.5, colors=MUTED)
        ax.axvline(0, color=GRAY, lw=0.9)
        clean(ax, grid='x')
        ax.set_yticks([y for y, _ in ylab])
        ax.set_yticklabels([t for _, t in ylab], fontsize=8.8, color=INK)
        ax.set_ylim(-(len(groups) * 3 - 1) - 0.2, 0.8)
        ax.set_title('%s − %s' % (DISP[a], DISP[b]), fontsize=11.5, color=INK, loc='left')
        ax.set_xlabel('Dice 差（A − B），%d 位平均與 95%% CI' % n, fontsize=9.5, color=MUTED)
    fig.legend([Line2D([0], [0], color='#2F6DB5', marker='o', lw=1.6), Line2D([0], [0], color='#B03A2E', marker='o', lw=1.6),
                Line2D([0], [0], color=INK, marker='o', lw=0, mfc='w')],
               ['VoxelMorph', 'ANTs SyN', '空心 = 配對 Wilcoxon p ≥ 0.05'], loc='upper center', ncol=3, frameon=False, fontsize=9.2)
    fig.subplots_adjust(left=0.27 if len(pairs) == 1 else 0.12, right=0.98, top=0.8, bottom=0.17, wspace=0.6)
    save(fig, 'v3_ants_groups.png')
    fig2.text(0.01, 0.995, '各群區域平均 Dice 之 Bland–Altman 圖（ANTs SyN）\n顏色 = 該群旁之殘留差（紅 = A 殘留較多）',
              ha='left', va='top', fontsize=10, color=MUTED)
    save(fig2, 'v3_ants_ba_groups.png')

    json.dump(num, open(os.path.join(OUT, 'v3_ants_numbers.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=lambda x: None)
    print('[OK]', os.path.join(OUT, 'v3_ants_numbers.json'))


if __name__ == '__main__':
    main()
