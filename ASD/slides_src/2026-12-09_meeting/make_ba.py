# -*- coding: utf-8 -*-
"""12/9 簡報之 Bland–Altman 圖（老師 11/25 紅字 p1「BA Plot」、p12「不要用人數比」「也可以去看深層區」）

11-27 已做過（ASD/v3_ba_deep.py → models\\skullstrip_check\\v3_ba\\，給自己看的版本）；這支只把同樣的圖改成投影片用：
  - 拿掉每格的「A 較高 n/131 位」（老師：不要用人數比）
  - 圖寬＝投影片內容寬、字級照投影片
  - 30 個結構那張：affine、配準後六格共用同一個縱軸，看得出配準後差異變窄
  1209_ba_dice30.png   30 個結構之平均 Dice：affine（上）、配準後（下）× 三對方法
  1209_ba_groups.png   三群區域（表面 32 區、其他皮質 36 區、深層灰質 14 個結構）之平均 Dice（配準後）× 三對方法；顏色＝該群旁之殘留差
  1209_ba.json         build.js 讀的數字
  12-04（使用者：p4～p6 也要 ANTs 版）：同樣兩張圖換成 ANTs SyN 之 Dice → 1209_ba_dice30_ants.png、1209_ba_groups_ants.png，
  數字放 1209_ba.json 的 ants 鍵（VoxelMorph 那兩張圖、JSON 原有的鍵不變）。ANTs 之資料＝v3_ba_deep.load_ants()
資料讀法、配對統計（平均差、95% CI、±1.96 SD、配對 Wilcoxon）都直接用 v3_ba_deep.py 的函式，算完核對：
VoxelMorph 跟 v3_ba_numbers.json（11-27）、ANTs 跟 v3_ants_numbers.json（v3_ants_residue.py）逐項比。
不改任何既有的程式與資料。用法：python ASD\\slides_src\\2026-12-09_meeting\\make_ba.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'ASD'))
import v3_ba_deep as B                                       # noqa: E402  （backend Agg、字型設定在這裡）
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.colors import TwoSlopeNorm                   # noqa: E402

plt.rcParams['axes.unicode_minus'] = True                    # 負號用 U+2212（DejaVu Sans 補字）
CH = os.path.join(ROOT, 'models', 'deck_charts')
INK, MUTED, RULE, GRAY = B.INK, B.MUTED, B.RULE, B.GRAY
PAIRS, DISP = B.PAIRS, B.DISP
FS = 10.0
FW = 12.13                                                   # 圖寬＝投影片內容寬（吋）


def m(x, d=4, sign=True):
    return (('%+.*f' if sign else '%.*f') % (d, x)).replace('-', '−')


def ptxt(p):
    return 'p < 0.001' if p < 0.001 else 'p = %.3f' % p if p < 0.1 else 'p = %.2f' % p


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=FS - 1.8, length=2.5)
    ax.grid(color=RULE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def ba(ax, x, y, c=None, norm=None, loa_text=True):
    """同 v3_ba_deep.ba()，只是不寫人數、字級照投影片。"""
    st = B.paired(x, y)
    mx, d = (x + y) / 2, x - y
    if c is None:
        ax.scatter(mx, d, s=9, color=INK, alpha=0.55, lw=0, zorder=3)
        sc = None
    else:
        sc = ax.scatter(mx, d, s=11, c=c, cmap='RdBu_r', norm=norm, lw=0.3, edgecolor='#7A7A74', zorder=3)
    ax.axhline(0, color=GRAY, lw=0.9, zorder=1)
    ax.axhline(st['mean'], color=INK, lw=1.3, ls='--', zorder=2)
    for v in st['loa']:
        ax.axhline(v, color=INK, lw=0.9, ls=':', zorder=2)
    style(ax)
    s = ('平均差 %s（95%% CI %s～%s）' if loa_text else '平均差 %s（%s～%s）') % (m(st['mean']), m(st['ci'][0]), m(st['ci'][1]))
    s += ('\n±1.96 SD：%s～%s；%s' % (m(st['loa'][0]), m(st['loa'][1]), ptxt(st['p']))) if loa_text else '；' + ptxt(st['p'])
    ax.text(0.02, 0.97, s, transform=ax.transAxes, ha='left', va='top', fontsize=FS - 1.4, color=INK,
            bbox=dict(boxstyle='round,pad=0.2', fc='w', ec='none', alpha=0.85), zorder=5)
    return st, sc, d


ANTS_GNAME = {'surface': '表面 32 區', 'other': '其他皮質 36 區', 'deep': '深層灰質 14 個'}     # v3_ants_numbers.json 的群組名稱


def same(a, b):
    """跟 11-27 的 v3_ba_numbers.json 核對（同一份 CSV、同一個函式，應逐項相同）。"""
    for k in ('mean', 'sd', 'p'):
        assert abs(a[k] - b[k]) < 1e-12, (k, a[k], b[k])
    assert a['ci'] == b['ci'] and a['loa'] == b['loa']


def main():
    old = json.load(open(os.path.join(B.OUT, 'v3_ba_numbers.json'), encoding='utf-8'))
    old_ants = json.load(open(os.path.join(ROOT, 'models', 'skullstrip_check', 'v3_ants', 'v3_ants_numbers.json'), encoding='utf-8'))
    out = None
    # VoxelMorph（原本那兩張，輸出不變）→ ANTs SyN（12-04 新增）
    for meth, loader, reg_name, sfx in (('vxm', B.load, '配準後', ''), ('ants', B.load_ants, 'ANTs 配準後', '_ants')):
        D = {t: loader(t) for t, _, _ in B.TOOLS}
        files = D['freesurfer']['files']
        assert all(D[t]['files'] == files for t in D)
        n = len(files)
        o = {'dice30': {}, 'groups': {}}
        if meth == 'vxm':
            out = dict(n=n, **o)
            o = out
        else:
            out['ants'] = o

        def check30(st, key, a, b):
            if meth == 'vxm':
                same(st, old['ba_dice30']['%s_%s_%s' % (key, a, b)])
            else:
                same(st, old_ants['dice30']['%s_%s' % (a, b)]['aff' if key == 'dice30_aff' else 'ants'])

        def check_g(st, gk, oldname, a, b):
            if meth == 'vxm':
                same(st, old['ba_groups']['%s｜%s_%s' % (oldname, a, b)])
            else:
                same(st, old_ants['groups']['%s_%s' % (a, b)][ANTS_GNAME[gk]]['ants'])

        # ── 1. 30 個結構：affine（上）、配準後（下）；六格共用縱軸
        fig, axs = plt.subplots(2, 3, figsize=(FW, 4.45), sharey=True)
        lim = 0
        for i, (key, name) in enumerate((('dice30_aff', 'affine'), ('dice30', reg_name))):
            for j, (a, b) in enumerate(PAIRS):
                ax = axs[i][j]
                st, _, d = ba(ax, D[a][key], D[b][key])
                check30(st, key, a, b)
                o['dice30']['%s|%s_%s' % ('aff' if key == 'dice30_aff' else 'reg', a, b)] = st
                lim = max(lim, float(np.abs(d).max()), *[abs(v) for v in st['loa']])
                if i == 0:
                    ax.set_title('%s − %s' % (DISP[a], DISP[b]), fontsize=FS + 0.6, color=INK, loc='left', pad=5)
                ax.set_xlabel('兩者之平均 Dice（%s）' % name, fontsize=FS - 1.2, color=MUTED, labelpad=2)
                if j == 0:
                    ax.set_ylabel('%s\nDice 差（前者 − 後者）' % name, fontsize=FS - 0.8, color=INK)
            # 同一列共用橫軸範圍
            xs = np.concatenate([(D[a][key] + D[b][key]) / 2 for a, b in PAIRS])
            pad = (xs.max() - xs.min()) * 0.04
            for ax in axs[i]:
                ax.set_xlim(xs.min() - pad, xs.max() + pad)
        axs[0][0].set_ylim(-lim * 1.15, lim * 1.75)              # 上方多留一點給註解
        fig.subplots_adjust(left=0.075, right=0.995, top=0.93, bottom=0.1, hspace=0.42, wspace=0.12)
        p = os.path.join(CH, '1209_ba_dice30%s.png' % sfx)
        fig.savefig(p, dpi=200, facecolor='white')
        plt.close(fig)
        print('[OK]', p)

        # ── 2. 三群區域（配準後）；顏色＝該群旁之殘留差（前者 − 後者，cm³）；同一列共用縱軸
        dk = sorted(int(k[2:]) for k in D['freesurfer'] if k.startswith('d_'))
        surf = [q['lab'] for q in json.load(open(os.path.join(CH, '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']]
        assert len(dk) == 68 and len(surf) == 32 and set(surf) <= set(dk)
        other = [l for l in dk if l not in surf]
        groups = [('surface', '表面 32 區', surf, 'd_', '表面 32 區（11/25 那一組）'),
                  ('other', '其他皮質 36 區', other, 'd_', '其他皮質 36 區'),
                  ('deep', '深層灰質 14 個結構', B.DEEP_LABS, 'reg_', '深層灰質 14 個結構')]
        fig, axs = plt.subplots(3, 3, figsize=(FW, 5.0), squeeze=False)
        fig.subplots_adjust(left=0.085, right=0.915, top=0.95, bottom=0.075, hspace=0.62, wspace=0.12)
        for i, (gk, gname, labs, pre, oldname) in enumerate(groups):
            res = {t: np.sum(np.stack([D[t]['r_%d' % l] for l in labs]), axis=0) / 1000 for t in D}
            diffs = [res[a] - res[b] for a, b in PAIRS]
            vmax = max(float(np.percentile(np.abs(np.concatenate(diffs)), 98)), 0.05)
            norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
            lim, sc = 0, None
            for j, (a, b) in enumerate(PAIRS):
                ax = axs[i][j]
                st, sc, d = ba(ax, B.group_mean(D[a], labs, pre), B.group_mean(D[b], labs, pre), c=res[a] - res[b], norm=norm,
                               loa_text=False)
                check_g(st, gk, oldname, a, b)
                st['res_diff_mean_cm3'] = float(np.mean(res[a] - res[b]))
                st['res_median_cm3'] = {a: float(np.median(res[a])), b: float(np.median(res[b]))}
                o['groups']['%s|%s_%s' % (gk, a, b)] = st
                lim = max(lim, float(np.abs(d).max()), *[abs(v) for v in st['loa']])
                if i == 0:
                    ax.set_title('%s − %s' % (DISP[a], DISP[b]), fontsize=FS + 0.6, color=INK, loc='left', pad=5)
                if i == 2:
                    ax.set_xlabel('兩者之平均 Dice', fontsize=FS - 1.2, color=MUTED, labelpad=2)
                if j == 0:
                    ax.set_ylabel('%s\nDice 差' % gname, fontsize=FS - 0.8, color=INK)
                else:
                    ax.tick_params(labelleft=False)
            for ax in axs[i]:
                ax.set_ylim(-lim * 1.15, lim * 1.55)
            xs = np.concatenate([(B.group_mean(D[a], labs, pre) + B.group_mean(D[b], labs, pre)) / 2 for a, b in PAIRS])
            pad = (xs.max() - xs.min()) * 0.04
            for ax in axs[i]:
                ax.set_xlim(xs.min() - pad, xs.max() + pad)
            pos = axs[i][2].get_position()
            cb = fig.colorbar(sc, cax=fig.add_axes([0.93, pos.y0, 0.009, pos.height]))
            cb.set_label('殘留差（cm³）', fontsize=FS - 2.0, color=MUTED, labelpad=2)
            cb.ax.tick_params(labelsize=FS - 2.4, colors=MUTED, length=2)
            cb.outline.set_visible(False)
        p = os.path.join(CH, '1209_ba_groups%s.png' % sfx)
        fig.savefig(p, dpi=200, facecolor='white')
        plt.close(fig)
        print('[OK]', p)

    p = os.path.join(CH, '1209_ba.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)
    for tag, o in (('VXM', out), ('ANTs', out['ants'])):
        for k, s in list(o['dice30'].items()) + list(o['groups'].items()):
            print('  %-4s %-28s 平均差 %s [%s, %s]  LoA %s～%s  %s%s' % (tag, k, m(s['mean']), m(s['ci'][0]), m(s['ci'][1]), m(s['loa'][0]),
                                                                    m(s['loa'][1]), ptxt(s['p']),
                                                                    '  殘留差 %+.1f cm³' % s['res_diff_mean_cm3'] if 'res_diff_mean_cm3' in s else ''))


if __name__ == '__main__':
    main()
