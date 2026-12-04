# -*- coding: utf-8 -*-
"""12/9 meeting：三種去頭殼方法，各腦區之 Dice（11/25 會議 p12 紅字之延伸；使用者 12-02：「做一張各去頭顱方法的不同腦區的 dice 大小圖」）

每一列一個腦區，三個點 = 三種去頭殼方法在 test 131 位之平均 Dice（VoxelMorph v3_<工具>_exp6，配準後），
右邊寫各方法在該區旁之平均殘留（cm³），看「殘留多的方法，Dice 是否較低」。
- 表面 32 區：11/25 簡報同一組（只看 atlas 外側面面積選的，不看 Dice；1125_v3_numbers.json 的 surface）
- 深層灰質 7 對：論文 30 個結構裡的視丘、尾核、殼核、蒼白球、海馬、杏仁核、ventral DC（同 ASD/v3_ba_deep.py）
- 列的順序：表面區依「三種方法、左右兩側平均之殘留」由多到少（不看 Dice）；左右兩欄同一順序
- 數字全部從 CSV 讀（ASD/v3_ba_deep.py 的 load()，不改它）

- 入選版（12-03）：表面區只放殘留影響明顯之區（ASD/v3_surface_slopes.py 的 selection，要先跑它），其餘同圖 1；全部 32 區那張改放附錄
- ANTs 版（12-04，使用者：p4～p6 也要 ANTs 版）：圖 1 同版面，Dice 換成 ANTs SyN（v3_ba_deep.load_ants()；殘留同一份）
  → 1209_region_dice_ants.png；數字放 JSON 的 ants 鍵（regions、summary）。VoxelMorph 那幾張圖與 JSON 原有的鍵不變

輸出：models\\deck_charts\\1209_region_dice.png（表面 32 區＋深層灰質）、1209_region_dice_sel.png（入選區＋深層灰質）、
      1209_region_dice_all68.png（皮質 68 區，備用）、1209_region_dice.json（summary 多 surface_sel）
用法：python ASD\\slides_src\\2026-12-09_meeting\\make_region_dice.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
J = lambda *p: os.path.join(ROOT, *p)            # noqa: E731
sys.path.insert(0, J('ASD'))
sys.stdout.reconfigure(encoding='utf-8')
import v3_ba_deep as B                           # noqa: E402  （backend 已設成 Agg）
import matplotlib.pyplot as plt                  # noqa: E402
from matplotlib.lines import Line2D              # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MultipleLocator   # noqa: E402

INK, MUTED, RULE, GRAY = '#141A1D', '#5F6A6B', '#D9D9D2', '#9A9A93'
# 配色：FreeSurfer 紅、tigerbx 藍沿用 11/25 簡報；SynthStrip 原本的綠 #2E8B3E 跟紅在紅綠色盲下分不開（validate_palette.js CVD FAIL），
# 改藍綠 #1B9E8A（"#C8372D,#1B9E8A,#2F6DB5" 五項皆 PASS）。點會重疊，另用形狀區分
STYLE = {'freesurfer': ('FreeSurfer', '#C8372D', 'o'), 'synthstrip': ('SynthStrip', '#1B9E8A', 's'),
         'tigerbx': ('tigerbx', '#2F6DB5', '^')}
TOOLS = list(STYLE)
FS = 8.6
FS1 = 9.6          # 圖 1 要放進投影片內容區（12.13 × 4.85 吋）以原尺寸顯示，字放大


def stats(D, labs, key):
    """每個標籤：三種方法之平均 Dice、平均殘留（cm³）。key = 'd_%d'（皮質）或 'reg_%d'（深層，test_dice.py 的 CSV）"""
    return {l: {'dice': {t: float(D[t][key % l].mean()) for t in TOOLS},
                'res': {t: float(D[t]['r_%d' % l].mean() / 1000) for t in TOOLS}} for l in labs}


def panel(ax, rows, S, xlim, show_res_head, fs=FS):
    """rows：[(顯示名稱, 標籤)]，由上到下"""
    n = len(rows)
    for i, (nm, l) in enumerate(rows):
        y = n - 1 - i
        v = [S[l]['dice'][t] for t in TOOLS]
        ax.plot([min(v), max(v)], [y, y], color=GRAY, lw=1.2, zorder=2, solid_capstyle='round')
        for t in TOOLS:
            ax.scatter(S[l]['dice'][t], y, s=34, marker=STYLE[t][2], color=STYLE[t][1], edgecolor='white', lw=0.7, zorder=3)
        r = S[l]['res']
        ax.text(1.02, y, '%.1f / %.1f / %.1f' % tuple(r[t] for t in TOOLS), transform=ax.get_yaxis_transform(),
                fontsize=fs - 0.6, color=MUTED, va='center', ha='left')
    if show_res_head:
        ax.text(1.02, n - 0.45, '殘留（cm³）\nFS / SS / TB', transform=ax.get_yaxis_transform(), fontsize=fs - 0.8,
                color=MUTED, va='bottom', ha='left', linespacing=1.15)
    ax.set_yticks(range(n))
    ax.set_yticklabels([nm for nm, _ in rows][::-1], fontsize=fs, color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='x', color=RULE, lw=0.6, zorder=0)
    for y in range(n):
        ax.axhline(y, color='#F0F0EC', lw=0.5, zorder=0)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color(GRAY)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', colors=MUTED, labelsize=fs - 0.6)


def legend(fig, y, fs=FS):
    fig.legend([Line2D([0], [0], marker=STYLE[t][2], lw=0, color=STYLE[t][1], mec='white', ms=8) for t in TOOLS],
               [STYLE[t][0] for t in TOOLS], loc='upper center', bbox_to_anchor=(0.5, y), ncol=3, frameon=False,
               fontsize=fs + 1, labelcolor=INK, handletextpad=0.3, columnspacing=2.0)


def lim(vals, pad):
    return (min(vals) - pad, max(vals) + pad)


def fig_surface(S, n, cols, xs, xd, deep_max, path):
    """圖 1 的版面（12-03 從 main 抽出來，入選版也用；全部區域那張照舊）。
    cols：[(標題, [(顯示名稱, 標籤)]), …] 左右兩欄。兩欄每列同高（以列數多的那欄填滿 PH）、靠上對齊"""
    FW, FH = 12.13, 4.85
    fig = plt.figure(figsize=(FW, FH))
    ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])       # noqa: E731
    Y0, PH, PW = 0.62, 3.5, 1.85                     # 圖框下緣、高、寬（吋）
    nmax = max(len(rows) for _, rows in cols)
    for j, (title, rows) in enumerate(cols):
        ph = PH * len(rows) / nmax
        ax = ax_in(1.62 + j * 4.42, Y0 + (PH - ph), PW, ph)
        panel(ax, rows, S, xs, True, FS1)
        ax.set_title(title, fontsize=FS1 + 1, color=INK, loc='left', pad=5)
        ax.set_xlabel('Dice（test %d 位之平均）' % n, fontsize=FS1 - 0.4, color=MUTED, labelpad=2)
    dh = (PH - 0.42) / 2
    for j, (h, title) in enumerate([('L', '左'), ('R', '右')]):
        ax = ax_in(10.05, Y0 + (1 - j) * (dh + 0.42), 1.95, dh)
        panel(ax, [(d, a if h == 'L' else b) for a, b, d in B.DEEP], S, xd, False, FS1)
        for t in ax.texts[:]:                        # 深層不列殘留欄
            t.remove()
        ax.set_title('深層灰質（%s）' % title, fontsize=FS1 + 1, color=INK, loc='left', pad=5)
        if j == 0:                                   # 跟表面區「殘留（cm³）」欄頭同一高度
            ax.annotate('旁之殘留：三種方法\n皆 < %d cm³' % np.ceil(deep_max), (1.0, 1.0), xycoords='axes fraction',
                        xytext=(0, 5), textcoords='offset points', ha='right', va='bottom', fontsize=FS1 - 0.8,
                        color=MUTED, linespacing=1.15)
        if j == 1:
            ax.set_xlabel('Dice（test %d 位之平均）' % n, fontsize=FS1 - 0.4, color=MUTED, labelpad=2)
        else:
            ax.tick_params(axis='x', labelbottom=False)
    legend(fig, 1.0, FS1)
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', path)


def main():
    D = {t: B.load(t) for t in TOOLS}
    n = len(D['freesurfer']['files'])
    surf = [p['lab'] for p in json.load(open(J('models', 'deck_charts', '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']]
    cort = sorted(int(k[2:]) for k in D['freesurfer'] if k.startswith('d_'))
    Sc = stats(D, cort, 'd_%d')
    Sd = stats(D, B.DEEP_LABS, 'reg_%d')
    S = {**Sc, **Sd}

    def order(types):
        """區的種類（DK 編號 % 1000）依三種方法、左右兩側平均之殘留由多到少"""
        return sorted(types, key=lambda k: -np.mean([S[h + k]['res'][t] for h in (1000, 2000) for t in TOOLS]))

    out = {'n': n, 'epochs': {t: D[t]['epoch'] for t in TOOLS}, 'regions': {}}
    for l, v in S.items():
        nm = (('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000]) if l >= 1000 else \
            next(('L ' if l == a else 'R ') + d for a, b, d in B.DEEP if l in (a, b))
        out['regions'][str(l)] = dict(v, name=nm, surface=l in surf)

    # ── 圖 1：表面 32 區（左右各 16）＋深層灰質（左右各 7）。放進投影片內容區（12.13 × 4.85 吋）以原尺寸顯示：
    #    三欄（左表面｜右表面｜深層灰質左上右下），軸的位置以吋指定；深層灰質旁殘留皆 < 1 cm³，不另列殘留欄、寫在標題
    st = order(sorted({l % 1000 for l in surf}))
    xs = lim([S[l]['dice'][t] for l in surf for t in TOOLS], 0.015)
    xd = lim([S[l]['dice'][t] for l in B.DEEP_LABS for t in TOOLS], 0.012)
    deep_max = max(S[l]['res'][t] for l in B.DEEP_LABS for t in TOOLS)
    fig_surface(S, n, [('%s：表面 %d 區' % (title, len(st)), [(B.DK_DISP[k], base + k) for k in st])
                       for base, title in [(1000, '左半腦'), (2000, '右半腦')]],
                xs, xd, deep_max, J('models', 'deck_charts', '1209_region_dice.png'))

    # ── 圖 1 入選版（12-03）：只放殘留影響明顯之區（ASD/v3_surface_slopes.py 的 selection：嚴格版 β < 0、32 區 FDR q < 0.05），
    #    順序同圖 1（殘留由多到少）；深層灰質照舊
    sel = json.load(open(J('models', 'deck_charts', '1209_surface_slopes.json'), encoding='utf-8'))['selection']['labels']
    assert set(sel) <= set(surf)
    xsel = lim([S[l]['dice'][t] for l in sel for t in TOOLS], 0.015)
    cols = []
    for base, title in [(1000, '左半腦'), (2000, '右半腦')]:
        rows = [(B.DK_DISP[k], base + k) for k in st if base + k in sel]
        cols.append(('%s：入選 %d 區' % (title, len(rows)), rows))
    fig_surface(S, n, cols, xsel, xd, deep_max, J('models', 'deck_charts', '1209_region_dice_sel.png'))

    # ── 圖 2（備用）：皮質 68 區（左右各 34）
    allk = order(sorted({l % 1000 for l in cort}))
    xa = lim([S[l]['dice'][t] for l in cort for t in TOOLS], 0.02)
    fig, axs = plt.subplots(1, 2, figsize=(12.13, 8.6), gridspec_kw={'wspace': 0.72})
    for j, (base, title) in enumerate([(1000, '左半腦'), (2000, '右半腦')]):
        panel(axs[j], [(B.DK_DISP[k] + ('　◆' if base + k in surf else ''), base + k) for k in allk], S, xa, True)
        axs[j].set_title('%s：皮質 %d 區' % (title, len(allk)), fontsize=FS + 1, color=INK, loc='left', pad=4)
        axs[j].set_xlabel('Dice（test %d 位之平均）' % n, fontsize=FS, color=MUTED)
    legend(fig, 0.995)
    fig.text(0.5, 0.958, '由上而下，殘留由多到少（三種方法、左右兩側平均）；◆ = 表面 32 區之一', ha='center', va='top',
             fontsize=FS, color=MUTED)
    fig.subplots_adjust(left=0.15, right=0.89, top=0.915, bottom=0.05)
    p = J('models', 'deck_charts', '1209_region_dice_all68.png')
    fig.savefig(p, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', p)

    out['surface_order'] = st
    # 給簡報的摘要：各組區域之平均（先每位受試者平均各區、再平均 131 位 = 各區平均之平均，兩者相同）
    out['summary'] = {}
    for g, labs in (('surface', surf), ('deep', B.DEEP_LABS), ('cortex68', cort), ('surface_sel', sel)):
        out['summary'][g] = {'n_regions': len(labs),
                             'dice': {t: float(np.mean([S[l]['dice'][t] for l in labs])) for t in TOOLS},
                             'res': {t: float(np.mean([S[l]['res'][t] for l in labs])) for t in TOOLS},
                             # 該組裡，三種方法中 Dice 最高者是不是殘留最少者（區數）
                             'n_top_dice_is_least_res': int(sum(
                                 max(TOOLS, key=lambda t: S[l]['dice'][t]) == min(TOOLS, key=lambda t: S[l]['res'][t]) for l in labs))}
        sm = out['summary'][g]
        print('%-8s %2d 區  Dice FS %.4f SS %.4f TB %.4f | 殘留 %.2f / %.2f / %.2f cm³ | Dice 最高＝殘留最少 %d 區'
              % (g, sm['n_regions'], *(sm['dice'][t] for t in TOOLS), *(sm['res'][t] for t in TOOLS), sm['n_top_dice_is_least_res']))
    # ── 圖 1 ANTs 版（12-04）：同版面、同列序（殘留同一份），Dice 換成 ANTs SyN
    DA = {t: B.load_ants(t) for t in TOOLS}
    assert all(DA[t]['files'] == D[t]['files'] for t in TOOLS)
    SA = {**stats(DA, cort, 'd_%d'), **stats(DA, B.DEEP_LABS, 'reg_%d')}
    assert all(SA[l]['res'] == S[l]['res'] for l in S)
    fig_surface(SA, n, [('%s：表面 %d 區' % (title, len(st)), [(B.DK_DISP[k], base + k) for k in st])
                        for base, title in [(1000, '左半腦'), (2000, '右半腦')]],
                lim([SA[l]['dice'][t] for l in surf for t in TOOLS], 0.015), lim([SA[l]['dice'][t] for l in B.DEEP_LABS for t in TOOLS], 0.012),
                deep_max, J('models', 'deck_charts', '1209_region_dice_ants.png'))
    out['ants'] = {'regions': {str(l): dict(v, name=out['regions'][str(l)]['name'], surface=l in surf) for l, v in SA.items()},
                   'summary': {}}
    for g, labs in (('surface', surf), ('deep', B.DEEP_LABS), ('cortex68', cort)):
        out['ants']['summary'][g] = {'n_regions': len(labs),
                                     'dice': {t: float(np.mean([SA[l]['dice'][t] for l in labs])) for t in TOOLS},
                                     'res': {t: float(np.mean([SA[l]['res'][t] for l in labs])) for t in TOOLS},
                                     'n_top_dice_is_least_res': int(sum(
                                         max(TOOLS, key=lambda t: SA[l]['dice'][t]) == min(TOOLS, key=lambda t: SA[l]['res'][t]) for l in labs))}
        sm = out['ants']['summary'][g]
        print('ANTs %-8s %2d 區  Dice FS %.4f SS %.4f TB %.4f | Dice 最高＝殘留最少 %d 區'
              % (g, sm['n_regions'], *(sm['dice'][t] for t in TOOLS), sm['n_top_dice_is_least_res']))
    p = J('models', 'deck_charts', '1209_region_dice.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)
    for k in st[:5]:
        for h in (1000, 2000):
            r = S[h + k]
            print('%-28s Dice FS %.3f SS %.3f TB %.3f | 殘留 %.1f / %.1f / %.1f'
                  % (out['regions'][str(h + k)]['name'], *(r['dice'][t] for t in TOOLS), *(r['res'][t] for t in TOOLS)))


if __name__ == '__main__':
    main()
