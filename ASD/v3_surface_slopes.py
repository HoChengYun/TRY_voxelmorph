# -*- coding: utf-8 -*-
"""v3 三種去頭殼：事先選定的表面 32 區，「殘留 → Dice」的受試者內斜率（2026-12-02 試作；老師：研究有沒有更好的方法改善 11/25 p10、p11）

11/25 p10、p11 的做法：每區畫每位受試者 FreeSurfer、SynthStrip 兩點連線，數「殘留較多者 Dice 較低」的人數。問題：
  ① 數人數（老師 p12：不要用人數比），差 0.001 跟差 0.05 都算一票
  ② 縱軸是原始 Dice：人和人之間差 0.3，同一人換工具只差約 0.01，線幾乎是平的、看不出方向
  ③ 只比兩種工具（tigerbx 當時還沒練完）
  ④ 32 區各自判斷，沒有一個整體的答案

這支改用受試者內迴歸（固定效應），一次用三種工具：
  每一區：Dice[s,t] = a_s + b_t + β · 殘留[s,t] + e    （s = 受試者、t = 去頭殼工具）
  a_s：受試者效應（腦形、年齡、萎縮…同一人三種工具共用，消掉）
  b_t：工具效應（工具之間殘留以外的固定差異，例如切除、亮度；消掉，所以 β 只來自「同一對工具，殘留差得多的人 Dice 差得多」）
  β：殘留每多 1 cm³，Dice 的變化。95% CI：以受試者為單位重抽（bootstrap 2,000 次）
  另算不扣工具效應的版本（只有 a_s）當敏感度分析；以及三對工具 Theil–Sen 斜率的中位數（同 v3_effect_regions.py）
合併：32 區一起估一個 β（每區各自的 a_s、b_t），同樣以受試者重抽 → 一個檢定，沒有多重比較

圖 2（使用者 12-02：森林圖「看不出來各個方法差異」）：1209_surface_tools_L／R.png，同 p10、p11 的版面（每區一格，x = 殘留、y = Dice），
  131 條連線改成三種工具各一點（131 位平均）＋受試者內 95% CI（Cousineau–Morey），虛線 = 只扣受試者效應的 β；每格座標範圍不同

挑區（12-03 使用者：p9、p10 的兩兩比較在多方法下不好 → 拿掉；p6～p8 只放效果明顯的區、全部區域放附錄）：
  每區嚴格版 β（扣受試者＋工具效應）之重抽 p ＝ (2·min(#β* ≤ 0, #β* ≥ 0) + 1) / (重抽次數 + 1)，32 區做 FDR（BH）→ q；
  β < 0 且 q < 0.05 入選（使用者選的規則；12-03 先算過是 18 區，左 10、右 8）。
  入選版的圖 1209_surface_tools_L／R_sel.png：同 tools 圖，只放入選區、格子較大，每格多寫一行嚴格版 β

輸出：models\\skullstrip_check\\v3_surface_slopes\\slopes.csv、models\\deck_charts\\1209_surface_slopes.png／.json、1209_surface_tools_L／R.png、
      1209_surface_tools_L／R_sel.png
ANTs 版（12-04，使用者：表面分區也要 ANTs）：同樣的 32 區、同樣的殘留，Dice 換成 ANTs SyN（v3_ba_deep.load_ants()），同一套算法、同一個重抽矩陣
  → slopes_ants.csv、1209_surface_tools_L／R_ants.png；JSON 多一個 ants 鍵（regions、pooled）。VoxelMorph 的輸出不變
不改任何既有的程式與資料；表面 32 區同 11/25（1125_v3_numbers.json 的 surface，只看 atlas 外側面面積選的）。
用法：python ASD\\v3_surface_slopes.py
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import false_discovery_control
from scipy.stats import t as t_dist
from scipy.stats import theilslopes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import v3_ba_deep as B                                       # noqa: E402  （backend 已設成 Agg；load() 不改）
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402

J = B.J
OUT = J('models', 'skullstrip_check', 'v3_surface_slopes')
CHARTS = J('models', 'deck_charts')
TOOLS = [t for t, _, _ in B.TOOLS]
NB = 2000
SEED = 0
# 區的順序：依腦葉（事先定，不看結果）
ORDER = ['superior frontal', 'rostral middle frontal', 'caudal middle frontal', 'precentral', 'pars opercularis',
         'pars triangularis', 'pars orbitalis', 'lateral orbitofrontal',
         'postcentral', 'superior parietal', 'inferior parietal', 'supramarginal',
         'superior temporal', 'middle temporal', 'inferior temporal', 'lateral occipital']
LOBE = {'superior frontal': '額葉', 'postcentral': '頂葉', 'superior temporal': '顳葉', 'lateral occipital': '枕葉'}
INK, MUTED, RULE, GRAY = '#141A1D', '#5F6A6B', '#D9D9D2', '#9A9A93'
C_MAIN = '#2F6DB5'
C_POS = '#C47A12'     # CI 整段 > 0（跟 C_MAIN 同一組驗證過的配色：v3_effect_regions.py 的 PC）
# 三種工具：同 12/9 簡報 1209_region_dice.png（make_region_dice.py）的配色與形狀
TC = ['#C8372D', '#1B9E8A', '#2F6DB5']
TM = ['o', 's', '^']
FS = 9.6


def fe_parts(U, V, W, tool_fe):
    """U、V：n × 3（已扣掉每位受試者三種工具的平均）；W：重抽的次數矩陣（nb × n）。
    回傳 β 的分子、分母（nb 個），方便跨區相加。tool_fe：再扣掉每種工具的平均（＝工具效應）"""
    Suv, Suu = W @ (U * V), W @ (U * U)                      # nb × 3
    if not tool_fe:
        return Suv.sum(1), Suu.sum(1)
    N = W.sum(1, keepdims=True)
    Su, Sv = W @ U, W @ V
    return (Suv - Su * Sv / N).sum(1), (Suu - Su * Su / N).sum(1)


def region_stats(X, Y, W):
    """一區：X 殘留（cm³）、Y Dice，都是 n × 3；W 重抽矩陣。回傳平均、受試者內 CI、兩種 β（含重抽的分子分母）、Theil–Sen 中位數。
    12-04 從 main 的迴圈抽出來（VoxelMorph、ANTs 共用），算法照舊"""
    U, V = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)   # 受試者效應
    o = {'res': X.mean(0).tolist(), 'dice': Y.mean(0).tolist(), 'sd_within': float(U.std()),
         'res_ci': ws_ci(X), 'dice_ci': ws_ci(Y)}
    for k, tfe in (('fe', True), ('subj', False)):
        num, den = fe_parts(U, V, W, tfe)
        b = num / den
        o[k] = {'beta': float(b[0]), 'ci': np.percentile(b[1:], [2.5, 97.5]).tolist(), 'num': num, 'den': den}
    ts = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ts.append(theilslopes(Y[:, i] - Y[:, j], X[:, i] - X[:, j])[0])
    o['ts_median'] = float(np.median(ts))
    return o


def pool(res, labs, k):
    """多區合併成一個 β：各區的分子、分母分別相加（每區各自的受試者效應）"""
    num = sum(res[l][k]['num'] for l in labs)
    den = sum(res[l][k]['den'] for l in labs)
    b = num / den
    return {'beta': float(b[0]), 'ci': np.percentile(b[1:], [2.5, 97.5]).tolist(),
            'p_two': float(min(1.0, 2 * min((b[1:] >= 0).mean(), (b[1:] <= 0).mean())))}


def ws_ci(Z):
    """受試者內 95% CI 的半寬（Cousineau–Morey）：先扣掉每位受試者三種工具的平均、加回總平均，再算每種工具的 CI，
    乘 √(k/(k−1)) 修正。平均值不變（還是原本的 Dice／殘留），只是 CI 只反映「同一人換工具」的變異"""
    n, k = Z.shape
    Zc = Z - Z.mean(1, keepdims=True) + Z.mean()
    return (t_dist.ppf(0.975, n - 1) * Zc.std(0, ddof=1) / np.sqrt(n) * np.sqrt(k / (k - 1))).tolist()


def draw_panel(ax, o, title, fs=FS, strict=False):
    """一格：x = 該區旁之殘留、y = 該區之 Dice；三種工具各一點（131 位平均）＋受試者內 95% CI；虛線 = 只扣受試者效應的 β。
    strict：右上角多一行嚴格版 β（扣受試者＋工具效應，挑區用的）。12-03 從 tool_panels 抽出來，全圖照舊（fs = FS、strict = False）"""
    x, y, xe, ye = map(np.array, (o['res'], o['dice'], o['res_ci'], o['dice_ci']))
    xm, ym = x.mean(), y.mean()
    b = o['subj']['beta']
    xs = np.array([x.min() - 0.15 * np.ptp(x), x.max() + 0.15 * np.ptp(x)])
    ax.plot(xs, ym + b * (xs - xm), color=GRAY, lw=1.0, ls=(0, (3, 2)), zorder=1)
    for j in range(3):
        ax.errorbar(x[j], y[j], xerr=xe[j], yerr=ye[j], fmt='none', ecolor=TC[j], elinewidth=1.1, capsize=0, zorder=2)
        ax.scatter(x[j], y[j], s=34, marker=TM[j], color=TC[j], edgecolor='white', lw=0.7, zorder=3)
    # 範圍：含 CI，留邊
    x0, x1 = (x - xe).min(), (x + xe).max()
    y0, y1 = (y - ye).min(), (y + ye).max()
    ax.set_xlim(x0 - 0.12 * (x1 - x0), x1 + 0.12 * (x1 - x0))
    ax.set_ylim(y0 - 0.18 * (y1 - y0), y1 + 0.18 * (y1 - y0))
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.3f'))
    ax.grid(color=RULE, lw=0.5, zorder=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=fs - 2.4, length=2, pad=1.5)
    ci = o['subj']['ci']
    ax.set_title(title, fontsize=fs - 0.8, color=INK, loc='left', pad=2)
    lab = ('β %.4f' % b).replace('-', '−') + ('*' if ci[1] < 0 or ci[0] > 0 else '')
    if strict:
        lab += ('\n嚴格 %.4f' % o['fe']['beta']).replace('-', '−')
    ax.text(0.99, 0.97, lab, transform=ax.transAxes, ha='right', va='top', fontsize=fs - 2.4, color=MUTED)


def tool_panels(labs, hemi, res, path):
    """11/25 p10、p11 的改良：每區一格，x = 該區旁之殘留、y = 該區之 Dice；三種工具各一點（131 位平均）＋受試者內 95% CI；
    虛線 = 受試者內斜率（只扣受試者效應，穿過三點的總平均）。每格各自的座標範圍，工具間的差異才看得到"""
    FW, FH = 12.13, 4.85
    fig, axs = plt.subplots(4, 4, figsize=(FW, FH))
    for ax, m, l in zip(axs.ravel(), ORDER, labs):
        draw_panel(ax, res[l], '%s %s' % (hemi, m))
    fig.legend([Line2D([0], [0], marker=TM[j], lw=1.1, color=TC[j], mec='white', ms=7) for j in range(3)]
               + [Line2D([0], [0], color=GRAY, lw=1.0, ls=(0, (3, 2)))],
               ['FreeSurfer', 'SynthStrip', 'tigerbx', '受試者內斜率 β（* = 95% CI 不含 0）'],
               loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=FS - 0.4, labelcolor=INK,
               handletextpad=0.4, columnspacing=2.0)
    fig.text(0.004, 0.5, 'Dice', rotation=90, fontsize=FS - 0.8, color=MUTED, va='center')
    fig.text(0.5, 0.004, '該區旁之殘留（cm³）', fontsize=FS - 0.8, color=MUTED, ha='center', va='bottom')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.075, hspace=0.62, wspace=0.24)
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', path)


def tool_panels_sel(labs, hemi, res, path):
    """入選版（12-03）：只放入選的區（順序同 ORDER），2 列、格子較大、字放大；每格右上角兩行：β（只扣受試者，＝虛線）、嚴格（入選依據）。
    圖的大小同全圖，簡報上放在同一個位置"""
    FW, FH = 12.13, 4.85
    fs = FS + 1.4
    nc = int(np.ceil(len(labs) / 2))
    fig, axs = plt.subplots(2, nc, figsize=(FW, FH), squeeze=False)
    for ax in axs.ravel()[len(labs):]:
        ax.set_visible(False)
    for ax, l in zip(axs.ravel(), labs):
        draw_panel(ax, res[l], '%s %s' % (hemi, B.DK_DISP[l % 1000]), fs=fs, strict=True)
    fig.legend([Line2D([0], [0], marker=TM[j], lw=1.1, color=TC[j], mec='white', ms=7) for j in range(3)]
               + [Line2D([0], [0], color=GRAY, lw=1.0, ls=(0, (3, 2)))],
               ['FreeSurfer', 'SynthStrip', 'tigerbx', '受試者內斜率 β（* = 95% CI 不含 0）'],
               loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=fs - 0.6, labelcolor=INK,
               handletextpad=0.4, columnspacing=2.0)
    fig.text(0.5, 0.915, '嚴格：再扣方法效應之 β（入選依據：β < 0、FDR q < 0.05）', fontsize=fs - 1.4, color=MUTED, ha='center', va='center')
    fig.text(0.004, 0.5, 'Dice', rotation=90, fontsize=fs - 0.8, color=MUTED, va='center')
    fig.text(0.5, 0.004, '該區旁之殘留（cm³）', fontsize=fs - 0.8, color=MUTED, ha='center', va='bottom')
    fig.subplots_adjust(left=0.055, right=0.99, top=0.83, bottom=0.10, hspace=0.42, wspace=0.26)
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', path)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    D = {t: B.load(t) for t in TOOLS}
    files = D['freesurfer']['files']
    assert all(D[t]['files'] == files for t in TOOLS)
    n = len(files)
    surf = [p['lab'] for p in json.load(open(J('models', 'deck_charts', '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']]
    assert len(surf) == 32, len(surf)
    by_name = {(l // 1000, B.DK_DISP[l % 1000]): l for l in surf}
    assert sorted(by_name) == sorted((h, m) for h in (1, 2) for m in ORDER), '表面 32 區跟 ORDER 對不上'

    rng = np.random.default_rng(SEED)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(NB)])   # 第 0 列 = 原始資料
    res = {l: region_stats(np.stack([D[t]['r_%d' % l] / 1000 for t in TOOLS], 1),          # cm³，n × 3
                           np.stack([D[t]['d_%d' % l] for t in TOOLS], 1), W) for l in surf}
    L = [by_name[(1, m)] for m in ORDER]
    R = [by_name[(2, m)] for m in ORDER]
    pooled = {k: {'all': pool(res, surf, k), 'L': pool(res, L, k), 'R': pool(res, R, k)} for k in ('fe', 'subj')}

    # ── 挑區（12-03）：每區嚴格版 β 的重抽 p → 32 區 BH q；β < 0 且 q < 0.05 入選
    for l in surf:
        bs = res[l]['fe']['num'][1:] / res[l]['fe']['den'][1:]
        res[l]['fe']['p'] = float(min(1.0, (2 * min((bs <= 0).sum(), (bs >= 0).sum()) + 1) / (NB + 1)))
    qs = false_discovery_control([res[l]['fe']['p'] for l in L + R], method='bh')
    for l, q in zip(L + R, qs):
        res[l]['fe']['q'] = float(q)
        res[l]['selected'] = bool(res[l]['fe']['beta'] < 0 and q < 0.05)
    sel = [l for l in L + R if res[l]['selected']]
    selection = {'rule': '每區 Dice = 受試者效應 + 方法效應 + β·殘留；β 之受試者重抽 p（%d 次），表面 32 區 BH FDR；β < 0 且 q < 0.05' % NB,
                 'labels': sel, 'names': [('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000] for l in sel],
                 'n': len(sel), 'n_L': sum(l < 2000 for l in sel), 'n_R': sum(l >= 2000 for l in sel)}

    # ── 輸出
    with open(os.path.join(OUT, 'slopes.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['label', 'name', 'beta_fe', 'ci_lo', 'ci_hi', 'beta_subject_only', 'ci_lo', 'ci_hi', 'theil_sen_median_of_3_pairs',
                    'res_FS', 'res_SS', 'res_TB', 'dice_FS', 'dice_SS', 'dice_TB', 'res_sd_within', 'p_fe', 'q_fe', 'selected'])
        for l in L + R:
            o = res[l]
            w.writerow([l, ('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000], '%.6f' % o['fe']['beta'], *['%.6f' % x for x in o['fe']['ci']],
                        '%.6f' % o['subj']['beta'], *['%.6f' % x for x in o['subj']['ci']], '%.6f' % o['ts_median'],
                        *['%.3f' % x for x in o['res']], *['%.4f' % x for x in o['dice']], '%.3f' % o['sd_within'],
                        '%.4f' % o['fe']['p'], '%.4f' % o['fe']['q'], int(o['selected'])])
    print('[OK]', os.path.join(OUT, 'slopes.csv'))
    for k, lab in (('fe', '扣受試者＋工具效應'), ('subj', '只扣受試者效應')):
        for part in ('all', 'L', 'R'):
            q = pooled[k][part]
            print('合併 %-3s %-12s β = %+.5f Dice／cm³  95%% CI [%+.5f, %+.5f]  p ≈ %.4f' % (part, lab, q['beta'], *q['ci'], q['p_two']))
    neg = sum(res[l]['fe']['ci'][1] < 0 for l in surf)
    pos = sum(res[l]['fe']['ci'][0] > 0 for l in surf)
    print('32 區（扣受試者＋工具效應）：CI 整段 < 0 有 %d 區、整段 > 0 有 %d 區' % (neg, pos))
    for l in L + R:
        o = res[l]
        print('  %-26s β %+.4f [%+.4f, %+.4f] | 只扣受試者 %+.4f | Theil–Sen 中位數 %+.4f | p %.4f q %.4f%s' % (
            ('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000], o['fe']['beta'], *o['fe']['ci'], o['subj']['beta'], o['ts_median'],
            o['fe']['p'], o['fe']['q'], '  ← 入選' if o['selected'] else ''))
    print('入選 %d 區（左 %d、右 %d）：%s' % (selection['n'], selection['n_L'], selection['n_R'], '、'.join(selection['names'])))

    # ── ANTs 版（12-04）：同 32 區、同殘留、同重抽矩陣，Dice 換成 ANTs SyN
    DA = {t: B.load_ants(t) for t in TOOLS}
    assert all(DA[t]['files'] == files for t in TOOLS)
    res_a = {l: region_stats(np.stack([DA[t]['r_%d' % l] / 1000 for t in TOOLS], 1),
                             np.stack([DA[t]['d_%d' % l] for t in TOOLS], 1), W) for l in surf}
    assert all(res_a[l]['res'] == res[l]['res'] and res_a[l]['res_ci'] == res[l]['res_ci'] for l in surf)
    pooled_a = {k: {'all': pool(res_a, surf, k), 'L': pool(res_a, L, k), 'R': pool(res_a, R, k)} for k in ('fe', 'subj')}
    with open(os.path.join(OUT, 'slopes_ants.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['label', 'name', 'beta_subject_only', 'ci_lo', 'ci_hi', 'beta_fe', 'ci_lo', 'ci_hi', 'theil_sen_median_of_3_pairs',
                    'res_FS', 'res_SS', 'res_TB', 'dice_FS', 'dice_SS', 'dice_TB'])
        for l in L + R:
            o = res_a[l]
            w.writerow([l, ('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000], '%.6f' % o['subj']['beta'], *['%.6f' % x for x in o['subj']['ci']],
                        '%.6f' % o['fe']['beta'], *['%.6f' % x for x in o['fe']['ci']], '%.6f' % o['ts_median'],
                        *['%.3f' % x for x in o['res']], *['%.4f' % x for x in o['dice']]])
    print('[OK]', os.path.join(OUT, 'slopes_ants.csv'))
    for part in ('all', 'L', 'R'):
        q, v = pooled_a['subj'][part], pooled['subj'][part]
        print('ANTs 合併 %-3s 只扣受試者 β = %+.5f [%+.5f, %+.5f]（VoxelMorph %+.5f，ANTs／VoxelMorph = %.2f）'
              % (part, q['beta'], *q['ci'], v['beta'], q['beta'] / v['beta']))
    print('ANTs 32 區（只扣受試者）：CI 整段 < 0 有 %d 區、整段 > 0 有 %d 區'
          % (sum(res_a[l]['subj']['ci'][1] < 0 for l in surf), sum(res_a[l]['subj']['ci'][0] > 0 for l in surf)))
    strip = lambda o: {k: ({kk: vv for kk, vv in v.items() if kk not in ('num', 'den')} if isinstance(v, dict) else v)   # noqa: E731
                       for k, v in o.items()}

    js = {'n': n, 'nb': NB, 'order': ORDER, 'pooled': pooled, 'n_ci_below0': int(neg), 'n_ci_above0': int(pos), 'selection': selection,
          'regions': [{'label': l, 'name': ('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000],
                       **{k: ({kk: vv for kk, vv in v.items() if kk not in ('num', 'den')} if isinstance(v, dict) else v)
                          for k, v in res[l].items()}} for l in L + R]}
    js['ants'] = {'pooled': pooled_a,
                  'regions': [{'label': l, 'name': ('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000], **strip(res_a[l])} for l in L + R]}
    p = os.path.join(CHARTS, '1209_surface_slopes.json')
    json.dump(js, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)

    # ── 圖：左右半腦各一欄森林圖；最上面一列是該半腦合併
    FW, FH = 12.13, 4.85
    fig = plt.figure(figsize=(FW, FH))
    ax_in = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])       # noqa: E731
    Y0, PH = 0.55, 3.75
    allv = [v for l in surf for v in res[l]['fe']['ci']]
    xl = (min(allv) * 1.08, max(max(allv) * 1.08, 0.001))
    for col, (labs, hemi) in enumerate(((L, 'L'), (R, 'R'))):
        ax = ax_in(1.95 + col * 6.2, Y0, 3.95, PH)
        rows = [('%s 合併（16 區）' % ('左半腦' if hemi == 'L' else '右半腦'), pooled['fe'][hemi], True)] + \
               [(('L ' if hemi == 'L' else 'R ') + m, res[l]['fe'], False) for m, l in zip(ORDER, labs)]
        nr = len(rows)
        for i, (nm, o, is_pool) in enumerate(rows):
            y = nr - 1 - i + (0.35 if is_pool else 0)
            c = C_MAIN if (o['ci'][1] < 0 or is_pool) else (C_POS if o['ci'][0] > 0 else None)
            ax.plot(o['ci'], [y, y], color=c or GRAY, lw=2.2 if is_pool else 1.4, solid_capstyle='round', zorder=2)
            ax.scatter(o['beta'], y, s=46 if is_pool else 26, marker='D' if is_pool else 'o',
                       color=c or 'white', edgecolor=c or GRAY, lw=1.2, zorder=3)
        ax.axvline(0, color=GRAY, lw=0.9, zorder=1)
        ax.axhline(nr - 1.35, color=RULE, lw=0.8, zorder=1)
        # 腦葉分隔
        for m in ('postcentral', 'superior temporal', 'lateral occipital'):
            k = ORDER.index(m)
            ax.axhline(nr - 1 - (k + 1) + 0.5, color=RULE, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.set_ylim(-0.6, nr - 0.2)
        ax.set_yticks([nr - 1 + 0.35] + [nr - 2 - i for i in range(len(ORDER))])
        ax.set_yticklabels([r[0] for r in rows], fontsize=FS - 0.4, color=INK)
        ax.get_yticklabels()[0].set_fontweight('bold')
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(*xl)
        ax.grid(axis='x', color=RULE, lw=0.6, zorder=0)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color(GRAY)
        ax.tick_params(axis='x', colors=MUTED, labelsize=FS - 1.4)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.005))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: ('%.3f' % v).replace('-', '−') if abs(v) > 1e-9 else '0'))
        ax.set_xlabel('β：殘留每多 1 cm³，Dice 之變化（95% CI）', fontsize=FS - 0.6, color=MUTED, labelpad=2)
    fig.legend([Line2D([0], [0], marker='D', lw=2.2, color=C_MAIN, ms=6),
                Line2D([0], [0], marker='o', lw=1.4, color=C_MAIN, ms=5),
                Line2D([0], [0], marker='o', lw=1.4, color=GRAY, mfc='white', ms=5),
                Line2D([0], [0], marker='o', lw=1.4, color=C_POS, ms=5)],
               ['合併（16 區一起估）', '95% CI 整段 < 0', '95% CI 含 0', '95% CI 整段 > 0'], loc='upper center',
               bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=FS - 0.4, labelcolor=INK, handletextpad=0.4, columnspacing=2.2)
    p = os.path.join(CHARTS, '1209_surface_slopes.png')
    fig.savefig(p, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', p)

    # ── 圖 2：p10、p11 的改良（每區一格，三種工具各一點）
    tool_panels(L, 'L', res, os.path.join(CHARTS, '1209_surface_tools_L.png'))
    tool_panels(R, 'R', res, os.path.join(CHARTS, '1209_surface_tools_R.png'))
    # ── 入選版（12-03）
    tool_panels_sel([l for l in L if res[l]['selected']], 'L', res, os.path.join(CHARTS, '1209_surface_tools_L_sel.png'))
    tool_panels_sel([l for l in R if res[l]['selected']], 'R', res, os.path.join(CHARTS, '1209_surface_tools_R_sel.png'))
    # ── ANTs 版（12-04）
    tool_panels(L, 'L', res_a, os.path.join(CHARTS, '1209_surface_tools_L_ants.png'))
    tool_panels(R, 'R', res_a, os.path.join(CHARTS, '1209_surface_tools_R_ants.png'))


if __name__ == '__main__':
    main()
