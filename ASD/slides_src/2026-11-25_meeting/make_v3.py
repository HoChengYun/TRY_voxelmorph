# -*- coding: utf-8 -*-
"""11/25 簡報 Part 1（三種去頭殼方法之比較）的數字與圖 → models\\deck_charts\\1125_v3_*.png、1125_v3_numbers.json

資料（都從 CSV 算，不手打）：
- 30 個結構：models\\v3_<工具>_exp6\\dice_<epoch>.csv（test_dice.py --merge-cortex，test 131 位）、dice_baseline.csv（affine）
- HD95、SDlogJ：surface_<epoch>.csv（test_dice.py --surface）；folding：dice CSV 的 jneg_fg_pct × MNI152 腦內 voxel 數
- 皮質 68 區（aparc+aseg）配準後的 Dice：models\\skullstrip_check\\v3_parcels\\<工具>.csv（ASD\\v3_parcel_residue.py，要模型）
- 殘留、被切掉的皮質：models\\skullstrip_check\\v3_parcels\\<工具>_mask.csv（v3_parcel_residue.py --mask-only，不要模型，三套都有）
  殘留 = 遮罩內、aparc+aseg 補成之「球」（closing 5 mm＋補洞）外之 voxel，每一點歸給最近之有標結構（切太少）
  被切掉 = 有標、但去頭殼後影像為 0 之 voxel（切太多）
- 兩套工具之比較（同一位受試者、同一區）：殘留差（A − B）與 Dice 差（A − B）之 Spearman r，FDR（68 區）
  同一套工具內「殘留 vs Dice」會混到萎縮（腦溝變寬，溝裡的腦脊髓液在球外，被算成殘留），所以投影片用兩套之間的比較
- 腦表面圖：atlas 的 aparc+aseg 沿視線投影（第一個碰到的有標 voxel），依每一區的數值上色；深淺 = 遠近
tigerbx 模型還沒練完：Dice 相關的圖表留「訓練中」；練完、跑完 v3_parcel_residue.py --tools tigerbx 後，再跑一次這支就會畫進去。
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon, false_discovery_control
from scipy import ndimage as ndi

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
J = lambda *p: os.path.join(ROOT, *p)      # noqa: E731
sys.path.insert(0, J('ASD'))
from v3_parcel_residue import dk_name     # noqa: E402
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding='utf-8', errors='replace')

OUT = J('models', 'deck_charts')
PARCELS = J('models', 'skullstrip_check', 'v3_parcels')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'cm'
INK, MUTED, PAPER, RULE, GRAY = '#141A1D', '#5F6A6B', '#FFFFFF', '#D9D9D2', '#9A9A93'
plt.rcParams['figure.facecolor'] = PAPER
plt.rcParams['axes.facecolor'] = PAPER
FG_VOX = 1867705                                   # MNI152 atlas 非背景 voxel 數（同 make_numbers.py）
# 顏色同 11-11 的遮罩對照圖（1111_p1_masks.png）：FreeSurfer 紅、tigerbx 藍、SynthStrip 綠
TOOLS = [('freesurfer', 'FreeSurfer', '#C8372D'), ('synthstrip', 'SynthStrip', '#2E8B3E'), ('tigerbx', 'tigerbx', '#2F6DB5')]
DISP = {t: d for t, d, _ in TOOLS}
COL = {t: c for t, _, c in TOOLS}
PAIRS = [('freesurfer', 'synthstrip'), ('freesurfer', 'tigerbx'), ('synthstrip', 'tigerbx')]
# 投影片用的 DK 分區名稱（英文、分開寫；L／R = 左右半腦）
DK_DISP = {1: 'banks of STS', 2: 'caudal anterior cingulate', 3: 'caudal middle frontal', 5: 'cuneus', 6: 'entorhinal',
           7: 'fusiform', 8: 'inferior parietal', 9: 'inferior temporal', 10: 'isthmus cingulate', 11: 'lateral occipital',
           12: 'lateral orbitofrontal', 13: 'lingual', 14: 'medial orbitofrontal', 15: 'middle temporal',
           16: 'parahippocampal', 17: 'paracentral', 18: 'pars opercularis', 19: 'pars orbitalis', 20: 'pars triangularis',
           21: 'pericalcarine', 22: 'postcentral', 23: 'posterior cingulate', 24: 'precentral', 25: 'precuneus',
           26: 'rostral anterior cingulate', 27: 'rostral middle frontal', 28: 'superior frontal', 29: 'superior parietal',
           30: 'superior temporal', 31: 'supramarginal', 32: 'frontal pole', 33: 'temporal pole', 34: 'transverse temporal',
           35: 'insula'}


# DK 編號（第 5 頁對照圖 make_v3_dk_atlas.py 用同一份）：34 區依英文名稱排序，1～34；左右同一個編號
DK_NUM = {k: i + 1 for i, k in enumerate(sorted(DK_DISP, key=lambda k: DK_DISP[k]))}


def disp(lab):
    return ('L ' if lab < 2000 else 'R ') + DK_DISP[lab % 1000]


def save(fig, name, dpi=200):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=dpi, facecolor=PAPER)
    plt.close(fig)
    print('[OK]', p)


def clean(ax, grid='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=MUTED, labelsize=9)
    if grid:
        ax.grid(axis=grid, color=RULE, lw=0.6)
        ax.set_axisbelow(True)


def read_rows(p):
    return list(csv.DictReader(open(p, encoding='utf-8')))


def cols(rows):
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != 'file'}


def best_epoch(exp):
    rows = read_rows(J('models', exp, 'dice_curve_val.csv'))
    return '%04d' % int(max(rows, key=lambda x: float(x['dice_mean']))['epoch'])


def load_mask(tool):
    p = os.path.join(PARCELS, tool + '_mask.csv')
    if not os.path.exists(p):
        return None
    rows = read_rows(p)
    o = cols(rows)
    o['files'] = [r['file'] for r in rows]
    return o


def load_model(tool):
    """回傳 None（模型還沒有結果）或 30 結構、指標、每區 Dice。"""
    exp = 'v3_%s_exp6' % tool
    pc = os.path.join(PARCELS, tool + '.csv')
    if not (os.path.isdir(J('models', exp)) and os.path.exists(pc)):
        return None
    ep = best_epoch(exp)
    d = {r['file']: r for r in read_rows(J('models', exp, 'dice_%s.csv' % ep))}
    b = {r['file']: r for r in read_rows(J('models', exp, 'dice_baseline.csv'))}
    sp = J('models', exp, 'surface_%s.csv' % ep)
    s = {r['file']: r for r in read_rows(sp)} if os.path.exists(sp) else None
    pr = read_rows(pc)
    files = [r['file'] for r in pr]
    assert sorted(files) == sorted(d) == sorted(b), tool
    o = cols(pr)
    o.update({'epoch': int(ep), 'files': files,
              'dice': np.array([float(d[f]['dice_mean']) for f in files]),
              'aff': np.array([float(b[f]['dice_mean']) for f in files]),
              'fold': np.array([float(d[f]['jneg_fg_pct']) for f in files]) / 100 * FG_VOX,
              'hd95': np.array([float(s[f]['hd95_mean']) for f in files]) if s else None,
              'sdlogj': np.array([float(s[f]['sdlogj']) for f in files]) if s else None})
    # 自己重算的 30 結構要跟 test_dice.py 的 CSV 一致（不同 GPU 每位最多差約 1e-4）
    assert np.abs(o['dice30'] - o['dice']).max() < 5e-4, tool
    return o


def pair(x, y, better='high'):
    n = int(np.sum(x > y) if better == 'high' else np.sum(x < y))
    return {'n': n, 'p': float(wilcoxon(x, y).pvalue), 'diff': float(np.mean(x - y))}


def fdr(ps):
    ps = np.asarray(ps, float)
    q = np.full(len(ps), np.nan)
    ok = ~np.isnan(ps)
    q[ok] = false_discovery_control(ps[ok])
    return q


# ── 腦表面圖：atlas 的 aparc+aseg 沿視線投影 ─────────────────────────────────
# 陣列方向 RAS（第 0 軸越大越右、第 1 軸越大越前、第 2 軸越大越上；同 skullstrip_volume.py）
VIEW_NAME = {'L': '左側', 'R': '右側', 'S': '上方', 'I': '下方'}


def project(seg, view):
    """回傳（標籤影像, 深度影像）；左右側：前方朝外（左側圖前方在左）；上下方：前方朝上。"""
    if view == 'L':
        a = seg
    elif view == 'R':
        a = seg[::-1]
    elif view == 'S':
        a = np.moveaxis(seg[:, :, ::-1], 2, 0)
    else:
        a = np.moveaxis(seg, 2, 0)
    hit = a > 0
    first = hit.argmax(0)
    lab = np.take_along_axis(a, first[None], 0)[0]
    lab[~hit.any(0)] = 0
    if view == 'L':
        lab, dep = lab.T[::-1, ::-1], first.T[::-1, ::-1]
    elif view == 'R':
        lab, dep = lab.T[::-1, :], first.T[::-1, :]
    elif view == 'S':
        lab, dep = lab.T[::-1, :], first.T[::-1, :]
    else:
        lab, dep = lab.T[::-1, ::-1], first.T[::-1, ::-1]
    ys, xs = np.nonzero(lab)
    sl = (slice(max(ys.min() - 3, 0), ys.max() + 4), slice(max(xs.min() - 3, 0), xs.max() + 4))
    return lab[sl], dep[sl].astype(float)


def render(ax, lab, dep, values, cmap, norm, sig=(), sig2=()):
    """values：{標籤: 數值}；皮質沒有數值的淡灰、非皮質（小腦、腦幹）更淡；sig 的區加實線外框、sig2 加虛線外框。"""
    rgb = np.ones(lab.shape + (3,))
    m = lab > 0
    d = dep[m]
    shade = np.ones(lab.shape)
    shade[m] = 0.62 + 0.38 * (1 - (d - d.min()) / max(np.ptp(d), 1))
    for v in np.unique(lab[m]):
        val = values.get(int(v), None)
        if 1000 < v < 3000 and val is not None and not np.isnan(val):
            c = np.array(cmap(norm(val))[:3])
        elif 1000 < v < 3000:
            c = np.array([0.80, 0.80, 0.78])
        else:
            c = np.array([0.90, 0.90, 0.88])
        rgb[lab == v] = c
    rgb[m] *= shade[m, None]
    ax.imshow(rgb, interpolation='nearest')
    for v in sig:
        sel = (lab == v).astype(float)
        if sel.any():
            ax.contour(sel, levels=[0.5], colors=INK, linewidths=0.9)
    for v in sig2:
        sel = (lab == v).astype(float)
        if sel.any():
            ax.contour(sel, levels=[0.5], colors=INK, linewidths=0.9, linestyles=[(0, (2.5, 1.5))])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def maps(seg, rows, views, name, cmap, norm, cbar_label, ticks=None, row_h=1.85, width=11.6):
    """rows：[(列標題, 顏色, {標籤: 數值} 或 None, 實線外框的標籤[, 虛線外框的標籤])]；None = 還沒有結果，整列留「訓練中」。"""
    projs = [project(seg, v) for v in views]
    widths = [p[0].shape[1] for p in projs]
    fig = plt.figure(figsize=(width, row_h * len(rows) + 0.55))
    gs = fig.add_gridspec(len(rows), len(views) + 2, width_ratios=[0.62 * max(widths)] + widths + [0.05 * max(widths)],
                          left=0.005, right=0.93, top=1 - 0.4 / (row_h * len(rows) + 0.55), bottom=0.03,
                          wspace=0.05, hspace=0.1)
    for j, v in enumerate(views):
        pos = gs[0, j + 1].get_position(fig)
        fig.text(pos.x0 + pos.width / 2, pos.y1 + 0.01, VIEW_NAME[v], ha='center', va='bottom', fontsize=11, color=MUTED)
    for i, row in enumerate(rows):
        title, col, vals, sig = row[:4]
        sig2 = row[4] if len(row) > 4 else ()
        axl = fig.add_subplot(gs[i, 0])
        axl.axis('off')
        axl.text(0.97, 0.5, title, ha='right', va='center', fontsize=12, fontweight='bold', color=col,
                 transform=axl.transAxes, linespacing=1.3)
        if vals is None:
            ax = fig.add_subplot(gs[i, 1:len(views) + 1])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(RULE)
                s.set_linestyle((0, (4, 3)))
            ax.text(0.5, 0.5, '訓練中（完成後補上）', ha='center', va='center', fontsize=13, color=GRAY, transform=ax.transAxes)
            continue
        for j, (lab, dep) in enumerate(projs):
            render(fig.add_subplot(gs[i, j + 1]), lab, dep, vals, cmap, norm, sig, sig2)
    cax = fig.add_subplot(gs[:, -1])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=ticks)
    cb.set_label(cbar_label, color=MUTED, fontsize=10)
    cb.ax.tick_params(colors=MUTED, labelsize=9)
    cb.outline.set_edgecolor(RULE)
    save(fig, name)


def box_group(ax, x0, vals, col, label_y, fmt='%.4f'):
    """一組箱形圖＋散點；回傳中位數。"""
    rng = np.random.default_rng(0)
    xs = x0 + rng.uniform(-0.18, 0.18, len(vals))
    ax.scatter(xs, vals, s=6, color=col, alpha=0.3, lw=0, zorder=2)
    bp = ax.boxplot([vals], positions=[x0], widths=0.5, showfliers=False, patch_artist=True, zorder=3)
    for p in bp['boxes']:
        p.set(facecolor='none', edgecolor=col, linewidth=1.4)
    for k in ('whiskers', 'caps'):
        for p in bp[k]:
            p.set(color=col, linewidth=1.1)
    for p in bp['medians']:
        p.set(color=INK, linewidth=1.6)
    if label_y is not None:
        ax.text(x0, label_y, fmt % np.mean(vals), ha='center', va='bottom', fontsize=9, color=INK)


def placeholder(ax, x0, x1, y0, y1, text='訓練中'):
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=RULE, ls=(0, (4, 3)), lw=1))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha='center', va='center', fontsize=11, color=GRAY)


def nonan(x):
    """JSON 不能有 NaN（算不出相關的區，例如兩套殘留都一樣）→ 換成 null。"""
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: nonan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [nonan(v) for v in x]
    return x


def main():
    seg = np.load(J('IXI', 'atlas_mni152_09c_v3_seg_aparc+aseg.npz'))['seg'].astype(np.int32)
    dk = [int(x) for x in np.unique(seg) if 1000 < x < 3000 and x % 1000]
    MK = {t: load_mask(t) for t, _, _ in TOOLS}
    MD = {t: load_model(t) for t, _, _ in TOOLS}
    files = next(MK[t]['files'] for t in MK if MK[t] is not None)
    for t in TOOLS:
        t = t[0]
        for o in (MK[t], MD[t]):
            if o is not None:
                assert o['files'] == files, '各工具的受試者順序要一樣（%s）' % t
        if MK[t] is not None and MD[t] is not None:          # 兩次算的殘留要一樣（同一個 residue()）
            assert np.array_equal(MK[t]['res_total'], MD[t]['res_total']), t
    n = len(files)
    print('殘留／切除有結果：', [t for t in MK if MK[t] is not None], '；模型有結果：', [t for t in MD if MD[t] is not None])

    out = {'n': n, 'mask': {}, 'model': {}, 'mask_pairs': {}, 'model_pairs': {}, 'cross': {}}
    # ── 去頭殼本身：殘留（切太少）、被切掉（切太多） ──
    for t, dn, _ in TOOLS:
        o = MK[t]
        if o is None:
            out['mask'][t] = None
            continue
        rt, ct = o['res_total'] / 1000, o['cut_total'] / 1000
        top_r = sorted(((o['r_%d' % l].mean() / 1000, l) for l in dk), reverse=True)[:6]
        top_c = sorted(((o['c_%d' % l].mean() / 1000, l) for l in dk), reverse=True)[:6]
        top_r = [(v, l) for v, l in top_r]
        top_c = [(v, l) for v, l in top_c]
        out['mask'][t] = {'res_med': float(np.median(rt)), 'res_q1': float(np.percentile(rt, 25)), 'res_q3': float(np.percentile(rt, 75)),
                          'cut_med': float(np.median(ct)), 'cut_q1': float(np.percentile(ct, 25)), 'cut_q3': float(np.percentile(ct, 75)),
                          'cut_mean': float(ct.mean()), 'cut_any': int(np.sum(ct > 0)),
                          'res_ctx_share': float(np.median(sum(o['r_%d' % l] for l in dk) / o['res_total'])),
                          'top_res': [[disp(l), v] for v, l in top_r], 'top_cut': [[disp(l), v] for v, l in top_c]}
        m = out['mask'][t]
        print('%-10s 殘留中位數 %.0f cm³（%.0f～%.0f），皮質旁占 %.0f%%；被切掉中位數 %.2f cm³（平均 %.2f，%d/%d 位 > 0）'
              % (t, m['res_med'], m['res_q1'], m['res_q3'], 100 * m['res_ctx_share'], m['cut_med'], m['cut_mean'], m['cut_any'], n))
        print('    殘留最多：', ', '.join('%s %.1f' % (a, b) for a, b in m['top_res']))
        print('    切掉最多：', ', '.join('%s %.2f' % (a, b) for a, b in m['top_cut']))
    for a, b in PAIRS:
        if MK[a] is None or MK[b] is None:
            continue
        out['mask_pairs'][a + '_' + b] = {'res': pair(MK[a]['res_total'], MK[b]['res_total']),
                                          'cut': pair(MK[a]['cut_total'], MK[b]['cut_total'])}
        print('去頭殼 %s vs %s：' % (a, b), out['mask_pairs'][a + '_' + b])

    # ── 配準：30 個結構 ──
    for t, dn, _ in TOOLS:
        o = MD[t]
        if o is None:
            out['model'][t] = None
            continue
        out['model'][t] = {'epoch': o['epoch'], 'dice': float(o['dice'].mean()), 'aff': float(o['aff'].mean()),
                           'hd95': float(o['hd95'].mean()) if o['hd95'] is not None else None,
                           'sdlogj': float(o['sdlogj'].mean()) if o['sdlogj'] is not None else None,
                           'fold_vox': float(o['fold'].mean()),
                           'dk_dice': float(np.mean([np.nanmean(o['d_%d' % l]) for l in dk])),
                           'dk_aff': float(np.mean([np.nanmean(o['a_%d' % l]) for l in dk]))}
        print('%-10s epoch %d Dice %.4f（affine %.4f）HD95 %s SDlogJ %s folding %.1f；68 區 Dice %.4f（affine %.4f）'
              % ((t,) + tuple(out['model'][t][k] for k in ('epoch', 'dice', 'aff', 'hd95', 'sdlogj', 'fold_vox', 'dk_dice', 'dk_aff'))))
    for a, b in PAIRS:
        if MD[a] is None or MD[b] is None:
            continue
        k = a + '_' + b
        out['model_pairs'][k] = {'dice': pair(MD[a]['dice'], MD[b]['dice']), 'aff': pair(MD[a]['aff'], MD[b]['aff'])}
        if MD[a]['hd95'] is not None and MD[b]['hd95'] is not None:
            out['model_pairs'][k]['hd95'] = pair(MD[a]['hd95'], MD[b]['hd95'], 'low')
        # 11-25：皮質 68 區（每位受試者 68 區之平均 Dice）也做兩兩比較（tigerbx 練完後發現皮質較高）
        dk_a = np.nanmean(np.stack([MD[a]['d_%d' % l] for l in dk]), axis=0)
        dk_b = np.nanmean(np.stack([MD[b]['d_%d' % l] for l in dk]), axis=0)
        out['model_pairs'][k]['dk'] = pair(dk_a, dk_b)
        print('配準 %s vs %s：' % (a, b), out['model_pairs'][k])
        # ── 兩套之間（同一位受試者、同一區）：殘留差 vs Dice 差 ──
        res = []
        for l in dk:
            dr = (MD[a]['r_%d' % l] - MD[b]['r_%d' % l]) / 1000
            dd = MD[a]['d_%d' % l] - MD[b]['d_%d' % l]
            r, p = spearmanr(dr, dd) if np.ptp(dr) > 0 else (np.nan, np.nan)
            res.append({'lab': l, 'name': dk_name(l), 'disp': disp(l), 'r': float(r), 'p': float(p),
                        'res_a': float(MD[a]['r_%d' % l].mean() / 1000), 'res_b': float(MD[b]['r_%d' % l].mean() / 1000),
                        'dice_a': float(np.nanmean(MD[a]['d_%d' % l])), 'dice_b': float(np.nanmean(MD[b]['d_%d' % l])),
                        'n_a_higher': int(np.sum(MD[a]['d_%d' % l] > MD[b]['d_%d' % l])),
                        'p_dice': float(wilcoxon(MD[a]['d_%d' % l], MD[b]['d_%d' % l]).pvalue)})
        for e, q in zip(res, fdr([e['p'] for e in res])):
            e['q'] = float(q)
        for e, q in zip(res, fdr([e['p_dice'] for e in res])):
            e['q_dice'] = float(q)
        out['cross'][k] = res
        neg = sorted([e for e in res if e['q'] < 0.05 and e['r'] < 0], key=lambda e: e['r'])
        pos = [e for e in res if e['q'] < 0.05 and e['r'] > 0]
        print('  同一位受試者：殘留差 vs Dice 差，q < 0.05 負相關 %d 區、正相關 %d 區' % (len(neg), len(pos)))
        for e in neg:
            print('    %-28s r %+.3f q %.2g  殘留 %.1f vs %.1f cm³  Dice %.3f vs %.3f（%s 較高 %d/%d）'
                  % (e['name'], e['r'], e['q'], e['res_a'], e['res_b'], e['dice_a'], e['dice_b'], a, e['n_a_higher'], n))
        print('    正相關：', [(e['name'], round(e['r'], 2)) for e in pos])
    json.dump(nonan(out), open(os.path.join(OUT, '1125_v3_numbers.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, allow_nan=False)
    print('[OK]', os.path.join(OUT, '1125_v3_numbers.json'))

    # ── 圖：去頭殼本身（每位受試者的殘留、被切掉的體積） ──
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, key, ylab in ((axs[0], 'res_total', '殘留體積（cm³）'), (axs[1], 'cut_total', '被切掉之有標體積（cm³）')):
        clean(ax)
        allv = []
        for i, (t, dn, col) in enumerate(TOOLS):
            if MK[t] is None:
                continue
            v = MK[t][key] / 1000
            allv.append(v)
            box_group(ax, i, v, col, None)
            ax.text(i, 1.02, '中位數 %.1f' % np.median(v) if key == 'cut_total' else '中位數 %.0f' % np.median(v),
                    ha='center', va='bottom', fontsize=9, color=INK, transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(TOOLS)))
        ax.set_xticklabels([d for _, d, _ in TOOLS], fontsize=11)
        for lbl, (_, _, col) in zip(ax.get_xticklabels(), TOOLS):
            lbl.set_color(col)
            lbl.set_fontweight('bold')
        ax.set_ylabel(ylab, color=MUTED, fontsize=10)
        ax.set_xlim(-0.6, len(TOOLS) - 0.4)
        if key == 'cut_total':
            ax.set_yscale('symlog', linthresh=0.1)
            ax.set_ylim(-0.02, max(v.max() for v in allv) * 1.5)
            ax.set_yticks([0, 0.1, 1, 10])                     # 直接寫數字（10⁻¹ 的負號在這個字型會缺字）
            ax.set_yticklabels(['0', '0.1', '1', '10'])
            ax.minorticks_off()
    axs[0].set_title('切太少：殘留', fontsize=12, color=INK, loc='left', pad=18)
    axs[1].set_title('切太多：被切掉之腦（FreeSurfer 標籤內）', fontsize=12, color=INK, loc='left', pad=18)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.12, wspace=0.28)
    save(fig, '1125_v3_mask_box.png')

    # ── 圖：殘留與被切掉的分區（腦表面） ──
    rmax = max(max(MK[t]['r_%d' % l].mean() / 1000 for l in dk) for t in MK if MK[t] is not None)
    maps(seg, [(DISP[t], COL[t], None if MK[t] is None else {l: MK[t]['r_%d' % l].mean() / 1000 for l in dk}, ())
               for t, _, _ in TOOLS],
         ['L', 'R', 'S', 'I'], '1125_v3_map_res.png', plt.cm.YlOrRd, Normalize(0, rmax), '殘留（cm³，131 位平均）')
    cmax = max(max(MK[t]['c_%d' % l].mean() / 1000 for l in dk) for t in MK if MK[t] is not None)
    maps(seg, [(DISP[t], COL[t], None if MK[t] is None else {l: MK[t]['c_%d' % l].mean() / 1000 for l in dk}, ())
               for t, _, _ in TOOLS],
         ['L', 'R', 'S', 'I'], '1125_v3_map_cut.png', plt.cm.PuBu, Normalize(0, max(cmax, 1e-3)), '被切掉（cm³，131 位平均）')

    # ── 圖：配準，30 個結構（每位受試者），affine 與配準後；tigerbx 留位置 ──
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    clean(ax)
    for i, (t, dn, col) in enumerate(TOOLS):
        x0 = i * 3.0
        if MD[t] is None:
            placeholder(ax, x0 - 0.55, x0 + 1.55, 0.62, 0.88)
            continue
        box_group(ax, x0, MD[t]['aff'], GRAY, 0.905)
        box_group(ax, x0 + 1, MD[t]['dice'], col, 0.905)
    ax.set_xticks([i * 3.0 + j for i in range(len(TOOLS)) for j in (0, 1)])
    ax.set_xticklabels(['Affine', '配準後'] * len(TOOLS), fontsize=9, color=MUTED)
    for i, (_, dn, col) in enumerate(TOOLS):
        ax.text(i * 3.0 + 0.5, -0.13, dn, ha='center', va='top', fontsize=12, fontweight='bold', color=col,
                transform=ax.get_xaxis_transform())
    ax.set_ylim(0.6, 0.93)
    ax.set_xlim(-0.8, (len(TOOLS) - 1) * 3.0 + 1.8)
    ax.set_ylabel('Dice（30 個結構平均）', color=MUTED, fontsize=10)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.2)
    save(fig, '1125_v3_dice_box.png')

    # ── 圖：兩套之間（同一位受試者、同一區）的 r，畫在腦表面；外框 = q < 0.05 ──
    lim = 0.5
    rows = []
    for a, b in PAIRS:
        k = a + '_' + b
        if k in out['cross']:
            res = out['cross'][k]
            rows.append(('%s\nvs %s' % (DISP[a], DISP[b]), INK, {e['lab']: e['r'] for e in res},
                         [e['lab'] for e in res if e['q'] < 0.05]))
    if MD['tigerbx'] is None:                # tigerbx 還沒練完：兩兩比較合成一列「訓練中」
        rows.append(('含 tigerbx\n之兩兩比較', GRAY, None, ()))
    maps(seg, rows, ['L', 'R', 'S', 'I'], '1125_v3_map_cross.png', plt.cm.RdBu, TwoSlopeNorm(0, -lim, lim),
         'Spearman r（殘留差 vs Dice 差）', ticks=[-0.5, -0.25, 0, 0.25, 0.5])

    # ── 圖：例子（最強的一區）：依「哪一套在該區旁殘留較多」把受試者分三組，直接比兩套的 Dice ──
    if 'freesurfer_synthstrip' in out['cross']:
        a, b = 'freesurfer', 'synthstrip'
        ex = min(out['cross'][a + '_' + b], key=lambda e: e['r'])
        l = ex['lab']
        dr = (MD[a]['r_%d' % l] - MD[b]['r_%d' % l]) / 1000
        t1, t2 = np.percentile(dr, [100 / 3, 200 / 3])
        # 依殘留差（a − b，該區旁，cm³）三等分，由小到大
        groups = [('殘留差 < %.1f' % t1, dr < t1),
                  ('%.1f ≤ 殘留差 < %.1f' % (t1, t2), (dr >= t1) & (dr < t2)),
                  ('殘留差 ≥ %.1f' % t2, dr >= t2)]
        fig, ax = plt.subplots(figsize=(6.0, 3.9))
        clean(ax)
        ex_out = []
        for g, (gl, sel) in enumerate(groups):
            va, vb = MD[a]['d_%d' % l][sel], MD[b]['d_%d' % l][sel]
            box_group(ax, g * 3.0, va, COL[a], None)
            box_group(ax, g * 3.0 + 1, vb, COL[b], None)
            na = int(np.sum(va > vb))
            ax.text(g * 3.0 + 0.5, 1.01, '%s 較高 %d/%d 位' % (DISP[a], na, sel.sum()), ha='center', va='bottom',
                    fontsize=9.5, color=INK, transform=ax.get_xaxis_transform())
            ax.text(g * 3.0 + 0.5, -0.1, gl, ha='center', va='top', fontsize=9, color=MUTED, transform=ax.get_xaxis_transform(),
                    linespacing=1.3)
            ex_out.append({'label': gl.replace('\n', ''), 'n': int(sel.sum()), 'n_a_higher': na,
                           'dice_a': float(va.mean()), 'dice_b': float(vb.mean())})
        ax.set_xticks([g * 3.0 + j for g in range(3) for j in (0, 1)])
        ax.set_xticklabels([DISP[a], DISP[b]] * 3, fontsize=8.5)
        for i2, lbl in enumerate(ax.get_xticklabels()):
            lbl.set_color(COL[a] if i2 % 2 == 0 else COL[b])
        ax.tick_params(axis='x', pad=2)
        ax.set_ylabel('Dice（%s）' % ex['disp'], color=MUTED, fontsize=10)
        ax.set_xlim(-0.8, 7.8)
        fig.subplots_adjust(left=0.13, right=0.98, top=0.9, bottom=0.2)     # 殘留差的定義寫在投影片註腳
        save(fig, '1125_v3_cross_example.png')
        out['cross_example'] = {'pair': a + '_' + b, 'lab': l, 'name': ex['name'], 'disp': ex['disp'], 'r': ex['r'], 'q': ex['q'],
                                't1': float(t1), 't2': float(t2), 'groups': ex_out}
        json.dump(nonan(out), open(os.path.join(OUT, '1125_v3_numbers.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, allow_nan=False)
        print('例子：', out['cross_example'])

    # ── 第 6 頁（11-22 使用者：相關係數圖看不懂 → 改畫殘留差本身）：每一區旁之殘留差（a − b，131 位平均），
    #    實線框 = 殘留差越大、a 之 Dice 越常低於 b（q < 0.05）；虛線框 = 相反 ──
    # ── 第 7 頁（使用者：「變成很多個小區來看各自切割工具的 dice」）：上面實線框的每一區一張小圖，
    #    依該區旁之殘留差分三組，直接畫兩套之 Dice（平均 ± 95% CI），不畫 Dice 差 ──
    if 'freesurfer_synthstrip' in out['cross']:
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.lines import Line2D
        a, b = 'freesurfer', 'synthstrip'
        res = out['cross'][a + '_' + b]
        diff = {l: float((MD[a]['r_%d' % l] - MD[b]['r_%d' % l]).mean() / 1000) for l in dk}
        sig_neg = [e['lab'] for e in res if e['q'] < 0.05 and e['r'] < 0]       # NaN 的比較一律為 False，不會被選到
        sig_pos = [e['lab'] for e in res if e['q'] < 0.05 and e['r'] > 0]
        lim = max(abs(v) for v in diff.values())
        cmap_d = LinearSegmentedColormap.from_list('fs_ss', [COL[b], '#FFFFFF', COL[a]])
        rows = [('%s\nvs %s' % (DISP[a], DISP[b]), INK, diff, sig_neg, sig_pos)]
        if MD['tigerbx'] is None:
            rows.append(('含 tigerbx\n之兩兩比較', GRAY, None, ()))
        maps(seg, rows, ['L', 'R', 'S', 'I'], '1125_v3_map_diff.png', cmap_d, TwoSlopeNorm(0, -lim, lim),
             '殘留差（%s − %s，cm³）' % (DISP[a], DISP[b]))
        out['diff'] = {'lim': lim, 'n_neg': len(sig_neg), 'n_pos': len(sig_pos),
                       'n_neg_red': int(sum(1 for l in sig_neg if diff[l] > 0))}
        print('殘留差圖：實線框 %d 區（其中 %d 區 %s 殘留較多）、虛線框 %d 區' % (len(sig_neg), out['diff']['n_neg_red'], a, len(sig_pos)))

        sel_p = sorted([e for e in res if e['q'] < 0.05 and e['r'] < 0], key=lambda e: e['r'])
        ncol = 4
        nrow = int(np.ceil(len(sel_p) / ncol))
        H = 2.35 * nrow + 0.8
        fig, axs = plt.subplots(nrow, ncol, figsize=(12.0, H), squeeze=False)
        small = []
        for k, e in enumerate(sel_p):
            ax = axs[k // ncol][k % ncol]
            clean(ax)
            l = e['lab']
            dr = (MD[a]['r_%d' % l] - MD[b]['r_%d' % l]) / 1000
            t1, t2 = np.percentile(dr, [100 / 3, 200 / 3])
            groups = [dr < t1, (dr >= t1) & (dr < t2), dr >= t2]
            # 不畫 95% CI：那是組間（不同的人）的變異；這裡的證據是同一個人兩套之比較（上方的人數），CI 重疊會被誤讀成沒差
            for t, mk in ((a, 'o'), (b, 's')):
                ax.plot([0, 1, 2], [MD[t]['d_%d' % l][g].mean() for g in groups], color=COL[t], marker=mk, ms=5, lw=1.8)
            nh = [int(np.sum(MD[a]['d_%d' % l][g] > MD[b]['d_%d' % l][g])) for g in groups]
            ng = [int(g.sum()) for g in groups]
            ax.set_title(e['disp'], fontsize=13.5, color=INK, pad=19, fontweight='bold')
            ax.text(0.5, 1.02, '%s 較高 %s 位' % (DISP[a], '／'.join(map(str, nh))), transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=11.5, color=MUTED)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(['小', '中', '大'], fontsize=12)
            ax.set_xlim(-0.35, 2.35)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            ax.tick_params(axis='y', labelsize=11)
            small.append({'lab': l, 'disp': e['disp'], 'r': e['r'], 'q': e['q'], 'n': ng, 'n_a_higher': nh,
                          'dice_a': [float(MD[a]['d_%d' % l][g].mean()) for g in groups],
                          'dice_b': [float(MD[b]['d_%d' % l][g].mean()) for g in groups]})
        for k in range(len(sel_p), nrow * ncol):
            axs[k // ncol][k % ncol].axis('off')
        fig.legend([Line2D([0], [0], color=COL[a], marker='o', lw=1.6), Line2D([0], [0], color=COL[b], marker='s', lw=1.6)],
                   [DISP[a], DISP[b]], loc='upper right', ncol=2, frameon=False, fontsize=13)
        fig.text(0.01, 1 - 0.12 / H, '縱軸：配準後 Dice（各組平均）；橫軸：該區旁之殘留差由小到大（131 位分三組）',
                 ha='left', va='top', fontsize=12.5, color=MUTED)
        fig.subplots_adjust(left=0.055, right=0.99, top=1 - 1.05 / H, bottom=0.05, hspace=1.0, wspace=0.32)
        save(fig, '1125_v3_cross_small.png')
        out['cross_small'] = small
        out['cross_small_summary'] = {
            'n_parcels': len(small),
            'n_top_minority': int(sum(1 for s in small if s['n_a_higher'][2] < s['n'][2] / 2)),   # 殘留差最大的一組，a 較高者不到一半
            'n_monotone': int(sum(1 for s in small if s['n_a_higher'][0] > s['n_a_higher'][2]))}  # a 較高的人數從小到大組減少
        print('小圖：', out['cross_small_summary'])

        # ── 第 7、8 頁（使用者 11-23：「每一點改成一個人，一張圖看一個小區」）：每位受試者兩點（兩種工具），灰線連接同一人；
        #    往右下斜（殘留較多的那一點 Dice 較低）= 深灰。數線條方向會受工具本身之高低影響（例：L entorhinal FreeSurfer 本來就較高）。
        #    上面的三組折線圖（1125_v3_cross_small.png）改當備用
        from matplotlib.collections import LineCollection

        def pair_panel(ax, l, big=False):
            xa, ya = MD[a]['r_%d' % l] / 1000, MD[a]['d_%d' % l]
            xb, yb = MD[b]['r_%d' % l] / 1000, MD[b]['d_%d' % l]
            down = (xa - xb) * (ya - yb) < 0
            for sel, col, lw, z in ((~down, '#D9D9D3', 0.7, 1), (down, '#6E6E68', 0.9 if big else 0.7, 2)):
                segs = [[(xb[i], yb[i]), (xa[i], ya[i])] for i in np.where(sel)[0]]
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, zorder=z))
            ax.scatter(xb, yb, s=18 if big else 8, color=COL[b], zorder=3, lw=0)
            ax.scatter(xa, ya, s=18 if big else 8, color=COL[a], zorder=3, lw=0)
            ax.autoscale()
            clean(ax, grid='both')
            return int(down.sum()), int(np.sum(xa > xb))

        pair_hd = [Line2D([0], [0], color=COL[a], marker='o', lw=0), Line2D([0], [0], color=COL[b], marker='o', lw=0),
                   Line2D([0], [0], color='#6E6E68', lw=1.8), Line2D([0], [0], color='#D9D9D3', lw=1.8)]
        pair_lb = [DISP[a], DISP[b], '殘留多者 Dice 低', '殘留多者 Dice 高']
        ex0 = sel_p[0]
        fig, ax = plt.subplots(figsize=(7.4, 5.4))
        nd0, nm0 = pair_panel(ax, ex0['lab'], big=True)
        ax.set_xlabel('該區旁之殘留（cm³）', color=MUTED, fontsize=12)
        ax.set_ylabel('配準後 Dice（%s）' % ex0['disp'], color=MUTED, fontsize=12)
        ax.tick_params(labelsize=11)
        fig.legend(pair_hd, pair_lb, loc='upper center', ncol=4, frameon=False, fontsize=11, handletextpad=0.4, columnspacing=1.2)
        fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.12)
        save(fig, '1125_v3_pair_big.png')

        H2 = 2.35 * nrow + 0.8
        fig, axs = plt.subplots(nrow, ncol, figsize=(12.0, H2), squeeze=False)
        lines = []
        for k, e in enumerate(sel_p):
            ax = axs[k // ncol][k % ncol]
            nd, nm = pair_panel(ax, e['lab'])
            ax.set_title('%s (%d)' % (e['disp'], DK_NUM[e['lab'] % 1000]), fontsize=13.5, color=INK, pad=19, fontweight='bold')
            ax.text(0.5, 1.02, '殘留多者 Dice 低：%d/%d 位' % (nd, n), transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=11.5, color=MUTED)
            ax.tick_params(labelsize=10)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            lines.append({'lab': e['lab'], 'disp': e['disp'], 'n_down': nd, 'n_a_more': nm, 'n': n})
        for k in range(len(sel_p), nrow * ncol):
            axs[k // ncol][k % ncol].axis('off')
        fig.legend(pair_hd, pair_lb, loc='upper left', bbox_to_anchor=(0.04, 1.0), ncol=4, frameon=False,
                   fontsize=12, handletextpad=0.4, columnspacing=1.2)
        fig.text(0.99, 1 - 0.14 / H2, '橫軸：該區旁之殘留（cm³）；縱軸：配準後 Dice',
                 ha='right', va='top', fontsize=12, color=MUTED)
        fig.subplots_adjust(left=0.055, right=0.99, top=1 - 1.05 / H2, bottom=0.05, hspace=1.0, wspace=0.32)
        save(fig, '1125_v3_pair_grid.png')
        nds = [x['n_down'] for x in lines]
        out['pair_lines'] = lines
        out['pair_lines_summary'] = {'n_parcels': len(lines), 'n_over_half': int(sum(1 for v in nds if v > n / 2)),
                                     'n_over_two_thirds': int(sum(1 for v in nds if v >= 2 * n / 3)),
                                     'big': {'disp': ex0['disp'], 'n_down': nd0, 'n_a_more': nm0}}
        print('連線圖：', out['pair_lines_summary'], [(x['disp'], x['n_down']) for x in lines])

        # ── 啞鈴圖（使用者 11-23：「這個圖有點亂，有沒有可以量化裡面資訊的方法」，先試畫）：
        #    同上 12 區，每位受試者分成「殘留較多之方法」「殘留較少之方法」，各取該區配準後 Dice 平均（直接比 Dice，不畫 Dice 差）；
        #    右邊：殘留較多之方法 Dice 較低之人數、符號檢定（兩套一樣好時，誰較低像丟硬幣）之 p；兩套殘留一樣的人不算
        from scipy.stats import binomtest
        dumb = []
        for e in sel_p:
            l = e['lab']
            ra, rb = MD[a]['r_%d' % l], MD[b]['r_%d' % l]
            da, db = MD[a]['d_%d' % l], MD[b]['d_%d' % l]
            keep = ra != rb
            more = np.where(ra > rb, da, db)[keep]
            less = np.where(ra > rb, db, da)[keep]
            nd = int(np.sum(more < less))
            dumb.append({'lab': l, 'disp': e['disp'], 'more': float(more.mean()), 'less': float(less.mean()),
                         'n_down': nd, 'n': int(keep.sum()), 'p_sign': float(binomtest(nd, int(keep.sum())).pvalue)})
        dumb.sort(key=lambda d: -d['n_down'])
        fig, ax = plt.subplots(figsize=(8.4, 5.4))
        ys = np.arange(len(dumb))[::-1]
        for d, y in zip(dumb, ys):
            ax.plot([d['less'], d['more']], [y, y], color='#9A9A93', lw=2.2, zorder=1, solid_capstyle='round')
            ax.scatter(d['less'], y, s=70, facecolor='w', edgecolor=INK, lw=1.4, zorder=3)
            ax.scatter(d['more'], y, s=70, color=INK, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([d['disp'] for d in dumb], fontsize=11.5, color=INK)
        ax.set_xlabel('配準後 Dice（131 位平均）', color=MUTED, fontsize=11.5)
        clean(ax, grid='x')
        ax.tick_params(axis='x', labelsize=10.5)
        ax.set_ylim(-0.7, len(dumb) - 0.3)
        from matplotlib.transforms import blended_transform_factory
        tr = blended_transform_factory(ax.transAxes, ax.transData)       # 橫向用圖框比例、縱向用列，文字放在圖框外面
        ax.text(1.04, len(dumb) - 0.3, '殘留較多者\nDice 較低', fontsize=10.5, color=MUTED, va='bottom', transform=tr)
        ax.text(1.36, len(dumb) - 0.3, '符號檢定', fontsize=10.5, color=MUTED, va='bottom', transform=tr)
        for d, y in zip(dumb, ys):
            ptxt = 'p < 0.001' if d['p_sign'] < 0.001 else 'p = %.3f' % d['p_sign'] if d['p_sign'] < 0.1 else 'p = %.2f' % d['p_sign']
            ax.text(1.04, y, '%d/%d 位' % (d['n_down'], d['n']), fontsize=10.5, color=INK, va='center', transform=tr)
            ax.text(1.36, y, ptxt, fontsize=10.5, color=INK, va='center', transform=tr)
        ax.legend([Line2D([0], [0], color=INK, marker='o', lw=0, ms=8),
                   Line2D([0], [0], color=INK, marker='o', lw=0, ms=8, mfc='w', mew=1.4)],
                  ['殘留較多之方法', '殘留較少之方法'], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2,
                  frameon=False, fontsize=11)
        fig.subplots_adjust(left=0.27, right=0.72, top=0.88, bottom=0.11)
        save(fig, '1125_v3_dumbbell.png')
        out['dumbbell'] = dumb
        print('啞鈴圖：', [(d['disp'], round(d['more'], 3), round(d['less'], 3), d['n_down'], '%.1e' % d['p_sign']) for d in dumb])

        # ── 表面分區（使用者 11-23：「從裡面挑靠近表面的區域然後拿出來分析，我不希望是為了湊殘留差越大、Dice 差越大這個結果」）：
        #    挑區只看 MNI152 atlas，不看任何受試者、不看 Dice：從外側看（同腦表面圖的投影 project 'L'／'R'），
        #    同名左右兩區「看得到的面積」平均 ≥ 300 voxel 就選（左右一起選），共 16 種；次大的 fusiform 約 94，界線明確。
        #    （第一版用腦外 3 mm 殼層的分配比例 ≥ 1%，選到 13 種；pars opercularis／triangularis／orbitalis 剛好差一點
        #    （0.42～0.97%），使用者 11-23 要加進來 → 改成這條規則，剛好是那 13 種加 3 個 pars。）
        #    選到的每一區都畫（不管結果），左右半腦各一張
        lab_l, lab_r = project(seg, 'L')[0], project(seg, 'R')[0]
        lat = {k: (int((lab_l == 1000 + k).sum()) + int((lab_r == 2000 + k).sum())) / 2 for k in DK_DISP}
        kinds = sorted([k for k in DK_DISP if lat[k] >= 300], key=lambda k: -lat[k])
        rest = max(v for k, v in lat.items() if k not in kinds)
        print('外側面看得到之分區：%d 種；未選者最大面積 %.0f voxel' % (len(kinds), rest))
        assert rest < 150, rest                        # 界線要明確，不能剛好卡在 300 附近
        surf = []
        for hemi, base_ in (('L', 1000), ('R', 2000)):
            fig, axs = plt.subplots(4, 4, figsize=(11.0, 2.35 * 4 + 0.8), squeeze=False)
            for k_, kd in enumerate(kinds):
                l = base_ + kd
                ax = axs[k_ // 4][k_ % 4]
                nd, nm = pair_panel(ax, l)
                ra, rb = MD[a]['r_%d' % l], MD[b]['r_%d' % l]
                da, db = MD[a]['d_%d' % l], MD[b]['d_%d' % l]
                keep = ra != rb
                more = np.where(ra > rb, da, db)[keep]
                less = np.where(ra > rb, db, da)[keep]
                nd_k = int(np.sum(more < less))
                surf.append({'lab': l, 'disp': disp(l), 'lat_area': float(lat[kd]), 'n_down': nd_k, 'n': int(keep.sum()),
                             'p_sign': float(binomtest(nd_k, int(keep.sum())).pvalue),
                             'more': float(more.mean()), 'less': float(less.mean()), 'n_a_more': nm})
                ax.set_title('%s (%d)' % (disp(l), DK_NUM[kd]), fontsize=13, color=INK, pad=19, fontweight='bold')
                ax.text(0.5, 1.02, '殘留多者 Dice 低：%d/%d 位' % (nd, n), transform=ax.transAxes,
                        ha='center', va='bottom', fontsize=12, color=MUTED)
                ax.tick_params(labelsize=11.5)
                ax.yaxis.set_major_locator(plt.MaxNLocator(3))
                ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            for k_ in range(len(kinds), 16):
                axs[k_ // 4][k_ % 4].axis('off')
            H3 = 2.35 * 4 + 0.8
            fig.legend(pair_hd, pair_lb, loc='upper left', bbox_to_anchor=(0.04, 1.0), ncol=4, frameon=False,
                       fontsize=14, handletextpad=0.4, columnspacing=1.2)
            # 橫軸／縱軸的說明寫在投影片頁尾（圖例太寬，放圖裡會疊在一起）
            fig.subplots_adjust(left=0.05, right=0.965, top=1 - 1.05 / H3, bottom=0.05, hspace=1.05, wspace=0.42)
            save(fig, '1125_v3_pair_surface_%s.png' % hemi)

            # 旁邊的小腦圖（使用者 11-23：「挑了表面哪幾區畫出來在旁邊，我想看你挑了哪些」）：
            # 該半腦外側面，選到的 13 區塗藍、標 DK 編號（同小圖標題），其他皮質淡灰；投影同 project()
            lab, dep = project(seg, hemi)
            Hh, Ww = lab.shape
            fig2, ax2 = plt.subplots(figsize=(4.2, 4.2 * Hh / Ww))
            m_ = lab > 0
            d_ = dep[m_]
            shade = np.ones(lab.shape)
            shade[m_] = 0.70 + 0.30 * (1 - (d_ - d_.min()) / max(np.ptp(d_), 1))
            rgb = np.ones(lab.shape + (3,))
            chosen = {base_ + kd for kd in kinds}
            for u in np.unique(lab[m_]):
                if u in chosen:
                    c = np.array([0.36, 0.56, 0.79])
                elif 1000 < u < 3000:
                    c = np.array([0.86, 0.86, 0.84])
                else:
                    c = np.array([0.93, 0.93, 0.91])
                rgb[lab == u] = c
            rgb[m_] *= shade[m_, None]
            ax2.imshow(rgb, interpolation='nearest')
            for u in np.unique(lab[m_]):
                if 1000 < u < 3000:
                    ax2.contour((lab == u).astype(float), levels=[0.5], colors='w', linewidths=0.6)
            pts = []
            for u in sorted(chosen):
                cc, nc = ndi.label(lab == u)
                if nc == 0:
                    continue
                big = cc == (1 + int(np.argmax(ndi.sum(np.ones_like(cc), cc, range(1, nc + 1)))))
                yy, xx = np.nonzero(big)
                k_ = np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)
                pts.append([u, float(yy[k_]), float(xx[k_])])
            pos = np.array([[p_[1], p_[2]] for p_ in pts])
            need = 0.26 / (4.2 / Ww)                  # 編號圈中心至少隔 0.26 英吋（換成 voxel）
            for _ in range(200):                      # 太近的圈互相推開
                moved = False
                for i_ in range(len(pos)):
                    for j_ in range(i_ + 1, len(pos)):
                        dv = pos[j_] - pos[i_]
                        dist = np.hypot(*dv)
                        if dist < need:
                            u_ = dv / dist if dist > 1e-6 else np.array([1.0, 0.0])
                            pos[i_] -= u_ * ((need - dist) / 2 + 0.01)
                            pos[j_] += u_ * ((need - dist) / 2 + 0.01)
                            moved = True
                if not moved:
                    break
            for (u, py, px), (qy, qx) in zip(pts, pos):
                if np.hypot(qy - py, qx - px) > 2:
                    ax2.plot([px, qx], [py, qy], color=INK, lw=0.6, zorder=3)
                ax2.text(qx, qy, str(DK_NUM[u % 1000]), ha='center', va='center', fontsize=9, color=INK, zorder=4,
                         bbox=dict(boxstyle='circle,pad=0.18', fc='w', ec=INK, lw=0.6))
            ax2.set_xticks([]), ax2.set_yticks([])
            for sp_ in ax2.spines.values():
                sp_.set_visible(False)
            fig2.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
            save(fig2, '1125_v3_surface_sel_%s.png' % hemi)
        qs = false_discovery_control([s_['p_sign'] for s_ in surf])
        for s_, q_ in zip(surf, qs):
            s_['q_sign'] = float(q_)
        # 每位受試者：在這 26 區中，「殘留多者 Dice 低」的區所佔比例
        mat = []
        for s_ in surf:
            l = s_['lab']
            ra, rb = MD[a]['r_%d' % l], MD[b]['r_%d' % l]
            da, db = MD[a]['d_%d' % l], MD[b]['d_%d' % l]
            dn = np.where(ra > rb, da < db, db < da).astype(float)
            dn[ra == rb] = np.nan
            mat.append(dn)
        per = np.nanmean(np.array(mat), axis=0)
        n_over = int(np.sum(per > 0.5))
        out['surface'] = {'kinds': [DK_DISP[k] for k in kinds], 'parcels': surf, 'rule': '外側面看得到之面積（左右平均）≥ 300 voxel',
                          'n_parcels': len(surf), 'n_low': int(sum(s_['n_down'] > s_['n'] / 2 for s_ in surf)),
                          'n_sig_low': int(sum(s_['q_sign'] < 0.05 and s_['n_down'] > s_['n'] / 2 for s_ in surf)),
                          'n_sig_high': int(sum(s_['q_sign'] < 0.05 and s_['n_down'] < s_['n'] / 2 for s_ in surf)),
                          'subj_over_half': n_over, 'subj_median': float(np.median(per)),
                          'p_subj': float(binomtest(n_over, int(np.sum(per != 0.5))).pvalue),
                          'more_mean': float(np.mean([s_['more'] for s_ in surf])),
                          'less_mean': float(np.mean([s_['less'] for s_ in surf]))}
        print('表面分區：', {k: v for k, v in out['surface'].items() if k != 'parcels'})
        # 表面 26 區的啞鈴圖：左、右半腦各一欄，列的順序 = kinds（分到的薄殼由多到少，跟結果無關）
        from matplotlib.transforms import blended_transform_factory
        fig, axs2 = plt.subplots(1, 2, figsize=(12.6, 6.0), sharex=True)
        by = {s_['lab']: s_ for s_ in surf}
        ys = np.arange(len(kinds))[::-1]
        for ax, (hemi, base_) in zip(axs2, (('左半腦', 1000), ('右半腦', 2000))):
            for kd, y in zip(kinds, ys):
                d = by[base_ + kd]
                ax.plot([d['less'], d['more']], [y, y], color='#9A9A93', lw=2.0, zorder=1, solid_capstyle='round')
                ax.scatter(d['less'], y, s=48, facecolor='w', edgecolor=INK, lw=1.2, zorder=3)
                ax.scatter(d['more'], y, s=48, color=INK, zorder=3)
            ax.set_yticks(ys)
            ax.set_yticklabels(['%s (%d)' % (DK_DISP[kd], DK_NUM[kd]) for kd in kinds], fontsize=10.5, color=INK)
            clean(ax, grid='x')
            ax.set_ylim(-0.7, len(kinds) - 0.3)
            ax.set_title(hemi, fontsize=12.5, color=INK, loc='left', pad=6)
            tr = blended_transform_factory(ax.transAxes, ax.transData)
            ax.text(1.03, len(kinds) - 0.3, '殘留多者\nDice 低', fontsize=9.5, color=MUTED, va='bottom', transform=tr)
            ax.text(1.27, len(kinds) - 0.3, '符號檢定', fontsize=9.5, color=MUTED, va='bottom', transform=tr)
            for kd, y in zip(kinds, ys):
                d = by[base_ + kd]
                ptxt = 'p < 0.001' if d['p_sign'] < 0.001 else 'p = %.3f' % d['p_sign'] if d['p_sign'] < 0.1 else 'p = %.2f' % d['p_sign']
                ax.text(1.03, y, '%d/%d' % (d['n_down'], d['n']), fontsize=10, color=INK, va='center', transform=tr)
                ax.text(1.27, y, ptxt, fontsize=10, color=INK, va='center', transform=tr)
        fig.text(0.5, 0.005, '配準後 Dice（131 位平均）', ha='center', va='bottom', fontsize=11, color=MUTED)
        fig.legend([Line2D([0], [0], color=INK, marker='o', lw=0, ms=7),
                    Line2D([0], [0], color=INK, marker='o', lw=0, ms=7, mfc='w', mew=1.2)],
                   ['殘留較多之方法', '殘留較少之方法'], loc='upper center', ncol=2, frameon=False, fontsize=11)
        fig.subplots_adjust(left=0.15, right=0.865, top=0.85, bottom=0.09, wspace=1.32)
        save(fig, '1125_v3_dumbbell_surface.png')

        # 同樣 32 區，改成直接比各套工具（使用者 11-23：「這樣分就看不出 FreeSurfer、SynthStrip 訓練出來的模型差別」；
        # 「之後有 tigerbx，後面兩欄改成 131 位中殘留最多、Dice 最高，FreeSurfer／SynthStrip／tigerbx 各佔幾名」）：
        # 點 = 各套（有模型的）平均 Dice；右邊兩欄各三個數字（紅綠藍 = 三套）：殘留最多的人數（有殘留資料的套都算，
        # tigerbx 不用模型也有）、Dice 最高的人數（有模型的套才算，沒有的寫「—」）。同分（極少）算給排在前面的那套
        t_res = [t_ for t_, _, _ in TOOLS if MK[t_] is not None]
        t_dice = [t_ for t_, _, _ in TOOLS if MD[t_] is not None]
        fig, axs3 = plt.subplots(1, 2, figsize=(13.6, 6.0), sharex=True)
        tool_rows = []
        for ax, (hemi, base_) in zip(axs3, (('左半腦', 1000), ('右半腦', 2000))):
            for kd, y in zip(kinds, ys):
                l = base_ + kd
                means = {t_: float(MD[t_]['d_%d' % l].mean()) for t_ in t_dice}
                ax.plot([min(means.values()), max(means.values())], [y, y], color='#BDBDB5', lw=2.0, zorder=1, solid_capstyle='round')
                for t_ in t_dice:
                    ax.scatter(means[t_], y, s=48, color=COL[t_], zorder=3)
                wr = np.argmax(np.stack([MK[t_]['r_%d' % l] for t_ in t_res]), axis=0)
                wd = np.argmax(np.stack([MD[t_]['d_%d' % l] for t_ in t_dice]), axis=0)
                tool_rows.append({'lab': l, 'disp': disp(l), 'dice': means, 'n': n,
                                  'most_res': {t_: int(np.sum(wr == k_)) for k_, t_ in enumerate(t_res)},
                                  'best_dice': {t_: int(np.sum(wd == k_)) for k_, t_ in enumerate(t_dice)}})
            ax.set_yticks(ys)
            ax.set_yticklabels(['%s (%d)' % (DK_DISP[kd], DK_NUM[kd]) for kd in kinds], fontsize=10.5, color=INK)
            clean(ax, grid='x')
            ax.set_ylim(-0.7, len(kinds) - 0.3)
            ax.set_title(hemi, fontsize=12.5, color=INK, loc='left', pad=6)
            tr = blended_transform_factory(ax.transAxes, ax.transData)
            X1, X2, DX = 1.04, 1.45, 0.12                 # 兩欄的起點、欄內三個數字的間距（圖框寬的比例）
            ax.text(X1, len(kinds) - 0.3, '殘留最多（人數）', fontsize=9.5, color=MUTED, va='bottom', transform=tr)
            ax.text(X2, len(kinds) - 0.3, 'Dice 最高（人數）', fontsize=9.5, color=MUTED, va='bottom', transform=tr)
            for kd, y in zip(kinds, ys):
                r_ = next(x for x in tool_rows if x['lab'] == base_ + kd)
                m1, m2 = max(r_['most_res'].values()), max(r_['best_dice'].values())
                HL = dict(boxstyle='round,pad=0.18', fc='#FFEE58', ec='none')     # 螢光筆：該欄人數最多（同分都標）
                for k_, (t_, _, _) in enumerate(TOOLS):
                    v1 = r_['most_res'].get(t_)
                    v2 = r_['best_dice'].get(t_)
                    ax.text(X1 + k_ * DX, y, '—' if v1 is None else str(v1), fontsize=10, color=COL[t_] if v1 is not None else GRAY,
                            va='center', transform=tr, bbox=HL if v1 is not None and v1 == m1 else None)
                    ax.text(X2 + k_ * DX, y, '—' if v2 is None else str(v2), fontsize=10, color=COL[t_] if v2 is not None else GRAY,
                            va='center', transform=tr, bbox=HL if v2 is not None and v2 == m2 else None)
        fig.text(0.5, 0.005, '配準後 Dice（131 位平均）', ha='center', va='bottom', fontsize=11, color=MUTED)
        fig.legend([Line2D([0], [0], color=COL[t_], marker='o', lw=0, ms=7) for t_, _, _ in TOOLS],
                   [DISP[t_] + ('' if MD[t_] is not None else '（模型訓練中，僅殘留）') for t_, _, _ in TOOLS],
                   loc='upper center', ncol=3, frameon=False, fontsize=11)
        fig.subplots_adjust(left=0.14, right=0.83, top=0.85, bottom=0.09, wspace=1.62)
        save(fig, '1125_v3_dumbbell_tool.png')
        out['surface_tool'] = tool_rows
        print('各套直接比：殘留最多', {t_: sum(r_['most_res'][t_] for r_ in tool_rows) for t_ in t_res},
              '；Dice 最高', {t_: sum(r_['best_dice'][t_] for r_ in tool_rows) for t_ in t_dice}, '（32 區 × 131 位加總）')
        json.dump(nonan(out), open(os.path.join(OUT, '1125_v3_numbers.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, allow_nan=False)

        # ── 備用圖（使用者 11-22 提的設計；不放投影片，老師問「為什麼不直接畫殘留量 vs Dice」時用）：
        #    橫軸 = 該區旁之殘留體積、縱軸 = Dice、顏色 = 工具、直線 = 各工具之線性擬合。
        #    比的是不同的人：個體差異比殘留的影響大，12 區中約一半看不出往下（所以投影片用同一個人兩套之比較）
        fig, axs = plt.subplots(nrow, ncol, figsize=(12.0, 2.6 * nrow + 0.6), squeeze=False)
        for k, e in enumerate(sel_p):
            ax = axs[k // ncol][k % ncol]
            clean(ax, grid='both')
            l = e['lab']
            rr = []
            for t in (a, b):
                x, y = MD[t]['r_%d' % l] / 1000, MD[t]['d_%d' % l]
                ax.scatter(x, y, s=9, color=COL[t], alpha=0.45, lw=0)
                b1, b0 = np.polyfit(x, y, 1)
                xs = np.linspace(x.min(), x.max(), 2)
                ax.plot(xs, b0 + b1 * xs, color=COL[t], lw=2)
                rr.append(spearmanr(x, y)[0])
            ax.set_title(e['disp'], fontsize=12.5, color=INK, pad=17, fontweight='bold')
            ax.text(0.5, 1.02, 'r：%s %+.2f、%s %+.2f' % (DISP[a], rr[0], DISP[b], rr[1]), transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=10, color=MUTED)
        for k in range(len(sel_p), nrow * ncol):
            axs[k // ncol][k % ncol].axis('off')
        fig.legend([Line2D([0], [0], color=COL[a], marker='o', lw=2), Line2D([0], [0], color=COL[b], marker='o', lw=2)],
                   [DISP[a], DISP[b]], loc='upper right', ncol=2, frameon=False, fontsize=12)
        fig.text(0.01, 0.995, '備用：橫軸 = 該區旁之殘留體積（cm³），縱軸 = 配準後 Dice；每位受試者兩點，直線 = 線性擬合',
                 ha='left', va='top', fontsize=11, color=MUTED)
        fig.subplots_adjust(left=0.05, right=0.99, top=1 - 0.9 / (2.6 * nrow + 0.6), bottom=0.05, hspace=0.75, wspace=0.28)
        save(fig, '1125_v3_scatter_backup.png')
        json.dump(nonan(out), open(os.path.join(OUT, '1125_v3_numbers.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
