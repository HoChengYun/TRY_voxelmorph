# -*- coding: utf-8 -*-
"""12/23 meeting：架構線「每一輪 val」相關的圖與數字（林益如風格：黑底、白／青／黃／橘線）。
輸入（都在 models\\，不進 git）：
  - 訓練 log：log\\v3_freesurfer_cascade_pyramid_rcn.txt（AI，0～500 輪完整）、log\\v3_freesurfer_pyramid.txt（Colab，只剩第 262～500 輪：
    第 261 輪接著練時舊 log 被蓋掉，Drive 上那份也一樣）
  - 每一輪的 val：models\\<模型>\\val_every\\dice_NNNN_val.csv（5060ti 用 test_dice.py 131eb0e 掃，131 位）
  - test（130 位）：新挑法 models\\<模型>\\test_loss\\；舊挑法 models\\<模型>\\dice_NNNN.csv、surface_NNNN.csv
輸出：models\\deck_charts\\1223_*.png、1223_arch.json
"""
import csv, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
M = lambda *p: os.path.join(ROOT, 'models', *p)
OUT = M('deck_charts')
os.makedirs(OUT, exist_ok=True)

# 林益如風格的色票（project/tokens.json）
INK, CYAN, ACC, ORANGE, MUTED, ALERT = '#ffffff', '#33ccff', '#ffff66', '#ff9933', '#b2b2b2', '#ff5c5c'
KAI = font_manager.FontProperties(fname=r'C:\Windows\Fonts\kaiu.ttf')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 20, 'axes.facecolor': 'black', 'figure.facecolor': 'black',
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2, 'savefig.facecolor': 'black'})
MODELS = {'merged': 'v3_freesurfer_cascade_pyramid_rcn', 'pyramid': 'v3_freesurfer_pyramid'}

def val_every(m):
    d = {}
    for f in glob.glob(M(m, 'val_every', 'dice_*_val.csv')):
        with open(f, encoding='utf-8') as fh:
            r = list(csv.DictReader(fh))
        assert len(r) == 131, f
        d[int(os.path.basename(f)[5:9])] = {k: float(np.mean([float(x[k]) for x in r]))
                                             for k in ('dice_mean', 'jneg_fg_pct', 'ncc_loss', 'grad_loss', 'total_loss')}
    assert sorted(d) == list(range(501)), (m, len(d))
    return d

LINE = re.compile(r'epoch:\s*(\d+)\s+step:\s*(\d+)/(\d+).*?loss:\s*(-?[\d.eE+-]+)\s+\((-?[\d.eE+-]+),\s*(-?[\d.eE+-]+)\)')
def train_log(m):
    """每一輪 100 步的平均（同一輪出現兩段時取最後一段，同 plot_loss_curve.py）。log 的 epoch 是第幾輪（1 起算），
    第 e 輪練完存的是 e.pt → 跟 val 的 dice_e 對齊。"""
    ep = {}
    with open(os.path.join(ROOT, 'log', m + '.txt'), encoding='utf-8', errors='replace') as fh:
        for ln in fh:
            g = LINE.search(ln)
            if not g:
                continue
            e, s = int(g.group(1)), int(g.group(2))
            if s == 1:
                ep[e] = []
            ep.setdefault(e, []).append(tuple(float(g.group(i)) for i in (4, 5, 6)))
    return {e: np.mean(v, axis=0).tolist() for e, v in ep.items() if len(v) == 100}

def rd(p):
    with open(p, encoding='utf-8') as fh:
        return {r['file']: r for r in csv.DictReader(fh)}

def test_set(model, ep, new):
    md = M(model)
    if new:
        d, s = rd(os.path.join(md, 'test_loss', 'dice_%04d_test.csv' % ep)), rd(os.path.join(md, 'test_loss', 'surface_%04d.csv' % ep))
    else:
        d, s = rd(os.path.join(md, 'dice_%04d.csv' % ep)), rd(os.path.join(md, 'surface_%04d.csv' % ep))
    assert len(d) == 130 and set(d) == set(s)
    return d, s

def arr(d, files, k):
    return np.array([float(d[f][k]) for f in files])

J = {}
V = {k: val_every(m) for k, m in MODELS.items()}
T = {k: train_log(m) for k, m in MODELS.items()}
OLD5 = {}
for k, m in MODELS.items():
    with open(M(m, 'dice_curve_val.csv'), encoding='utf-8') as fh:
        OLD5[k] = {int(r['epoch']): float(r['dice_mean']) for r in csv.DictReader(fh)}
    best1 = max(V[k], key=lambda e: V[k][e]['dice_mean'])
    best5 = max(OLD5[k], key=OLD5[k].get)
    nb = lambda c: float(np.mean([V[k][e]['dice_mean'] for e in range(c - 5, c + 6) if e in V[k]]))
    J[k] = dict(best1=best1, best1_val=V[k][best1]['dice_mean'], best5=best5, best5_val=OLD5[k][best5],
                nb1=nb(best1), nb5=nb(best5), train_epochs=[min(T[k]), max(T[k])],
                max_diff_vs_old5=max(abs(OLD5[k][e] - V[k][e]['dice_mean']) for e in OLD5[k]))

# ── 圖 1：每一輪的 val Dice（兩顆）──
fig, ax = plt.subplots(figsize=(7.0, 4.4))
for k, c, lab in (('merged', INK, 'Cascade + coarse-to-fine'), ('pyramid', CYAN, 'Coarse-to-fine')):
    e = np.arange(501); y = [V[k][i]['dice_mean'] for i in e]
    ax.plot(e[1:], y[1:], color=c, lw=1.6, label=lab)
ax.set_xlim(0, 500); ax.set_ylim(0.78, 0.83)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation Dice')
ax.legend(frameon=False, labelcolor='linecolor', loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(OUT, '1223_val_dice.png'), dpi=200); plt.close(fig)

# ── 圖 2：train vs val 總 loss（兩顆並排，縱軸同範圍）──
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
for ax, k, ttl in ((axs[0], 'merged', 'Cascade + coarse-to-fine'), (axs[1], 'pyramid', 'Coarse-to-fine')):
    te = sorted(T[k]); ax.plot(te, [T[k][e][0] for e in te], color=INK, lw=1.2, label='Train')
    ve = np.arange(1, 501); ax.plot(ve, [V[k][e]['total_loss'] for e in ve], color=ACC, lw=1.6, label='Validation')
    ax.set_xlim(0, 500); ax.set_title(ttl, color=INK, fontsize=20); ax.set_xlabel('Epoch')
axs[0].set_ylabel('Total loss'); axs[0].set_ylim(-0.27, -0.17)
axs[0].legend(frameon=False, labelcolor='linecolor', loc='upper right')
fig.tight_layout(); fig.savefig(os.path.join(OUT, '1223_loss.png'), dpi=200); plt.close(fig)

# ── 圖 3：合併版 每一輪 vs 每 5 輪（200～500 輪放大）──
fig, ax = plt.subplots(figsize=(7.0, 4.4))
e = np.arange(200, 501)
ax.plot(e, [V['merged'][i]['dice_mean'] for i in e], color=INK, lw=1.2, label='Every epoch')
e5 = [i for i in e if i % 5 == 0]
ax.plot(e5, [OLD5['merged'][i] for i in e5], 'o', color=ACC, ms=4, label='Every 5 epochs')
for ep, c in ((J['merged']['best5'], ACC), (J['merged']['best1'], ALERT)):
    ax.plot([ep], [V['merged'][ep]['dice_mean']], 'o', ms=14, mfc='none', mec=c, mew=2.5)
    ax.annotate('Epoch %d' % ep, (ep, V['merged'][ep]['dice_mean']), xytext=(-30, 16), textcoords='offset points', color=c, fontsize=20)
ax.set_xlim(200, 500); ax.set_ylim(0.812, 0.834)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation Dice')
ax.legend(frameon=False, labelcolor='linecolor', loc='upper right', ncol=2, fontsize=17, handlelength=1.2, columnspacing=1.0)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '1223_every_merged.png'), dpi=200); plt.close(fig)

# ── test：每 5 輪挑 vs 每一輪挑（新版程式，兩輪都重跑）──
J['test_pair'] = {}
for k, m in MODELS.items():
    a, b = J[k]['best5'], J[k]['best1']
    da, sa = test_set(m, a, True); db, sb = test_set(m, b, True)
    files = sorted(da)
    res = {}
    for name, src_a, src_b, key in (('dice', da, db, 'dice_mean'), ('hd95', sa, sb, 'hd95_mean'),
                                    ('sdlogj', sa, sb, 'sdlogj'), ('fold', da, db, 'jneg_fg_pct')):
        x, y = arr(src_a, files, key), arr(src_b, files, key)
        res[name] = dict(a=float(x.mean()), b=float(y.mean()), p=float(wilcoxon(y, x).pvalue),
                         n_b_better=int((y > x).sum() if name == 'dice' else (y < x).sum()))
    J['test_pair'][k] = dict(a=a, b=b, **res)

# ── 架構線結果表（test 130 位；新挑法有跑的用新的，其餘用 12-13 的舊結果）──
TABLE = [('VoxelMorph', 'v3_freesurfer_exp6', 430, False),
         ('Cascade', 'v3_freesurfer_cascade_rcn', 480, False),
         ('Coarse-to-fine', 'v3_freesurfer_pyramid', J['pyramid']['best1'], True),
         ('Cascade + coarse-to-fine', 'v3_freesurfer_cascade_pyramid_rcn', J['merged']['best1'], True),
         ('Coarse-to-fine + correlation', 'v3_freesurfer_pyramid_corr', 415, False)]
base = rd(M('v3_freesurfer_exp6', 'dice_baseline.csv'))
J['affine_dice'] = float(np.mean([float(r['dice_mean']) for r in base.values()]))
J['table'] = []
for name, m, ep, new in TABLE:
    d, s = test_set(m, ep, new)
    files = sorted(d)
    J['table'].append(dict(name=name, model=m, epoch=ep, every1=new,
                           dice=float(arr(d, files, 'dice_mean').mean()), hd95=float(arr(s, files, 'hd95_mean').mean()),
                           sdlogj=float(arr(s, files, 'sdlogj').mean()), fold=float(arr(d, files, 'jneg_fg_pct').mean())))

with open(os.path.join(OUT, '1223_arch.json'), 'w', encoding='utf-8') as fh:
    json.dump(J, fh, ensure_ascii=False, indent=1)
print(json.dumps(J, ensure_ascii=False, indent=1))
