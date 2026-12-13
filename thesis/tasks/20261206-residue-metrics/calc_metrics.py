# -*- coding: utf-8 -*-
"""殘留 → Dice 的劑量關係：同一份資料換不同指標（子任務 20261206-residue-metrics，2026-12-06）

讀的資料（只讀，不改）：跟 ASD/v3_surface_slopes.py 一樣，透過 ASD/v3_ba_deep.py 的 load()、load_ants() 讀
  models\\v3_<工具>_exp6\\dice_<epoch>.csv、models\\skullstrip_check\\v3_parcels\\<工具>.csv、<工具>_ants.csv、
  models\\ants_syn_v3\\<工具>\\dice_syn_test.csv；表面 32 區 = models\\deck_charts\\1125_v3_numbers.json 的 surface
對答案用：models\\skullstrip_check\\v3_surface_slopes\\slopes.csv、slopes_ants.csv

算的東西（每區，VoxelMorph 與 ANTs）：
  1. 寬鬆 β（只扣受試者）＝ rmcorr 的斜率；r_rm（寬鬆）；嚴格 β（再扣工具）與嚴格版 r
  2. r_rm 的兩種 p／CI：rmcorr 套件那種「假設 393 筆誤差獨立」的 t 檢定（df = n(k−1) − 1），與以受試者重抽 2,000 次（同一個 W）
  3. 合併迴歸（不扣人，Dice = β0 + β·殘留 + ε）、受試者間斜率（每人三個平均點的迴歸）
  4. 寬鬆 β 的分母裡，有幾成來自「三種工具的平均殘留本來就不同」
  5. 線性混合模型（statsmodels MixedLM，REML）：L superior parietal、32 區合併；有無 within–between 拆解、有無工具效應
  6. 兩兩比較（差值）跟 β／r 的關係：L superior parietal 三對
輸出：同資料夾 out\\（per_region_vxm.csv、per_region_ants.csv、pooled.csv、lmm.csv、pairs.csv、log.txt）

不需要 pingouin：rmcorr 的斜率與 r 用 numpy 照公式算（扣掉每人平均後的 Σuv、Σuu、Σvv）。
用法（repo 根目錄）：vxm_env\\Scripts\\python.exe thesis\\tasks\\20261206-residue-metrics\\calc_metrics.py
"""
import csv
import io
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ASD'))
import v3_ba_deep as B                                       # noqa: E402  只用 load()、load_ants()、DK_DISP、J
import statsmodels.formula.api as smf                        # noqa: E402

OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
TOOLS = ['freesurfer', 'synthstrip', 'tigerbx']
NB, SEED = 2000, 0
ORDER = ['superior frontal', 'rostral middle frontal', 'caudal middle frontal', 'precentral', 'pars opercularis',
         'pars triangularis', 'pars orbitalis', 'lateral orbitofrontal',
         'postcentral', 'superior parietal', 'inferior parietal', 'supramarginal',
         'superior temporal', 'middle temporal', 'inferior temporal', 'lateral occipital']   # 同 v3_surface_slopes.ORDER

LOG = io.StringIO()


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    LOG.write(s + '\n')


def name(l):
    return ('L ' if l < 2000 else 'R ') + B.DK_DISP[l % 1000]


def sums(X, Y, W, tool_fe):
    """X、Y：n × k（殘留 cm³、Dice）；W：(1 + NB) × n 重抽次數矩陣（第 0 列＝原始資料）。
    回傳扣掉受試者效應（tool_fe 時再扣工具效應）後的 Σuv、Σuu、Σvv，每一列對應 W 的一列。
    寫法跟 v3_surface_slopes.fe_parts() 同一個代數，但這裡獨立重寫一次，拿來對答案"""
    U, V = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    Suv, Suu, Svv = W @ (U * V), W @ (U * U), W @ (V * V)          # (1+NB) × k
    if tool_fe:
        N = W.sum(1, keepdims=True)
        Su, Sv = W @ U, W @ V
        Suv, Suu, Svv = Suv - Su * Sv / N, Suu - Su * Su / N, Svv - Sv * Sv / N
    return Suv.sum(1), Suu.sum(1), Svv.sum(1)


def ci(a):
    return np.percentile(a[1:], [2.5, 97.5])


def p_boot(a):
    """同 v3_surface_slopes：(2·min(#≤0, #≥0) + 1) / (NB + 1)"""
    b = a[1:]
    return min(1.0, (2 * min((b <= 0).sum(), (b >= 0).sum()) + 1) / (NB + 1))


def rm_parametric(r, df):
    """rmcorr 套件的做法：殘差當獨立，t = r·√(df / (1 − r²))；CI 用 Fisher z。
    z 的標準誤這裡用 1/√(df − 1)（把 df + 2 當成「有效樣本數」代入 1/√(N − 3)）；
    rmcorr R 套件、pingouin 實際用哪個分母沒有核對（待查證），差別只在 CI 第三位小數"""
    t = r * np.sqrt(df / (1 - r * r))
    p = 2 * stats.t.sf(abs(t), df)
    z, se = np.arctanh(r), 1 / np.sqrt(df - 1)
    return p, np.tanh([z - 1.96 * se, z + 1.96 * se])


def region(X, Y, W):
    n, k = X.shape
    o = {}
    for tag, tfe in (('loose', False), ('strict', True)):
        uv, uu, vv = sums(X, Y, W, tfe)
        b, r = uv / uu, uv / np.sqrt(uu * vv)
        df = n * (k - 1) - 1 - (k - 1 if tfe else 0)
        pp, pci = rm_parametric(r[0], df)
        se_b = np.sqrt((vv[0] - uv[0] ** 2 / uu[0]) / df / uu[0])          # ANCOVA（受試者當因子）的 β 標準誤，誤差當獨立
        tq = stats.t.ppf(0.975, df)
        o[tag] = dict(beta=b[0], beta_ci=ci(b), r=r[0], r_ci=ci(r), r_p_boot=p_boot(r), r_p_param=pp, r_ci_param=pci,
                      beta_ci_param=np.array([b[0] - tq * se_b, b[0] + tq * se_b]), df=df, uv=uv, uu=uu, vv=vv)
    # 合併迴歸（不扣人）：Dice = β0 + β·殘留 + ε，393 個點
    o['pooled_ols'] = stats.linregress(X.ravel(), Y.ravel()).slope
    # 受試者間：每人三種工具的平均，每人一個點
    o['between'] = stats.linregress(X.mean(1), Y.mean(1)).slope
    # 寬鬆 β 分母 Σ(x − x̄_s)² 裡，工具平均之間的差占幾成（統計教學 §3.6 的 61%）
    U = X - X.mean(1, keepdims=True)
    o['tool_share'] = n * ((U.mean(0)) ** 2).sum() / (U * U).sum()
    o['n'] = n                                    # 受試者數（2026-12-13 A0131 移出 test 後是 130，pooled() 用）
    return o


def load_all():
    D = {t: B.load(t) for t in TOOLS}
    DA = {t: B.load_ants(t) for t in TOOLS}
    files = D['freesurfer']['files']
    assert all(D[t]['files'] == files and DA[t]['files'] == files for t in TOOLS)
    surf = [p['lab'] for p in json.load(open(B.J('models', 'deck_charts', '1125_v3_numbers.json'), encoding='utf-8'))['surface']['parcels']]
    by_name = {(l // 1000, B.DK_DISP[l % 1000]): l for l in surf}
    L = [by_name[(1, m)] for m in ORDER]
    R = [by_name[(2, m)] for m in ORDER]
    get = lambda S, l: (np.stack([S[t]['r_%d' % l] / 1000 for t in TOOLS], 1),      # noqa: E731
                        np.stack([S[t]['d_%d' % l] for t in TOOLS], 1))
    data = {'vxm': {l: get(D, l) for l in L + R}, 'ants': {l: get(DA, l) for l in L + R}}
    return files, L, R, data


def check_against_csv(res, L, R, path, method):
    rows = {int(r['label']): r for r in csv.DictReader(open(path, encoding='utf-8'))}
    # slopes.csv 的欄位：beta_fe, ci_lo, ci_hi, beta_subject_only, ci_lo, ci_hi …（欄名重複，用位置讀）
    raw = list(csv.reader(open(path, encoding='utf-8')))
    hdr = raw[0]
    i_subj = hdr.index('beta_subject_only')
    i_fe = hdr.index('beta_fe')
    bad = 0
    for line in raw[1:]:
        l = int(line[0])
        o = res[l]
        mine = ['%.6f' % o['loose']['beta'], '%.6f' % o['loose']['beta_ci'][0], '%.6f' % o['loose']['beta_ci'][1],
                '%.6f' % o['strict']['beta'], '%.6f' % o['strict']['beta_ci'][0], '%.6f' % o['strict']['beta_ci'][1]]
        theirs = [line[i_subj], line[i_subj + 1], line[i_subj + 2], line[i_fe], line[i_fe + 1], line[i_fe + 2]]
        if mine != theirs:
            bad += 1
            say('  不一致', name(l), mine, theirs)
    assert len(rows) == 32
    say('[對答案] %s：32 區的寬鬆 β、嚴格 β 與兩者的 95%% CI（6 位小數字串）跟 %s %s' %
        (method, os.path.relpath(path, ROOT), '完全一致' if bad == 0 else '有 %d 區不一致' % bad))
    return bad


def write_region_csv(res, labs, path):
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['label', 'name', 'beta_loose', 'beta_loose_lo', 'beta_loose_hi', 'r_rm', 'r_rm_lo_boot', 'r_rm_hi_boot', 'p_boot_r',
                    'p_param_r(df=261)', 'r_rm_lo_param', 'r_rm_hi_param',
                    'beta_strict', 'beta_strict_lo', 'beta_strict_hi', 'r_strict', 'r_strict_lo_boot', 'r_strict_hi_boot',
                    'pooled_ols_slope', 'between_slope', 'tool_share_of_loose_denominator'])
        for l in labs:
            o = res[l]
            a, s = o['loose'], o['strict']
            w.writerow([l, name(l), '%.6f' % a['beta'], *['%.6f' % x for x in a['beta_ci']], '%.4f' % a['r'], *['%.4f' % x for x in a['r_ci']],
                        '%.4f' % a['r_p_boot'], '%.2e' % a['r_p_param'], *['%.4f' % x for x in a['r_ci_param']],
                        '%.6f' % s['beta'], *['%.6f' % x for x in s['beta_ci']], '%.4f' % s['r'], *['%.4f' % x for x in s['r_ci']],
                        '%.6f' % o['pooled_ols'], '%.6f' % o['between'], '%.3f' % o['tool_share']])
    say('[OK]', os.path.relpath(path, ROOT))


def pooled(res, labs):
    o = {}
    for tag in ('loose', 'strict'):
        uv = sum(res[l][tag]['uv'] for l in labs)
        uu = sum(res[l][tag]['uu'] for l in labs)
        vv = sum(res[l][tag]['vv'] for l in labs)
        b, r = uv / uu, uv / np.sqrt(uu * vv)
        o[tag] = dict(beta=b[0], beta_ci=ci(b), r=r[0], r_ci=ci(r), p=p_boot(b))
    # 合併 r 若照標準 rmcorr 算 p（把 受試者數 × 區數 個「受試者×區」當獨立單位）
    n_units = res[labs[0]]['n'] * len(labs)       # 原本寫死 131（2026-12-13 改：A0131 移出 test）
    df = n_units * 2 - 1
    o['loose']['p_param'], o['loose']['r_ci_param'] = rm_parametric(o['loose']['r'], df)
    o['loose']['df_param'] = df
    # 每區 β 的兩種平均，跟「分子、分母相加」比
    bs = np.array([res[l]['loose']['beta'] for l in labs])
    var = np.array([res[l]['loose']['uv'][1:].__truediv__(res[l]['loose']['uu'][1:]).var() for l in labs])
    o['mean_beta_equal'] = bs.mean()
    o['mean_beta_invvar'] = (bs / var).sum() / (1 / var).sum()
    o['weights_top'] = sorted(((res[l]['loose']['uu'][0], name(l)) for l in labs), reverse=True)[:3]
    tot = sum(res[l]['loose']['uu'][0] for l in labs)
    o['weights_top'] = [(nm, w / tot) for w, nm in o['weights_top']]
    o['tool_share'] = sum(res[l]['tool_share'] * res[l]['loose']['uu'][0] for l in labs) / tot
    return o


# ───────────────────────── LMM ─────────────────────────
def long_frame(data, labs):
    rows = []
    for l in labs:
        X, Y = data[l]
        n = X.shape[0]
        for s in range(n):
            for t in range(3):
                rows.append((l, s, t, X[s, t], Y[s, t]))
    df = pd.DataFrame(rows, columns=['region', 'subj', 'tool', 'res', 'dice'])
    df['unit'] = df['region'].astype(str) + '_' + df['subj'].astype(str)
    df['res_b'] = df.groupby('unit')['res'].transform('mean')          # 每人（每區）三種工具的平均
    df['res_w'] = df['res'] - df['res_b']                              # 偏離自己平均的量
    return df


def fit(formula, df, groups, label, vc=None, re_formula=None, method='lbfgs'):
    """REML。隨機斜率的模型另外用 powell 再跑一次（lbfgs 常不收斂）；回傳的結果多一個 .tag 寫優化器與是否收斂"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = smf.mixedlm(formula, df, groups=df[groups], vc_formula=vc, re_formula=re_formula)
        r = m.fit(reml=True, method=[method])
    r.tag = '%s，%s' % (method, '收斂' if r.converged else '沒收斂')
    return r


def lmm_block(data, L, R, res, method):
    out = []
    sp = [l for l in L if B.DK_DISP[l % 1000] == 'superior parietal'][0]
    df = long_frame(data, [sp])
    o = res[sp]
    say('\n── LMM，%s，%s（%d 位 × 3 = %d 筆，受試者隨機截距）' % (method, name(sp), len(df) // 3, len(df)))
    specs = [('A 沒拆（Dice ~ 殘留）', 'dice ~ res', 'res'),
             ('B within–between（Dice ~ 殘留_w + 殘留_b）', 'dice ~ res_w + res_b', 'res_w'),
             ('C within–between＋工具（Dice ~ 殘留_w + 殘留_b + 工具）', 'dice ~ res_w + res_b + C(tool)', 'res_w'),
             ('G 同 B，再加受試者隨機斜率（1 + 殘留_w | 受試者）', 'dice ~ res_w + res_b', 'res_w')]
    for lab, f, term in specs:
        for opt in (('lbfgs', 'powell') if lab.startswith('G') else ('lbfgs',)):
            r = fit(f, df, 'subj', lab, re_formula='~res_w' if lab.startswith('G') else None, method=opt)
            lo, hi = r.conf_int().loc[term]
            extra = ''
            if 'res_b' in r.params:
                extra = '；受試者間係數 β_B = %+.5f' % r.params['res_b']
            say('  %-52s β = %+.6f（模型 95%% CI %+.5f～%+.5f）%s〔%s〕' % (lab, r.params[term], lo, hi, extra, r.tag))
            out.append([method, name(sp), lab, '%.6f' % r.params[term], '%.6f' % lo, '%.6f' % hi,
                        '%.6f' % r.params.get('res_b', np.nan), r.tag])
    X, Y = data[sp]
    U, V = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    bi = (U * V).sum(1) / (U * U).sum(1)
    say('  每人自己的斜率（3 點）：中位數 %+.5f、SD %.5f、四分位 %+.5f～%+.5f、負的 %d/%d 位'
        % (np.median(bi), bi.std(), *np.percentile(bi, [25, 75]), (bi < 0).sum(), len(bi)))
    say('  對照：寬鬆 β %+.6f（重抽 CI %+.5f～%+.5f）；嚴格 β %+.6f（重抽 CI %+.5f～%+.5f）；合併迴歸 %+.6f；受試者間 %+.6f'
        % (o['loose']['beta'], *o['loose']['beta_ci'], o['strict']['beta'], *o['strict']['beta_ci'], o['pooled_ols'], o['between']))

    # 32 區合併：每個「受試者×區」一個隨機截距，區的固定截距；殘留_b 的係數每區各一個（跟合併 β「每區各自扣受試者效應」對應）
    labs = L + R
    df = long_frame(data, labs)
    say('\n── LMM，%s，表面 32 區合併（%d × 32 × 3 = %d 筆）' % (method, len(df) // 96, len(df)))
    specs = [('D 沒拆（Dice ~ 區 + 殘留；受試者×區 隨機截距）', 'dice ~ C(region) + res', 'res', 'unit', None, None),
             ('E within–between（Dice ~ 區 + 殘留_w + 區:殘留_b；受試者×區 隨機截距）', 'dice ~ C(region) + res_w + C(region):res_b', 'res_w', 'unit', None, None),
             ('F 同 E，隨機效應改成「受試者」＋「受試者×區」兩層', 'dice ~ C(region) + res_w + C(region):res_b', 'res_w', 'subj',
              {'unit': '0 + C(region)'}, None),
             ('H 同 F，再加受試者隨機斜率（殘留_w 的斜率每人不同）', 'dice ~ C(region) + res_w + C(region):res_b', 'res_w', 'subj',
              {'unit': '0 + C(region)'}, '~res_w')]
    for lab, f, term, g, vc, ref in specs:
        for opt in (('lbfgs', 'powell') if ref else ('lbfgs',)):
            try:
                r = fit(f, df, g, lab, vc=vc, re_formula=ref, method=opt)
                lo, hi = r.conf_int().loc[term]
                say('  %-62s β = %+.6f（模型 95%% CI %+.5f～%+.5f）〔%s〕' % (lab, r.params[term], lo, hi, r.tag))
                out.append([method, '表面 32 區合併', lab, '%.6f' % r.params[term], '%.6f' % lo, '%.6f' % hi, '', r.tag])
            except Exception as e:                                     # noqa: BLE001
                say('  %-62s 沒跑成（%s）：%s' % (lab, opt, e))
                out.append([method, '表面 32 區合併', lab, '', '', '', '', 'failed: %s' % e])
    return out


def pairs_block(data, L, method):
    """兩兩比較跟 β／r 的關係（L superior parietal）"""
    sp = [l for l in L if B.DK_DISP[l % 1000] == 'superior parietal'][0]
    X, Y = data[sp]
    W1 = np.ones((1, X.shape[0]))
    say('\n── 兩兩比較 vs β／r，%s，%s' % (method, name(sp)))
    rows = []
    for i, j, nm in ((0, 1, 'FS − SS'), (0, 2, 'FS − TB'), (1, 2, 'SS − TB')):
        dx, dy = X[:, i] - X[:, j], Y[:, i] - Y[:, j]
        X2, Y2 = X[:, [i, j]], Y[:, [i, j]]
        uv, uu, vv = (a[0] for a in sums(X2, Y2, W1, False))
        b_loose2, r_loose2 = uv / uu, uv / np.sqrt(uu * vv)
        uv, uu, vv = (a[0] for a in sums(X2, Y2, W1, True))
        b_strict2, r_strict2 = uv / uu, uv / np.sqrt(uu * vv)
        b_origin = (dx * dy).sum() / (dx * dx).sum()                 # 差值過原點的迴歸
        r_origin = (dx * dy).sum() / np.sqrt((dx * dx).sum() * (dy * dy).sum())
        lr = stats.linregress(dx, dy)                                # 差值、有截距
        rho = stats.spearmanr(dx, dy).statistic
        ts = stats.theilslopes(dy, dx)[0]
        say('  %s：只用這兩種工具的寬鬆 β %+.6f ＝ 差值過原點斜率 %+.6f；寬鬆 r %+.4f ＝ 過原點 r %+.4f'
            % (nm, b_loose2, b_origin, r_loose2, r_origin))
        say('          嚴格 β %+.6f ＝ 差值一般迴歸斜率 %+.6f；嚴格 r %+.4f ＝ 差值 Pearson %+.4f；Spearman %+.4f；Theil–Sen %+.6f；截距 %+.5f'
            % (b_strict2, lr.slope, r_strict2, lr.rvalue, rho, ts, lr.intercept))
        rows.append([method, name(sp), nm, '%.6f' % b_loose2, '%.6f' % b_origin, '%.4f' % r_loose2, '%.4f' % r_origin,
                     '%.6f' % b_strict2, '%.6f' % lr.slope, '%.4f' % r_strict2, '%.4f' % lr.rvalue, '%.4f' % rho, '%.6f' % ts,
                     '%.6f' % lr.intercept])
    return rows


def toy():
    """統計教學 §3.1 的虛構兩人（12/9 簡報 p10 左圖）"""
    X = np.array([[15, 11, 7], [13, 9, 5]], float)
    Y = np.array([[0.600, 0.605, 0.610], [0.480, 0.485, 0.490]])
    W1 = np.ones((1, 2))
    uv, uu, vv = (a[0] for a in sums(X, Y, W1, False))
    say('\n── 虛構兩人（統計教學 §3.1）：合併迴歸 %+.5f；受試者內 β %+.5f；r_rm %+.3f；受試者間 %+.4f'
        % (stats.linregress(X.ravel(), Y.ravel()).slope, uv / uu, uv / np.sqrt(uu * vv), (Y.mean(1)[0] - Y.mean(1)[1]) / (X.mean(1)[0] - X.mean(1)[1])))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    files, L, R, data = load_all()
    n = len(files)
    rng = np.random.default_rng(SEED)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(NB)])   # 同 v3_surface_slopes.main
    say('n = %d 位，重抽 %d 次（seed %d，第 0 列＝原始資料）' % (n, NB, SEED))

    allres = {}
    for method, path in (('vxm', B.J('models', 'skullstrip_check', 'v3_surface_slopes', 'slopes.csv')),
                         ('ants', B.J('models', 'skullstrip_check', 'v3_surface_slopes', 'slopes_ants.csv'))):
        res = {l: region(*data[method][l], W) for l in L + R}
        allres[method] = res
        check_against_csv(res, L, R, path, method)
        write_region_csv(res, L + R, os.path.join(OUT, 'per_region_%s.csv' % method))

    # ── 每區摘要
    for method in ('vxm', 'ants'):
        res = allres[method]
        say('\n══ %s：每區 ══' % method)
        say('  %-26s %9s %7s %16s %9s %9s %7s %9s %9s %6s' % ('區', '寬鬆β', 'r_rm', 'r_rm 重抽CI', 'p(套件)', '嚴格β', '嚴格r', '合併迴歸', '受試者間', '工具占'))
        for l in L + R:
            o = res[l]
            a, s = o['loose'], o['strict']
            say('  %-26s %+9.5f %+7.3f [%+.3f,%+.3f] %9.1e %+9.5f %+7.3f %+9.5f %+9.5f %5.0f%%' % (
                name(l), a['beta'], a['r'], *a['r_ci'], a['r_p_param'], s['beta'], s['r'], o['pooled_ols'], o['between'], 100 * o['tool_share']))
        rr = np.array([res[l]['loose']['r'] for l in L + R])
        boot_w = np.array([np.diff(res[l]['loose']['r_ci'])[0] for l in L + R])
        par_w = np.array([np.diff(res[l]['loose']['r_ci_param'])[0] for l in L + R])
        say('  r_rm：中位數 %+.3f（範圍 %+.3f～%+.3f）；r_rm 的 CI 寬度 重抽／套件 的中位數 = %.2f'
            % (np.median(rr), rr.min(), rr.max(), np.median(boot_w / par_w)))
        bw = np.array([np.diff(res[l]['loose']['beta_ci'])[0] / np.diff(res[l]['loose']['beta_ci_param'])[0] for l in L + R])
        say('  寬鬆 β 的 CI 寬度 重抽／套件（誤差當獨立）：中位數 %.2f（範圍 %.2f～%.2f）；套件 CI 不含 0、重抽 CI 含 0 的區：%s'
            % (np.median(bw), bw.min(), bw.max(),
               '、'.join(name(l) for l in L + R if (res[l]['loose']['beta_ci_param'][1] < 0 or res[l]['loose']['beta_ci_param'][0] > 0)
                        and not (res[l]['loose']['beta_ci'][1] < 0 or res[l]['loose']['beta_ci'][0] > 0)) or '無'))
        ts = np.array([res[l]['tool_share'] for l in L + R])
        say('  寬鬆 β 分母中「工具平均之間的差」所占比例：中位數 %.0f%%（範圍 %.0f%%～%.0f%%）' % (100 * np.median(ts), 100 * ts.min(), 100 * ts.max()))
        sgn = sum(np.sign(res[l]['pooled_ols']) != np.sign(res[l]['loose']['beta']) for l in L + R)
        say('  合併迴歸與寬鬆 β 反號的區：%d 區；|合併迴歸 − 寬鬆 β| 中位數 %.5f'
            % (sgn, np.median([abs(res[l]['pooled_ols'] - res[l]['loose']['beta']) for l in L + R])))

    # ── 合併
    prow = []
    say('\n══ 合併 ══')
    for method in ('vxm', 'ants'):
        res = allres[method]
        for part, labs in (('32 區', L + R), ('左 16 區', L), ('右 16 區', R)):
            o = pooled(res, labs)
            a, s = o['loose'], o['strict']
            say('  %s %-7s 寬鬆 β %+.5f [%+.5f, %+.5f]  合併 r %+.3f [%+.3f, %+.3f]（若當獨立：[%+.3f, %+.3f]，df %d）'
                % (method, part, a['beta'], *a['beta_ci'], a['r'], *a['r_ci'], *a['r_ci_param'], a['df_param']))
            say('  %s %-7s 嚴格 β %+.5f [%+.5f, %+.5f]  合併嚴格 r %+.3f [%+.3f, %+.3f]'
                % (method, part, s['beta'], *s['beta_ci'], s['r'], *s['r_ci']))
            say('  %s %-7s 每區 β 等權平均 %+.5f；倒數變異數加權 %+.5f；分母權重最大 3 區：%s；分母中工具平均之差占 %.0f%%'
                % (method, part, o['mean_beta_equal'], o['mean_beta_invvar'], '、'.join('%s %.0f%%' % (nm, 100 * w) for nm, w in o['weights_top']),
                   100 * o['tool_share']))
            prow.append([method, part, '%.6f' % a['beta'], *['%.6f' % x for x in a['beta_ci']], '%.4f' % a['r'], *['%.4f' % x for x in a['r_ci']],
                         *['%.4f' % x for x in a['r_ci_param']], '%.6f' % s['beta'], *['%.6f' % x for x in s['beta_ci']],
                         '%.4f' % s['r'], *['%.4f' % x for x in s['r_ci']], '%.6f' % o['mean_beta_equal'], '%.6f' % o['mean_beta_invvar']])
    with open(os.path.join(OUT, 'pooled.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'regions', 'beta_loose', 'lo', 'hi', 'r_pooled', 'r_lo_boot', 'r_hi_boot', 'r_lo_if_independent', 'r_hi_if_independent',
                    'beta_strict', 'lo', 'hi', 'r_strict_pooled', 'lo', 'hi', 'mean_beta_equal_weight', 'mean_beta_inverse_variance'])
        w.writerows(prow)
    say('[OK]', os.path.relpath(os.path.join(OUT, 'pooled.csv'), ROOT))

    # ── 驗證：合併 β ＝ 把「受試者×區」當成 rmcorr 的重複單位、所有區共用一條斜率
    X = np.vstack([data['vxm'][l][0] for l in L + R])
    Y = np.vstack([data['vxm'][l][1] for l in L + R])
    uv, uu, vv = (a[0] for a in sums(X, Y, np.ones((1, X.shape[0])), False))
    say('  驗證：把 受試者數 × 32 = %d 個「受試者×區」各當一個單位、算一次 rmcorr：斜率 %+.6f、r %+.4f（上面 vxm 32 區合併 β、合併 r）'
        % (X.shape[0], uv / uu, uv / np.sqrt(uu * vv)))

    # ── LMM
    lrows = []
    for method in ('vxm', 'ants'):
        lrows += lmm_block(data[method], L, R, allres[method], method)
    with open(os.path.join(OUT, 'lmm.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'regions', 'model', 'beta(res or res_w)', 'model_ci_lo', 'model_ci_hi', 'beta_between', 'optimizer'])
        w.writerows(lrows)
    say('[OK]', os.path.relpath(os.path.join(OUT, 'lmm.csv'), ROOT))

    # ── 兩兩比較
    prs = []
    for method in ('vxm', 'ants'):
        prs += pairs_block(data[method], L, method)
    with open(os.path.join(OUT, 'pairs.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'region', 'pair', 'beta_loose_2tools', 'slope_diff_through_origin', 'r_loose_2tools', 'r_diff_through_origin',
                    'beta_strict_2tools', 'slope_diff_ols', 'r_strict_2tools', 'pearson_diff', 'spearman_diff', 'theil_sen_diff', 'intercept_diff_ols'])
        w.writerows(prs)
    say('[OK]', os.path.relpath(os.path.join(OUT, 'pairs.csv'), ROOT))

    toy()
    open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8').write(LOG.getvalue())
    print('[OK]', os.path.relpath(os.path.join(OUT, 'log.txt'), ROOT))


if __name__ == '__main__':
    main()
