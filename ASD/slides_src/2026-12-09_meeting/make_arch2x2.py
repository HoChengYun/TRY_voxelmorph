"""12/9 簡報 Part 2：v3 架構 2 × 2 的數字 → models\\deck_charts\\1209_arch2x2.json

使用者 12-06：「2 × 2 都放，等單獨 cascade 結果回來再看要怎麼調整」；cascade 單獨（8-B，v3_freesurfer_cascade_rcn）來不及就留白。
只讀 test 的 surface CSV（dice_mean、hd95_mean、sdlogj、jneg_fg_pct；131 位），不跑模型。
- epoch：val 最高那輪（thesis/results/v3.md §2）
- folding = jneg_fg_pct × MNI152 腦內 voxel 數（同 make_params.py）
- 參數量：讀 1209_params.json（make_params.py；同一個架構，v3 與 mixed_v2 相同）
- 配對 Wilcoxon：scipy.stats.wilcoxon（同 make_params.py）
cascade 的 CSV 出現時（models\\v3_freesurfer_cascade_rcn\\surface_XXXX.csv）把 EPOCH 補上、重跑就會填進那一格。

用法：vxm_env\\Scripts\\python ASD\\slides_src\\2026-12-09_meeting\\make_arch2x2.py
"""
import csv
import json
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
MODELS = os.path.join(ROOT, 'models')
CHARTS = os.path.join(MODELS, 'deck_charts')
FG_VOX = 1867705            # MNI152 atlas 非背景 voxel 數（jneg_fg_pct 之分母；同 make_params.py）

# 格 → (實驗名, val 最高那輪, 1209_params.json 的鍵)；epoch 為 None ＝ 還沒結果（留白）
CELLS = {
    'base': ('v3_freesurfer_exp6', 430, 'vxm_svf'),
    'pyr': ('v3_freesurfer_pyramid', 380, 'pyr'),
    'casc': ('v3_freesurfer_cascade_rcn', None, 'casc'),
    'comb': ('v3_freesurfer_cascade_pyramid_rcn', 255, 'comb'),
}
PAIRS = [('pyr', 'base'), ('comb', 'base'), ('comb', 'pyr'), ('casc', 'base'), ('comb', 'casc')]


def read(run, ep):
    p = os.path.join(MODELS, run, 'surface_%04d.csv' % ep)
    with open(p, encoding='utf-8') as f:
        return {r['file']: r for r in csv.DictReader(f)}


def main():
    params = json.load(open(os.path.join(CHARTS, '1209_params.json'), encoding='utf-8'))['models']
    data, out = {}, {'cells': {}, 'pairs': {}}
    for k, (run, ep, pk) in CELLS.items():
        o = {'run': run, 'epoch': ep, 'params': int(params[pk]['params'])}
        if ep is not None:
            d = read(run, ep)
            data[k] = d
            col = lambda c, s=1.0: np.array([float(d[f][c]) * s for f in sorted(d)])
            o.update(n=len(d), dice=float(col('dice_mean').mean()), hd95=float(col('hd95_mean').mean()),
                     sdlogj=float(col('sdlogj').mean()), fold_vox=float(col('jneg_fg_pct', FG_VOX / 100).mean()))
        out['cells'][k] = o
        print('%-5s %-36s ep %s  %s' % (k, run, ep, '' if ep is None else
              'Dice %.4f  HD95 %.3f  SDlogJ %.3f  folding %.1f  n %d' % (o['dice'], o['hd95'], o['sdlogj'], o['fold_vox'], o['n'])))
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        files = sorted(data[a])
        assert files == sorted(data[b]), '%s、%s 受試者不同' % (a, b)
        res = {}
        for m in ('dice_mean', 'hd95_mean', 'sdlogj'):
            x = np.array([float(data[a][f][m]) for f in files])
            y = np.array([float(data[b][f][m]) for f in files])
            res[m] = {'diff': float((x - y).mean()), 'n_a_higher': int((x > y).sum()), 'p': float(wilcoxon(x, y).pvalue)}
        out['pairs'][a + '_' + b] = res
        print('%s − %s：' % (a, b) + '；'.join('%s 差 %+.4f，%d/%d 位前者較高，p = %.3g' % (m, r['diff'], r['n_a_higher'], len(files), r['p'])
                                               for m, r in res.items()))
    out['n'] = out['cells']['base']['n']
    p = os.path.join(CHARTS, '1209_arch2x2.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('寫出', p)


if __name__ == '__main__':
    main()
