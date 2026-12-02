# -*- coding: utf-8 -*-
"""11/25 meeting（架構說明：RCN → DWP → 合併 → 四項細節）的數字 → models\\deck_charts\\1125_numbers.json

全部從 CSV、.pt、stage.json 算，不手打（同 11-11 的 make_p3.py）：
- test Dice、folding：dice_<epoch>.csv（folding = jneg_fg_pct × MNI152 腦內 voxel 數）
- HD95、SDlogJ：surface_<epoch>.csv（test_dice.py --surface）
- 參數量：arch.load_model() 讀 .pt 後 sum(p.numel())
- 兩級拆開（第 1 級後 Dice、各級在 1/16 層的位移）：models\\combo_ablation\\stage.json（ASD/analyze_combo_ablation.py）
- 配對 Wilcoxon：test 51 位逐人配對
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
J = lambda *p: os.path.join(ROOT, *p)     # noqa: E731
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, J('ASD'))
sys.path.insert(0, J('voxelmorph-code'))
os.environ.setdefault('NEURITE_BACKEND', 'pytorch')
os.environ.setdefault('VXM_BACKEND', 'pytorch')
FG_VOX = 1867705            # MNI152 atlas 非背景 voxel 數（同 11-11 style.py）

# key：(models 子資料夾, val 挑出的 epoch)
RUNS = {
    'svf': ('mix_exp6', '0190'),                          # VoxelMorph（SVF）
    'casc': ('mix_cascade_rcn', '0195'),                  # RCN（cascade 2 級）
    'pyr': ('mix_pyramid_dwp', '0205'),                   # DWP（coarse-to-fine）
    'comb_old': ('mix_cascade_pyramid', '0140'),          # 合併，四項皆不開（第 1 次）
    'rep2': ('mix_cascade_pyramid_rep2', '0250'),         # 合併，四項皆不開（重新訓練）
    'rcn': ('mix_cascade_pyramid_rcn', '0200'),           # 合併，開 ①②
    'dwp': ('mix_cascade_pyramid_dwp', '0215'),           # 合併，開 ③④（④ 在第 2 級）
    'both': ('mix_cascade_pyramid_rcn_dwp', '0155'),      # 合併，開 ①②③④（④ 在第 2 級）
    'ms1': ('mix_cascade_pyramid_dwp_ms1', '0195'),       # 合併，開 ③④（④ 在第 1 級）
}


def read_csv(p):
    return {r['file']: r for r in csv.DictReader(open(p, encoding='utf-8'))}


def n_params(name, ep):
    from arch import load_model
    m = load_model(J('models', name, '%s.pt' % ep), 'cpu')
    return int(sum(p.numel() for p in m.parameters()))


def main():
    per = {}            # key -> {'dice': [...], 'hd95': [...], 'sdlogj': [...]}（依受試者排序）
    out = {}
    files = None
    for k, (name, ep) in RUNS.items():
        d = read_csv(J('models', name, 'dice_%s.csv' % ep))
        s = read_csv(J('models', name, 'surface_%s.csv' % ep))
        if files is None:
            files = sorted(d)
        assert sorted(d) == files and sorted(s) == files, k
        dice = np.array([float(d[f]['dice_mean']) for f in files])
        # surface 重算的 Dice 要跟 test CSV 一致（11-18 手冊 §31.14.4 核對過，這裡再核一次）。
        # 兩份常在不同台 GPU 上算（AI／筆電），每位最多差 0.0002（實測），平均差 < 2e-5
        sd = np.array([float(s[f]['dice_mean']) for f in files])
        assert np.abs(dice - sd).max() < 5e-4 and abs(dice.mean() - sd.mean()) < 1e-4, k
        per[k] = {'dice': dice,
                  'hd95': np.array([float(s[f]['hd95_mean']) for f in files]),
                  'sdlogj': np.array([float(s[f]['sdlogj']) for f in files])}
        # mix_exp6 的 dice CSV（10-04）早於 jneg_fg_pct 欄（10-07 加），改讀 surface CSV 同名欄
        src = d if 'jneg_fg_pct' in d[files[0]] else s
        fold = np.mean([float(src[f]['jneg_fg_pct']) for f in files]) / 100 * FG_VOX
        out[k] = {'run': name, 'epoch': int(ep), 'dice': float(dice.mean()),
                  'hd95': float(per[k]['hd95'].mean()), 'sdlogj': float(per[k]['sdlogj'].mean()),
                  'fold_vox': float(fold), 'params': n_params(name, ep)}
        print('%-9s %-30s Dice %.4f  HD95 %.2f  SDlogJ %.3f  folding %.1f  params %d'
              % (k, name, out[k]['dice'], out[k]['hd95'], out[k]['sdlogj'], fold, out[k]['params']))

    base = read_csv(J('models', 'mix_exp6', 'dice_baseline.csv'))
    assert sorted(base) == files
    out['affine'] = {'dice': float(np.mean([float(base[f]['dice_mean']) for f in files]))}
    out['n'] = len(files)

    def pair(a, b, key='dice', better='high'):
        x, y = per[a][key], per[b][key]
        n = int(np.sum(x > y) if better == 'high' else np.sum(x < y))
        return {'n': n, 'p': float(wilcoxon(x, y).pvalue), 'diff': float(np.mean(x - y))}

    out['pairs'] = {
        'casc_svf': pair('casc', 'svf'), 'pyr_svf': pair('pyr', 'svf'), 'casc_pyr': pair('casc', 'pyr'),
        'ms1_svf': pair('ms1', 'svf'), 'ms1_casc': pair('ms1', 'casc'), 'ms1_pyr': pair('ms1', 'pyr'),
        'rep2_old': pair('rep2', 'comb_old'), 'old_rep2': pair('comb_old', 'rep2'),
        'rcn_rep2': pair('rcn', 'rep2'), 'dwp_rep2': pair('dwp', 'rep2'), 'both_rep2': pair('both', 'rep2'),
        'ms1_rep2': pair('ms1', 'rep2'), 'ms1_dwp': pair('ms1', 'dwp'), 'ms1_both': pair('ms1', 'both'),
        'ms1_rcn': pair('ms1', 'rcn'),
        'ms1_dwp_hd95': pair('ms1', 'dwp', 'hd95', 'low'), 'ms1_rep2_hd95': pair('ms1', 'rep2', 'hd95', 'low'),
        'rcn_rep2_hd95': pair('rcn', 'rep2', 'hd95', 'low'),
    }

    # 兩級拆開：lv1／lv2 是每一層合成後的總形變（腦內平均 mm），順序 1/16、1/8、1/4、1/2、1
    st = json.load(open(J('models', 'combo_ablation', 'stage.json'), encoding='utf-8'))
    out['stage'] = {}
    for k in ('rep2', 'rcn', 'dwp', 'both', 'ms1'):
        o = st[k]
        assert abs(np.mean(o['d2']) - out[k]['dice']) < 2e-4, k      # 兩級後 = test Dice
        out['stage'][k] = {'d1': float(np.mean(o['d1'])), 'u1': float(np.mean(o['u1'])), 'u2': float(np.mean(o['u2'])),
                           's1_16': float(o['lv1'][0]), 's2_16': float(o['lv2'][0]),
                           's2_fine': float(o['lv2'][4] - o['lv2'][2])}
    for k, v in out['stage'].items():
        print('stage %-5s 第1級後 %.4f  第1級@1/16 %.2f  第2級@1/16 %.2f  |φ1| %.2f  |φ2| %.2f'
              % (k, v['d1'], v['s1_16'], v['s2_16'], v['u1'], v['u2']))
    for k, v in out['pairs'].items():
        print('pair %-16s %2d/%d  p = %.4g  diff %+.4f' % (k, v['n'], len(files), v['p'], v['diff']))

    p = J('models', 'deck_charts', '1125_numbers.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)


if __name__ == '__main__':
    main()
