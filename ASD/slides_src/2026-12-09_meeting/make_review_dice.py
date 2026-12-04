# -*- coding: utf-8 -*-
"""12/9 簡報第 3 頁（複習 11/25 第 7 頁）加 ANTs SyN（2026-12-04，使用者：表格格子寫兩個數＋Dice 圖加 ANTs 箱）

11/25 的 1125_v3_dice_box.png 每種去頭殼方法兩個箱（affine、配準後）；這張改成三個箱：affine、VoxelMorph、ANTs SyN。
版面、配色、箱形圖畫法照 11/25 的 make_v3.py（直接用它的 box_group、clean、配色，左邊殘留那張也是它畫的，顏色才一致）。
數字另存 1209_review_dice.json 給 build.js 讀：每種方法之 30 結構 Dice、皮質 68 區 Dice（算法同 make_v3.py 的 dk_dice）、folding；
VoxelMorph 之值跟 1125_v3_numbers.json 核對（應相同）。ANTs 之資料＝ASD/v3_ba_deep.load_ants()。
→ models\\deck_charts\\1209_review_dice_box.png、1209_review_dice.json
不改任何既有的程式與資料。用法：python ASD\\slides_src\\2026-12-09_meeting\\make_review_dice.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'ASD'))
sys.path.insert(0, os.path.join(HERE, '..', '2026-11-25_meeting'))
import v3_ba_deep as B                                       # noqa: E402
import make_v3 as V                                          # noqa: E402  （11/25 的圖：box_group、clean、配色）
import matplotlib.pyplot as plt                              # noqa: E402

CH = os.path.join(ROOT, 'models', 'deck_charts')


def main():
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    ref = json.load(open(os.path.join(CH, '1125_v3_numbers.json'), encoding='utf-8'))['model']
    out = {}
    MV, MA = {}, {}
    for t, dn, col in V.TOOLS:
        MV[t] = V.load_model(t)
        MA[t] = B.load_ants(t)
        assert MV[t]['files'] == MA[t]['files'], t           # 同一批人、同一個順序（兩邊都是排序過的檔名）
        dk = sorted(int(k[2:]) for k in MA[t] if k.startswith('d_'))
        assert len(dk) == 68
        vx = {'dice30': float(MV[t]['dice'].mean()), 'dk_dice': float(np.mean([np.nanmean(MV[t]['d_%d' % l]) for l in dk]))}
        an = {'dice30': float(MA[t]['dice30'].mean()), 'dk_dice': float(np.mean([np.nanmean(MA[t]['d_%d' % l]) for l in dk])),
              'aff': float(MA[t]['dice30_aff'].mean())}
        # VoxelMorph 跟 11/25 的數字核對；affine 兩邊同一份
        assert abs(vx['dice30'] - ref[t]['dice']) < 1e-12 and abs(vx['dk_dice'] - ref[t]['dk_dice']) < 1e-12, t
        assert abs(an['aff'] - ref[t]['aff']) < 1e-12, t
        out[t] = {'vxm': vx, 'ants': an}
        print('%-10s affine %.4f | VoxelMorph 30 結構 %.4f、皮質 68 區 %.4f | ANTs 30 結構 %.4f、皮質 68 區 %.4f'
              % (t, an['aff'], vx['dice30'], vx['dk_dice'], an['dice30'], an['dk_dice']))

    # ── 圖：每種去頭殼方法三個箱（affine、VoxelMorph、ANTs SyN），同 11/25 那張的畫法
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    V.clean(ax)
    for i, (t, dn, col) in enumerate(V.TOOLS):
        x0 = i * 4.0
        V.box_group(ax, x0, MV[t]['aff'], V.GRAY, 0.905)
        V.box_group(ax, x0 + 1, MV[t]['dice'], col, 0.905)
        V.box_group(ax, x0 + 2, MA[t]['dice30'], col, 0.905)
    ax.set_xticks([i * 4.0 + j for i in range(len(V.TOOLS)) for j in (0, 1, 2)])
    ax.set_xticklabels(['Affine', 'VoxelMorph', 'ANTs'] * len(V.TOOLS), fontsize=8.5, color=V.MUTED)
    for i, (_, dn, col) in enumerate(V.TOOLS):
        ax.text(i * 4.0 + 1, -0.13, dn, ha='center', va='top', fontsize=12, fontweight='bold', color=col,
                transform=ax.get_xaxis_transform())
    ax.set_ylim(0.6, 0.93)
    ax.set_xlim(-0.8, (len(V.TOOLS) - 1) * 4.0 + 2.8)
    ax.set_ylabel('Dice（30 個結構平均）', color=V.MUTED, fontsize=10)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.96, bottom=0.2)
    p = os.path.join(CH, '1209_review_dice_box.png')
    fig.savefig(p, dpi=200, facecolor='white')
    plt.close(fig)
    print('[OK]', p)
    p = os.path.join(CH, '1209_review_dice.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[OK]', p)


if __name__ == '__main__':
    main()
