# -*- coding: utf-8 -*-
"""把論文候選圖從各處複製到 thesis_fig\\candidates\\（依章節分資料夾），並產生總覽縮圖 _overview_<章>.png
（2026-12-02 起。來源圖更新後重跑這支即可同步；candidates\\ 裡的圖不要直接改。）

清單 = 下面 FIGS（與 README.md 的表同一份；改清單兩邊都要改）。
用法：python thesis_fig\\candidates\\collect.py
"""
import os
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
M = os.path.join(ROOT, 'models')
DC = os.path.join(M, 'deck_charts')
sys.stdout.reconfigure(encoding='utf-8')

# (子資料夾, 新檔名, 來源)
FIGS = [
    ('ch3_methods', 'M01_pipeline.png', os.path.join(DC, '1111_p1_pipeline.png')),
    ('ch3_methods', 'M02_masks.png', os.path.join(DC, '1111_p1_masks.png')),
    ('ch3_methods', 'M03_residue_def.png', os.path.join(DC, '1125_v3_residue_demo.png')),
    ('ch3_methods', 'M04_dk_atlas.png', os.path.join(DC, '1125_v3_dk_atlas.png')),
    ('ch3_methods', 'M05_surface32_L.png', os.path.join(DC, '1125_v3_surface_sel_L.png')),
    ('ch3_methods', 'M05_surface32_R.png', os.path.join(DC, '1125_v3_surface_sel_R.png')),
    ('ch3_methods', 'M06_metrics.png', os.path.join(DC, '1014_metric_demo.png')),

    ('ch4a_arch', 'A01_dice_per_subject.png', os.path.join(DC, '1028_arch_2x2.png')),
    ('ch4a_arch', 'A02_dice_per_structure.png', os.path.join(DC, '1028_try_box.png')),
    ('ch4a_arch', 'A03_qualitative_2x2.png', os.path.join(DC, '1111_p3_deform_cor.png')),
    ('ch4a_arch', 'A03b_qualitative_all.png', os.path.join(DC, '1028_try_errgrid.png')),
    ('ch4a_arch', 'A04_params_vs_dice.png', os.path.join(DC, '1209_params_scatter.png')),
    ('ch4a_arch', 'A05_c2f_levels.png', os.path.join(DC, '1028_try_c2f.png')),
    ('ch4a_arch', 'A06_ablation_stage.png', os.path.join(M, 'combo_ablation', 'stage.png')),
    ('ch4a_arch', 'A07_lambda.png', os.path.join(DC, '1028_try_lambda.png')),
    ('ch4a_arch', 'A08_train_curves.png', os.path.join(DC, '1028_train_curves.png')),
    ('ch4a_arch', 'A09_bg_folding.png', os.path.join(DC, '1028_bgfold.png')),
    ('ch4a_arch', 'A10_folding_regions.png', os.path.join(M, 'folding_check', 'folding_regions.png')),

    ('ch4b_skullstrip', 'S01_residue_and_cut.png', os.path.join(DC, '1125_v3_mask_box.png')),
    ('ch4b_skullstrip', 'S02_dice_box.png', os.path.join(DC, '1125_v3_dice_box.png')),
    ('ch4b_skullstrip', 'S03_ba_dice30.png', os.path.join(M, 'skullstrip_check', 'v3_ba', 'v3_ba_dice30.png')),
    ('ch4b_skullstrip', 'S04_region_dice.png', os.path.join(DC, '1209_region_dice.png')),
    ('ch4b_skullstrip', 'S05_region_dice_all68.png', os.path.join(DC, '1209_region_dice_all68.png')),
    ('ch4b_skullstrip', 'S06_effect_forest.png', os.path.join(DC, '1209_effect_forest.png')),
    ('ch4b_skullstrip', 'S07_effect_scatter.png', os.path.join(DC, '1209_effect_scatter.png')),
    ('ch4b_skullstrip', 'S08_residue_diff_map.png', os.path.join(DC, '1125_v3_map_diff.png')),
    ('ch4b_skullstrip', 'S09_vxm_vs_ants_r.png', os.path.join(M, 'skullstrip_check', 'v3_ants', 'v3_ants_region_r.png')),
    ('ch4b_skullstrip', 'S10_ants_groups.png', os.path.join(M, 'skullstrip_check', 'v3_ants', 'v3_ants_groups.png')),
    ('ch4b_skullstrip', 'S11_ba_groups.png', os.path.join(M, 'skullstrip_check', 'v3_ba', 'v3_ba_groups.png')),

    ('ch5_discussion', 'D01_rcn_atlas_brightness.png', os.path.join(DC, '1111_rcn_mech.png')),
    ('ch5_discussion', 'D02_dice_struct_repro.png', os.path.join(DC, '1111_dice_struct_box.png')),
]


def overview(sub, items):
    W, H, NC = 520, 300, 4
    font = ImageFont.truetype(r'C:\Windows\Fonts\msjh.ttc', 18)
    nr = (len(items) + NC - 1) // NC
    sheet = Image.new('RGB', (W * NC, (H + 30) * nr), 'white')
    d = ImageDraw.Draw(sheet)
    for i, (name, path) in enumerate(items):
        im = Image.open(path).convert('RGB')
        im.thumbnail((W - 12, H - 6))
        x, y = (i % NC) * W, (i // NC) * (H + 30)
        sheet.paste(im, (x + 6, y + 30))
        d.text((x + 6, y + 5), name, fill='black', font=font)
    p = os.path.join(HERE, '_overview_%s.png' % sub)
    sheet.save(p)
    return p


def main():
    by = {}
    missing = []
    for sub, name, src in FIGS:
        if not os.path.exists(src):
            missing.append(src)
            continue
        os.makedirs(os.path.join(HERE, sub), exist_ok=True)
        dst = os.path.join(HERE, sub, name)
        shutil.copy2(src, dst)
        by.setdefault(sub, []).append((name, dst))
    for sub, items in by.items():
        print('%-16s %2d 張  總覽 %s' % (sub, len(items), os.path.basename(overview(sub, items))))
    for m in missing:
        print('[!] 找不到', m)


if __name__ == '__main__':
    main()
