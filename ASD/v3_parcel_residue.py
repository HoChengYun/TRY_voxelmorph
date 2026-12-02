# -*- coding: utf-8 -*-
"""v3 三種去頭殼工具：皮質 68 區（aparc+aseg）的 Dice，以及去頭殼殘留落在哪一區旁邊（2026-11-22，給 11/25 簡報）。

老師 10/29 紅字 p17：「之後看 FreeSurfer 其他 label 檔，看殘留體積 vs Dice 比較靠近哪一部分沒切乾淨」。
使用者 11-22：「有了 aparc+aseg 標籤可以看到更小區域，也就是可以知道殘留物對附近的小區有何影響」；tigerbx 還沒做完，之後補跑同一支。

每位受試者（v3 的 test 131 位；affine 後的 atlas 空間，1 voxel = 1 mm³），每一套工具用自己的資料與模型：
  1. Dice（算法同 ASD/test_dice.py：模型 registration=True 的 flow、標籤最近鄰搬、Dice 公式相同）
     - 皮質 68 區（DK：1001～1035、2001～2035，沒有 1004／2004）各一個，標籤不併
     - 30 個結構（皮質併回 3／42，同 test_dice.py --merge-cortex）的平均：拿來跟 dice_<epoch>.csv 對答案
     - affine 起點（不搬）兩種都算
  2. 殘留（定義同 ASD/skullstrip_volume.py 的 make_ball／measure_volume，10/14 簡報用的那一個）
     球 = seg > 0 做半徑 5 mm 的 closing 再補洞；殘留 = 球外、影像 > 0 的 voxel；
     每個殘留點分給離它最近的有標 voxel 的標籤（同 measure_volume 的 lab）→ 每一區旁邊的殘留體積（mm³）
     標籤是 aparc+aseg，所以最近的結構會落到皮質 68 區的某一區（顱底那邊的會落到小腦、腦幹等）

輸出 models/skullstrip_check/v3_parcels/<工具>.csv：每人一列
  file、dice30、dice30_aff、res_total、d_<區>（配準後 Dice）、a_<區>（affine Dice）、r_<標籤>（最近的是這個標籤的殘留體積，atlas 有的 110 種都記）

用法（筆電；test 131 位一套約 9 分鐘）
  python ASD\\v3_parcel_residue.py                       # 有模型的工具都跑（models\\v3_<工具>_exp6）
  python ASD\\v3_parcel_residue.py --tools tigerbx        # tigerbx 練完、評估完再補
  python ASD\\v3_parcel_residue.py --tools freesurfer --limit 2   # 試跑
epoch 自動用 dice_curve_val.csv 裡 val Dice 最高的那一輪（同挑 test 用的那一顆）。

--mask-only（11-22 加；不跑模型，只讀資料，一套約 7 分鐘）：殘留（切太少）＋被切掉的腦（切太多），tigerbx 還沒有模型也能算。
  殘留同上（residue()）；被切掉 = 該區有標（FreeSurfer aparc+aseg）、但去頭殼後影像為 0 的 voxel（affine 後的 atlas 空間）。
  輸出 <工具>_mask.csv：file、res_total、cut_total、r_<標籤>、c_<標籤>（atlas 有的 110 種都記）。
  起因：顳極 FreeSurfer 旁邊殘留較多、Dice 卻較高（123/131 位），懷疑 SynthStrip 把顳極切掉一塊。
"""
import os
import sys
import csv
import glob
import time
import argparse
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault('NEURITE_BACKEND', 'pytorch')
os.environ.setdefault('VXM_BACKEND', 'pytorch')
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'voxelmorph-code'))
sys.stdout.reconfigure(encoding='utf-8')
DATA_ROOT = r'D:\MyHome\MRI\Cdisk_voxelmorph'   # 資料都放 D 槽（11-18 起，筆電）
if not os.path.isdir(DATA_ROOT):
    DATA_ROOT = os.path.join(ROOT, 'data')      # 其他機器（AI）：repo 底下的 data\
J = lambda *p: os.path.join(ROOT, *p)           # noqa: E731

TOOLS = ['freesurfer', 'synthstrip', 'tigerbx']
ATLAS = J('IXI', 'atlas_mni152_09c_v3.npz')
ATLAS_SEG = J('IXI', 'atlas_mni152_09c_v3_seg_aparc+aseg.npz')
LABELS30 = J('voxelmorph-code', 'data', 'labels.npz')
OUT_DIR = J('models', 'skullstrip_check', 'v3_parcels')
CLOSE_R = 5                                    # 同 skullstrip_volume.py 的 CLOSE_R
NL = 3000                                      # 標籤編號上限（aparc+aseg 最大 2035）

# DK 分區名稱（FreeSurferColorLUT；左 10xx、右 20xx，後兩位相同）
DK_NAME = {1: 'bankssts', 2: 'caudalanteriorcingulate', 3: 'caudalmiddlefrontal', 5: 'cuneus', 6: 'entorhinal',
           7: 'fusiform', 8: 'inferiorparietal', 9: 'inferiortemporal', 10: 'isthmuscingulate', 11: 'lateraloccipital',
           12: 'lateralorbitofrontal', 13: 'lingual', 14: 'medialorbitofrontal', 15: 'middletemporal',
           16: 'parahippocampal', 17: 'paracentral', 18: 'parsopercularis', 19: 'parsorbitalis', 20: 'parstriangularis',
           21: 'pericalcarine', 22: 'postcentral', 23: 'posteriorcingulate', 24: 'precentral', 25: 'precuneus',
           26: 'rostralanteriorcingulate', 27: 'rostralmiddlefrontal', 28: 'superiorfrontal', 29: 'superiorparietal',
           30: 'superiortemporal', 31: 'supramarginal', 32: 'frontalpole', 33: 'temporalpole', 34: 'transversetemporal',
           35: 'insula'}


def dk_name(lab):
    return ('lh-' if lab < 2000 else 'rh-') + DK_NAME[lab % 1000]


def merge(s):
    """皮質 68 區併回 3／42（同 test_dice.py 的 prep_seg --merge-cortex）。"""
    s = s.copy()
    s[(s >= 1000) & (s < 2000)] = 3
    s[(s >= 2000) & (s < 3000)] = 42
    return s


def dice_all(a, b, labs):
    """每個標籤的 Dice，跟 test_dice.py 的 dice() 相同（兩邊都沒有時 nan），用 bincount 一次算完。"""
    ca = np.bincount(a.ravel(), minlength=NL)
    cb = np.bincount(b.ravel(), minlength=NL)
    ci = np.bincount(a[a == b].ravel(), minlength=NL)
    s = (ca[labs] + cb[labs]).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s > 0, 2.0 * ci[labs] / s, np.nan)


def residue(vol, seg, r=CLOSE_R):
    """同 skullstrip_volume.py：make_ball（5 mm closing＋補洞）、殘留 = 球外且 vol > 0、最近的有標結構。
    第一次 distance transform 同時拿距離（做 closing）跟最近點（分給哪一區），結果跟 make_ball／measure_volume 相同。"""
    brain = seg > 0
    dist_b, ind_b = ndi.distance_transform_edt(~brain, return_indices=True)
    ball = ndi.binary_fill_holes((ndi.distance_transform_edt(dist_b <= r) > r) | brain)
    res = (~ball) & (vol > 0)
    lab = seg[tuple(ind_b[:, res])]
    return np.bincount(lab, minlength=NL), int(res.sum())


def best_epoch(exp):
    rows = list(csv.DictReader(open(J('models', exp, 'dice_curve_val.csv'), encoding='utf-8')))
    b = max(rows, key=lambda x: float(x['dice_mean']))            # 同分取第一個（max 的行為）
    return '%04d' % int(b['epoch'])


def read_ref(path):
    if not os.path.exists(path):
        return {}
    return {r['file']: float(r['dice_mean']) for r in csv.DictReader(open(path, encoding='utf-8'))}


def mask_only(args):
    """殘留（residue()，同主流程）與被遮罩切掉的 voxel（有標 seg > 0 但影像為 0）。不跑模型。"""
    atlas_seg = np.load(ATLAS_SEG)['seg'].astype(np.int32)
    all_labs = np.array(sorted(int(x) for x in np.unique(atlas_seg) if x > 0))
    os.makedirs(OUT_DIR, exist_ok=True)
    tools = args.tools or [t for t in TOOLS if os.path.isdir(os.path.join(DATA_ROOT, 'v3_%s_preprocessed' % t, args.split))]
    for tool in tools:
        files = sorted(glob.glob(os.path.join(DATA_ROOT, 'v3_%s_preprocessed' % tool, args.split, '*.npz')))
        if args.limit:
            files = files[:args.limit]
        rows = []
        t0 = time.time()
        for i, f in enumerate(files):
            d = np.load(f)
            vol = d['vol'].astype(np.float32)
            seg = d['seg'].astype(np.int32)
            rc, tot = residue(vol, seg)
            cc = np.bincount(seg[(seg > 0) & (vol == 0)], minlength=NL)
            r = {'file': os.path.basename(f), 'res_total': tot, 'cut_total': int(cc.sum())}
            for lab in all_labs:
                r['r_%d' % lab] = int(rc[lab])
            for lab in all_labs:
                r['c_%d' % lab] = int(cc[lab])
            rows.append(r)
            if (i + 1) % 20 == 0:
                print('  %s %d/%d（%.1f 秒/位）' % (tool, i + 1, len(files), (time.time() - t0) / (i + 1)), flush=True)
        out = os.path.join(OUT_DIR, '%s_mask%s.csv' % (tool, '' if args.split == 'test' else '_' + args.split))
        with open(out, 'w', newline='', encoding='utf-8') as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        rt = np.array([r['res_total'] for r in rows]) / 1000
        ct = np.array([r['cut_total'] for r in rows]) / 1000
        print('== %s：%d 位，殘留中位數 %.0f cm³、被切掉中位數 %.1f cm³（最多 %.1f）-> %s（%.1f 分鐘）'
              % (tool, len(rows), np.median(rt), np.median(ct), ct.max(), out, (time.time() - t0) / 60), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tools', nargs='+', choices=TOOLS, default=None, help='不給 = 有模型的都跑')
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=0, help='只跑前幾位（試跑用）')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--mask-only', action='store_true', help='只算殘留與被遮罩切掉的 voxel（不跑模型）')
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.mask_only:
        return mask_only(args)

    import torch
    import voxelmorph as vxm
    from arch import load_model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    atlas_vol = np.load(ATLAS)['vol'].astype(np.float32)
    atlas_seg = np.load(ATLAS_SEG)['seg'].astype(np.int32)
    atlas30 = merge(atlas_seg)
    l30 = np.load(LABELS30)['labels'].astype(int)
    all_labs = np.array(sorted(int(x) for x in np.unique(atlas_seg) if x > 0))
    dk = np.array([x for x in all_labs if 1000 < x < 3000 and x % 1000 != 0])
    assert len(dk) == 68, len(dk)
    atlas_t = torch.from_numpy(atlas_vol)[None, None].to(device)
    warp_nn = vxm.torch.layers.SpatialTransformer(atlas_vol.shape, mode='nearest').to(device)
    os.makedirs(OUT_DIR, exist_ok=True)

    tools = args.tools or [t for t in TOOLS if os.path.isdir(J('models', 'v3_%s_exp6' % t))]
    for tool in tools:
        exp = 'v3_%s_exp6' % tool
        ep = best_epoch(exp)
        mp = J('models', exp, '%s.pt' % ep)
        files = sorted(glob.glob(os.path.join(DATA_ROOT, 'v3_%s_preprocessed' % tool, args.split, '*.npz')))
        if args.limit:
            files = files[:args.limit]
        print('== %s：模型 %s（val 最高的一輪），%s %d 位，裝置 %s' % (tool, mp, args.split, len(files), device), flush=True)
        model = load_model(mp, device)
        model.to(device)
        model.eval()
        ref = read_ref(J('models', exp, 'dice_%s.csv' % ep)) if args.split == 'test' else {}
        ref_aff = read_ref(J('models', exp, 'dice_baseline.csv')) if args.split == 'test' else {}

        rows = []
        t0 = time.time()
        for i, f in enumerate(files):
            d = np.load(f)
            vol = d['vol'].astype(np.float32)
            seg = d['seg'].astype(np.int32)
            with torch.no_grad():
                _, flow = model(torch.from_numpy(vol)[None, None].to(device), atlas_t, registration=True)
                sw = warp_nn(torch.from_numpy(seg.astype(np.float32))[None, None].to(device), flow.float())
            sw = sw[0, 0].cpu().numpy()
            frac = float(np.abs(sw - np.round(sw)).max())
            if frac > 1e-4:
                sys.exit('[X] 搬完的標籤出現非整數值（%.4g）' % frac)
            sw = np.round(sw).astype(np.int32)

            name = os.path.basename(f)
            r = {'file': name,
                 'dice30': float(np.nanmean(dice_all(merge(sw), atlas30, l30))),
                 'dice30_aff': float(np.nanmean(dice_all(merge(seg), atlas30, l30)))}
            cnt, tot = residue(vol, seg)
            r['res_total'] = tot
            for lab, v in zip(dk, dice_all(sw, atlas_seg, dk)):
                r['d_%d' % lab] = float(v)
            for lab, v in zip(dk, dice_all(seg, atlas_seg, dk)):
                r['a_%d' % lab] = float(v)
            for lab in all_labs:
                r['r_%d' % lab] = int(cnt[lab])
            rows.append(r)
            chk = ''
            if name in ref:
                chk = '  對答案 30 結構 %.4f（CSV %.4f）、affine %.4f（CSV %.4f）' % (
                    r['dice30'], ref[name], r['dice30_aff'], ref_aff.get(name, np.nan))
            print('  [%3d/%d] %-14s 殘留 %6.1f cm³%s  (%.1f 秒/位)'
                  % (i + 1, len(files), name, tot / 1000, chk, (time.time() - t0) / (i + 1)), flush=True)

        out = os.path.join(OUT_DIR, '%s%s.csv' % (tool, '' if args.split == 'test' else '_' + args.split))
        if args.limit:
            out = out.replace('.csv', '_limit%d.csv' % args.limit)
        with open(out, 'w', newline='', encoding='utf-8') as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if ref:
            a = np.array([r['dice30'] - ref[r['file']] for r in rows])
            b = np.array([r['dice30_aff'] - ref_aff[r['file']] for r in rows]) if ref_aff else np.array([np.nan])
            print('  對答案（跟 test_dice.py 的 CSV）：配準後 30 結構 每位最大差 %.2g、平均差 %.2g；affine 最大差 %.2g'
                  % (np.abs(a).max(), a.mean(), np.nanmax(np.abs(b))))
        print('  -> %s（%.1f 分鐘）' % (out, (time.time() - t0) / 60), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
