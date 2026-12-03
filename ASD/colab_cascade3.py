#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Colab 上的 v3_freesurfer_cascade3_rcn 一條龍（操作單 ASD/指令_colab_cascade3.md，2026-12-03）。

    訓練（串 3 顆 VoxelMorph、--rcn，其餘同 v3_freesurfer_cascade_rcn，500 輪；要 A100 或 L4）
    → val 掃描（每 5 輪一點、共 101 點，分兩半，各存一個 CSV）
    → 挑 val Dice 最高的 epoch → test（含 --surface）

val、test 只在 T4 這類 < 20 GB 的卡上跑（2026-12-03 使用者）：推論只要約 7.6 GB，時間大多花在 CPU（Dice、Jacobian），
放在 A100 上每小時約 5.4 個運算單元、T4 約 1.2 個。所以在 A100／L4 上練完就停下來，換 T4 再跑同一格；
真的要在大卡上接著掃，加 --eval-here。

斷線後重開 runtime、重跑操作單的儲存格就好：已經做完的步驟會跳過，訓練從 Drive 上最新的 .pt 接著練
（最新那顆讀不進來就退一顆；接著練時 Adam 的狀態會重設，跟專案以前的 --resume 一樣）。
訓練、評估都直接呼叫 ASD/train_arch.py、ASD/test_dice.py，這支只負責排順序，不改任何計算。

不用 ASD/run_train.py 的原因：它把模型寫到 repo 底下的 models\\，--resume 還會覆蓋 log。
進度另外記在 Drive 的 log/<實驗名>_pipeline.txt。
"""
import os
import sys
import csv
import glob
import shutil
import datetime
import subprocess

import torch

EXP = 'v3_freesurfer_cascade3_rcn'
EPOCHS = 500
EVAL_EVERY = 5                       # val 每 5 輪一點，同 v3_freesurfer_exp6、合併版（指令_v3_skullstrip.md 7-3）
REPO = '/content/TRY_voxelmorph'
DATA = '/content/data/v3_freesurfer_preprocessed'
DRIVE = '/content/drive/MyDrive/vxm_colab'
MD = os.path.join(DRIVE, 'models', EXP)
LOGDIR = os.path.join(DRIVE, 'log')
ATLAS = os.path.join(REPO, 'IXI', 'atlas_mni152_09c_v3.npz')
ATLAS_SEG = os.path.join(DRIVE, 'atlas_mni152_09c_v3_seg_aparc+aseg.npz')    # 這個沒進 git，跟資料一起傳上 Drive
VSCAN = '/content/vscan'             # val 掃描時把要掃的 .pt 複製到本機
EVAL_MAX_GB = 20                     # val、test 只在顯存小於這個的卡上跑（T4 15 GB）；--eval-here 可以不管這條
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=os.path.join(REPO, 'voxelmorph-code'),
           PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')

# 跟 v3_freesurfer_cascade_rcn（指令_v3_skullstrip.md 8-B）只差 --n-cascades 3
TRAIN_ARGS = ['--epochs', str(EPOCHS), '--steps-per-epoch', '100', '--gpu', '0',
              '--image-loss', 'ncc', '--lambda', '1.0', '--int-steps', '7', '--int-downsize', '1',
              '--arch', 'cascade', '--n-cascades', '3', '--stage', 'vxm', '--rcn']


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def say(msg):
    line = '[%s] %s' % (now(), msg)
    print(line, flush=True)
    with open(os.path.join(LOGDIR, EXP + '_pipeline.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run(cmd, log):
    """跑一個指令，輸出附加到 log（Drive 上），回傳 return code。"""
    with open(log, 'a', encoding='utf-8') as f:
        f.write('\n# [%s] %s\n' % (now(), ' '.join(cmd)))
        f.flush()
        return subprocess.run(cmd, cwd=REPO, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode


def gpu_info():
    """(卡名, 顯存 GB)。用 nvidia-smi 查，這支程式自己不碰 CUDA（不然會一直佔著一塊顯存）。"""
    line = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                                   text=True).splitlines()[0]
    name, mib = line.rsplit(',', 1)
    return name.strip(), float(mib) / 1024


def latest_ok():
    """Drive 上最新、而且讀得進來的 .pt（存到一半斷線的那顆會讀不進來）；一顆都沒有就回傳 None。"""
    for p in sorted(glob.glob(os.path.join(MD, '[0-9]' * 4 + '.pt')), reverse=True):
        try:
            torch.load(p, map_location='cpu')          # 同 ASD/arch.py 的 load_model()；讀到 CPU，不碰 CUDA
            return p
        except Exception as e:                          # noqa: BLE001
            say('[!] %s 讀不進來（%s），改用前一顆；接著練時會重新存' % (os.path.basename(p), type(e).__name__))
    return None


def train():
    """回傳 True = 500 輪都練完了。"""
    final = os.path.join(MD, '%04d.pt' % EPOCHS)        # train_arch.py 練完最後一輪才存這顆
    p = latest_ok()
    if p == final:
        say('訓練已經完成（%s 在）' % os.path.basename(final))
        return True
    gpu, gb = gpu_info()
    if gb < 20:
        say('[X] 分到 %s（%.0f GB），串 3 顆放不下（全尺寸約 25 GB）。換 A100 或 L4 再重跑。' % (gpu, gb))
        return False
    cmd = [PY, os.path.join('ASD', 'train_arch.py'), os.path.join(DATA, 'train'),
           '--atlas', ATLAS, '--model-dir', MD] + TRAIN_ARGS
    if gb < 30:                                           # L4（24 GB）：省顯存模式，數字一樣、慢約 1.24 倍
        cmd.append('--grad-checkpoint')
    ep = None
    if p:
        ep = int(os.path.basename(p)[:4])
        cmd += ['--load-model', p, '--initial-epoch', str(ep)]

    script = os.path.join(LOGDIR, EXP + '_script.txt')
    first = not os.path.exists(script)
    with open(script, 'a', encoding='utf-8') as f:       # 專案慣例：每次下的指令都留紀錄
        if first:
            n_tr = len(glob.glob(os.path.join(DATA, 'train', '*.npz')))
            f.write('# %s 訓練指令記錄（ASD/colab_cascade3.py 產生，每次開跑或接著練各記一筆）\n' % EXP)
            f.write('# 資料: v3_freesurfer_preprocessed (train %d)\n\n' % n_tr)
        f.write('# [%s] 機器：Colab，%s（%.0f GB）；%s%s\n%s\n\n'
                % (now(), gpu, gb, '從頭開始' if ep is None else '從第 %d 輪接著練' % ep,
                   '；省顯存模式' if '--grad-checkpoint' in cmd else '', ' '.join(cmd)))
    say('開始訓練：%s，%s（%s）' % (gpu, '從頭開始' if ep is None else '從第 %d 輪接著練' % ep,
                                 '省顯存模式' if '--grad-checkpoint' in cmd else '一般模式'))
    rc = run(cmd, os.path.join(LOGDIR, EXP + '.txt'))
    if rc != 0:
        say('[X] 訓練停了（return code %d），看 log/%s.txt 最後幾行' % (rc, EXP))
        return False
    if not os.path.exists(final):
        say('[X] 訓練程式結束了，但沒有 %s' % os.path.basename(final))
        return False
    say('訓練完成')
    return True


def val_scan():
    """每 EVAL_EVERY 輪一點掃 val，分兩半各存一個 CSV（斷線最多重做半份），最後合成 dice_curve_val.csv。"""
    out = os.path.join(MD, 'dice_curve_val.csv')
    if os.path.exists(out):
        say('val 掃描已經做完（%s 在）' % os.path.basename(out))
        return out
    eps = list(range(0, EPOCHS + 1, EVAL_EVERY))
    half = (len(eps) + 1) // 2
    rows = []
    for name, part in (('A', eps[:half]), ('B', eps[half:])):
        if not part:
            continue
        part_csv = os.path.join(MD, 'dice_curve_val_%s.csv' % name)
        if not os.path.exists(part_csv):
            d = os.path.join(VSCAN, name)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            for e in part:
                shutil.copy2(os.path.join(MD, '%04d.pt' % e), d)
            say('val 掃描第 %s 半：第 %d～%d 輪，%d 點' % (name, part[0], part[-1], len(part)))
            tmp = part_csv + '.tmp'
            rc = run([PY, os.path.join('ASD', 'test_dice.py'), '--model-dir', d,
                      '--test-dir', os.path.join(DATA, 'val'), '--exp-name', EXP,
                      '--atlas-seg', ATLAS_SEG, '--merge-cortex', '--step', '1', '--gpu', '0', '--out-csv', tmp],
                     os.path.join(LOGDIR, EXP + '_eval.txt'))
            if rc != 0 or not os.path.exists(tmp):
                say('[X] val 掃描第 %s 半停了（return code %d），看 log/%s_eval.txt' % (name, rc, EXP))
                return None
            os.replace(tmp, part_csv)
        with open(part_csv, encoding='utf-8') as f:
            rows += list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r['epoch']))
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    say('val 掃描完成：%d 點 -> %s' % (len(rows), os.path.basename(out)))
    return out


def test(curve):
    """val Dice 最高的那一輪跑 test（只跑一次）；dice、surface 兩個 CSV 都在就跳過。"""
    with open(curve, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r['dice_mean']))
    ep = int(best['epoch'])
    say('val Dice 最高：第 %d 輪（%.4f）' % (ep, float(best['dice_mean'])))
    outs = [os.path.join(MD, '%s_%04d.csv' % (k, ep)) for k in ('dice', 'surface')]
    if all(os.path.exists(o) for o in outs):
        say('test 已經跑過（%s）' % '、'.join(os.path.basename(o) for o in outs))
        return True
    rc = run([PY, os.path.join('ASD', 'test_dice.py'), '--model', os.path.join(MD, '%04d.pt' % ep),
              '--test-dir', os.path.join(DATA, 'test'), '--exp-name', EXP,
              '--atlas-seg', ATLAS_SEG, '--merge-cortex', '--surface', '--gpu', '0'],
             os.path.join(LOGDIR, EXP + '_eval.txt'))
    if rc != 0 or not all(os.path.exists(o) for o in outs):
        say('[X] test 停了（return code %d），看 log/%s_eval.txt' % (rc, EXP))
        return False
    say('test 完成：%s' % '、'.join(os.path.basename(o) for o in outs))
    return True


def main():
    os.makedirs(MD, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    if not train():
        say('停在上面那一步。修好後重跑同一格會從停下的地方接著做。')
        return
    gpu, gb = gpu_info()
    if gb >= EVAL_MAX_GB and '--eval-here' not in sys.argv[1:]:
        say('訓練完成，val、test 留給 T4（%s 每小時扣得多、val 又多半在等 CPU）。請「執行階段 → 中斷連線並刪除執行階段」，'
            '改選 T4 GPU，重跑第 1、2、3、5 格；要在這張卡上直接掃，第 5 格改成加 --eval-here。' % gpu)
        return
    curve = val_scan()
    ok = bool(curve) and test(curve)
    say('全部做完。記得在 Colab「執行階段 → 中斷連線並刪除執行階段」，不然閒著也會扣運算單元。' if ok
        else '停在上面那一步。修好後重跑同一格會從停下的地方接著做。')


if __name__ == '__main__':
    main()
