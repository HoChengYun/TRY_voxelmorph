#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Colab 上的訓練＋評估一條龍（操作單 ASD/指令_colab.md）。12-03 寫給串 3 顆（原名 colab_cascade3.py），12-04 改成可以選實驗。

    python colab_train.py --exp v3_freesurfer_pyramid                  訓練 → val 掃描 → 挑 epoch → test
    python colab_train.py --exp v3_freesurfer_pyramid --smoke --rate 2.7
                                                                       全尺寸試跑 20 步，印顯存、每步秒數、估時數與運算單元

實驗（EXPS）：
    v3_freesurfer_pyramid       指令_v3_skullstrip.md 8-A：由粗到細、不開 --dwp。不省顯存（12-04 使用者），要 ≥ 20 GB 的卡（L4、A100）
    v3_freesurfer_cascade3_rcn  串 3 顆（12-03 開跑，12-04 延期）：跟 8-B v3_freesurfer_cascade_rcn 只差 --n-cascades 3；
                                全尺寸約 25 GB，< 30 GB 的卡（L4）自動省顯存（數字一樣、比較慢）
    v3_freesurfer_cascade_rcn   指令_v3_skullstrip.md 8-B：串 2 顆（--stage vxm --rcn）。不省顯存，訓練時限制 PyTorch 最多預留
                                90% 顯存（PYTORCH_CUDA_ALLOC_CONF，12-06 使用者）：實際約 16.9 GB、不限制時想預留約 23.5 GB（手冊 §25），
                                L4 只有 22.5 GB。只管記憶體、不改計算（手冊 §23.7）

    訓練（每輪開頭存一顆 .pt 到 Drive）
    → val 掃描（每 5 輪一點、共 101 點，分兩半，各存一個 CSV）
    → 挑 val Dice 最高的 epoch → test（含 --surface）

val、test 只在 T4 這類 < 20 GB 的卡上跑（2026-12-03 使用者）：推論用不到大卡，時間大多花在 CPU（Dice、Jacobian），
大卡每小時扣得多。所以在 ≥ 20 GB 的卡上練完就停下來，換 T4 再跑同一格；真的要在大卡上接著掃，加 --eval-here。

斷線後重開 runtime、重跑操作單的儲存格就好：已經做完的步驟會跳過，訓練從 Drive 上最新的 .pt 接著練
（最新那顆讀不進來就退一顆；接著練時 Adam 的狀態會重設，跟專案以前的 --resume 一樣）。
訓練、評估都直接呼叫 ASD/train_arch.py、ASD/test_dice.py，這支只負責排順序，不改任何計算。

不用 ASD/run_train.py 的原因：它把模型寫到 repo 底下的 models\\，--resume 還會覆蓋 log。
進度另外記在 Drive 的 log/<實驗名>_pipeline.txt。
"""
import os
import re
import sys
import csv
import glob
import shutil
import argparse
import datetime
import statistics
import subprocess
import time

import torch

EPOCHS = 500
EVAL_EVERY = 5                       # val 每 5 輪一點，同 v3_freesurfer_exp6、合併版（指令_v3_skullstrip.md 7-3）
REPO = '/content/TRY_voxelmorph'
DATA = '/content/data/v3_freesurfer_preprocessed'
DRIVE = '/content/drive/MyDrive/vxm_colab'
LOGDIR = os.path.join(DRIVE, 'log')
ATLAS = os.path.join(REPO, 'IXI', 'atlas_mni152_09c_v3.npz')
ATLAS_SEG = os.path.join(DRIVE, 'atlas_mni152_09c_v3_seg_aparc+aseg.npz')    # 這個沒進 git，跟資料一起傳上 Drive
VSCAN = '/content/vscan'             # val 掃描時把要掃的 .pt 複製到本機
LOCAL_LOGDIR = '/content/logs'       # 子程式的輸出先寫這裡（本機），再複製到 Drive 的 LOGDIR（見 run()）
LOG_SYNC_SEC = 60                    # val、test 這類沒有「輪」的輸出，每幾秒同步一次
POLL_SEC = 5                         # 每幾秒看一次有沒有新的輸出
EPOCH_END = re.compile(rb'step: (\d+)/\1\b[^\n]*\n')     # train_arch.py 每輪最後一步那行（step: 100/100 ...）
TRAIN_MIN_GB = 20                    # 訓練只在顯存 ≥ 這個的卡上跑（L4 22.5、A100）
EVAL_MAX_GB = 20                     # val、test 只在顯存小於這個的卡上跑（T4 15 GB）；--eval-here 可以不管這條
SMOKE_STEPS = 20
SMOKE_DIR = '/content/smoke'          # 試跑的模型存這裡（本機，跑完刪掉）
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=os.path.join(REPO, 'voxelmorph-code'),
           PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')

# 共同設定 = mix_exp6（速度場、全尺寸、λ 1），500 輪 × 100 步，同 指令_v3_skullstrip.md 第 7、8 節
COMMON = ['--epochs', str(EPOCHS), '--steps-per-epoch', '100', '--gpu', '0',
          '--image-loss', 'ncc', '--lambda', '1.0', '--int-steps', '7', '--int-downsize', '1']
EXPS = {
    # 8-A：跟 run_train.py --arch pyramid 交給 train_arch.py 的參數相同（不開 --dwp）。不省顯存（12-04 使用者）
    'v3_freesurfer_pyramid': dict(args=['--arch', 'pyramid'], ckpt_below_gb=None),
    # 跟 8-B 只差 --n-cascades 3
    'v3_freesurfer_cascade3_rcn': dict(args=['--arch', 'cascade', '--n-cascades', '3', '--stage', 'vxm', '--rcn'],
                                       ckpt_below_gb=30),
    # 8-B：跟 指令_v3_skullstrip.md 8-B（run_train.py --arch cascade --n-cascades 2 --stage vxm --rcn）交給 train_arch.py 的參數相同。
    # alloc_conf：訓練（含 --smoke）時設給子程式的 PYTORCH_CUDA_ALLOC_CONF；val、test 不設
    'v3_freesurfer_cascade_rcn': dict(args=['--arch', 'cascade', '--n-cascades', '2', '--stage', 'vxm', '--rcn'],
                                      ckpt_below_gb=None, alloc_conf='per_process_memory_fraction:0.9'),
}

EXP = MD = None                      # main() 依 --exp 設定
EVAL_HERE = False


def set_exp(name):
    global EXP, MD
    EXP = name
    MD = os.path.join(DRIVE, 'models', EXP)


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def say(msg):
    line = '[%s] %s' % (now(), msg)
    print(line, flush=True)
    with open(os.path.join(LOGDIR, EXP + '_pipeline.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sync_log(local, log, upto=None):
    """本機的 log 複製到 Drive（整份，或只到前 upto 個 byte）：先寫 .tmp 再改名，寫完就關檔（Drive 關檔才確實上傳）。
    失敗只警告、不中斷。"""
    tmp = log + '.tmp'
    try:
        with open(local, 'rb') as src:
            data = src.read() if upto is None else src.read(upto)
        with open(tmp, 'wb') as dst:
            dst.write(data)
        os.replace(tmp, log)
    except OSError as e:
        print('[!] log 複製到 Drive 失敗（%s），下一次再試' % e, flush=True)


def train_env():
    """訓練子程式的環境變數：EXPS 有 alloc_conf 就多設 PYTORCH_CUDA_ALLOC_CONF（只管記憶體，不改計算）。"""
    conf = EXPS[EXP].get('alloc_conf')
    return dict(ENV, PYTORCH_CUDA_ALLOC_CONF=conf) if conf else ENV


def run(cmd, log, env=None):
    """跑一個指令，輸出附加到 log（Drive 上），回傳 return code。

    2026-12-06 改：v3_freesurfer_pyramid 第 1～261 輪的訓練 log 不見了（.pt、_pipeline.txt 每次寫完就關，都還在）。
    推測（沒驗證）：以前直接開著 Drive 上的 log 一路寫到程式結束，執行階段被收走時這個一直沒關的檔沒有上傳。
    現在先寫在本機 LOCAL_LOGDIR，再複製到 Drive：
      - 訓練：每輪最後一步那行一出現，就同步到那行為止（12-06 使用者）。train_arch.py 每輪開頭才存 .pt，
        斷線後接著練會從那輪重做，所以 Drive 上只留完整的輪、不會有重做那輪的半截重複
      - 沒有「輪」的輸出（val、test）：每 LOG_SYNC_SEC 秒整份同步
      - 結束（含出錯、按停止）時整份同步一次
    """
    os.makedirs(LOCAL_LOGDIR, exist_ok=True)
    local = os.path.join(LOCAL_LOGDIR, os.path.basename(log))
    if os.path.exists(log):
        shutil.copyfile(log, local)                    # 接著 Drive 上前幾次的內容寫
    elif os.path.exists(local):
        os.remove(local)
    try:
        with open(local, 'a', encoding='utf-8') as f:
            f.write('\n# [%s] %s\n' % (now(), ' '.join(cmd)))
            f.flush()
            p = subprocess.Popen(cmd, cwd=REPO, env=env or ENV, stdout=f, stderr=subprocess.STDOUT)
            scan = os.path.getsize(local)              # 從這裡往後找「每輪最後一步」那行
            by_epoch = False                           # 看到過那行 = 這是訓練，改成每輪同步
            last = time.time()
            try:
                while True:
                    try:
                        rc = p.wait(timeout=POLL_SEC)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    with open(local, 'rb') as r:
                        r.seek(scan)
                        new = r.read()
                    m = None
                    for m in EPOCH_END.finditer(new):  # 取最後一個
                        pass
                    if m:
                        by_epoch = True
                        scan += m.end()
                        sync_log(local, log, scan)
                        last = time.time()
                    else:
                        scan = max(scan, scan + len(new) - 256)    # 只留尾巴，接住被切成兩半的那行
                        if not by_epoch and time.time() - last >= LOG_SYNC_SEC:
                            sync_log(local, log)
                            last = time.time()
            except BaseException:                      # 使用者按停止：子程式一起停，不留在背景跑
                p.kill()
                p.wait()
                raise
    finally:
        sync_log(local, log)
    return rc


def gpu_info():
    """(卡名, 顯存 GB)。用 nvidia-smi 查，這支程式自己不碰 CUDA（不然會一直佔著一塊顯存）。"""
    line = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                                   text=True).splitlines()[0]
    name, mib = line.rsplit(',', 1)
    return name.strip(), float(mib) / 1024


def train_cmd(model_dir, gb):
    """訓練指令；省不省顯存照 EXPS 的 ckpt_below_gb（None = 不省）。"""
    cmd = [PY, os.path.join('ASD', 'train_arch.py'), os.path.join(DATA, 'train'),
           '--atlas', ATLAS, '--model-dir', model_dir] + COMMON + EXPS[EXP]['args']
    below = EXPS[EXP]['ckpt_below_gb']
    if below is not None and gb < below:
        cmd.append('--grad-checkpoint')
    return cmd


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
    if gb < TRAIN_MIN_GB:
        say('[X] 分到 %s（%.0f GB），訓練要 ≥ %d GB 的卡。換 L4 或 A100 再重跑。' % (gpu, gb, TRAIN_MIN_GB))
        return False
    cmd = train_cmd(MD, gb)
    ep = None
    if p:
        ep = int(os.path.basename(p)[:4])
        cmd += ['--load-model', p, '--initial-epoch', str(ep)]

    env = train_env()
    conf = EXPS[EXP].get('alloc_conf')
    script = os.path.join(LOGDIR, EXP + '_script.txt')
    first = not os.path.exists(script)
    with open(script, 'a', encoding='utf-8') as f:       # 專案慣例：每次下的指令都留紀錄
        if first:
            n_tr = len(glob.glob(os.path.join(DATA, 'train', '*.npz')))
            f.write('# %s 訓練指令記錄（ASD/colab_train.py 產生，每次開跑或接著練各記一筆）\n' % EXP)
            f.write('# 資料: v3_freesurfer_preprocessed (train %d)\n\n' % n_tr)
        f.write('# [%s] 機器：Colab，%s（%.0f GB）；%s%s\n%s\n\n'
                % (now(), gpu, gb, '從頭開始' if ep is None else '從第 %d 輪接著練' % ep,
                   '；省顯存模式' if '--grad-checkpoint' in cmd else '',
                   ('PYTORCH_CUDA_ALLOC_CONF=%s ' % conf if conf else '') + ' '.join(cmd)))
    say('開始訓練：%s，%s（%s）' % (gpu, '從頭開始' if ep is None else '從第 %d 輪接著練' % ep,
                                 '省顯存模式' if '--grad-checkpoint' in cmd else '一般模式'))
    rc = run(cmd, os.path.join(LOGDIR, EXP + '.txt'), env)
    if rc != 0:
        say('[X] 訓練停了（return code %d），看 log/%s.txt 最後幾行' % (rc, EXP))
        return False
    if not os.path.exists(final):
        say('[X] 訓練程式結束了，但沒有 %s' % os.path.basename(final))
        return False
    say('訓練完成')
    return True


def smoke(rate):
    """全尺寸試跑 SMOKE_STEPS 步（指令同正式訓練，只多 --max-steps、模型存到本機暫存）：印顯存、每步秒數、估計。"""
    gpu, gb = gpu_info()
    cmd = train_cmd(SMOKE_DIR, gb) + ['--max-steps', str(SMOKE_STEPS)]
    env, conf = train_env(), EXPS[EXP].get('alloc_conf')
    print('%s，%s（%.1f GB）；%s%s' % (EXP, gpu, gb, '省顯存模式' if '--grad-checkpoint' in cmd else '一般模式（不省顯存）',
                                    '；PYTORCH_CUDA_ALLOC_CONF=%s' % conf if conf else ''),
          flush=True)
    out = subprocess.run(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         encoding='utf-8', errors='replace').stdout       # 子程式是 PYTHONIOENCODING=utf-8 輸出
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    times = [float(x) for x in re.findall(r'time: ([\d.]+) sec', out)][4:]     # 前幾步比較慢，不算
    if len(times) < 10:
        print(out[-3000:])                                  # 出錯了：把這段貼給我
        return False
    print('\n'.join(l for l in out.splitlines() if '架構' in l or '顯存' in l))
    sec = statistics.mean(times)
    h = sec * EPOCHS * 100 / 3600
    print('每步 %.2f 秒 → %d 步約 %.0f 小時、約 %.0f 個運算單元（%.1f／小時）'
          % (sec, EPOCHS * 100, h, h * rate, rate))
    if gb < TRAIN_MIN_GB:
        print('⚠️ 這張卡 < %d GB，正式訓練時程式會擋下來（只讓 ≥ %d GB 的卡練）' % (TRAIN_MIN_GB, TRAIN_MIN_GB))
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


def pipeline():
    os.makedirs(MD, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    if not train():
        say('停在上面那一步。修好後重跑同一格會從停下的地方接著做。')
        return
    gpu, gb = gpu_info()
    if gb >= EVAL_MAX_GB and not EVAL_HERE:
        say('訓練完成，val、test 留給 T4（%s 每小時扣得多、val 又多半在等 CPU）。請「執行階段 → 中斷連線並刪除執行階段」，'
            '改選 T4 GPU，重跑第 1、2、3、5、5b 格；要在這張卡上直接掃，第 5 格改成加 --eval-here。' % gpu)
        return
    curve = val_scan()
    ok = bool(curve) and test(curve)
    say('全部做完。記得在 Colab「執行階段 → 中斷連線並刪除執行階段」，不然閒著也會扣運算單元。' if ok
        else '停在上面那一步。修好後重跑同一格會從停下的地方接著做。')


def main(argv=None):
    global EVAL_HERE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True, choices=sorted(EXPS), help='要跑哪一顆')
    ap.add_argument('--smoke', action='store_true', help='只做全尺寸試跑 %d 步、估時間與運算單元' % SMOKE_STEPS)
    ap.add_argument('--rate', type=float, default=0.0, help='--smoke 用：Colab「資源」面板上的每小時運算單元')
    ap.add_argument('--eval-here', action='store_true', help='在 ≥ %d GB 的卡上練完也直接掃 val、跑 test' % EVAL_MAX_GB)
    a = ap.parse_args(argv)
    set_exp(a.exp)
    EVAL_HERE = a.eval_here
    if a.smoke:
        return 0 if smoke(a.rate) else 1
    pipeline()
    return 0


if __name__ == '__main__':
    sys.exit(main())
