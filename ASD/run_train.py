"""
ASD 訓練包裝：VoxelMorph scan-to-atlas

用法（在專案根目錄，venv 啟動後）：
    python ASD\\run_train.py --train-dir data\\mixed_preprocessed_v1\\train --exp-name mix_exp2 --check-only
    python ASD\\run_train.py --train-dir data\\mixed_preprocessed_v1\\train --exp-name mix_exp2
    python ASD\\run_train.py --train-dir data\\mixed_preprocessed_v1\\train --exp-name mix_exp2 --resume
    python ASD\\run_train.py --train-dir data\\ASD_preprocessed_v1\\train --exp-name asd_exp2 --image-loss mse --lambda 0.01

--train-dir 與 --exp-name 都必填（2026-09-13 改）：原本的 --dataset ASD 看不出用的是哪一版資料，
--exp-name 預設 asd_exp1 則可能一不小心蓋到舊實驗。
預設 ncc + lambda 1.0、250 epochs。test 取 --train-dir 旁邊的 test/，只用來做起跑前檢查。

專案根目錄由本檔位置自動推出，換一台機器 clone 到別的路徑也不用改。
用的 python 就是執行本檔的那一個（sys.executable），所以只要 venv 有啟動就一定對。

🔴 lambda 的尺度取決於 image-loss：
     ncc -> 論文（TMI 2019 Fig.7）最佳約 1~2
            train.py 預設的 0.01 是為 mse 設的，搭 ncc 等於幾乎沒有正則化
     mse -> 論文最佳約 0.01~0.02
"""

import os
import sys
import glob
import time
import argparse
import subprocess
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument('--exp-name', required=True,
                help='輸出到 models/<實驗名>/，指令記錄存 log/<實驗名>_script.txt')
ap.add_argument('--image-loss', default='ncc', choices=['ncc', 'mse'])
ap.add_argument('--lambda', dest='weight', type=float, default=1.0)
ap.add_argument('--epochs', type=int, default=250)
# 預設 7 / 2 是 repo 的微分同胚版（速度場積分、半解析度形變場）。
# 論文 Table I 的主結果是非微分同胚的位移場版：--int-steps 0 --int-downsize 1。
# ⚠️ train.py 是 Grad('l2', loss_mult=args.int_downsize)，所以 --int-downsize 從 2 改成 1
#    會把平滑懲罰的實際權重砍半 —— 這是論文版本本來的設定，不是失誤，但要知道。
ap.add_argument('--int-steps', type=int, default=7)
ap.add_argument('--int-downsize', type=int, default=2)
# U-Net 的通道數。不給就是 train.py 的預設（編碼器 16 32 32 32、解碼器 32 32 32 32 32 16 16），
# 也就是 2018 年論文的設定，只有約 30 萬個參數。加寬／加深要成對給，例如
#   --enc 32 64 64 64  --dec 64 64 64 64 64 32 32      （通道加倍）
# ⚠️ 解碼器的長度要跟編碼器對得上（VoxelMorph 的慣例是「層數 + 3」），不然 train.py 會報錯。
# ⚠️ 加深（--enc 多一層）時影像每個維度要能被 2^層數 整除；
#    192x224x192 最多 4 層（224 / 16 = 14），再深要改前處理。
ap.add_argument('--enc', type=int, nargs='+', default=None, help='U-Net 編碼器通道數')
ap.add_argument('--dec', type=int, nargs='+', default=None, help='U-Net 解碼器通道數')
ap.add_argument('--steps-per-epoch', type=int, default=100)
# 2026-10-04：訓練時也用 FreeSurfer 標籤（論文式 10 的 γ）。> 0 就改跑 ASD/train_semisup.py，其他參數照舊。
# 🔴 γ 的尺度跟 λ 一樣取決於 image-loss：論文 γ 0.01 / 0.1 是搭 MSE，NCC 要放大約 50 倍 → 0.5 / 5（見 train_semisup.py 檔頭）
ap.add_argument('--seg-weight', type=float, default=0.0, help='標籤項權重 γ；0 = 不用標籤（原本的 train.py）')
ap.add_argument('--atlas-seg', default=None, help='--seg-weight 用的 atlas 標籤，預設 IXI/atlas_mni152_09c_v3_seg.npz')
# 2026-10-06：改架構（CLAUDE.md 待辦 5）。不給就是原本的 VoxelMorph（train.py）；其他兩種改跑 ASD/train_arch.py，其他參數照舊：
#   cascade = 把 n 顆 VoxelMorph 串起來（第 1 步，RCN，ICCV 2019）
#   pyramid = 由粗到細（第 2 步）：兩張影像各自抽特徵、解碼器每一層都出形變；只支援 --int-downsize 1
ap.add_argument('--arch', default='vxm', choices=['vxm', 'cascade', 'pyramid'], help='網路架構；vxm = 原本的 VoxelMorph')
ap.add_argument('--n-cascades', type=int, default=2, help='--arch cascade 時串幾顆')
#   --arch cascade --stage pyramid = 兩個疊在一起：串 n 顆，每一顆都是由粗到細的網路
ap.add_argument('--stage', default='vxm', choices=['vxm', 'pyramid'],
                help='--arch cascade 時每一顆用什麼；pyramid = 跟由粗到細疊在一起')
# 串接時省顯存：每一顆的中間結果不留、反向傳播時再算一次。數字一樣（10-06 實測梯度差 2e-7），顯存約一半，慢約 1.24 倍
ap.add_argument('--grad-checkpoint', action='store_true', help='串接時省顯存（數字一樣，比較慢）')
# 2026-10-21：照原作程式補上的細節（手冊 §29；ASD/arch.py、train_arch.py 檔頭）。不給就是以前的版本。
#   --rcn：串接照 RCN —— 每顆輸出乘 1/n、串接的 warp 取邊界值
#   --dwp：由粗到細照 DWP（Jian et al., WBIR 2024）—— 合成時 δ detach、粗的層（1/16、1/8、1/4）也算影像項＋平滑項
ap.add_argument('--rcn', action='store_true', help='串接照 RCN 原作程式（只給 --arch cascade）')
ap.add_argument('--dwp', action='store_true', help='由粗到細照 DWP 原作程式（--arch pyramid 或 --stage pyramid）')
#   --dwp-ms-stage first（2026-11-13，手冊 §31.14）：串接＋由粗到細時，DWP 的子層 loss 改算第 1 顆（預設 last = 最後一顆）
ap.add_argument('--dwp-ms-stage', default='last', choices=['last', 'first'],
                help='--dwp 的子層 loss 算哪一顆（只給 --arch cascade --stage pyramid --dwp）')
# 2026-12-09（ASD/train_arch.py 檔頭；thesis/methods/arch_methods.md I1）。不給就是以前的版本。
#   --corr-radius r：由粗到細加 correlation 層（DWP 期刊版 DWCP），1/2～1/16 四層用 (2r+1)³ 個通道取代搬過的移動特徵；原作腦部用 1
#   --seed s：固定初始權重與抽受試者的順序（只給 --arch cascade／pyramid；原本的 train.py 沒有這個參數）
ap.add_argument('--corr-radius', type=int, default=0, help='由粗到細的 correlation 層半徑；0 = 不加')
ap.add_argument('--seed', type=int, default=None, help='固定初始權重與抽受試者的順序（只給 --arch cascade／pyramid）')
# 2026-12-16（ASD/train_arch.py 檔頭）：--amp 混合精度（卷積 float16，積分、搬影像、loss 留 float32）。不給就是以前的單精度
ap.add_argument('--amp', action='store_true', help='混合精度訓練（只給 --arch cascade／pyramid）')
ap.add_argument('--gpu', default='0')
ap.add_argument('--train-dir', '--data-dir', dest='train_dir', required=True,
                help='train 資料夾，例如 data\\mixed_preprocessed_v1\\train')
ap.add_argument('--atlas', default=None, help='預設 IXI/atlas_mni152_09c_v3.npz')
ap.add_argument('--resume', action='store_true', help='從最後一個 .pt 續跑')
ap.add_argument('--check-only', action='store_true', help='只做起跑前檢查')
ap.add_argument('--yes', action='store_true', help='跳過確認')
args = ap.parse_args()

PY = sys.executable                    # 就是目前這個 venv 的 python
SEG = args.seg_weight > 0
ARCH = args.arch != 'vxm'
if SEG and ARCH:
    sys.exit('[X] --seg-weight 跟 --arch 還不能一起用（train_semisup.py 只會蓋原本的 VoxelMorph）')
TRAIN = (os.path.join(ROOT, 'ASD', 'train_semisup.py') if SEG
         else os.path.join(ROOT, 'ASD', 'train_arch.py') if ARCH
         else os.path.join(ROOT, 'voxelmorph-code', 'scripts', 'torch', 'train.py'))
PYR = args.arch == 'pyramid' or (args.arch == 'cascade' and args.stage == 'pyramid')
if args.stage != 'vxm' and args.arch != 'cascade':
    sys.exit('[X] --stage 只在 --arch cascade 時有意義')
if PYR and args.int_downsize != 1:
    sys.exit('[X] 由粗到細只支援 --int-downsize 1（粗的層本來就是縮小過的）')
if args.amp and not ARCH:
    sys.exit('[X] --amp 只給 --arch cascade／pyramid（ASD/train_arch.py）；原版要用 --arch cascade --n-cascades 1')
if args.grad_checkpoint and args.arch != 'cascade':
    sys.exit('[X] --grad-checkpoint 目前只給串接（--arch cascade）用')
if args.rcn and args.arch != 'cascade':
    sys.exit('[X] --rcn 只給串接（--arch cascade）用')
if args.dwp and not PYR:
    sys.exit('[X] --dwp 只給由粗到細（--arch pyramid 或 --arch cascade --stage pyramid）用')
if args.dwp_ms_stage != 'last' and not (args.dwp and args.arch == 'cascade' and args.stage == 'pyramid'):
    sys.exit('[X] --dwp-ms-stage first 只給 --arch cascade --stage pyramid --dwp 用')
if args.corr_radius and not PYR:
    sys.exit('[X] --corr-radius 只給由粗到細（--arch pyramid 或 --arch cascade --stage pyramid）用')
if args.seed is not None and not ARCH:
    sys.exit('[X] --seed 目前只給 --arch cascade／pyramid（ASD/train_arch.py）用')
# 每步時間、存檔大小大約是一顆 VoxelMorph 的幾倍（2026-10-06 筆電實測：串兩顆 1.89、由粗到細 1.49、
# 疊在一起 2.86、疊在一起＋省顯存 3.54 倍；參數 2、1.35、2.7 倍）
per = 1.43 if args.stage == 'pyramid' else 0.95                         # 串接時每一顆的時間倍數
TMUL = {'vxm': 1.0, 'cascade': per * args.n_cascades, 'pyramid': 1.5}[args.arch] * (1.24 if args.grad_checkpoint else 1.0)
NMUL = {'vxm': 1.0, 'cascade': (1.35 if args.stage == 'pyramid' else 1.0) * args.n_cascades, 'pyramid': 1.35}[args.arch]
ARCH_DESC = {'cascade': ('串 %d 顆 VoxelMorph（RCN；ASD/train_arch.py），每一顆都罰平滑' % args.n_cascades
                         if args.stage == 'vxm' else
                         '串 %d 顆由粗到細的網路（兩個疊在一起；ASD/train_arch.py），每一顆的每一層都罰平滑' % args.n_cascades),
             'pyramid': '由粗到細（兩張影像各自抽特徵、每一層都出形變；ASD/train_arch.py），每一層都罰平滑'}.get(args.arch)
if ARCH_DESC and args.rcn:
    ARCH_DESC += '；照 RCN 原作：每顆輸出乘 1/%d、串接的 warp 取邊界值' % args.n_cascades
if ARCH_DESC and args.dwp:
    ARCH_DESC += '；照 DWP 原作：合成時 δ detach、子層 1/16、1/8、1/4 也算影像項＋平滑項' + (
        '（只算第 1 顆）' if args.dwp_ms_stage == 'first' else '（串接時只算最後一顆）' if args.arch == 'cascade' else '')
if ARCH_DESC and args.corr_radius:
    ARCH_DESC += '；correlation 層（DWCP）半徑 %d' % args.corr_radius
if ARCH_DESC and args.seed is not None:
    ARCH_DESC += '；seed %d' % args.seed
DATA = os.path.abspath(args.train_dir)
TEST = os.path.join(os.path.dirname(DATA), 'test')     # 只用來做起跑前檢查
ATLAS = args.atlas or os.path.join(ROOT, 'IXI', 'atlas_mni152_09c_v3.npz')
ATLAS_SEG = args.atlas_seg or os.path.join(ROOT, 'IXI', 'atlas_mni152_09c_v3_seg.npz')
MODEL_DIR = os.path.join(ROOT, 'models', args.exp_name)
LOG_DIR = os.path.join(ROOT, 'log')
LOG_FILE = os.path.join(LOG_DIR, args.exp_name + '.txt')
CMD_FILE = os.path.join(LOG_DIR, args.exp_name + '_script.txt')

BAR = '=' * 69
print()
print(BAR)
print('  ASD 訓練：%s' % args.exp_name)
print(BAR)
print()

# ── 起跑前檢查 ───────────────────────────────────────────────────────
print('[1/3] 起跑前檢查')
print('      專案根目錄 : %s' % ROOT)
print('      python     : %s' % PY)

ok = True
for p in (TRAIN, ATLAS) + ((ATLAS_SEG,) if SEG else ()):
    if os.path.exists(p):
        print('      [v] %s' % p)
    else:
        print('      [X] 找不到：%s' % p)
        ok = False
if SEG:
    _f = sorted(glob.glob(os.path.join(DATA, '*.npz')))
    if _f:
        import numpy as _np
        with _np.load(_f[0]) as _z:
            if 'seg' in _z.files:
                print('      [v] 訓練資料有 seg（%s）' % os.path.basename(_f[0]))
            else:
                print('      [X] 訓練資料沒有 seg，--seg-weight 用不了（要 preprocess_fs.py 產生的 npz）')
                ok = False

for d, tag in ((DATA, 'train'), (TEST, 'test')):
    if os.path.isdir(d):
        n = len(glob.glob(os.path.join(d, '*.npz')))
        print('      [v] %s  (%d 個 npz)' % (d, n))
        if n == 0:
            print('      [X] 資料夾是空的')
            ok = False
    else:
        print('      [X] 找不到：%s' % d)
        print('          前處理過的 npz 要從另一台機器搬過來（約 1.28 GB）；')
        print('          它不在 git 裡（.gitignore 有擋）。')
        ok = False

# GPU
try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        vram = p.total_memory / 1024 ** 3
        print('      [v] GPU: %s  (%.1f GB VRAM)' % (torch.cuda.get_device_name(0), vram))
        if vram < 7.5:
            print('      [!] VRAM < 7.5 GB，192x224x192 可能會 OOM')
    else:
        print('      [X] 沒有偵測到 CUDA GPU')
        print('          NCC loss 的 sum_filt 寫死在 cuda 上（losses.py:28），沒 GPU 跑不了')
        ok = False
    print('      [v] torch %s' % torch.__version__)
except ImportError:
    print('      [X] 這個環境沒有安裝 torch')
    ok = False

print('      [i] atlas: %s  <- 必須跟前處理用的同一版' % os.path.basename(ATLAS))

if not ok:
    print()
    print('  起跑前檢查未通過，已中止。')
    sys.exit(1)

os.makedirs(LOG_DIR, exist_ok=True)

# ── 續跑判斷 ─────────────────────────────────────────────────────────
initial_epoch = 0
existing = sorted(glob.glob(os.path.join(MODEL_DIR, '*.pt')))
if existing:
    last = int(os.path.basename(existing[-1])[:-3])
    if args.resume:
        initial_epoch = last
        print('      [i] --resume：從 epoch %d 續跑' % last)
    else:
        print()
        print('  [!] %s 已經有 %d 個 .pt（最後是 %s）'
              % (MODEL_DIR, len(existing), os.path.basename(existing[-1])))
        print('      直接跑會從 epoch 0 覆蓋。要續跑請加 --resume，或換一個 --exp-name。')
        if not args.yes:
            if input('      仍要從頭開始？(y/N) ').strip().lower() != 'y':
                print('  已取消。')
                sys.exit(0)
elif args.resume:
    print('      [!] --resume 但 %s 裡沒有 .pt，將從 epoch 0 開始' % MODEL_DIR)

# ── 參數摘要 ─────────────────────────────────────────────────────────
hint = '1~2' if args.image_loss == 'ncc' else '0.01~0.02'
remain = args.epochs - initial_epoch
print()
print('[2/3] 訓練設定')
print('      實驗名稱    : %s' % args.exp_name)
print('      image-loss  : %s' % args.image_loss)
print('      lambda      : %g   <- %s 建議 %s' % (args.weight, args.image_loss, hint))
if SEG:
    print('      標籤權重 γ  : %g   <- 訓練時也用 FreeSurfer 標籤（%s）；%s 時建議 %s'
          % (args.seg_weight, os.path.basename(ATLAS_SEG), args.image_loss, '0.5 或 5' if args.image_loss == 'ncc' else '0.01 或 0.1'))
print('      epochs      : %d (從 %d 開始，還要跑 %d)' % (args.epochs, initial_epoch, remain))
print('      steps/epoch : %d' % args.steps_per_epoch)
if args.enc or args.dec:
    print('      U-Net       : enc %s / dec %s  <- 非預設架構'
          % (args.enc or '預設', args.dec or '預設'))
if ARCH:
    print('      架構        : %s%s' % (ARCH_DESC, '；省顯存模式（--grad-checkpoint）' if args.grad_checkpoint else ''))
print('      訓練資料    : %s' % DATA)
print('      模型輸出    : %s' % MODEL_DIR)
print('      記錄檔      : %s' % LOG_FILE)
print()
print('      預估 : 每步約 %.1f 秒 -> %.1f 小時（實際看 GPU）'
      % (1.5 * TMUL, remain * args.steps_per_epoch * 1.5 * TMUL / 3600))
print('      磁碟 : 每 epoch 存一個 .pt（%.2f MB）-> 約 %d MB' % (1.16 * NMUL, round(args.epochs * 1.16 * NMUL)))

if args.check_only:
    print()
    print('  --check-only，到此結束。')
    sys.exit(0)

# ── 組指令 ───────────────────────────────────────────────────────────
cmd = [PY, TRAIN, DATA,
       '--atlas', ATLAS,
       '--model-dir', MODEL_DIR,
       '--epochs', str(args.epochs),
       '--steps-per-epoch', str(args.steps_per_epoch),
       '--gpu', args.gpu,
       '--image-loss', args.image_loss,
       '--lambda', str(args.weight),
       '--int-steps', str(args.int_steps),
       '--int-downsize', str(args.int_downsize)]
if args.enc:
    cmd += ['--enc'] + [str(x) for x in args.enc]
if args.dec:
    cmd += ['--dec'] + [str(x) for x in args.dec]
if SEG:
    cmd += ['--seg-weight', str(args.seg_weight), '--atlas-seg', ATLAS_SEG]
if ARCH:
    cmd += ['--arch', args.arch] + (['--n-cascades', str(args.n_cascades), '--stage', args.stage]
                                    if args.arch == 'cascade' else [])
    if args.grad_checkpoint:
        cmd += ['--grad-checkpoint']
    if args.rcn:
        cmd += ['--rcn']
    if args.dwp:
        cmd += ['--dwp']
    if args.dwp_ms_stage != 'last':
        cmd += ['--dwp-ms-stage', args.dwp_ms_stage]
    if args.corr_radius:
        cmd += ['--corr-radius', str(args.corr_radius)]
    if args.seed is not None:
        cmd += ['--seed', str(args.seed)]
    if args.amp:
        cmd += ['--amp']
if initial_epoch > 0:
    cmd += ['--initial-epoch', str(initial_epoch),
            '--load-model', os.path.join(MODEL_DIR, '%04d.pt' % initial_epoch)]

# 專案慣例：每次跑都要留指令記錄，之後才查得出當初的參數
import platform

# Windows 主控台預設 cp950，印到 emoji 會 UnicodeEncodeError 直接中斷程式。
# 不要求使用者記得設 PYTHONIOENCODING —— 忘一次就白跑一輪。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
# 2026-12-09 改：以前 log、指令記錄都用 'w' 開，--resume 會把前面幾輪的 log 洗掉（專案慣例是先手動改名備份）。
#   接著練（initial_epoch > 0）：兩個檔都接在後面寫，log 先寫一行「# [時間] 從第 N 輪接著練」
#   從頭開始：已經有舊檔就先改名成 <原檔名>_backup_<時間>.txt，不覆蓋
#   舊的 log 如果是 UTF-16（早期用 PowerShell Tee 存的），接上去會混編碼 → 也改走備份
NOW = datetime.now()


def _utf16(path):
    with open(path, 'rb') as fb:
        return fb.read(2) in (b'\xff\xfe', b'\xfe\xff')


APPEND = initial_epoch > 0
for _p in (LOG_FILE, CMD_FILE):
    if os.path.exists(_p) and (not APPEND or _utf16(_p)):
        _bak = '%s_backup_%s.txt' % (os.path.splitext(_p)[0], NOW.strftime('%Y%m%d-%H%M%S'))
        os.rename(_p, _bak)
        print('      [i] 舊的 %s 改名成 %s' % (os.path.basename(_p), os.path.basename(_bak)))

with open(CMD_FILE, 'a', encoding='utf-8') as f:
    if f.tell() > 0:
        f.write('\n')
    f.write('# %s 訓練指令記錄（%s）\n' % (args.exp_name, '從第 %d 輪接著練' % initial_epoch if APPEND else '從頭開始'))
    f.write('# 執行時間: %s\n' % NOW.strftime('%Y-%m-%d %H:%M:%S'))
    f.write('# 機器: %s\n' % platform.node())
    # 🔴 這行以前寫死「train 150」，事後查不出當初到底跑了幾顆。改成執行時實數。
    n_tr = len(glob.glob(os.path.join(DATA, '*.npz')))
    n_te = len(glob.glob(os.path.join(TEST, '*.npz')))
    f.write('# 資料: %s (train %d / test %d, grouping=none)\n'
            % (os.path.basename(os.path.dirname(DATA)), n_tr, n_te))
    f.write('# 由 ASD/run_train.py 產生\n\n')
    f.write(' '.join('"%s"' % c if ' ' in c else c for c in cmd) + '\n')

print()
print('[3/3] 開始訓練')
print('      指令已記錄到 %s' % CMD_FILE)
print('      另開視窗看進度： python ASD\\tail.py %s' % LOG_FILE)
print()

t0 = time.time()
env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
with open(LOG_FILE, 'a', encoding='utf-8') as log:
    if APPEND:
        log.write('\n# [%s] --resume：從第 %d 輪接著練（%04d.pt）；第 %d 輪會重做，前面那次沒做完的那幾步作廢\n'
                  % (NOW.strftime('%Y-%m-%d %H:%M:%S'), initial_epoch, initial_epoch, initial_epoch + 1))
        log.flush()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace', bufsize=1)
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
    except KeyboardInterrupt:
        proc.terminate()
        print('\n  已中斷。用 --resume 可以從最後一個 .pt 續跑。')
        sys.exit(130)
    rc = proc.wait()

hrs = (time.time() - t0) / 3600
print()
print('      耗時 %.2f 小時' % hrs)

if rc != 0:
    print('  訓練回傳非零結束碼 (%d)，請看 %s' % (rc, LOG_FILE))
    print('  中斷的話可以用 --resume 續跑。')
    sys.exit(rc)

n_pt = len(glob.glob(os.path.join(MODEL_DIR, '*.pt')))
print('      產出 %d 個 .pt' % n_pt)

print()
print(BAR)
print('  訓練完成 — 下一步：挑最佳 epoch')
print(BAR)
print()
print('    %s voxelmorph-code\\scripts\\torch\\batch_test_ixi.py \\' % os.path.basename(PY))
print('        --model-dir %s \\' % MODEL_DIR)
print('        --atlas %s \\' % ATLAS)
print('        --test-dir %s \\' % TEST)
print('        --out-dir %s --step 1 --gpu %s' % (MODEL_DIR, args.gpu))
print()
print('  會產生 epoch_curve.csv / .png，用來挑 epoch。')
print('  ⚠️ 目前沒有 val set，epoch 是依 test 曲線挑的 —— 發表時方法學要明講。')
print()
print('  要搬回主機的只有：最佳的幾個 .pt、epoch_curve.csv/.png、log。')
print('  不用把 %d 個 .pt 全搬。' % n_pt)
print()
