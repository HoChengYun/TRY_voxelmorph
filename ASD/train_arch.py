#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""改架構的訓練腳本（2026-10-06；CLAUDE.md 待辦 5）。網路都在 ASD/arch.py：
    --arch cascade：把 n 顆 VoxelMorph 串起來（第 1 步，RCN）
    --arch pyramid：由粗到細（第 2 步）—— 兩張影像各自抽特徵，解碼器每一層都出形變、先把移動影像的特徵拉過去再修
                    （串接的說明換成「每一層」：影像項只算最後，每一層積分前的速度場都罰平滑；只支援 --int-downsize 1）
    --arch cascade --stage pyramid：兩個疊在一起 —— 串 n 顆，每一顆都是由粗到細的網路（每一顆的每一層都罰平滑）

跟 voxelmorph-code/scripts/torch/train.py 一樣的部分：
    參數名稱、每步從訓練資料隨機抽一位、scan-to-atlas（受試者 → atlas）、NCC／MSE、
    平滑項 Grad('l2', loss_mult=int_downsize) 算在積分前的形變場上、每個 epoch 開頭存一個 .pt、log 格式。
串接的部分照 RCN（Zhao et al., ICCV 2019）：
    - 每一顆有自己的權重，一起訓練（end-to-end）
    - 影像項只算最後搬好的影像：L_sim(atlas, 受試者∘U_n)
    - 每一顆的形變場都罰平滑：λ · Σ_k Grad(v_k)
log：  loss: 總計  (影像項, 平滑項)   —— 平滑項是 n 顆加起來；ASD/plot_loss_curve.py 讀得懂。

照原作程式補上的細節（2026-10-21，手冊 §29；arch.py 檔頭有原作檔名與行號）
    --rcn（--arch cascade）：RCN —— 每顆輸出乘 1/n（flow_multiplier）、串接那一層的 warp 取邊界值（padding_mode='border'）
    --dwp（由粗到細，--arch pyramid 或 --stage pyramid）：DWP（Jian et al., WBIR 2024）——
          ① 合成時 δ detach（vxm_pwc.py 第 97 行）
          ② 粗的層也算相似度：1/16、1/8、1/4 三層，各層用當下的總形變 warp 縮小（average pooling）後的移動影像，
             跟縮小的 atlas 算影像項（同一個 NCC，窗格 9），加上 λ × 該層總形變的平滑項，再乘權重 1/16、1/8、1/4
             （論文 Implementation Details「the computed loss is 2^-4 * (L_sim + λL_reg)」；程式 run_iter.py 第 97～125 行、
             configs/pwc_cfg.py 的 scale_pyramid、scale_loss_weights）。λ 用這次的 --lambda（原作 0.5，我們整個系列 1）。
             串兩顆時只算最後一顆（RCN 只對最後一顆算相似度）。
          log 在括號後面多印「ms: 子層 loss 合計」；總計＝影像項＋平滑項＋ms。影像項只有最後一層，照樣能跟其他模型比。
    --dwp-ms-stage first（2026-11-13，手冊 §31.14 選項 1；只給 --arch cascade --stage pyramid --dwp）：
          ② 的子層 loss 改算**第 1 顆**（預設 last = 最後一顆，跟以前一樣）。第 1 顆的輸入就是原始的移動影像，
          等於 DWP 原作「一個金字塔從頭對齊」的用法；第 2 顆只修細節、不再被要求在粗層對齊。
          消融（mix_cascade_pyramid_dwp）顯示 ② 加在第 2 顆時，第 2 顆在 1/16、1/8 層多動 2～3 倍、細層少動，兩級後 Dice 變低。
          這個選項不存進 .pt 的 config，--resume 時要自己帶一樣的參數。
存出來的 .pt 帶 config['arch']，test_dice.py 等腳本透過 ASD/arch.py 的 load_model() 讀。

2026-12-09 加（thesis/methods/arch_methods.md I1；不給＝以前的行為）
    --corr-radius r（由粗到細，--arch pyramid 或 --stage pyramid）：DWP 期刊版的 correlation 層（DWCP），
          1/2～1/16 四層用 (2r+1)³ 個 correlation 通道取代搬過的移動特徵；原作腦部設定 r = 1。細節見 arch.py 檔頭。
          存進 .pt 的 config，--resume 時要帶一樣的值（會檢查）。
    --seed s：固定初始權重（torch.manual_seed）與抽受試者的順序。
          抽受試者用獨立的亂數產生器，每一輪用 (s, 第幾輪) 重新產生：
            - 不同架構用同一個 s，抽到的受試者順序相同（初始化用掉多少亂數不影響）
            - --resume 從第 N 輪接著練，第 N 輪起抽到的順序跟沒中斷時相同（不用存亂數狀態）
          ⚠️ 不會逐位元重現：grid_sample 在 GPU 的反向傳播用 atomicAdd、加總順序不固定（手冊 §31.16 盤點表「隨機起點」那列），
          TF32 也會造成差異；同一個 s 只保證起點和資料順序相同。
          不存進 .pt 的 config（不是模型設定）；寫在 log 第一行，指令記錄在 log/<實驗名>_script.txt。

2026-12-16 加（使用者：「評估一下改半精度的 TRAIN 可行性」→「先加並實測」；不給＝以前的行為，一行計算都不變）
    --amp：混合精度。網路（卷積）用半精度 float16 算，下面這些一律留在單精度 float32：
            - 積分（VecInt，scaling and squaring 7 次，誤差會一次次累積）
            - 搬影像／搬形變（SpatialTransformer、BorderTransformer 的 grid_sample）、形變放大縮小（ResizeTransform）
            - 影像項 NCC（9³ 窗格的平方和相減，半精度只有約 3 位有效數字）與平滑項：在 autocast 外面、用 float32 算
          做法：只在這支程式裡把上面幾個層的 forward 包一層「關掉 autocast、輸入轉 float32」，arch.py 與 voxelmorph 不改。
          反向傳播用 GradScaler（loss 先放大再算梯度，免得太小的梯度在半精度變成 0；出現 inf 的那一步會跳過不更新）。
          GradScaler 的狀態每輪存在 optim/NNNN.scaler（跟 .optim 一起留兩份），接著練時讀回。
          ⚠️ 照原作的規矩：VoxelMorph 原作是單精度，這是我們自己定的（DWP 原作是 fp16 混合精度）。
          不存進 .pt 的 config；接著練時要帶一樣的參數。

用法（一般透過 ASD/run_train.py --arch cascade 呼叫，不直接跑）：
    python ASD\\train_arch.py data\\mixed_preprocessed_v2\\train --atlas IXI\\atlas_mni152_09c_v3.npz ^
        --model-dir models\\mix_cascade --epochs 250 --gpu 0 --image-loss ncc --lambda 1.0 ^
        --int-steps 7 --int-downsize 1 --arch cascade --n-cascades 2
筆電試跑（縮小尺寸、只跑幾步、最後印顯存峰值）：再加 --crop 96 112 96 --max-steps 5
"""
import os
import sys
import glob
import time
import argparse
import numpy as np
import torch

os.environ['VXM_BACKEND'] = 'pytorch'
os.environ['NEURITE_BACKEND'] = 'pytorch'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch import VxmCascade, VxmPyramid, load_model        # noqa: E402
import voxelmorph as vxm                         # noqa: E402

for _stream in (sys.stdout, sys.stderr):       # 直接跑、又導向檔案時也是 UTF-8（log 不要混編碼，見 CLAUDE.md）
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

parser = argparse.ArgumentParser()
parser.add_argument('datadir', help='train 資料夾（npz 的 key: vol）')
parser.add_argument('--atlas', required=True, help='atlas 影像 npz（key: vol）')
parser.add_argument('--model-dir', default='models')
parser.add_argument('--gpu', default='0')
parser.add_argument('--batch-size', type=int, default=1)
parser.add_argument('--epochs', type=int, default=250)
parser.add_argument('--steps-per-epoch', type=int, default=100)
parser.add_argument('--load-model', help='從這顆 .pt 接著訓練（--resume 用）')
parser.add_argument('--initial-epoch', type=int, default=0)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--cudnn-nondet', action='store_true')
parser.add_argument('--enc', type=int, nargs='+')
parser.add_argument('--dec', type=int, nargs='+')
parser.add_argument('--int-steps', type=int, default=7)
parser.add_argument('--int-downsize', type=int, default=2)
parser.add_argument('--image-loss', default='mse')
parser.add_argument('--lambda', type=float, dest='weight', default=0.01)
parser.add_argument('--arch', required=True, choices=['cascade', 'pyramid'])
parser.add_argument('--n-cascades', type=int, default=2, help='--arch cascade 時串幾顆')
parser.add_argument('--stage', default='vxm', choices=['vxm', 'pyramid'],
                    help='--arch cascade 時每一顆用什麼：vxm = 原本的 VoxelMorph；pyramid = 由粗到細（兩個疊在一起）')
parser.add_argument('--grad-checkpoint', action='store_true',
                    help='串接時省顯存：每一顆的中間結果不留、反向傳播時再算一次（數字一樣，比較慢）')
parser.add_argument('--crop', type=int, nargs=3, help='測試用：只取中間這麼大一塊（每邊要能被 16 整除）')
parser.add_argument('--max-steps', type=int, default=0, help='測試用：總共只跑幾步就停，並印顯存峰值（0 = 不限）')
parser.add_argument('--rcn', action='store_true', help='照 RCN 原作程式：每顆輸出乘 1/n、串接的 warp 取邊界值（只給 --arch cascade）')
parser.add_argument('--dwp', action='store_true', help='照 DWP 原作程式：合成時 δ detach、粗的層也算相似度（只給由粗到細）')
parser.add_argument('--dwp-ms-stage', default='last', choices=['last', 'first'],
                    help='--dwp 的子層 loss 算哪一顆（只給 --arch cascade --stage pyramid）：last = 最後一顆（預設，以前都是這樣）、first = 第 1 顆')
parser.add_argument('--corr-radius', type=int, default=0,
                    help='由粗到細加 correlation 層（DWCP），鄰域半徑；0 = 不加（預設，以前都是這樣）；原作腦部用 1')
parser.add_argument('--seed', type=int, default=None,
                    help='固定初始權重與抽受試者的順序；不給 = 不固定（預設，以前都是這樣）')
parser.add_argument('--amp', action='store_true',
                    help='混合精度：卷積用 float16，積分、搬影像、loss 留在 float32（見檔頭 2026-12-16）；不給 = 以前的單精度')
args = parser.parse_args()

PYR = args.arch == 'pyramid' or (args.arch == 'cascade' and args.stage == 'pyramid')
assert not args.rcn or args.arch == 'cascade', '--rcn 只給 --arch cascade 用'
assert not args.dwp or PYR, '--dwp 只給由粗到細（--arch pyramid 或 --stage pyramid）用'
assert args.dwp_ms_stage == 'last' or (args.dwp and args.arch == 'cascade' and args.stage == 'pyramid'), \
    '--dwp-ms-stage first 只給 --arch cascade --stage pyramid --dwp 用'
assert args.corr_radius >= 0 and (args.corr_radius == 0 or PYR), '--corr-radius 只給由粗到細（--arch pyramid 或 --stage pyramid）用'
FLOW_MULT = 1.0 / args.n_cascades if args.rcn else 1.0
DWP_SCALES = (16, 8, 4)          # DWP 的子層：1/16、1/8、1/4；權重 = 1/scale

# ── 資料 ─────────────────────────────────────────────────────────────
files = sorted(glob.glob(os.path.join(args.datadir, '*.npz')))
assert files, '找不到訓練資料：%s' % args.datadir
with np.load(files[0]) as z:
    full_shape = z['vol'].shape
atlas_vol = np.load(args.atlas)['vol'].astype(np.float32)
assert atlas_vol.shape == full_shape, '大小對不上：資料 %s、atlas %s' % (full_shape, atlas_vol.shape)

if args.crop:
    assert all(c % 16 == 0 and c <= s for c, s in zip(args.crop, full_shape)), \
        '--crop 每邊要能被 16 整除、而且不能比影像大：%s vs %s' % (args.crop, full_shape)
    box = tuple(slice((s - c) // 2, (s - c) // 2 + c) for c, s in zip(args.crop, full_shape))
    cut = lambda a: a[box]
    inshape = tuple(args.crop)
else:
    cut = lambda a: a
    inshape = full_shape


def sample(rng=None):
    """跟 vxm.generators.volgen 一樣：每步從全部訓練資料裡隨機抽（可重複）。
    rng：--seed 時每一輪的獨立亂數產生器（見檔頭）；None = 用 np.random（以前的行為）。"""
    vols = []
    idx = rng.integers(len(files), size=args.batch_size) if rng is not None else np.random.randint(len(files), size=args.batch_size)
    for i in idx:
        with np.load(files[i]) as z:
            vols.append(cut(z['vol'].astype(np.float32)))
    return np.stack(vols)


# ── 裝置、模型 ───────────────────────────────────────────────────────
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
device = 'cuda'
torch.backends.cudnn.deterministic = not args.cudnn_nondet
os.makedirs(args.model_dir, exist_ok=True)
if args.seed is not None:
    torch.manual_seed(args.seed)                    # 初始權重（建模型之前設；CPU 與所有 GPU 都設）

# ── 混合精度（--amp，2026-12-16；見檔頭）──────────────────────────────
# 積分、搬影像、放大縮小形變這幾層一律關掉 autocast、輸入轉 float32 再算。只在 --amp 時包，不給 --amp 時一行都不動。
if args.amp:
    import arch as _arch
    def _keep_fp32(cls):
        orig = cls.forward
        def forward(self, *xs):
            with torch.autocast('cuda', enabled=False):
                return orig(self, *[x.float() for x in xs])
        cls.forward = forward
    for _cls in (vxm.torch.layers.VecInt, vxm.torch.layers.SpatialTransformer,
                 vxm.torch.layers.ResizeTransform, _arch.BorderTransformer):
        _keep_fp32(_cls)
scaler = torch.amp.GradScaler('cuda') if args.amp else None

enc_nf =args.enc if args.enc else [16, 32, 32, 32]
dec_nf = args.dec if args.dec else [32, 32, 32, 32, 32, 16, 16]
if args.load_model:
    model = load_model(args.load_model, device)
    c = model.config
    assert c.get('arch') == args.arch and \
        (args.arch != 'cascade' or (c['n_cascades'] == args.n_cascades and c.get('stage', 'vxm') == args.stage)), \
        '--load-model 的架構跟這次的參數不一樣：%s' % c
    assert (c.get('flow_mult', 1.0) == FLOW_MULT and bool(c.get('border', False)) == args.rcn
            and bool(c.get('detach_compose', False)) == args.dwp), \
        '--load-model 的 --rcn／--dwp 跟這次不一樣（不能混著接）：%s' % c
    assert c.get('corr_radius', 0) == args.corr_radius, \
        '--load-model 的 --corr-radius 是 %s，這次給 %d（不能混著接）' % (c.get('corr_radius', 0), args.corr_radius)
elif args.arch == 'cascade':
    model = VxmCascade(inshape, nb_unet_features=[enc_nf, dec_nf], int_steps=args.int_steps,
                       int_downsize=args.int_downsize, n_cascades=args.n_cascades, stage=args.stage,
                       flow_mult=FLOW_MULT, border=args.rcn, detach_compose=args.dwp,
                       **({'corr_radius': args.corr_radius} if args.corr_radius else {}))
else:
    model = VxmPyramid(inshape, nb_unet_features=[enc_nf, dec_nf], int_steps=args.int_steps,
                       int_downsize=args.int_downsize, detach_compose=args.dwp,
                       **({'corr_radius': args.corr_radius} if args.corr_radius else {}))
if args.grad_checkpoint:
    assert args.arch == 'cascade', '--grad-checkpoint 目前只給串接用'
    model.grad_ckpt = True
model.to(device)
model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

# ── Adam 的狀態（2026-12-09 加）─────────────────────────────────────
# 以前 .pt 只有權重，接著練時 Adam 的動量歸零重新累積。現在每輪開頭存 NNNN.pt 時，另存 optim/NNNN.optim
# （Adam 的 state_dict：兩個動量、步數），接著練時讀同編號那份。
# 放子資料夾、不用 .pt 副檔名：test_dice.py、run_train.py、colab_train.py 都抓 model-dir 底下的 *.pt。
# 只留本輪和前一輪兩份（最新那顆 .pt 存壞了，colab_train.py 會退一顆，那一顆也要有）。
OPT_DIR = os.path.join(args.model_dir, 'optim')


def save_optim(epoch):
    os.makedirs(OPT_DIR, exist_ok=True)
    path = os.path.join(OPT_DIR, '%04d.optim' % epoch)
    torch.save(optimizer.state_dict(), path + '.tmp')
    os.replace(path + '.tmp', path)                     # 先寫暫存檔再改名：斷線不會留下寫一半的檔
    keep = {'%04d.optim' % epoch, '%04d.optim' % (epoch - 1)}
    for old in glob.glob(os.path.join(OPT_DIR, '*.optim')):
        if os.path.basename(old) not in keep:
            os.remove(old)
    if scaler is not None:                              # --amp：GradScaler 的狀態（放大倍數等），規則同 .optim
        spath = os.path.join(OPT_DIR, '%04d.scaler' % epoch)
        torch.save(scaler.state_dict(), spath + '.tmp')
        os.replace(spath + '.tmp', spath)
        keep_s = {'%04d.scaler' % epoch, '%04d.scaler' % (epoch - 1)}
        for old in glob.glob(os.path.join(OPT_DIR, '*.scaler')):
            if os.path.basename(old) not in keep_s:
                os.remove(old)


if args.load_model:
    stem = os.path.splitext(os.path.basename(args.load_model))[0]
    opt_path = os.path.join(os.path.dirname(os.path.abspath(args.load_model)), 'optim', stem + '.optim')
    if os.path.exists(opt_path):
        optimizer.load_state_dict(torch.load(opt_path, map_location='cpu'))   # 動量由 PyTorch 搬到參數所在的 GPU；step 照預設留在 CPU
        for g in optimizer.param_groups:                # 學習率照這次的參數（state_dict 裡存的是當時的）
            g['lr'] = args.lr
        n_step = max((int(s['step']) for s in optimizer.state.values()), default=0)
        print('優化器：讀回 %s（Adam 已走 %d 步）' % (os.path.relpath(opt_path), n_step), flush=True)
    else:
        print('優化器：找不到 %s，Adam 重新開始（動量歸零）' % os.path.relpath(opt_path), flush=True)
    if scaler is not None:
        sc_path = opt_path[:-len('.optim')] + '.scaler'
        if os.path.exists(sc_path):
            scaler.load_state_dict(torch.load(sc_path, map_location='cpu'))
            print('混合精度：讀回 %s（放大倍數 %g）' % (os.path.relpath(sc_path), scaler.get_scale()), flush=True)
        else:
            print('混合精度：找不到 %s，GradScaler 從預設放大倍數重新開始' % os.path.relpath(sc_path), flush=True)

if args.image_loss == 'ncc':
    image_loss = vxm.losses.NCC().loss
elif args.image_loss == 'mse':
    image_loss = vxm.losses.MSE().loss
else:
    raise ValueError('--image-loss 只能是 mse 或 ncc，收到 "%s"' % args.image_loss)
grad_loss = vxm.losses.Grad('l2', loss_mult=args.int_downsize).loss      # 同 train.py:139

atlas_t = torch.from_numpy(cut(atlas_vol))[None, None].to(device).repeat(args.batch_size, 1, 1, 1, 1)
if args.dwp:
    import torch.nn.functional as F
    N_LV = (model.stages[-1] if args.arch == 'cascade' else model).n          # 由粗到細有幾層（預設 4：1/2～1/16）
    atlas_down = {s: F.avg_pool3d(atlas_t, s, s) for s in DWP_SCALES}


def dwp_sublevel_loss(src_in, Us, warps):
    """DWP 的子層 loss：Σ_s (1/s)·[L_sim(atlas↓s, warp_k(src↓s, U_k)) + λ·Grad(U_k)]，k = log2(s)。
    Us 的順序是最粗（k = N_LV）到原尺寸（k = 0）；U_k 的單位是該層的 voxel。"""
    tot = 0.0
    for s in DWP_SCALES:
        k = int(round(np.log2(s)))
        Uk = Us[N_LV - k]
        moved_k = warps[k](F.avg_pool3d(src_in, s, s), Uk)
        tot = tot + (1.0 / s) * (image_loss(atlas_down[s], moved_k) + args.weight * grad_loss(None, Uk))
    return tot


n_par = sum(p.numel() for p in model.parameters())
desc = ('串 %d 顆 VoxelMorph（RCN）' % args.n_cascades if args.arch == 'cascade' and args.stage == 'vxm'
        else '串 %d 顆由粗到細的網路（兩個疊在一起）' % args.n_cascades if args.arch == 'cascade'
        else '由粗到細（兩張影像各自抽特徵、每一層都出形變）')
if args.rcn:
    desc += '；照 RCN 原作：每顆輸出乘 1/%d、串接的 warp 取邊界值' % args.n_cascades
if args.dwp:
    desc += '；照 DWP 原作：合成時 δ detach、子層 1/16、1/8、1/4 也算影像項＋平滑項（權重 1/16、1/8、1/4%s）' % (
        ('，只算第 1 顆（--dwp-ms-stage first）' if args.dwp_ms_stage == 'first' else '，只算最後一顆') if args.arch == 'cascade' else '')
if args.corr_radius:
    desc += '；correlation 層（DWCP）：半徑 %d、%d 個通道，取代 1/2～1/16 四層搬過的移動特徵' % (
        args.corr_radius, (2 * args.corr_radius + 1) ** 3)
print('seed：%s' % (('%d（初始權重、抽受試者的順序；每一輪用 (seed, 第幾輪) 重新產生）' % args.seed)
                    if args.seed is not None else '不固定'), flush=True)
print('架構：%s，共 %d 個參數；影像項 %s，λ = %g（每一%s都罰）；int_steps %d、int_downsize %d；'
      '%d 位訓練資料；影像 %s%s'
      % (desc + ('，省顯存模式（--grad-checkpoint）' if args.grad_checkpoint else ''), n_par, args.image_loss, args.weight,
         ('顆' if args.stage == 'vxm' else '顆的每一層') if args.arch == 'cascade' else '層',
         args.int_steps, args.int_downsize, len(files),
         'x'.join(map(str, inshape)), '（--crop 測試用）' if args.crop else ''), flush=True)
if args.amp:
    print('精度：混合精度（--amp）：卷積 float16；積分、搬影像、放大縮小形變、loss 用 float32；GradScaler', flush=True)

# ── 訓練 ─────────────────────────────────────────────────────────────
import contextlib
done_steps = 0
for epoch in range(args.initial_epoch, args.epochs):
    model.save(os.path.join(args.model_dir, '%04d.pt' % epoch))
    save_optim(epoch)
    rng = np.random.default_rng([args.seed, epoch]) if args.seed is not None else None   # 見檔頭 --seed
    n_skip = 0                                          # --amp：這一輪 GradScaler 跳過（出現 inf／nan、沒更新）的步數
    for step in range(args.steps_per_epoch):
        t0 = time.time()
        source = torch.from_numpy(sample(rng))[:, None].to(device)
        # --amp 時網路在 autocast 裡跑；不給 --amp 時是空的 context，跟以前一樣
        amp_ctx = torch.autocast('cuda', dtype=torch.float16) if args.amp else contextlib.nullcontext()
        with amp_ctx:
            if args.dwp:
                kw = {'levels_stage': 0} if args.dwp_ms_stage == 'first' else {}       # 預設不傳 = 最後一顆（同以前）
                moved, pres, (src_in, Us, warps) = model(source, atlas_t, return_levels=True, **kw)
            else:
                moved, pres = model(source, atlas_t)
        # loss 一律在 autocast 外面算；--amp 時先轉 float32（.float() 對本來就是 float32 的張量是原物，不影響單精度）
        ms = dwp_sublevel_loss(src_in, Us, warps) if args.dwp else None
        terms = [image_loss(atlas_t, moved.float()),
                 args.weight * sum(grad_loss(None, p.float()) for p in pres)]
        loss = sum(terms) + (ms if ms is not None else 0.0)
        optimizer.zero_grad()
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)                      # 梯度有 inf／nan 時這一步不更新
            scaler.update()
            if scaler.get_scale() < old_scale:          # 放大倍數被調降 = 這一步被跳過
                n_skip += 1
        if device.startswith('cuda'):
            torch.cuda.synchronize()   # 2026-10-11：CUDA 是非同步的，不等 GPU 算完，time 只量到讀資料＋送出指令（log 秒數偏低約一半）

        print('  '.join(('epoch: %04d' % (epoch + 1),
                         ('step: %d/%d' % (step + 1, args.steps_per_epoch)).ljust(14),
                         'time: %.2f sec' % (time.time() - t0),
                         'loss: %.6f  (%s)%s' % (loss.item(), ', '.join('%.6f' % t.item() for t in terms),
                                                 '  ms: %.6f' % ms.item() if ms is not None else ''))),
              flush=True)
        done_steps += 1
        if args.max_steps and done_steps >= args.max_steps:
            model.save(os.path.join(args.model_dir, '%04d.pt' % (epoch + 1)))
            save_optim(epoch + 1)
            print('--max-steps %d 到了，停止（測試用）。顯存峰值：實際用到 %.2f GB、PyTorch 預留 %.2f GB'
                  % (args.max_steps, torch.cuda.max_memory_allocated() / 1024 ** 3,
                     torch.cuda.max_memory_reserved() / 1024 ** 3), flush=True)
            if scaler is not None:
                print('[amp] 這一輪到目前：GradScaler 跳過 %d 步，放大倍數 %g' % (n_skip, scaler.get_scale()), flush=True)
            raise SystemExit(0)
    if scaler is not None:                              # 這行沒有 "step:"，plot_loss_curve.py 讀 log 時不會讀到
        print('[amp] 第 %04d 輪：GradScaler 跳過 %d 步，放大倍數 %g' % (epoch + 1, n_skip, scaler.get_scale()), flush=True)

model.save(os.path.join(args.model_dir, '%04d.pt' % args.epochs))
save_optim(args.epochs)
