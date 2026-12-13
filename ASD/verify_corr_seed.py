# -*- coding: utf-8 -*-
"""驗證 2026-12-09 加的兩個開關：correlation 層（ASD/arch.py corr_radius；train_arch.py --corr-radius）與 --seed。
（thesis/methods/arch_methods.md I1；arch.py、train_arch.py 檔頭）

1. 舊模型完全不受影響：git 裡改之前的 arch.py（--old）跟現在的 arch.py，讀同一顆 v3 模型、同一位受試者，
   總位移逐 voxel 相同（v3_freesurfer_pyramid 第 380 輪、v3_freesurfer_cascade_pyramid_rcn 第 255 輪）
2. window_corr 跟原作 rethink-reg 的 WinCorrTorch（mode='for' 與 'einsum'）在隨機資料上數值相同（半徑 1、2）
3. 有 correlation 的網路：各層輸入通道數、參數量、一開始幾乎不動、梯度傳得到每個參數、存讀一致（由粗到細與合併版）
4. --seed（實際跑 train_arch.py，--crop 96 112 96、每輪 2 步、2 輪）：
   a. 同一個 seed 跑兩次：初始權重（0000.pt）逐位元相同；第 1 步 loss 相同（同一位受試者）；之後的步數只差很小
   b. 換一個 seed：初始權重不同、第 1 步 loss 不同
   c. 從第 1 輪的 .pt 接著練（--resume 的做法）：第 2 輪每一步的 loss 跟一口氣練完的差很小（同一串受試者）
   d. 不給 --seed、不給 --corr-radius（以前的指令）照樣跑得起來；--corr-radius 1 的由粗到細、合併版也跑得起來
   e. --load-model 的 --corr-radius 跟這次不一樣時會擋下來

用法：python ASD\\verify_corr_seed.py --old <改之前的 arch.py> --orig-repo D:\\MyHome\\MRI\\orig_repos\\rethink-reg
"""
import os
import re
import sys
import glob
import shutil
import argparse
import tempfile
import subprocess
import importlib.util

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_ROOT = r'D:\MyHome\MRI\Cdisk_voxelmorph'   # 資料都放 D 槽（筆電）
if not os.path.isdir(DATA_ROOT):
    DATA_ROOT = os.path.join(ROOT, 'data')      # 其他機器：repo 底下的 data\
V3 = os.path.join(DATA_ROOT, 'v3_freesurfer_preprocessed')
ATLAS = os.path.join(ROOT, 'IXI', 'atlas_mni152_09c_v3.npz')
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument('--old', required=True, help='改之前的 arch.py（git show HEAD:ASD/arch.py > 某處）')
ap.add_argument('--orig-repo', default=r'D:\MyHome\MRI\orig_repos\rethink-reg')
ap.add_argument('--subject', default='A022', help='v3 test 裡的受試者（2026-12-13 A0131 移出 test，預設改 A022）')
ap.add_argument('--gpu', default='0')
ap.add_argument('--skip-train', action='store_true', help='不跑第 4 項（訓練）')
args = ap.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
os.environ.setdefault('VXM_BACKEND', 'pytorch')
os.environ.setdefault('NEURITE_BACKEND', 'pytorch')
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import torch                                             # noqa: E402
import arch as new                                       # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = load_module('arch_old', args.old)
dev = 'cuda'
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
ok = True


def check(cond, msg):
    global ok
    ok &= bool(cond)
    print('  [%s] %s' % ('v' if cond else 'X', msg), flush=True)


atlas = np.load(ATLAS)['vol'].astype(np.float32)
tgt = torch.from_numpy(atlas)[None, None].to(dev)
src = torch.from_numpy(np.load(os.path.join(V3, 'test', args.subject + '.npz'))['vol'].astype(np.float32))[None, None].to(dev)

# ── 1. 舊模型 ────────────────────────────────────────────────────────
print('1. 舊模型：改之前 vs 現在的 arch.py（同一組權重、受試者 %s）' % args.subject)
for exp, ep in (('v3_freesurfer_pyramid', 380), ('v3_freesurfer_cascade_pyramid_rcn', 255)):
    p = os.path.join(ROOT, 'models', exp, '%04d.pt' % ep)
    with torch.no_grad():
        mo = old.load_model(p, dev).to(dev).eval()
        _, Uo = mo(src, tgt, registration=True)
        Uo = Uo.cpu()
        del mo
        mn = new.load_model(p, dev).to(dev).eval()
        _, Un = mn(src, tgt, registration=True)
        Un = Un.cpu()
        cfg = mn.config
        del mn
    torch.cuda.empty_cache()
    d = (Uo - Un).abs().max().item()
    check(d == 0.0 and cfg.get('corr_radius', 0) == 0,
          '%s 第 %d 輪：總位移最大差 %g（要 0）；讀進來的 corr_radius = %s（存檔裡沒有這個鍵，用預設 0）'
          % (exp, ep, d, cfg.get('corr_radius', 0)))

# ── 2. window_corr vs 原作 ──────────────────────────────────────────
print('2. window_corr vs 原作 WinCorrTorch（%s）' % args.orig_repo)
orig = load_module('orig_corr', os.path.join(args.orig_repo, 'models', 'networks', 'correlation.py'))
g = torch.Generator(device='cpu').manual_seed(0)
for r in (1, 2):
    x = torch.randn(2, 16, 12, 14, 10, generator=g).to(dev)
    y = torch.randn(2, 16, 12, 14, 10, generator=g).to(dev)
    ours = new.window_corr(x, y, r)
    for mode in ('for', 'einsum'):
        ref = orig.WinCorrTorch(radius=r, ndim=3, mode=mode, norm_vectors=False, scale=True, padding='constant')(x, y)
        d = (ours - ref).abs().max().item()
        check(ours.shape == ref.shape and d < 1e-5,
              '半徑 %d、原作 mode=%s：形狀 %s、最大差 %.2e' % (r, mode, tuple(ours.shape), d))
# 自己對答案：中心那個通道 ＝ 同一格的內積 / √C
c = (2 * 1 + 1) ** 3 // 2
x = torch.randn(1, 8, 6, 6, 6, generator=g)
y = torch.randn(1, 8, 6, 6, 6, generator=g)
d = (new.window_corr(x, y, 1)[:, c] - (x * y).sum(1) / 8 ** 0.5).abs().max().item()
check(d < 1e-6, '中心通道（第 %d 個）＝ 同一格內積 / √C：最大差 %.2e' % (c, d))

# ── 3. 有 correlation 的網路 ───────────────────────────────────────
print('3. 有 correlation 的網路')
inshape = atlas.shape
npar = lambda m: sum(p.numel() for p in m.parameters())
P0, P1 = new.VxmPyramid(inshape), new.VxmPyramid(inshape, corr_radius=1)
C0 = new.VxmCascade(inshape, n_cascades=2, int_downsize=1, stage='pyramid', flow_mult=0.5, border=True)
C1 = new.VxmCascade(inshape, n_cascades=2, int_downsize=1, stage='pyramid', flow_mult=0.5, border=True, corr_radius=1)
cin = lambda m: [blk[0].main.in_channels for blk in m.blocks]
print('      由粗到細  各層輸入通道（原尺寸→1/16）：不加 %s、加 %s' % (cin(P0), cin(P1)))
print('      參數量：由粗到細 %d → %d；合併版 %d → %d' % (npar(P0), npar(P1), npar(C0), npar(C1)))
check(cin(P1) == [cin(P0)[0]] + [c0 - e + 27 for c0, e in zip(cin(P0)[1:], [16, 32, 32, 32])],
      '1/2～1/16 四層：搬過的移動特徵（16、32、32、32 通道）換成 27 個 correlation 通道；原尺寸那層不變')
check(npar(P0) == 408127 and npar(C0) == 816254, '不加時參數量跟 v3 模型一樣（408,127、816,254）')
del P0, P1, C0, C1

small = (64, 80, 64)
crop = tuple(slice((s - c) // 2, (s - c) // 2 + c) for c, s in zip(small, inshape))
s_src, s_tgt = src[(..., *crop)].contiguous(), tgt[(..., *crop)].contiguous()
for name, m in (('由粗到細', new.VxmPyramid(small, corr_radius=1)),
                ('合併版', new.VxmCascade(small, n_cascades=2, int_downsize=1, stage='pyramid',
                                        flow_mult=0.5, border=True, corr_radius=1))):
    m = m.to(dev)
    m.train()
    moved, pres = m(s_src, s_tgt)
    loss = moved.mean() + sum(p.pow(2).mean() for p in pres)
    loss.backward()
    no_grad = [n for n, p in m.named_parameters() if p.grad is None]
    check(not no_grad, '%s：梯度傳得到每個參數（沒有的：%s）' % (name, no_grad[:3]))
    m.eval()
    with torch.no_grad():
        _, U = m(s_src, s_tgt, registration=True)
        check(U.abs().max().item() < 0.05, '%s：一開始幾乎不動（總位移最大 %.2e voxel）' % (name, U.abs().max().item()))
        tmp = os.path.join(tempfile.mkdtemp(), 'm.pt')
        m.save(tmp)
        m2 = new.load_model(tmp, dev).to(dev).eval()
        _, U2 = m2(s_src, s_tgt, registration=True)
        check((U - U2).abs().max().item() == 0.0 and m2.config.get('corr_radius') == 1,
              '%s：存讀一致，config 記著 corr_radius = %s' % (name, m2.config.get('corr_radius')))
    del m
    torch.cuda.empty_cache()

if args.skip_train:
    print('\n%s（第 4 項略過）' % ('全部通過' if ok else '有沒過的項目'))
    sys.exit(0 if ok else 1)

# ── 4. --seed（實際跑 train_arch.py）────────────────────────────────
print('4. --seed、--corr-radius 實際訓練（--crop 96 112 96，每輪 2 步）')
PY = sys.executable
TA = os.path.join(HERE, 'train_arch.py')
WORK = tempfile.mkdtemp(prefix='verify_corr_seed_')
BASE = [PY, TA, os.path.join(V3, 'train'), '--atlas', ATLAS, '--gpu', args.gpu, '--image-loss', 'ncc',
        '--lambda', '1', '--int-steps', '7', '--int-downsize', '1', '--crop', '96', '112', '96',
        '--steps-per-epoch', '2']
PYR = ['--arch', 'pyramid']
LOSS = re.compile(r'epoch: (\d+)\s+step: (\d+)/\d+.*?loss: ([0-9.eE+-]+)')


def train(tag, extra, epochs=2, expect_fail=False):
    md = os.path.join(WORK, tag)
    cmd = BASE + ['--model-dir', md, '--epochs', str(epochs)] + extra
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    if expect_fail:
        return r
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
        check(False, '%s 跑失敗（回傳 %d）' % (tag, r.returncode))
        return md, {}
    losses = {(int(e), int(s)): float(v) for e, s, v in LOSS.findall(r.stdout)}
    return md, losses


def same_pt(a, b):
    sa, sb = torch.load(a, map_location='cpu')['model_state'], torch.load(b, map_location='cpu')['model_state']
    return all(torch.equal(sa[k], sb[k]) for k in sa if not k.endswith('.grid'))


mdA, LA = train('A_seed7', PYR + ['--seed', '7'])
mdB, LB = train('B_seed7', PYR + ['--seed', '7'])
mdC, LC = train('C_seed8', PYR + ['--seed', '8'])
print('      loss（第幾輪, 第幾步）：seed 7 第一次 %s' % {k: round(v, 6) for k, v in sorted(LA.items())})
print('                             seed 7 第二次 %s' % {k: round(v, 6) for k, v in sorted(LB.items())})
print('                             seed 8        %s' % {k: round(v, 6) for k, v in sorted(LC.items())})
if LA and LB and LC:
    check(same_pt(os.path.join(mdA, '0000.pt'), os.path.join(mdB, '0000.pt')), 'a. 同一個 seed：初始權重逐位元相同')
    check(LA[(1, 1)] == LB[(1, 1)], 'a. 同一個 seed：第 1 步 loss 相同（%.6f vs %.6f）' % (LA[(1, 1)], LB[(1, 1)]))
    dmax = max(abs(LA[k] - LB[k]) for k in LA)
    check(dmax < 1e-3, 'a. 同一個 seed：每一步 loss 最大差 %.2e（GPU 反向傳播不固定造成，要很小）' % dmax)
    check(not same_pt(os.path.join(mdA, '0000.pt'), os.path.join(mdC, '0000.pt')), 'b. 換 seed：初始權重不同')
    check(abs(LA[(1, 1)] - LC[(1, 1)]) > 1e-3, 'b. 換 seed：第 1 步 loss 不同（%.6f vs %.6f）' % (LA[(1, 1)], LC[(1, 1)]))

    # c. 接著練：拿 A 第 1 輪結束存的 0001.pt（與 optim/0001.optim）接著練第 2 輪
    mdD = os.path.join(WORK, 'D_resume')
    os.makedirs(os.path.join(mdD, 'optim'))
    shutil.copy(os.path.join(mdA, '0001.pt'), mdD)
    shutil.copy(os.path.join(mdA, 'optim', '0001.optim'), os.path.join(mdD, 'optim'))
    _, LD = train('D_resume', PYR + ['--seed', '7', '--initial-epoch', '1',
                                    '--load-model', os.path.join(mdD, '0001.pt')])
    print('      接著練第 2 輪：%s；一口氣練完的第 2 輪：%s'
          % ({k: round(v, 6) for k, v in sorted(LD.items())}, {k: round(v, 6) for k, v in sorted(LA.items()) if k[0] == 2}))
    if LD:
        dmax = max(abs(LD[k] - LA[k]) for k in LD)
        check(set(LD) == {(2, 1), (2, 2)} and dmax < 1e-3,
              'c. 接著練：第 2 輪每一步 loss 跟一口氣練完的最大差 %.2e（同一串受試者）' % dmax)

_, LE = train('E_old_cmd', PYR, epochs=1)
check(len(LE) == 2, 'd. 不給 --seed、--corr-radius（以前的指令）：跑得起來（%d 步）' % len(LE))
mdF, LF = train('F_pyr_corr', PYR + ['--corr-radius', '1', '--seed', '7'], epochs=1)
check(len(LF) == 2, 'd. 由粗到細＋correlation：跑得起來（loss %s）' % [round(v, 6) for v in LF.values()])
_, LG = train('G_comb_corr', ['--arch', 'cascade', '--n-cascades', '2', '--stage', 'pyramid', '--rcn',
                              '--corr-radius', '1', '--seed', '7'], epochs=1)
check(len(LG) == 2, 'd. 合併版＋correlation：跑得起來（loss %s）' % [round(v, 6) for v in LG.values()])
r = train('H_mismatch', PYR + ['--initial-epoch', '1', '--load-model', os.path.join(mdF, '0001.pt')],
          expect_fail=True)
check(r.returncode != 0 and 'corr-radius' in (r.stdout + r.stderr),
      'e. --load-model 有 correlation、這次沒給 --corr-radius：擋下來')

shutil.rmtree(WORK, ignore_errors=True)
print('\n%s' % ('全部通過' if ok else '有沒過的項目'))
sys.exit(0 if ok else 1)
