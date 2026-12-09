# -*- coding: utf-8 -*-
"""改架構用的網路（2026-10-06 起；CLAUDE.md 待辦 5、文獻/對位模型文獻筆記.md §7）。

原則：全部是「加上去的」—— voxelmorph-code 裡的 VxmDense 一行都不改，舊的 .pt 照舊能讀。
老師如果不希望改架構：這個檔、ASD/train_arch.py、run_train.py 的 --arch 拿掉即可；
評估腳本用的 load_model() 遇到舊模型就是原本的 VxmDense.load，留著也沒有影響。

VxmCascade：把 n 顆 VoxelMorph 串起來（RCN：Zhao et al., ICCV 2019）
---------------------------------------------------------------------
    第 1 顆：受試者 → 位移 U1
    第 k 顆：受試者照 U_{k-1} 搬好（每次都從原圖重新內插，不會越搬越糊）→ 修正 u_k
             U_k(x) = u_k(x) + U_{k-1}(x + u_k(x))
             （SpatialTransformer 的慣例是 out(x) = in(x + u(x))，所以「搬好的再搬一次」的總位移就是這條）
    每一顆都是完整的 VxmDense（各自的權重；速度場版的話各自積分，每一段本身都不會翻）。
    跟 VxmDense 一樣：model(受試者, atlas, registration=True) -> (搬好的受試者, 一個全尺寸的總位移)
    → test_dice.py、check_folding.py、visualize_*.py 算法都不用改，只要改用 load_model() 讀檔。
    訓練時 model(受試者, atlas) -> (搬好的受試者, [每一顆積分前的形變場])，平滑項每一顆都要算（見 train_arch.py）。

這個接法跟 ASD/test_multipass.py（第 0 步：同一顆模型連跑幾次）完全一樣；
cascade_from_single() 把同一顆的權重放進每一顆，結果要跟 test_multipass.py 一致（試跑時用來對答案）。

VxmPyramid：由粗到細（第 2 步；Mamba 那篇的 dual stream + pyramid + warping、Dual-PRNet、LapIRN 同一類）
---------------------------------------------------------------------
    VoxelMorph 原文的 U-Net 特徵有粗有細，但形變只在最後輸出一次（TMI 2019 Fig. 3）。這裡改成：
    1. 兩張影像**各自**用同一個編碼器抽特徵（共用權重），不再一開始就疊在一起
       —— 才能只把「移動影像的特徵」照目前的形變拉過去（由粗到細一定要這樣，兩件事綁在一起）
    2. 解碼器從 1/16 開始，**每一層都出一個速度場**、積分成這一層的小修正 u_k，接到前面的總位移上，再放大到下一層：
             U_k(x) = u_k(x) + U↑(x + u_k(x))      （U↑ = 上一層的總位移放大 2 倍、向量也乘 2）
       下一層先用 U↑ 把移動影像的特徵拉過去，看到的是已經對好大半的樣子，只要修細節。
    其他照 VxmDense：層數與通道數（預設 enc 16 32 32 32、dec 32 32 32 32 32 16 16，原文 Fig. 3）、
    3×3×3 卷積＋LeakyReLU(0.2)、步長 2 縮小、最近鄰放大、跳接、速度場積分 7 次（每一層都積分，每一段本身不會翻）。
    參數約 41 萬（VxmDense 30 萬）：解碼器每層多吃一份「固定影像的特徵」。
    訓練時 model(受試者, atlas) -> (搬好的受試者, [每一層積分前的速度場])，平滑項每一層都算。
    （粗的層用的是粗格子的單位；粗格子上的差分剛好就是實際形變的梯度，所以同一個 λ 對每一層的意思一樣。）

兩個疊在一起：VxmCascade(stage='pyramid') —— 串兩顆，每一顆都是 VxmPyramid（mix_cascade_pyramid）
---------------------------------------------------------------------
    接法跟串接一樣，只是每一顆換成由粗到細的網路；平滑項是「每一顆的每一層」都罰（2 顆 × 5 層 = 10 項）。
    用來看兩種設計的進步加不加得起來（跟 mix_exp6、mix_cascade、mix_pyramid 湊成 2 × 2）。

load_model(path, device)：看存檔裡的 config['arch'] 決定蓋哪一種網路；沒有 arch 就是原本的 VxmDense。

照原作程式補上的細節（2026-10-21，使用者：「要先看過他們原始碼再寫自己程式」；對照見手冊 §29）
---------------------------------------------------------------------
都是開關，預設＝舊行為，舊的 .pt（config 裡沒有這些鍵）讀進來結果一模一樣。
  VxmCascade(flow_mult, border) —— RCN（github.com/microsoft/Recursive-Cascaded-Networks，commit 0709490）
    flow_mult = 1/n：network/recursive_cascaded_networks.py 第 48～50 行每顆 stem 給 flow_multiplier=1/n_cascades，
                     base_networks.py 的 VoxelMorph 輸出 net * flow_multiplier；平滑項罰的是乘過的（第 120 行）。
                     我們乘在每顆網路的輸出（速度場，積分前），平滑項也算在乘過的速度場上。
    border = True：  network/spatial_transformer.py 的 Dense3DSpatialTransformer 取樣時 tf.clip_by_value 把座標夾回影像內
                     （warp_padding 預設 False），等於 grid_sample 的 padding_mode='border'。
                     只改串接那一層的 warp（warp 移動影像、合成兩顆形變）；每顆內部的積分維持 VoxelMorph 原本的。
  VxmPyramid(detach_compose) —— DWP（Jian et al., WBIR 2024；github.com/BailiangJ/rethink-reg，commit 97175ff）
    detach_compose = True：models/networks/vxm_pwc.py 第 97 行 warp(prev_flow, delta_flow.detach()) + delta_flow，
                     合成時 δ 只當「去哪裡取上一層的形變」的座標、不往回傳梯度（往前算出來的形變不變）。
    DWP 的另一項「粗的層也算相似度」是 loss，在 ASD/train_arch.py --dwp；這裡只提供各層的總形變（return_levels=True）。

correlation 層（2026-12-09 加；DWP 期刊版的 C ＝ DWCP，arXiv 2512.01913；thesis/methods/arch_methods.md I1）
---------------------------------------------------------------------
開關，預設 corr_radius = 0 ＝ 舊行為（舊的 .pt 沒有這個鍵，讀進來結果一模一樣）。
  VxmPyramid(corr_radius=r)、VxmCascade(stage='pyramid', corr_radius=r)（傳給每一顆）
  照 rethink-reg（github.com/BailiangJ/rethink-reg；筆電 D:\\MyHome\\MRI\\orig_repos\\rethink-reg）：
    models/networks/correlation.py 的 WinCorrTorch（mode='for'）：固定影像特徵的每一格，跟移動影像特徵在
        (2r+1)³ 個鄰居位置各做一次內積（對通道加總），得到 (2r+1)³ 個通道；除以 √C（scale=True）、
        不先正規化（norm_vectors=False）、移動特徵外圍補 0（padding='constant'）；鄰居的順序同 itertools.product。
    models/networks/vxm_pwc.py 的 WarpCorrPyramidalDecoder._build_skip：skip ＝ [corr | 固定影像特徵]，
        **搬過的移動影像特徵不再直接放進去**（腦部設定 tasks/brainmri/configs/pwc_cfg.py：type='VXMPlus_PWC'、
        corr_radius=[1, 1, 1, 1]）。
  我們的對應：1/2～1/16 四層（k ≥ 1）的輸入從 [搬過的移動特徵, 固定特徵, 上一層] 改成 [corr, 固定特徵, 上一層]；
  原尺寸那層（k = 0，特徵就是影像本身、1 個通道）不加 —— DWP 最細只到 1/2，沒有這一層。
"""
import os
import sys
from itertools import product

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as nnf
from torch.distributions.normal import Normal

ROOT =os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, 'voxelmorph-code') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'voxelmorph-code'))
os.environ.setdefault('VXM_BACKEND', 'pytorch')
os.environ.setdefault('NEURITE_BACKEND', 'pytorch')
import voxelmorph as vxm                                                  # noqa: E402
from voxelmorph.torch.modelio import LoadableModel, store_config_args     # noqa: E402


def stage_flows(m, source, target, mult=1.0):
    """跟 VxmDense.forward（networks.py:180-205）同一套計算，但同時回傳兩個形變場：
    積分完、全尺寸的位移（拿來搬東西、往下接），以及積分前的形變場（給平滑項，跟 train.py 一樣）。
    mult：RCN 的 flow_multiplier（每顆輸出乘 1/n）；1.0 時跟以前完全一樣。"""
    x = m.unet_model(torch.cat([source, target], dim=1))
    pos = m.flow(x)
    if mult != 1.0:
        pos = pos * mult
    if m.resize:
        pos = m.resize(pos)
    pre = pos
    if m.integrate:
        pos = m.integrate(pos)
        if m.fullsize:
            pos = m.fullsize(pos)
    return pos, pre


class BorderTransformer(vxm.torch.layers.SpatialTransformer):
    """SpatialTransformer（layers.py:6）一模一樣的算法，只把 grid_sample 改成 padding_mode='border'：
    取到影像外面時用最靠近的邊界值，不補 0（RCN 的 Dense3DSpatialTransformer 用 clip 把座標夾回影像內，效果相同）。"""

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode, padding_mode='border')


def window_corr(x, y, radius):
    """局部 correlation（照 rethink-reg correlation.py 的 WinCorrTorch，mode='for'、norm_vectors=False、
    scale=True、padding='constant'，見檔頭）。x：固定影像特徵，y：（搬過的）移動影像特徵，形狀都是 (B, C, D, H, W)。
    回傳 (B, (2r+1)³, D, H, W)：第 j 個通道 ＝ Σ_c x[c, p] · y[c, p + o_j] / √C，o_j 依 itertools.product 的順序。"""
    assert x.shape == y.shape, (x.shape, y.shape)
    w = 2 * radius + 1
    spatial = x.shape[2:]
    y_pad = nnf.pad(y, [radius] * (2 * len(spatial)), mode='constant')
    corr = torch.cat([(x * y_pad[(..., *[slice(o, o + s) for o, s in zip(off, spatial)])]).sum(dim=1, keepdim=True)
                      for off in product(range(w), repeat=len(spatial))], dim=1)
    return corr * (x.shape[1] ** -0.5)


class VxmCascade(LoadableModel):
    """n 顆網路串起來，最後接成一個總位移。參數名稱跟 VxmDense 一樣，多 n_cascades 和 stage：
        stage='vxm'（預設）    每一顆是 VxmDense —— 第 1 步 mix_cascade
        stage='pyramid'        每一顆是 VxmPyramid —— 串接和由粗到細疊在一起（mix_cascade_pyramid）
    照 RCN 原作程式（10-21，見檔頭）：flow_mult = 1/n、border = True；stage='pyramid' 時 detach_compose 傳給每一顆 VxmPyramid。
    corr_radius（12-09，見檔頭）：stage='pyramid' 時傳給每一顆 VxmPyramid；0 ＝ 不加 correlation。"""

    @store_config_args
    def __init__(self, inshape, nb_unet_features=None, int_steps=7, int_downsize=2, n_cascades=2,
                 arch='cascade', stage='vxm', flow_mult=1.0, border=False, detach_compose=False, corr_radius=0):
        super().__init__()
        assert arch == 'cascade', arch
        assert n_cascades >= 1, n_cascades
        assert stage in ('vxm', 'pyramid'), stage
        assert stage == 'pyramid' or not detach_compose, 'detach_compose 只給由粗到細的網路用'
        assert stage == 'pyramid' or not corr_radius, 'corr_radius 只給由粗到細的網路用'
        net = vxm.networks.VxmDense if stage == 'vxm' else VxmPyramid
        kw = dict(nb_unet_features=nb_unet_features, int_steps=int_steps, int_downsize=int_downsize)
        if stage == 'pyramid':
            kw['detach_compose'] = detach_compose
            kw['corr_radius'] = corr_radius
        self.stage = stage
        self.flow_mult = flow_mult
        self.stages = nn.ModuleList([net(inshape, **kw) for _ in range(n_cascades)])
        # border = False 時用原本的 SpatialTransformer（舊模型的計算一個位元都不變）
        self.transformer = (BorderTransformer if border else vxm.torch.layers.SpatialTransformer)(inshape)
        # 省顯存用（訓練腳本 --grad-checkpoint 會打開，不存進 config）：每一顆的中間結果不留，反向傳播時再算一次。
        # 算出來的數字一樣，只是比較慢；給顯存不夠的時候用。
        self.grad_ckpt = False

    def _run_stage(self, m, src, target, keep_levels=False):
        """一顆的（總位移, 積分前的形變場…[, 各層的總形變…]），攤平成一個 tuple（checkpoint 要這樣）。"""
        if self.stage == 'vxm':
            u, pre = stage_flows(m, src, target, self.flow_mult)
            return (u, pre)
        if keep_levels:                                   # DWP 的多尺度 loss 要用各層的總形變（只有最後一顆）
            u, pre, Us = m.fields(src, target, mult=self.flow_mult, keep_levels=True)
            return (u,) + tuple(pre) + tuple(Us)
        u, pre = m.fields(src, target, mult=self.flow_mult)   # 由粗到細：每一層一個速度場，全部都要罰
        return (u,) + tuple(pre)

    def forward(self, source, target, registration=False, return_levels=False, levels_stage=None):
        """return_levels=True（訓練用，只給 stage='pyramid'）：另外回傳某一顆的（輸入影像, 各層總形變, 各層的 warp），
        給 train_arch.py --dwp 算粗的層的相似度。
        levels_stage：回傳第幾顆（0 起算）。None（預設）= 最後一顆 —— RCN 只對最後一顆算相似度，所以子層 loss 也只算最後一顆。
        2026-11-13 加（手冊 §31.14 選項 1）：train_arch.py --dwp-ms-stage first 傳 0，子層 loss 改算第 1 顆；預設行為不變。"""
        assert not return_levels or self.stage == 'pyramid', 'return_levels 只給 stage=pyramid 用'
        U, pres, extra = None, [], None
        last = len(self.stages) - 1
        want = last if levels_stage is None else levels_stage
        assert 0 <= want <= last, levels_stage
        for i, m in enumerate(self.stages):
            src = source if U is None else self.transformer(source, U)
            keep = return_levels and i == want
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                out = torch.utils.checkpoint.checkpoint(self._run_stage, m, src, target, keep, use_reentrant=False)
            else:
                out = self._run_stage(m, src, target, keep)
            u = out[0]
            if keep:
                nl = (len(out) - 1) // 2
                pres.extend(out[1:1 + nl])
                extra = (src, list(out[1 + nl:]), m.warp)
            else:
                pres.extend(out[1:])
            U = u if U is None else u + self.transformer(U, u)
        moved = self.transformer(source, U)
        if registration:
            return moved, U
        if return_levels:
            return moved, pres, extra
        return moved, pres


class VxmPyramid(LoadableModel):
    """由粗到細：兩張影像各自抽特徵，解碼器每一層都出形變、先把移動影像的特徵拉過去再修（見檔頭）。"""

    @store_config_args
    def __init__(self, inshape, nb_unet_features=None, int_steps=7, int_downsize=1, arch='pyramid',
                 detach_compose=False, corr_radius=0):
        super().__init__()
        assert arch == 'pyramid', arch
        assert corr_radius >= 0, corr_radius
        self.detach_compose = detach_compose              # DWP：合成時 δ 不往回傳梯度（見檔頭）
        self.corr_radius = corr_radius                    # DWCP：1/2～1/16 四層用 correlation 取代搬過的移動特徵（見檔頭）；0 = 不加
        n_corr = (2 * corr_radius + 1) ** len(inshape) if corr_radius else 0
        assert int_downsize == 1, '由粗到細只做全尺寸積分（--int-downsize 1），粗的層本來就是縮小過的'
        ndims = len(inshape)
        enc_nf, dec_nf = nb_unet_features or ([16, 32, 32, 32], [32, 32, 32, 32, 32, 16, 16])
        n = len(enc_nf)                                   # 縮小幾次（預設 4：1/2、1/4、1/8、1/16）
        assert len(dec_nf) > n, '解碼器的長度要比編碼器多（VoxelMorph 的慣例是「層數 + 3」）'
        assert all(s % 2 ** n == 0 for s in inshape), '影像每邊要能被 %d 整除：%s' % (2 ** n, inshape)
        self.n = n
        shapes = [tuple(s // 2 ** k for s in inshape) for k in range(n + 1)]   # 第 k 層 = 原尺寸 / 2^k
        Conv = getattr(nn, 'Conv%dd' % ndims)
        Block = vxm.networks.ConvBlock                    # 3×3×3 卷積 + LeakyReLU(0.2)，跟 VxmDense 同一個

        # 編碼器（兩張影像共用）：輸入 1 個通道，每次步長 2
        self.enc = nn.ModuleList()
        prev = 1
        for nf in enc_nf:
            self.enc.append(Block(ndims, prev, nf, stride=2))
            prev = nf

        # 解碼器：第 k 層吃「搬過的移動影像特徵 + 固定影像特徵 + 上一層放大的解碼特徵」
        self.blocks = nn.ModuleList()
        out_ch = []
        for k in range(n + 1):
            if k == 0:                                    # 原尺寸：跟 VxmDense 的 extras 一樣（影像本身 1+1 個通道）
                prev, chain = 2 + dec_nf[n - 1], nn.ModuleList()
                for nf in dec_nf[n:]:
                    chain.append(Block(ndims, prev, nf))
                    prev = nf
            else:                                         # 第 k 層：一個卷積，通道數照 VxmDense 的 dec_nf
                # 有 correlation 時，搬過的移動特徵（enc_nf[k-1] 個通道）換成 (2r+1)³ 個 correlation 通道
                cin = (n_corr if corr_radius else enc_nf[k - 1]) + enc_nf[k - 1] + (dec_nf[n - k - 1] if k < n else 0)
                prev = dec_nf[n - k]
                chain = nn.ModuleList([Block(ndims, cin, prev)])
            self.blocks.append(chain)
            out_ch.append(prev)

        # 每一層一個「出速度場」的卷積，初始權重很小（同 VxmDense），一開始每一層都幾乎不動
        self.flows = nn.ModuleList()
        for c in out_ch:
            f = Conv(c, ndims, kernel_size=3, padding=1)
            f.weight = nn.Parameter(Normal(0, 1e-5).sample(f.weight.shape))
            f.bias = nn.Parameter(torch.zeros(f.bias.shape))
            self.flows.append(f)

        self.integrate = (nn.ModuleList([vxm.torch.layers.VecInt(s, int_steps) for s in shapes])
                          if int_steps > 0 else None)
        self.warp = nn.ModuleList([vxm.torch.layers.SpatialTransformer(s) for s in shapes])
        self.up_flow = vxm.torch.layers.ResizeTransform(0.5, ndims)     # 放大 2 倍、向量也乘 2
        self.up_feat = nn.Upsample(scale_factor=2, mode='nearest')     # 跟 VxmDense 的解碼器一樣

    def encode(self, x):
        feats = [x]
        for blk in self.enc:
            feats.append(blk(feats[-1]))
        return feats                                      # feats[k] = 第 k 層（0 是影像本身）

    def fields(self, source, target, mult=1.0, keep_levels=False):
        """回傳（全尺寸的總位移, [每一層積分前的速度場]）。forward 和串接（VxmCascade stage='pyramid'）都用這個。
        mult：串接時 RCN 的每顆輸出乘 1/n（乘在每一層的速度場上）。
        keep_levels=True 時多回傳 [每一層合成後的總形變]，順序同速度場：第 0 個是最粗（1/2^n），最後一個是原尺寸。"""
        fm, ff = self.encode(source), self.encode(target)
        U, h, pres, Us = None, None, [], []
        for k in range(self.n, -1, -1):                   # 從最粗（1/16）到原尺寸
            if U is not None:
                U, h = self.up_flow(U), self.up_feat(h)
            m_k = fm[k] if U is None else self.warp[k](fm[k], U)   # 移動影像的特徵先照目前的形變拉過去
            if self.corr_radius and k >= 1:                         # DWCP：[corr, 固定特徵]，搬過的移動特徵不直接放（見檔頭）
                m_k = window_corr(ff[k], m_k, self.corr_radius)
            x = torch.cat([m_k, ff[k]] + ([h] if h is not None else []), dim=1)
            for blk in self.blocks[k]:
                x = blk(x)
            h = x
            v = self.flows[k](h)
            if mult != 1.0:
                v = v * mult
            pres.append(v)
            u = self.integrate[k](v) if self.integrate is not None else v
            if U is not None:                                       # U_k(x) = u_k(x) + U↑(x + u_k(x))
                U = u + self.warp[k](U, u.detach() if self.detach_compose else u)
            else:
                U = u
            if keep_levels:
                Us.append(U)
        return (U, pres, Us) if keep_levels else (U, pres)

    def forward(self, source, target, registration=False, return_levels=False):
        """return_levels=True（訓練用）：另外回傳（輸入影像, 各層總形變, 各層的 warp），給 train_arch.py --dwp。"""
        if return_levels:
            U, pres, Us = self.fields(source, target, keep_levels=True)
            return self.warp[0](source, U), pres, (source, Us, self.warp)
        U, pres = self.fields(source, target)
        moved = self.warp[0](source, U)
        if registration:
            return moved, U
        return moved, pres


ARCHS = {'cascade': VxmCascade, 'pyramid': VxmPyramid}


def load_model(path, device):
    """讀 .pt：新架構看 config['arch'] 蓋對應的網路；沒有 arch 的（以前所有模型）就是 VxmDense.load。"""
    ck = torch.load(path, map_location=torch.device(device))
    arch = ck['config'].get('arch')
    if arch is None:
        return vxm.networks.VxmDense.load(path, device)
    if arch not in ARCHS:
        raise ValueError('不認得的架構 %r（%s）' % (arch, path))
    model = ARCHS[arch](**ck['config'])
    # 存檔時拿掉了 .grid（SpatialTransformer 的座標格子，建模型時會重算），其他權重一個都不能少
    res = model.load_state_dict(ck['model_state'], strict=False)
    bad = [k for k in res.missing_keys if not k.endswith('.grid')] + list(res.unexpected_keys)
    if bad:
        raise RuntimeError('%s 的權重對不上（%d 個），例如 %s' % (path, len(bad), bad[:3]))
    return model


def cascade_from_single(path, n_cascades, device):
    """把一顆 VxmDense 的權重放進每一顆，得到「同一顆連跑 n 次」的串接網路（試跑時對答案用）。"""
    single = vxm.networks.VxmDense.load(path, device)
    c = single.config
    assert not c.get('bidir') and c.get('nb_unet_levels') is None and c.get('unet_feat_mult', 1) == 1, c
    model = VxmCascade(c['inshape'], nb_unet_features=c['nb_unet_features'], int_steps=c['int_steps'],
                       int_downsize=c['int_downsize'], n_cascades=n_cascades)
    for m in model.stages:
        m.load_state_dict(single.state_dict())
    return model
