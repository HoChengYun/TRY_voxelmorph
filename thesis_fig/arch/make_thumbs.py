# -*- coding: utf-8 -*-
"""架構圖用的小圖（thumbs/*.png）：固定影像 f、移動影像 m、搬過去的影像、形變網格。

全部從 MNI152 atlas（公開資料）的同一刀做出來，不用任何受試者影像：
    f        = atlas 軸切面（z = 90，看得到側腦室與深部灰質）
    m        = f 用一個平滑的合成形變 D 扭過（旋轉＋縮放＋局部非線性）
    m∘Φ_k    = 只剩一部分 D 的版本（示意「越串越接近 f」）
    網格圖   = 形變場畫成扭曲的格線（示意 φ 大小）
⚠️ 只是示意圖（schematic），不是模型的實際輸出；論文圖說要寫清楚，或之後換成真的受試者＋模型輸出。

用法：python thesis_fig/arch/make_thumbs.py
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, 'thumbs')
N = 256                                   # 小圖邊長（像素）
Z = 90                                    # 軸切面
os.makedirs(OUT, exist_ok=True)


def load_slice():
    v = np.load(os.path.join(ROOT, 'IXI', 'atlas_mni152_09c_v3.npz'))['vol']
    s = np.rot90(v[:, :, Z])              # 顯示：前方朝上（atlas 是 RAS）
    nz = np.argwhere(s > 0.05)
    (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    half = int(max(r1 - r0, c1 - c0) / 2 * 1.12)   # 留一點黑邊
    pad = np.pad(s, half)
    rc, cc = int(rc) + half, int(cc) + half
    sq = pad[rc - half:rc + half, cc - half:cc + half]
    return np.clip(zoom(sq, N / sq.shape[0], order=1), 0, 1)


def synthetic_field(seed=7):
    """平滑的合成位移場 D（像素）：旋轉 7°、放大 6%、加上局部的非線性扭曲。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    c = (N - 1) / 2
    th, sc = np.deg2rad(7.0), 1.06
    xr = (xx - c) / sc
    yr = (yy - c) / sc
    ax = c + np.cos(th) * xr - np.sin(th) * yr - xx
    ay = c + np.sin(th) * xr + np.cos(th) * yr - yy
    nl = [gaussian_filter(rng.standard_normal((N, N)), 22) for _ in range(2)]
    nl = [n / np.abs(n).max() * 7.0 for n in nl]
    return np.stack([ay + nl[0], ax + nl[1]])           # (dy, dx)


def warp(img, d):
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    return map_coordinates(img, [yy + d[0], xx + d[1]], order=1, mode='constant', cval=0.0)


def save_img(a, name):
    plt.imsave(os.path.join(OUT, name), np.clip(a, 0, 1), cmap='gray', vmin=0, vmax=1)


def save_grid(d, name, step=16, color='#222222', bg='white', lw=1.1):
    """形變場畫成扭曲的格線（d：像素位移，(dy, dx)）。"""
    fig = plt.figure(figsize=(2.56, 2.56), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, N - 1)
    ax.set_ylim(N - 1, 0)
    ax.axis('off')
    fig.patch.set_facecolor(bg)
    t = np.arange(0, N, 2)
    for g in range(step // 2, N, step):
        ys, xs = np.full_like(t, g, dtype=float), t.astype(float)          # 橫線
        ax.plot(xs + d[1][g, t], ys + d[0][g, t], color=color, lw=lw)
        ys, xs = t.astype(float), np.full_like(t, g, dtype=float)          # 直線
        ax.plot(xs + d[1][t, g], ys + d[0][t, g], color=color, lw=lw)
    fig.savefig(os.path.join(OUT, name), dpi=100, facecolor=bg)
    plt.close(fig)


def main():
    f = load_slice()
    D = synthetic_field()
    save_img(f, 'f.png')
    save_img(warp(f, D), 'm.png')                       # 移動影像
    save_img(warp(f, 0.35 * D), 'm_phi1.png')           # 第 1 級後：大致對齊
    save_img(warp(f, 0.04 * D), 'm_phi.png')            # 最後：幾乎對齊
    # 形變網格（只示意大小：第 1 級修大的、第 2 級修小的；放大 1.6 倍比較看得出來）
    save_grid(-1.6 * 0.65 * D, 'grid_phi1.png')
    save_grid(-1.6 * 0.31 * D, 'grid_phi2.png')
    save_grid(-1.6 * 0.96 * D, 'grid_phi.png')
    # 多尺度損失（fig_ms）用：縮小到 1/4、1/8、1/16（average pooling，同 train_arch.py 的 F.avg_pool3d），
    # 再用最近鄰放大回 256 顯示，看得出格子變粗（11-22 加）
    for s in (4, 8, 16):
        for img, name in ((f, 'f'), (warp(f, 0.04 * D), 'mphi')):
            p = img.reshape(N // s, s, N // s, s).mean(axis=(1, 3))
            save_img(np.kron(p, np.ones((s, s))), '%s_d%d.png' % (name, s))
    print('ok ->', OUT, sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
