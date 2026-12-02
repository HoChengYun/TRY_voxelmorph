# -*- coding: utf-8 -*-
"""11/25 簡報的方程式 → models\\deck_charts\\1125_eq_<名字>.png（600 dpi，透明以外的底色同投影片）

字型跟架構圖相同（thesis_fig/arch/style.tex：Times＋newtxmath）。編號不畫在圖裡，由 build.js 在投影片右側補上，
所以每張圖只有方程式本身、大小一致：build.js 用固定倍率放（圖上 10 pt 的字 = 投影片上 EQ_PT pt）。
用法：python ASD\\slides_src\\2026-11-25_meeting\\make_eq.py [名字 ...]（不給就全部）
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
STYLE = os.path.join(ROOT, 'thesis_fig', 'arch')
OUT = os.path.join(ROOT, 'models', 'deck_charts')
DPI = 600

PRE = r"""\documentclass[border=1.5pt]{standalone}
\usepackage{tikz}
\input{style}
\newcommand{\x}{\mathbf{x}}
\newcommand{\p}{\mathbf{p}}
\newcommand{\Lsim}{\mathcal{L}_{\mathrm{sim}}}
\newcommand{\Lreg}{\mathcal{L}_{\mathrm{reg}}}
\newcommand{\Lms}{\mathcal{L}^{\mathrm{ms}}}
\newcommand{\Pt}{\tilde{\Phi}}
\newcommand{\U}{\mathcal{U}}
\begin{document}
$\displaystyle """
POST = r"""$
\end{document}
"""

EQ = {
    # 符號定義（11-24 使用者：代號都要有方程式）。ℒ_sim、ℒ_reg 同 VoxelMorph 論文式 (6)、(7)，NCC 同程式取全部體素平均
    'def_id': r"\mathrm{Id}(\x)=\x,\qquad m\circ\mathrm{Id}=m",
    'def_sim': r"\Lsim\big(f,\ w\big)=-\frac{1}{|\Omega|}\sum_{\p\in\Omega}"
               r"\frac{\Big(\sum_{\p_i}\big(f(\p_i)-\bar{f}(\p)\big)\big(w(\p_i)-\bar{w}(\p)\big)\Big)^{2}}"
               r"{\sum_{\p_i}\big(f(\p_i)-\bar{f}(\p)\big)^{2}\ \sum_{\p_i}\big(w(\p_i)-\bar{w}(\p)\big)^{2}},"
               r"\qquad w=m\circ\varphi",
    'def_reg': r"\Lreg(\varphi)=\frac{1}{|\Omega|}\sum_{\p\in\Omega}\big\|\nabla u(\p)\big\|^{2},\qquad \varphi=\mathrm{Id}+u",
    'def_exp': r"\exp(v)=\varphi^{(T)},\qquad \varphi^{(0)}=\mathrm{Id}+\frac{v}{2^{T}},\qquad "
               r"\varphi^{(t+1)}=\varphi^{(t)}\circ\varphi^{(t)},\qquad T=7",
    # 基本運算
    # 記號同 VoxelMorph 論文（11-24 使用者）：φ、Φ 是映射（給目的地），u、U 是位移；φ = Id + u、Φ = Id + U
    'warp': r"(m\circ\varphi)(\x)=m\big(\varphi(\x)\big),\qquad \varphi(\x)=\x+u(\x)",
    'comp': r"(\varphi_1\circ\varphi_2)(\x)=\varphi_1\big(\varphi_2(\x)\big)=\x+u_2(\x)+u_1\big(\x+u_2(\x)\big),\qquad "
            r"m\circ(\varphi_1\circ\varphi_2)=(m\circ\varphi_1)\circ\varphi_2",
    # RCN
    'rcn_stage': r"\varphi_k=g_{\theta_k}\big(m\circ\Phi_{k-1},\ f\big),\qquad \Phi_0=\mathrm{Id}",
    'rcn_comp': r"\Phi_k=\Phi_{k-1}\circ\varphi_k,\qquad k=1,\dots,n",
    'rcn_loss': r"\mathcal{L}=\Lsim\big(f,\ m\circ\Phi_n\big)+\lambda\sum_{k=1}^{n}\Lreg(\varphi_k)",
    # DWP
    'dwp_enc': r"F_m^{l}=E_l(m),\qquad F_f^{l}=E_l(f),\qquad l=0,\dots,4",
    'dwp_up': r"\Pt_{l+1}=\U\big(\Phi_{l+1}\big),\qquad \Pt_{l+1}(\x)\approx 2\,\Phi_{l+1}(\x/2)",
    'dwp_dec': r"\big(h_l,\ v_l\big)=D_l\Big(\big[\,F_m^{l}\circ\Pt_{l+1},\ \U(h_{l+1}),\ F_f^{l}\,\big]\Big)",
    'dwp_comp': r"\varphi_l=\exp(v_l),\qquad \Phi_l=\Pt_{l+1}\circ\varphi_l,\qquad \Phi=\Phi_0",
    'dwp_loss': r"\mathcal{L}=\Lsim\big(f,\ m\circ\Phi_0\big)+\lambda\sum_{l=0}^{4}\Lreg(v_l)+\sum_{l=2}^{4}2^{-l}\,\Lms_l(\Phi_l)",
    'dwp_ms': r"\Lms_l(\Phi_l)=\Lsim\big(f_{\downarrow l},\ m_{\downarrow l}\circ\Phi_l\big)+\lambda\,\Lreg(\Phi_l)",
    # 合併
    'comb': r"\Phi^{(1)}=\mathrm{DWP}_{\theta_1}(m,\ f),\qquad \Phi^{(2)}=\mathrm{DWP}_{\theta_2}\big(m\circ\Phi^{(1)},\ f\big),\qquad "
            r"\Phi=\Phi^{(1)}\circ\Phi^{(2)}",
    'comb_loss': r"\mathcal{L}=\Lsim\big(f,\ m\circ\Phi\big)+\lambda\sum_{k=1}^{2}\sum_{l=0}^{4}\Lreg\big(v^{(k)}_l\big)"
                 r"+\sum_{l=2}^{4}2^{-l}\,\Lms_l\big(\Phi^{(1)}_l\big)",
    # 四項細節
    'd1': r"v^{(k)}_l\ \leftarrow\ \tfrac{1}{n}\,v^{(k)}_l,\qquad n=2",
    'd2': r"(m\circ\Phi)(\x)=m\Big(\mathrm{clip}_{\Omega}\big(\Phi(\x)\big)\Big),\qquad "
          r"\mathrm{clip}_{\Omega}(\p)_i=\min\big(\max(p_i,\,0),\,N_i-1\big)",
    'd3': r"U_l(\x)=u_l(\x)+\tilde{U}_{l+1}\big(\x+\mathrm{sg}[u_l(\x)]\big),\qquad \Phi_l=\mathrm{Id}+U_l,\ \ \varphi_l=\mathrm{Id}+u_l",
    'd4': r"\sum_{l=2}^{4}2^{-l}\Big[\Lsim\big(f_{\downarrow l},\ m^{(k)}_{\downarrow l}\circ\Phi^{(k)}_l\big)"
          r"+\lambda\,\Lreg\big(\Phi^{(k)}_l\big)\Big],\qquad m^{(1)}=m,\ \ m^{(2)}=m\circ\Phi^{(1)}",
}


def build(name, body):
    tmp = tempfile.mkdtemp()
    try:
        tex = os.path.join(tmp, 'eq.tex')
        open(tex, 'w', encoding='utf-8').write(PRE + body + POST)
        env = dict(os.environ, TEXINPUTS=STYLE + os.pathsep)
        r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'eq.tex'],
                           cwd=tmp, env=env, capture_output=True, text=True, errors='replace')
        if r.returncode != 0:
            print('FAIL', name, r.stdout[-2000:])
            return False
        png = os.path.join(OUT, '1125_eq_%s' % name)
        subprocess.run(['pdftoppm', '-r', str(DPI), '-png', '-singlefile', os.path.join(tmp, 'eq.pdf'), png], check=True)
        print('ok  ', name)
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    want = sys.argv[1:] or list(EQ)
    ok = all([build(n, EQ[n]) for n in want])
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
