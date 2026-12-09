# -*- coding: utf-8 -*-
"""12/9 簡報「統計方法」各頁的方程式 → models\\deck_charts\\1209_eq_<名字>.png（600 dpi）

做法同 2026-11-25_meeting\\make_eq.py：字型同論文架構圖（thesis_fig/arch/style.tex：Times＋newtxmath），
編號不畫在圖裡，由 build.js 補在右側；build.js 用固定倍率放（圖上 10 pt = 投影片 16 pt）。
符號：s／i＝受試者、t＝去頭殼方法、y＝Dice、r＝殘留（cm³）；Δ＝同一位受試者兩種方法相減（方法 A − 方法 B）
用法：python ASD\\slides_src\\2026-12-09_meeting\\make_eq.py [名字 ...]（不給就全部）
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
\begin{document}
$\displaystyle """
POST = r"""$
\end{document}
"""

EQ = {
    # 受試者內比較（Cousineau–Morey）
    'ws_norm': r"\tilde{y}_{s,t}=y_{s,t}-\bar{y}_{s\cdot}+\bar{y}_{\cdot\cdot}",
    'ws_ci': r"\bar{\tilde{y}}_{\cdot t}\ \pm\ t_{0.975,\,n-1}\,\frac{\mathrm{SD}\big(\tilde{y}_{\cdot t}\big)}{\sqrt{n}}\,\sqrt{\frac{k}{k-1}},"
             r"\qquad k=3",
    # 配對 Wilcoxon 符號秩檢定
    'wx_w': r"W^{+}=\sum_{i:\ \Delta y_i>0}R_i,\qquad R_i=\mathrm{rank}\big(|\Delta y_i|\big)",
    'wx_p': r"p=\Pr_{H_0}\!\Big(\,\big|W^{+}-\tfrac{n(n+1)}{4}\big|\ \ge\ \big|w^{+}_{\mathrm{obs}}-\tfrac{n(n+1)}{4}\big|\,\Big)",
    # 受試者內斜率（固定效應）
    'fe_model': r"y_{s,t}=a_s+\beta\,r_{s,t}+\varepsilon_{s,t}",
    'fe_beta': r"\hat{\beta}_j=\frac{N_j}{D_j}=\frac{\sum_{s}\sum_{t}\big(r_{s,t}-\bar{r}_{s\cdot}\big)\big(y_{s,t}-\bar{y}_{s\cdot}\big)}"
               r"{\sum_{s}\sum_{t}\big(r_{s,t}-\bar{r}_{s\cdot}\big)^{2}}",
    'fe_pool': r"\hat{\beta}_{\mathrm{pool}}=\frac{\sum_{j=1}^{32}N_j}{\sum_{j=1}^{32}D_j}",
    # 多重比較（Benjamini–Hochberg）
    'bh': r"p_{(i)}\ \le\ \frac{i}{m}\,\alpha,\qquad m=68,\quad \alpha=0.05",
    'q': r"q_{(i)}=\min_{j\,\ge\,i}\ \frac{m}{j}\,p_{(j)}",
    # 穩健方法
    'spearman': r"\rho=\mathrm{corr}\big(\mathrm{rank}(\Delta r_i),\ \mathrm{rank}(\Delta y_i)\big)",
    'theilsen': r"\hat{b}=\mathop{\mathrm{median}}\limits_{i<j}\ \frac{\Delta y_j-\Delta y_i}{\Delta r_j-\Delta r_i}",
    # Part 4：correlation 層（12-09；ASD/arch.py window_corr，照 rethink-reg WinCorrTorch：除以 √c、不正規化、邊界補 0）
    'corr': r"C_l(x,\mathbf{d})=\frac{1}{\sqrt{c}}\sum_{k=1}^{c}F^{l}_{f,k}(x)\,\big(F^{l}_{m,k}\circ\tilde{\Phi}_{l+1}\big)(x+\mathbf{d}),"
            r"\qquad \mathbf{d}\in\{-1,0,1\}^{3}",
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
        png = os.path.join(OUT, '1209_eq_%s' % name)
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
