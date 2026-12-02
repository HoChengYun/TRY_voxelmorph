# -*- coding: utf-8 -*-
"""編譯架構圖：fig_*.tex、eq/*.tex → out/*.pdf（論文用，向量）＋ out/*.png（投影片用，600 dpi）。

需要 MiKTeX（pdflatex、pdftoppm）。小圖先跑 make_thumbs.py。
用法：python thesis_fig/arch/build.py [fig_rcn ...]（不給就全部編）
"""
import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
DPI = 600


def build(tex):
    name = os.path.splitext(os.path.basename(tex))[0]
    src_dir = os.path.dirname(tex)
    tmp = os.path.join(OUT, '_tmp')
    os.makedirs(tmp, exist_ok=True)
    env = dict(os.environ, TEXINPUTS=HERE + os.pathsep + src_dir + os.pathsep)
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                        '-output-directory', tmp, os.path.basename(tex)],
                       cwd=src_dir if src_dir else HERE, env=env,
                       capture_output=True, text=True, errors='replace')
    if r.returncode != 0:
        log = r.stdout[-3000:]
        print('FAIL', name, '\n', log)
        return False
    pdf = os.path.join(OUT, name + '.pdf')
    shutil.copyfile(os.path.join(tmp, name + '.pdf'), pdf)
    subprocess.run(['pdftoppm', '-r', str(DPI), '-png', '-singlefile', pdf,
                    os.path.join(OUT, name)], check=True)
    print('ok  ', name)
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    want = sys.argv[1:]
    texs = sorted(glob.glob(os.path.join(HERE, 'fig_*.tex')) + glob.glob(os.path.join(HERE, 'eq', '*.tex')))
    if want:
        texs = [t for t in texs if os.path.splitext(os.path.basename(t))[0] in want]
    ok = all([build(t) for t in texs])
    shutil.rmtree(os.path.join(OUT, '_tmp'), ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
