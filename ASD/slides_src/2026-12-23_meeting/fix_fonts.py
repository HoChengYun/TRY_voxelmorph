# -*- coding: utf-8 -*-
"""pptxgenjs 的 fontFace 同時寫進 latin、ea、cs。林益如風格要「中文標楷體、英文數字 Arial」：
把每個 <a:latin typeface="標楷體" ...> 改成 Arial（ea 留標楷體），PowerPoint 就會自動分開。用法：python fix_fonts.py deck.pptx"""
import re, shutil, sys, zipfile, os
src = sys.argv[1]
tmp = src + '.tmp'
n = 0
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zo:
    for item in zi.infolist():
        data = zi.read(item.filename)
        if item.filename.endswith('.xml'):
            s = data.decode('utf-8')
            s, k = re.subn(r'<a:latin typeface="標楷體"', '<a:latin typeface="Arial"', s)
            n += k
            data = s.encode('utf-8')
        zo.writestr(item, data)
shutil.move(tmp, src)
print('latin -> Arial：%d 處' % n)
