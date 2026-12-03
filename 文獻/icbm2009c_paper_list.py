"""ICBM 2009c Nonlinear Symmetric vs. Asymmetric：哪一版比較多論文用（老師 2026-12-03 問的）。

從 Europe PMC 搜尋（摘要＋開放取用論文的全文）抓出所有提到該版本的論文，輸出 Excel：
  摘要（篇數，用 COUNTIFS 從兩張清單算）、Asymmetric、Symmetric（每篇一列）。

只比兩版本身，不另外按 fMRIPrep、深度學習、配準分類（使用者 2026-12-03：分類對 Symmetric 不公平）。
查詢字串跟 2026-12-03 在對話裡數篇數時一字不差（當時 Asym 927 篇、Sym 77 篇）。資料庫會更新，重跑數字可能略有不同。

用法（vxm_env）：
  python 文獻\\icbm2009c_paper_list.py
  python 文獻\\icbm2009c_paper_list.py --out D:\\某處\\清單.xlsx
"""
import argparse
import datetime
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

BASE = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'
HEAD = {'User-Agent': 'literature-list-script/1.0'}

# ── 查詢字串（跟 12-03 數篇數時相同）──
A = ('("MNI152NLin2009cAsym" OR "2009c Nonlinear Asymmetric" OR "2009c Non-linear Asymmetric" '
     'OR "2009c nonlinear asymmetrical" OR "Nonlinear Asymmetrical template version 2009c" '
     'OR "2009c asymmetric" OR "asymmetric 2009c" OR "nlin_asym_09c" OR "2009c asym")')
S = ('("MNI152NLin2009cSym" OR "2009c Nonlinear Symmetric" OR "2009c Non-linear Symmetric" '
     'OR "2009c nonlinear symmetrical" OR "Nonlinear Symmetrical template version 2009c" '
     'OR "2009c symmetric" OR "symmetric 2009c" OR "nlin_sym_09c" OR "2009c sym")')

COLS = ['年份', '標題', '期刊', '作者', '被引用數', '兩版都提到', 'DOI', 'PMID', 'PMCID', 'Europe PMC']
WIDTH = [7, 90, 32, 40, 9, 10, 30, 11, 13, 12]
LAST_ROW = 5000          # 公式範圍上限（目前每張約 1,000 列以內）

FONT = Font(name='Arial', size=10)
BOLD = Font(name='Arial', size=10, bold=True)
TITLE = Font(name='Arial', size=12, bold=True)
LINK = Font(name='Arial', size=10, color='0563C1', underline='single')
HEAD_FILL = PatternFill('solid', fgColor='D9D9D9')


def call(params):
    url = BASE + '?' + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=180) as r:
                d = json.loads(r.read().decode('utf-8'))
            time.sleep(0.3)
            return d
        except Exception as ex:          # Europe PMC 偶爾回 500，等一下再試
            if attempt == 3:
                raise
            print(f'  重試（{ex}）')
            time.sleep(5 * (attempt + 1))


def fetch_all(query, result_type='lite'):
    """cursorMark 翻頁，抓回全部結果；回傳 (hitCount, 結果 list)。"""
    out, cursor, hit = [], '*', None
    while True:
        d = call({'query': query, 'format': 'json', 'resultType': result_type,
                  'pageSize': 1000, 'cursorMark': cursor})
        if hit is None:
            hit = d['hitCount']
        res = d['resultList']['result']
        out += res
        nxt = d.get('nextCursorMark')
        if not res or not nxt or nxt == cursor or len(out) >= hit:
            return hit, out
        cursor = nxt


def key(r):
    return (r.get('source'), r.get('id'))


def ids(query):
    hit, res = fetch_all(query, 'idlist')
    s = {key(r) for r in res}
    if len(s) != hit:
        print(f'  ⚠️ {query[:60]}…：hitCount {hit}，實際抓到 {len(s)}')
    return s


def clean(s):
    # 標題常是轉義過的標記（&lt;i&gt;via&lt;/i&gt;）：先解轉義，再去標記
    s = html.unescape(html.unescape(s or ''))
    s = re.sub(r'<[^>]+>', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def collect(name, V, both):
    print(f'抓 {name} …')
    hit, recs = fetch_all(V)
    uniq = {key(r): r for r in recs}
    print(f'  hitCount {hit}，抓到 {len(recs)} 筆（不重複 {len(uniq)}）')
    rows = []
    for k, r in uniq.items():
        year = r.get('pubYear')
        rows.append({
            '年份': int(year) if str(year).isdigit() else year,
            '標題': clean(r.get('title')),
            '期刊': clean(r.get('journalTitle') or r.get('bookOrReportDetails', {}).get('publisher', '')
                         or ('預印本' if r.get('source') == 'PPR' else r.get('source', ''))),
            '作者': clean(r.get('authorString')),
            '被引用數': int(r.get('citedByCount') or 0),
            '兩版都提到': '是' if k in both else '否',
            'DOI': r.get('doi', ''),
            'PMID': r.get('pmid', ''),
            'PMCID': r.get('pmcid', ''),
            'Europe PMC': f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}",
        })
    rows.sort(key=lambda x: (-x['被引用數'], -(x['年份'] if isinstance(x['年份'], int) else 0), x['標題']))
    return hit, rows


def write_list(ws, rows):
    for j, c in enumerate(COLS, 1):
        cell = ws.cell(row=1, column=j, value=c)
        cell.font, cell.fill = BOLD, HEAD_FILL
        ws.column_dimensions[cell.column_letter].width = WIDTH[j - 1]
    for i, r in enumerate(rows, 2):
        for j, c in enumerate(COLS, 1):
            v = r[c]
            cell = ws.cell(row=i, column=j)
            if c == 'DOI' and v:
                cell.value, cell.hyperlink, cell.font = v, f'https://doi.org/{v}', LINK
            elif c == 'Europe PMC':
                cell.value, cell.hyperlink, cell.font = '開啟', v, LINK
            else:
                cell.value, cell.font = v, FONT
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = f'A1:{ws.cell(row=1, column=len(COLS)).column_letter}{len(rows) + 1}'


def write_summary(ws, today):
    ws['A1'] = 'ICBM 2009c Nonlinear Asymmetric vs. Symmetric：提到該版本的論文篇數'
    ws['A1'].font = TITLE
    hdr = ['範圍', 'Asymmetric', 'Symmetric', 'Asym ÷ Sym']
    for j, h in enumerate(hdr, 1):
        c = ws.cell(row=3, column=j, value=h)
        c.font, c.fill = BOLD, HEAD_FILL

    def rng(sheet, col):
        return f'{sheet}!${col}$2:${col}${LAST_ROW}'

    # 欄位：F 兩版都提到、J Europe PMC（每篇都有）
    items = [
        ('全部', lambda s: f'=COUNTA({rng(s, "J")})'),
        ('兩版都提到', lambda s: f'=COUNTIFS({rng(s, "F")},"是")'),
    ]
    for i, (label, f) in enumerate(items, 4):
        ws.cell(row=i, column=1, value=label).font = FONT
        ws.cell(row=i, column=2, value=f('Asymmetric')).font = FONT
        ws.cell(row=i, column=3, value=f('Symmetric')).font = FONT
        c = ws.cell(row=i, column=4, value=f'=IF(C{i}=0,"-",B{i}/C{i})')
        c.font, c.number_format = FONT, '0.0'
    n = 4 + len(items) + 1

    notes = [
        f'查詢日期：{today}；資料來源：Europe PMC（https://europepmc.org）。搜尋範圍是摘要，以及開放取用論文的全文。',
        '「提到」不等於「實際使用」：清單代表論文內文寫到該版本的名稱，沒有逐篇核對實際用法；兩版都提到的論文在兩張清單各出現一次。',
        '兩張清單依被引用數（Europe PMC 計數）由多到少排序，可用第一列的篩選鈕篩選。',
        '',
        '查詢字串（原文）：',
        f'Asymmetric：{A}',
        f'Symmetric：{S}',
    ]                    # 給老師看的，不放程式路徑（使用者 2026-12-03）
    for k, t in enumerate(notes):
        c = ws.cell(row=n + k, column=1, value=t)
        c.font = BOLD if t.endswith('（原文）：') else FONT
        c.alignment = Alignment(wrap_text=False)
    ws.column_dimensions['A'].width = 30
    for col in 'BCD':
        ws.column_dimensions[col].width = 13


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(root / 'meeting報告' / 'ICBM2009c_對稱vs非對稱_論文清單.xlsx'))
    args = ap.parse_args()

    today = datetime.date.today().isoformat()
    both = ids(f'{A} AND {S}')
    hit_a, rows_a = collect('Asymmetric', A, both)
    hit_s, rows_s = collect('Symmetric', S, both)

    wb = Workbook()
    write_summary(wb.active, today)
    wb.active.title = '摘要'
    write_list(wb.create_sheet('Asymmetric'), rows_a)
    write_list(wb.create_sheet('Symmetric'), rows_s)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)

    # 驗證用：Python 自己數一次（跟摘要頁的公式同樣的條件）
    both_a = sum(r['兩版都提到'] == '是' for r in rows_a)
    both_s = sum(r['兩版都提到'] == '是' for r in rows_s)
    print(f'\n全部：Asym {len(rows_a)}、Sym {len(rows_s)}（hitCount {hit_a}、{hit_s}）')
    print(f'兩版都提到：Asym 清單 {both_a}、Sym 清單 {both_s}')
    print(f'已存：{out}')


if __name__ == '__main__':
    main()
