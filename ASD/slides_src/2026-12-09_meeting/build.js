// 12/9 meeting 簡報（2026-12-02 開始）。預定內容（使用者 12-02）：
//   11/25 會議之紅字（p1 Bland–Altman、p7 傳統方法 ANTs SyN、p12 深層灰質）＋ v3 合併版之結果＋ 10/29 會議 p15 參數量
//   目前 11 頁：統計方法（受試者內比較）1 頁、Part 1 複習 11/25 第 7 頁 1 頁（12-02 使用者：老師可能沒看清楚）、Bland–Altman 圖 2 頁（p1、p12）、各腦區 Dice（p12）1 頁、
//   統計方法（受試者內斜率 β）1 頁、表面分區（改良 11/25 p10、p11）2 頁、Part 3 參數量 2 頁；
//   統計方法另 3 頁（p 值、FDR、穩健方法）：12-02 晚使用者「沒把握能講好」拿掉 → SHOW_STATS = false（程式留著；講稿在 講稿.md 最後）；
//   12-03 使用者把受試者內比較、表面分區 2 頁放回（SHOW_STAT_WITHIN、SHOW_SURFACE = true）；
//   12-03 使用者：「殘留影響明顯之 11 區」2 頁（三對方法兩兩比較）在多方法下不是好方法 → 拿掉（SHOW_EFFECT = false）；
//   12-03 曾改成只放嚴格 β（扣受試者與方法效應）FDR 入選之 18 區、全部區域放附錄；12-04 使用者：β 一律用寬鬆版（只扣受試者效應）、
//   不挑區 → 各腦區 Dice、表面分區回到全部 32 區，附錄拿掉（SHOW_SELECTION = false）；受試者內斜率那頁放回（SHOW_STAT_BETA），給老師看 β 之公式；
//   12-04 晚使用者：加 ANTs SyN（11/25 紅字 p7）→ 複習頁之表格與 Dice 圖加 ANTs；Bland–Altman 2 頁、各腦區 Dice、表面分區左右 2 頁各接一頁 ANTs 版
//   （SHOW_ANTS；數字＝make_review_dice.py、make_ba.py、make_region_dice.py、ASD/v3_surface_slopes.py 之 ants 鍵）→ 共 16 頁；
//   其餘等結果（v3 合併版）再加。
//   12-09 使用者：「去說架構線遇到的問題，以及接著往其他方向去豐富我們合併版的模型」→ 最後加 Part 4 共 3 頁（SHOW_ARCH_NEXT；前 17 頁不動）：
//   coarse-to-fine 單獨 vs 合併各指標、val 曲線、correlation 層（數字＝make_arch_issues.py；圖＝thesis_fig/arch/fig_corr.tex；式＝make_eq.py corr）。
//   使用者：候選模組先只講 correlation 層；H1「就把各項數據好好說」
// 版面、配色、寫法沿用 2026-11-25_meeting。數字＝make_params.py（1209_params.json），不手打。
// 給老師之簡報：正式學術用語、每條約一行、不放 ΔDice、Dice 只用論文 30 結構。
const path = require('path');
const fs = require('fs');
const pptxgen = require(require.resolve('pptxgenjs', {
  paths: [path.join(__dirname, '..', '2026-09_mix_tigerbx', 'node_modules')],
}));

const HERE = __dirname;
const OUT = process.argv[2] || path.join(HERE, 'deck.pptx');
const ROOT = path.join(HERE, '..', '..', '..');
const CH = (n) => path.join(ROOT, 'models', 'deck_charts', n);
const PR = JSON.parse(fs.readFileSync(CH('1209_params.json'), 'utf8'));
const DATE = '2026-12-09';
// 12-02 晚使用者：統計方法 5 頁、表面分區 2 頁「沒把握能講好」→ 拿掉。改成 true 就放回（講稿.md 最後「已拿掉之頁」那幾段要改回「## 第 N 頁」並重編頁碼）
// 12-03 使用者：統計方法只放回第一頁（受試者內比較，SHOW_STAT_WITHIN），表面分區 2 頁放回；其餘 4 頁統計方法仍拿掉
const SHOW_STATS = false;
const SHOW_STAT_WITHIN = true;
const SHOW_SURFACE = true;
// 12-03 使用者：兩兩比較的「殘留影響明顯之 11 區」2 頁拿掉（程式留著；改 true 就放回，講稿在 講稿.md 最後）
const SHOW_EFFECT = false;
// 12-04 使用者：「β 都先放寬鬆的」、不挑區 → false＝各腦區 Dice、表面分區放全部 32 區（只寫只扣受試者效應之 β），沒有附錄。
//   true＝12-03 的版本（正文只放嚴格 β FDR 入選之 18 區＋最後附錄 3 頁放全部區域；截圖在 備用_已拿掉之頁\12-04拿掉_*）
const SHOW_SELECTION = false;
// 12-04 使用者：給老師看 β 怎麼來的公式原理 → 統計方法「受試者內斜率」那頁放回（SHOW_STATS = false 時也放；式編號接在受試者內比較之後）
const SHOW_STAT_BETA = true;
// 12-04 晚使用者：傳統方法 ANTs SyN 之版本（複習頁加欄、5 頁 ANTs 版接在各 VoxelMorph 頁之後）。false＝回到 11 頁版（複習頁也回到原樣）
// 只做了不挑區之版本（SHOW_SELECTION = false）；SHOW_SELECTION = true 時 ANTs 頁不放
const SHOW_ANTS = true;
// 12-09 使用者：Part 4 架構線之問題與下一步（3 頁，放在最後）；false ＝ 回到 17 頁版
const SHOW_ARCH_NEXT = true;

const C = { INK: '141A1D', PAPER: 'FFFFFF', RULE: 'D9D9D2', MUTED: '5F6A6B', HI: 'F7E9E7' };
const F = { SANS: 'Microsoft JhengHei', MONO: 'Consolas', SERIF: 'Times New Roman' };
const f4 = (x) => x.toFixed(4);
const f2 = (x) => x.toFixed(2);
const pval = (p) => (p < 0.001 ? 'p < 0.001' : 'p = ' + p.toFixed(3));
const up4 = (x) => (Math.ceil(x * 1e4 - 1e-9) / 1e4).toFixed(4);     // 寫「≤」「至多」時用：無條件進位，免得寫出比實際值小的上限

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.title = '12/9 會議';
pres.author = 'HoChengYun';
const W = 13.333, M = 0.6, CW = 12.13;     // CW：內容寬
let page = 0;
const SLIDES = [];    // 每頁的 slide 與標題（檔尾把 講稿.md 寫進備忘稿時核對標題）
const FOOT = { x: M, y: 6.98, w: 11.6, h: 0.3, fontSize: 10, color: C.MUTED };

function pngSize(p) { const b = fs.readFileSync(p); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function txt(s, text, o) {
  s.addText(text, Object.assign({ fontFace: F.SANS, color: C.INK, margin: 0, isTextBox: true, valign: 'top', lang: 'zh-TW' }, o));
}
function base(eyebrow, title) {
  const s = pres.addSlide();
  page += 1;
  SLIDES.push({ s, title });
  s.background = { color: C.PAPER };
  txt(s, eyebrow, { x: M, y: 0.42, w: 11.5, h: 0.28, fontSize: 12, bold: true, color: C.MUTED, charSpacing: 2 });
  txt(s, title, { x: M, y: 0.74, w: 12.1, h: 0.7, fontSize: 24, bold: true });
  txt(s, String(page).padStart(2, '0'), { x: W - M - 0.8, y: 7.0, w: 0.8, h: 0.28, fontFace: F.MONO, fontSize: 11, color: C.MUTED, align: 'right' });
  return s;
}
function table(s, rows, o) {
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: C.MUTED, fontSize: 12, fill: { color: C.PAPER } } }));
  const body = rows.slice(1).map((r) => r.map((c) => (typeof c === 'object' ? c : { text: String(c) })));
  s.addTable([head].concat(body), Object.assign({
    fontFace: F.SANS, fontSize: 13, color: C.INK, valign: 'middle', lang: 'zh-TW',
    border: { type: 'solid', pt: 0.75, color: C.RULE }, fill: { color: C.PAPER }, margin: [0.06, 0.1, 0.06, 0.1],
  }, o));
}
function bullets(s, items, o) {
  const arr = items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } }));
  s.addText(arr, Object.assign({ fontFace: F.SANS, fontSize: 15, color: C.INK, margin: 0, isTextBox: true, valign: 'top', paraSpaceAfter: 8, lang: 'zh-TW' }, o));
}
function fitImage(s, p, x, y, maxW, maxH, alt) {
  if (!fs.existsSync(p)) throw new Error('找不到圖片 ' + p);
  const z = pngSize(p);
  let w = maxW, h = maxW * z.h / z.w;
  if (h > maxH) { h = maxH; w = maxH * z.w / z.h; }
  s.addImage({ path: p, x: x + (maxW - w) / 2, y, w, h, altText: alt || '' });
  return { x: x + (maxW - w) / 2, w, h };
}

// ── 統計方法（使用者 12-02：老師對這些統計不熟，各用一頁解釋原理；插在第一次用到的那頁之前）
// 方程式＝make_eq.py（1209_eq_*.png），同 11-25：一律同一個倍率（圖上 10 pt → 投影片 16 pt），編號 (n) 靠該欄右邊。
// 圖＝make_stats_demo.py（1209_stat_*.png，數字 1209_stat_demo.json）。式編號依放了哪幾頁統計方法排（EQNO），建檔時核對；
// 圖上寫死的只有「式 1、2」（受試者內比較，一定是第一頁）與「式 8」（FDR 那頁，只在 SHOW_STATS 時出現，那時就是 8）；
// 受試者內斜率的圖 12-04 起不寫式編號（那頁可能單獨放回，編號會變）
const EQ_SCALE = 1.6;
const EQ_ORDER = [];
if (SHOW_STATS || SHOW_STAT_WITHIN) EQ_ORDER.push('ws_norm', 'ws_ci');
if (SHOW_STATS) EQ_ORDER.push('wx_w', 'wx_p');
if (SHOW_STATS || SHOW_STAT_BETA) EQ_ORDER.push('fe_model', 'fe_beta', 'fe_pool');
if (SHOW_STATS) EQ_ORDER.push('bh', 'q', 'spearman', 'theilsen');
if (SHOW_ARCH_NEXT) EQ_ORDER.push('corr');      // Part 4 在最後，編號接在統計方法之後
const EQNO = Object.fromEntries(EQ_ORDER.map((k, i) => [k, i + 1]));
if (SHOW_STATS && (EQNO.ws_ci !== 2 || EQNO.bh !== 8)) throw new Error('圖上寫的式編號（2、8）跟 EQNO 對不上');
let EQN = 0;
// 12-06 使用者：統計方法頁的公式「進場沒有說是從哪裡來的觀念」→ 每式下方加一行小字「來源」（從哪個熟悉的公式變來）。
//   SHOW_EQ_SRC = false 就回到 12-04 的版面（圖高 3.15、無來源列）
const SHOW_EQ_SRC = true;
const EQ_SRC_H = 0.5;
function eqRow(s, names, y, rowH, src) {
  // 同一列放 2～3 式：編號 (n) 緊跟在各自的方程式右邊（放在欄的最右邊會貼著下一式的開頭，看起來像下一式的標號）；
  // 每欄＝方程式寬＋編號 0.85 吋，剩下的平均分給各欄當間距
  const sz = names.map((name) => {
    const p = CH('1209_eq_' + name + '.png');
    if (!fs.existsSync(p)) throw new Error('找不到方程式 ' + p + '（先跑 make_eq.py）');
    const z = pngSize(p);
    return { p, w: z.w / 600 * EQ_SCALE, h: z.h / 600 * EQ_SCALE };
  });
  const NUMW = 0.85;
  const extra = (CW - 0.15 - sz.reduce((a, o) => a + o.w + NUMW, 0)) / names.length;
  if (extra < 0.3) throw new Error('方程式太寬：' + names.join('、'));
  let xc = M + 0.15;
  names.forEach((name, i) => {
    const { p, w, h } = sz[i];
    EQN += 1;
    if (EQNO[name] !== EQN) throw new Error('方程式編號對不上：' + name + ' 應為 (' + EQNO[name] + ')，實際 (' + EQN + ')');
    s.addImage({ path: p, x: xc, y: y + (rowH - h) / 2, w, h, altText: name });
    txt(s, '(' + EQN + ')', { x: xc + w + 0.25, y: y + rowH / 2 - 0.17, w: NUMW - 0.25, h: 0.34, fontFace: F.SERIF, fontSize: 16, valign: 'middle' });
    if (src && src[i]) {
      // 來源列：寬度＝這一欄（最後一欄到內容右緣）
      const cw = i === names.length - 1 ? M + CW - xc : w + NUMW + extra - 0.2;
      txt(s, '式 ' + EQN + ' 來源：' + src[i], { x: xc, y: y + rowH + 0.02, w: cw, h: EQ_SRC_H, fontSize: 11, color: C.MUTED });
    }
    xc += w + NUMW + extra;
  });
}
const SD = JSON.parse(fs.readFileSync(CH('1209_stat_demo.json'), 'utf8'));
const mn = (x, d) => x.toFixed(d).replace('-', '−');
const STAT_BUL = { x: M, y: 5.55, w: CW, h: 1.35, fontSize: 13, paraSpaceAfter: 3 };
function statSlide(sub, title, img, alt, eqs, items, foot, src) {
  const s = base('統計方法' + sub, title);
  const useSrc = SHOW_EQ_SRC && src;
  // 有來源列時圖縮矮，讓出 EQ_SRC_H；條列位置不變（STAT_BUL.y = 5.55）
  const imgH = useSrc ? 3.15 - EQ_SRC_H + 0.07 : 3.15;
  fitImage(s, CH(img), M, 1.38, CW, imgH, alt);
  eqRow(s, eqs, 1.38 + imgH + 0.09, 0.8, useSrc ? src : null);
  if (items !== null) bullets(s, items, STAT_BUL);     // null：條列、頁尾等之後的頁建好再補（受試者內比較那頁要寫表面分區的頁碼）
  if (foot !== null) txt(s, foot, FOOT);
  return s;
}
// 12-04 使用者：表面分區圖的十字要說明怎麼來 → 受試者內比較那頁的條列寫「第 n 頁十字之直線即 (b) 之誤差線」、表面分區頁尾寫「第 n 頁式 1、2」；
// 頁碼建頁時記下（WS_PAGE：受試者內比較；SURF_PAGES：表面分區正文兩頁）
let WS_PAGE = 0, WS_SLIDE = null, WS_FINISH = null;
const SURF_PAGES = [];

// ═════════════════════════════════════════════ 封面
{
  const s = pres.addSlide();
  page += 1;
  s.background = { color: C.PAPER };
  SLIDES.push({ s, title: '12/9 會議' });
  txt(s, 'VoxelMorph × ASD', { x: M, y: 2.2, w: 12, h: 0.4, fontSize: 16, bold: true, color: C.MUTED, charSpacing: 2 });
  txt(s, '去頭殼殘留之影響（傳統方法）；合併架構於 v3 資料', { x: M, y: 2.7, w: 12, h: 0.9, fontSize: 34, bold: true });
  txt(s, 'Part 1　11/25 會議之回覆：各腦區 Dice（含深層灰質）、Bland–Altman 圖、傳統方法（ANTs SyN）\nPart 2　合併架構於 v3 資料\nPart 3　各模型之參數量（10/29 會議 p15）'
    + (SHOW_ARCH_NEXT ? '\nPart 4　架構線之問題與下一步' : ''),
    { x: M, y: 3.9, w: 12, h: SHOW_ARCH_NEXT ? 1.85 : 1.4, fontSize: 16, color: C.INK, paraSpaceAfter: 6 });
  txt(s, DATE, { x: M, y: 6.6, w: 4, h: 0.3, fontFace: F.MONO, fontSize: 12, color: C.MUTED });
}

// ═════════════════════════════════════════════ 統計方法（一）（二）：用於之後所有三種方法之比較（第一頁就是配對 Wilcoxon）
if (SHOW_STATS || SHOW_STAT_WITHIN) {
  const o = SD.within, n = SD.n;
  WS_SLIDE = statSlide(SHOW_STATS ? '（一）受試者內比較' : '：受試者內比較','受試者內比較：受試者間差異遠大於方法間差異，須先扣除', '1209_stat_within.png',
    'L superior parietal 之 Dice：(a) 原始值與一般 95% CI；(b) 扣除各受試者平均後與受試者內 95% CI', ['ws_norm', 'ws_ci'], null, null, [
      '每位減去自身三種方法之平均，再加回總平均 → 消去受試者間差異，總平均不變',
      '一般平均數之 t 信賴區間（平均 ± t × SD／√n），套用於式 1 之值；√(k/(k−1)) 補回扣除平均所減少之變異',
    ]);
  WS_PAGE = page;
  // 條列與頁尾等表面分區建好再補（第三條要寫那兩頁的頁碼）
  WS_FINISH = (sp) => {
    bullets(WS_SLIDE, [
      '同一受試者經三種方法處理；以 L superior parietal 為例，受試者間 SD ' + o.sd_between.toFixed(3) + '，受試者內（方法間）SD ' + o.sd_within.toFixed(3),
      '(a) 一般 95% CI（約 ±' + Math.max(...o.ci_raw).toFixed(3) + '）包含受試者間變異；(b) 受試者內 95% CI（式 2，約 ±'
        + Math.max(...o.ci_ws).toFixed(3) + '）僅反映同一人換方法之變動；兩圖平均相同',
      'tigerbx 高於 FreeSurfer 者 ' + o.tb_gt_fs + '/' + n + ' 位；本報告之配對檢定、受試者內斜率' + (SHOW_SELECTION ? '（含挑區）' : '') + '皆基於此原則'
        + (sp.length ? '（第 ' + sp.join('、') + ' 頁十字之直線即 (b) 之誤差線）' : ''),
    ], STAT_BUL);
    txt(WS_SLIDE, 'VoxelMorph（SVF），test ' + n + ' 位；y：Dice，s：受試者，t：去頭殼方法；下標「·」表示對該下標取平均；n：受試者數，k：方法數；(b) 為 Cousineau–Morey 法', FOOT);
  };
}
if (SHOW_STATS) {
  const o = SD.wilcoxon, n = SD.n;
  statSlide('（二）配對 Wilcoxon 符號秩檢定', 'p 值：假設兩方法無差異時，觀察到同等或更極端結果之機率', '1209_stat_wilcoxon.png',
    '配對 Wilcoxon 符號秩檢定：(a) 示意之秩次、(b) 虛無假設下之分布、(c) 實際 FreeSurfer − SynthStrip', ['wx_w', 'wx_p'], [
      '(a) 每位受試者兩方法相減（Δy），依 |Δy| 由小到大給秩次 R；正差之秩次和為 W⁺（式 3）',
      '(b) H₀ 下每位之正負如擲硬幣；p＝與觀察值同等或更極端之組合比例（式 4）：' + o.toy_n_extreme + '/32 = ' + o.toy_p.toFixed(2),
      '(c) 次頁之比較：FreeSurfer vs SynthStrip，' + o.real_n_pos + '/' + n + ' 位較高，p = ' + o.real_p.toFixed(2) + '；p 大表示未見差異，非證明兩者相同',
    ], 'Δyᵢ：受試者 i 兩方法之 Dice 差；n：受試者數；w⁺obs：實際資料之 W⁺；H₀：兩方法無差異；以秩次計算，不需常態假設；(a)、(b) 為虛構數值；(c) 為 VoxelMorph（SVF），30 個結構');
}

// ═════════════════════════════════════════════ Part 1　11/25 會議之回覆
const EB1 = 'Part 1　11/25 會議之回覆';
// 複習 11/25 第 7 頁（使用者 12-02：老師可能沒看清楚，再複習一次）。數字照 11/25 的 1125_v3_numbers.json（make_v3.py，tigerbx 已練完），不重算；
// 跟 11/25 原頁的差別：表格多「殘留中位數」「皮質 68 區 Dice」兩欄、拿掉「挑選之 epoch」（放備忘稿）；左邊多殘留的箱形圖（make_review_p7.py 從 1125_v3_mask_box.png 裁的）
{
  const V = JSON.parse(fs.readFileSync(CH('1125_v3_numbers.json'), 'utf8'));
  const T3 = ['freesurfer', 'synthstrip', 'tigerbx'];
  const TN = { freesurfer: 'FreeSurfer', synthstrip: 'SynthStrip', tigerbx: 'tigerbx' };
  const MK = V.mask, MDL = V.model, MP = V.model_pairs, KP = V.mask_pairs;
  const PK = ['freesurfer_synthstrip', 'freesurfer_tigerbx', 'synthstrip_tigerbx'];
  const pminDice = Math.min(...PK.map((k) => MP[k].dice.p));
  const pminAff = Math.min(...PK.map((k) => MP[k].aff.p));
  // tigerbx 殘留少於另兩者之人數；皮質 68 區 tigerbx 較高之人數（model_pairs 的 n = 前者較高之人數）
  const tbLess = [KP.freesurfer_tigerbx.res.n, KP.synthstrip_tigerbx.res.n];
  const tbDk = [V.n - MP.freesurfer_tigerbx.dk.n, V.n - MP.synthstrip_tigerbx.dk.n];
  const tbDkP = Math.max(MP.freesurfer_tigerbx.dk.p, MP.synthstrip_tigerbx.dk.p);
  const fold = (x) => (x < 1 ? x.toFixed(1) : String(Math.round(x)));
  const same = pminDice >= 0.05;
  const hl = (t) => ({ text: t, options: { bold: true, fill: { color: C.HI } } });
  let s;
  if (SHOW_ANTS) {
    // 12-04 晚：Dice 兩欄寫「VoxelMorph／ANTs」兩個數（make_review_dice.py → 1209_review_dice.json；VoxelMorph 之值跟 MDL 相同，該程式已核對）
    const RV = JSON.parse(fs.readFileSync(CH('1209_review_dice.json'), 'utf8'));
    const spread = (m) => Math.max(...T3.map((t) => RV[t][m].dice30)) - Math.min(...T3.map((t) => RV[t][m].dice30));
    const maxd = Math.max(spread('vxm'), spread('ants'));
    s = base(EB1 + '（複習 11/25 第 7 頁；加入 p7 傳統方法 ANTs SyN）', '複習：殘留量差異明顯；30 個結構之 Dice，三種方法之差至多 ' + up4(maxd));   // up4：同條列、第 5 頁標題
    const two = (t, k) => f4(RV[t].vxm[k]) + '／' + f4(RV[t].ants[k]);
    const row = (t) => { const o = MDL[t]; return [TN[t], hl(MK[t].res_med.toFixed(0)), f4(o.aff), hl(two(t, 'dice30')), two(t, 'dk_dice'), f2(o.hd95), fold(o.fold_vox), f2(o.sdlogj)]; };
    table(s, [['去頭殼方法', '殘留中位數（cm³）', 'Affine', '配準後 Dice\nVoxelMorph／ANTs', '皮質 68 區 Dice\nVoxelMorph／ANTs', 'HD95\n（mm）', 'Folding\n（voxel／位）', 'SDlogJ']]
      .concat(T3.map(row)),
    { x: M, y: 1.45, w: CW, colW: [1.45, 1.75, 0.95, 2.05, 2.05, 1.2, 1.75, 0.93], fontSize: 13, rowH: [0.58, 0.37, 0.37, 0.37] });
  } else {
    s = base(EB1 + '（複習 11/25 第 7 頁）', same ? '複習：殘留量差異明顯，30 個結構之 Dice 三種方法卻相同' : '複習：配準之整體表現（30 個結構）');
    const row = (t) => { const o = MDL[t]; return [TN[t], hl(MK[t].res_med.toFixed(0)), f4(o.aff), hl(f4(o.dice)), f4(o.dk_dice), f2(o.hd95), fold(o.fold_vox), f2(o.sdlogj)]; };
    table(s, [['去頭殼方法', '殘留中位數（cm³）', 'Affine', '配準後 Dice', '皮質 68 區 Dice', 'HD95（mm）', 'Folding（voxel／位）', 'SDlogJ']]
      .concat(T3.map(row)),
    { x: M, y: 1.45, w: CW, colW: [1.65, 1.95, 1.0, 1.45, 1.65, 1.45, 2.0, 0.98], fontSize: 13, rowH: 0.37 });
  }
  // 兩張圖並排：殘留（左）、Dice（右）；同一高度，整組置中
  const IY = SHOW_ANTS ? 3.22 : 3.05, IH = SHOW_ANTS ? 2.45 : 2.75, GAP = 0.5;
  const P1 = CH('1209_review_res_box.png'), P2 = CH(SHOW_ANTS ? '1209_review_dice_box.png' : '1125_v3_dice_box.png');
  const r1 = pngSize(P1), r2 = pngSize(P2);
  const w1 = IH * r1.w / r1.h, w2 = IH * r2.w / r2.h;
  const x1 = M + (CW - w1 - GAP - w2) / 2;
  fitImage(s, P1, x1, IY, w1, IH, '三種去頭殼方法之殘留體積（每位受試者）');
  fitImage(s, P2, x1 + w1 + GAP, IY, w2, IH, SHOW_ANTS ? '三種去頭殼方法之 Dice（30 個結構；affine、VoxelMorph、ANTs SyN，每位受試者）'
    : '三種去頭殼方法之 Dice（30 個結構；affine 與配準後，每位受試者）');
  const allLess = tbLess.every((n) => n === V.n);
  if (SHOW_ANTS) {
    const RV = JSON.parse(fs.readFileSync(CH('1209_review_dice.json'), 'utf8'));
    const BA = JSON.parse(fs.readFileSync(CH('1209_ba.json'), 'utf8')).ants.dice30;
    const gap = T3.reduce((a, t) => a + RV[t].vxm.dice30 - RV[t].ants.dice30, 0) / T3.length;      // VoxelMorph − ANTs（三組平均）
    const pmaxA = Math.max(...PK.map((k) => BA['reg|' + k].p));
    const dmaxA = Math.max(...PK.map((k) => Math.abs(BA['reg|' + k].mean)));
    const allNeg = PK.every((k) => BA['reg|' + k].mean < 0);       // 前者殘留較多（FS > SS > TB），差皆 < 0 ＝殘留較多者 Dice 較低
    bullets(s, [
      '殘留：tigerbx 最少（' + (allLess ? V.n + ' 位皆少於另兩者' : '少於另兩者 ' + tbLess.map((n) => n + '/' + V.n).join('、') + ' 位')
        + '）；VoxelMorph 30 個結構之 Dice：兩兩比較 p ≥ ' + pminDice.toFixed(2) + '（affine 亦同，p ≥ ' + pminAff.toFixed(2) + '）',
      'ANTs SyN：Dice 較 VoxelMorph 低約 ' + gap.toFixed(3) + '；方法間之差雖小（≤ ' + up4(dmaxA) + '），'
        + (allNeg ? '皆為殘留較多者較低' : '方向不一') + '（三對 p ≤ ' + pmaxA.toFixed(3) + '）',
      // 12-04：拿掉「VoxelMorph 僅皮質 68 區可見差異（94/131、103/131 位）」那條（老師 11/25：不要用人數比）；皮質 68 區之數字仍在表格
      '殘留之影響侷限於殘留附近之皮質；以下以 Bland–Altman 圖與各腦區檢視（各頁皆接 ANTs 版）',
    ], { x: M, y: 5.8, w: CW, h: 1.12, fontSize: 13, paraSpaceAfter: 2 });
    txt(s, 'test ' + V.n + ' 位；論文之 30 個結構（皮質併回左右各一）；配對 Wilcoxon 檢定；殘留定義同 11/25；HD95、Folding、SDlogJ 為 VoxelMorph（SVF）；ANTs 之 folding 皆為 0', FOOT);
  } else bullets(s, [
    '殘留：tigerbx 最少（' + (allLess ? V.n + ' 位皆少於另兩者' : '少於另兩者 ' + tbLess.map((n) => n + '/' + V.n).join('、') + ' 位')
      + '）；30 個結構之 Dice：兩兩比較 p ≥ ' + pminDice.toFixed(2) + '（affine 亦同，p ≥ ' + pminAff.toFixed(2) + '）',
    '僅皮質 68 區之平均可見差異：tigerbx ' + f4(MDL.tigerbx.dk_dice) + ' 高於 FreeSurfer ' + f4(MDL.freesurfer.dk_dice) + '、SynthStrip '
      + f4(MDL.synthstrip.dk_dice) + '（' + tbDk.map((n) => n + '/' + V.n).join('、') + ' 位，' + pval(tbDkP) + '）',
    '殘留之影響侷限於殘留附近之皮質；以下以 Bland–Altman 圖與各腦區檢視',
  ], { x: M, y: 5.9, w: CW, h: 1.0, fontSize: 13, paraSpaceAfter: 3 });
  if (!SHOW_ANTS) txt(s, 'VoxelMorph（SVF），test ' + V.n + ' 位；論文之 30 個結構（皮質併回左右各一）；配對 Wilcoxon 檢定；殘留定義同 11/25；folding：MNI152 腦內 |J| ≤ 0 之 voxel 數（每位平均）', FOOT);
}
// p1「BA Plot」、p12「不要用人數比；也可以去看深層區」→ Bland–Altman 圖 2 頁。圖與數字＝make_ba.py（1209_ba_dice30／groups.png、1209_ba.json；
// 同 11-27 ASD/v3_ba_deep.py 之圖，拿掉「A 較高 n/131 位」、改成投影片尺寸）
// 12-04 晚：兩頁各接一頁 ANTs SyN 版（make_ba.py 之 1209_ba_*_ants.png、1209_ba.json 之 ants 鍵）；VoxelMorph 那兩頁之字不變
{
  const BA = JSON.parse(fs.readFileSync(CH('1209_ba.json'), 'utf8'));
  const PK = ['freesurfer_synthstrip', 'freesurfer_tigerbx', 'synthstrip_tigerbx'];
  const pmin = (a) => Math.min(...a.map((o) => o.p));
  const pmax = (a) => Math.max(...a.map((o) => o.p));
  const half = (a) => a.map((o) => (o.loa[1] - o.loa[0]) / 2);                       // 一致性界限之半寬
  const rng = (a) => '±' + Math.min(...a).toFixed(3) + '～' + Math.max(...a).toFixed(3);
  const VN = JSON.parse(fs.readFileSync(CH('1125_v3_numbers.json'), 'utf8')).mask;
  // 三對皆「前者殘留較多」（殘留中位數 FreeSurfer > SynthStrip > tigerbx）才寫「殘留較多者較低」
  const resOrder = VN.freesurfer.res_med > VN.synthstrip.res_med && VN.synthstrip.res_med > VN.tigerbx.res_med;
  {
    const reg = PK.map((k) => BA.dice30['reg|' + k]), aff = PK.map((k) => BA.dice30['aff|' + k]);
    const maxAbs = Math.max(...reg.map((o) => Math.abs(o.mean)));
    const s = base(EB1 + '（p1 Bland–Altman 圖）', pmin(reg) >= 0.05 ? 'Bland–Altman 圖：30 個結構之 Dice，三種去頭殼方法一致' : 'Bland–Altman 圖：30 個結構之 Dice');
    fitImage(s, CH('1209_ba_dice30.png'), M, 1.38, CW, 4.45, '30 個結構平均 Dice 之 Bland–Altman 圖：affine 與配準後，三對去頭殼方法');
    bullets(s, [
      '配準後：三對方法之平均差皆在 ±' + maxAbs.toFixed(4) + ' 以內（p ≥ ' + pmin(reg).toFixed(2) + '）；affine 亦無差異（p ≥ ' + pmin(aff).toFixed(2) + '）',
      '一致性界限（平均差 ± 1.96 SD）：affine 約 ' + rng(half(aff)) + '，配準後縮小為約 ' + rng(half(reg)),
    ], { x: M, y: 5.98, w: CW, h: 0.85, fontSize: 13, paraSpaceAfter: 3 });
    txt(s, '每點一位受試者；x：兩方法之平均 Dice；y：Dice 差（前者 − 後者）；虛線：平均差；點線：平均差 ± 1.96 SD；六格縱軸相同；配對 Wilcoxon 檢定；VoxelMorph（SVF），test '
      + BA.n + ' 位', FOOT);
  }
  if (SHOW_ANTS) {     // 30 個結構，ANTs SyN
    const reg = PK.map((k) => BA.ants.dice30['reg|' + k]), aff = PK.map((k) => BA.ants.dice30['aff|' + k]);
    const regV = PK.map((k) => BA.dice30['reg|' + k]);
    const maxAbs = Math.max(...reg.map((o) => Math.abs(o.mean)));
    const allNeg = reg.every((o) => o.mean < 0);
    const s = base(EB1 + '（p1 Bland–Altman 圖；p7 傳統方法 ANTs SyN）', pmin(reg) >= 0.05 ? 'Bland–Altman 圖（ANTs SyN）：30 個結構之 Dice，三種去頭殼方法一致'
      : 'Bland–Altman 圖（ANTs）：30 個結構之差至多 ' + up4(maxAbs) + '，惟達統計顯著');
    fitImage(s, CH('1209_ba_dice30_ants.png'), M, 1.38, CW, 4.2, '30 個結構平均 Dice 之 Bland–Altman 圖：affine 與 ANTs SyN 配準後，三對去頭殼方法');
    bullets(s, [
      'ANTs 配準後之平均差（由左至右）：' + reg.map((o) => mn(o.mean, 4)).join('、') + '（' + reg.map((o) => pval(o.p)).join('；') + '）',
      (allNeg && resOrder ? '三對皆為殘留較多之方法 Dice 較低' : '三對之方向不一') + '；VoxelMorph（前頁）三對皆無差異（p ≥ ' + pmin(regV).toFixed(2) + '）',
      '一致性界限：affine 約 ' + rng(half(aff)) + '，ANTs 配準後約 ' + rng(half(reg)) + '（VoxelMorph 約 ' + rng(half(regV)) + '）',
    ], { x: M, y: 5.72, w: CW, h: 1.15, fontSize: 13, paraSpaceAfter: 3 });
    txt(s, '每點一位受試者；x：兩方法之平均 Dice；y：Dice 差（前者 − 後者）；虛線：平均差；點線：± 1.96 SD；上列 affine 同前頁；配對 Wilcoxon 檢定；ANTs SyN，test '
      + BA.n + ' 位', FOOT);
  }
  {
    const G = (g, k) => BA.groups[g + '|' + k];
    const tb = [G('surface', 'freesurfer_tigerbx'), G('surface', 'synthstrip_tigerbx')];
    const fss = G('surface', 'freesurfer_synthstrip');
    const dp = PK.map((k) => G('deep', k));
    const ok = tb.every((o) => o.ci[1] < 0 && o.res_diff_mean_cm3 > 0) && pmin(dp) >= 0.05;
    const s = base(EB1 + '（p1 Bland–Altman 圖、p12 深層區）', ok ? 'Bland–Altman 圖（分區）：差異僅見於殘留所在之表面區' : 'Bland–Altman 圖（分區）');
    fitImage(s, CH('1209_ba_groups.png'), M, 1.32, CW, 5.0, '表面 32 區、其他皮質 36 區、深層灰質之平均 Dice 之 Bland–Altman 圖，顏色為殘留差');
    bullets(s, [
      '表面 32 區：tigerbx 較 FreeSurfer、SynthStrip 高 ' + tb.map((o) => Math.abs(o.mean).toFixed(4)).join('、') + '（' + pval(Math.max(...tb.map((o) => o.p)))
        + '）；點多為紅色，即另兩者殘留較多',
      'FreeSurfer vs SynthStrip 於表面區無差異（p = ' + fss.p.toFixed(2) + '）；深層灰質旁幾無殘留，三對皆無差異（p ≥ ' + pmin(dp).toFixed(2) + '）',
    ], { x: M, y: 6.38, w: CW, h: 0.58, fontSize: 13, paraSpaceAfter: 2 });
    txt(s, '括號：95% CI；顏色：該群區域旁之殘留差（前者 − 後者，cm³；紅＝前者殘留較多）；各列縱軸、色階不同；配對 Wilcoxon 檢定；VoxelMorph（SVF），test '
      + BA.n + ' 位', FOOT);
  }
  if (SHOW_ANTS) {     // 分區，ANTs SyN
    const GA = (g, k) => BA.ants.groups[g + '|' + k], GV = (g, k) => BA.groups[g + '|' + k];
    const TBK = ['freesurfer_tigerbx', 'synthstrip_tigerbx'];
    const tb = TBK.map((k) => GA('surface', k)), tbV = TBK.map((k) => GV('surface', k));
    const ot = TBK.map((k) => GA('other', k)), otV = PK.map((k) => GV('other', k));
    const dp = PK.map((k) => GA('deep', k));
    const sum = (a) => a.reduce((x, o) => x + Math.abs(o.mean), 0);
    const ratio = sum(tb) / sum(tbV);
    const abs4 = (a) => a.map((o) => Math.abs(o.mean).toFixed(4)).join('、');
    const dMax = Math.max(...dp.map((o) => Math.abs(o.mean))), dRes = Math.max(...dp.map((o) => Math.abs(o.res_diff_mean_cm3)));
    const mixed = dp.some((o) => o.mean > 0) && dp.some((o) => o.mean < 0);
    const ok = tb.every((o) => o.ci[1] < 0) && ot.every((o) => o.ci[1] < 0);
    const s = base(EB1 + '（p1 Bland–Altman 圖、p12 深層區；p7 ANTs SyN）', ok ? 'Bland–Altman 圖（分區，ANTs）：表面區之差異約為 VoxelMorph 之 ' + ratio.toFixed(1) + ' 倍'
      : 'Bland–Altman 圖（分區，ANTs SyN）');
    fitImage(s, CH('1209_ba_groups_ants.png'), M, 1.32, CW, 4.72, '表面 32 區、其他皮質 36 區、深層灰質之平均 Dice 之 Bland–Altman 圖（ANTs SyN），顏色為殘留差');
    bullets(s, [
      '表面 32 區：tigerbx 較 FreeSurfer、SynthStrip 高 ' + abs4(tb) + '（' + pval(pmax(tb)) + '）；VoxelMorph 為 ' + abs4(tbV),
      '其他皮質 36 區：tigerbx 亦較高 ' + abs4(ot) + '（' + pval(pmax(ot)) + '）；VoxelMorph 之差 ≤ ' + up4(Math.max(...otV.map((o) => Math.abs(o.mean)))) + '，方向不一',
      '深層灰質：差 ≤ ' + up4(dMax) + '（' + dp.map((o) => pval(o.p)).join('；') + '）' + (mixed ? '，方向不一' : '') + '；旁之殘留差 ≤ '
        + (Math.ceil(dRes * 10) / 10).toFixed(1) + ' cm³，非殘留所能解釋',
    ], { x: M, y: 6.1, w: CW, h: 0.85, fontSize: 13, paraSpaceAfter: 2 });
    txt(s, '括號：95% CI；顏色：該群區域旁之殘留差（前者 − 後者，cm³；紅＝前者殘留較多）；各列縱軸、色階不同；配對 Wilcoxon 檢定；ANTs SyN，test '
      + BA.n + ' 位', FOOT);
  }
}
// p12「不要用人數比；也可以去看深層區」→ 各腦區之 Dice（三種去頭殼方法並列）。數字＝make_region_dice.py（1209_region_dice.json）
// 12-03：正文只放入選區（1209_region_dice_sel.png、summary.surface_sel），全部 32 區（原本那頁）原樣放附錄
const EBA = '附錄（全部區域）';
const SL = JSON.parse(fs.readFileSync(CH('1209_surface_slopes.json'), 'utf8'));     // 表面分區之斜率與入選（ASD/v3_surface_slopes.py）
const SEL = SL.selection;
function regionDiceSlide(appendix) {
  const RD = JSON.parse(fs.readFileSync(CH('1209_region_dice.json'), 'utf8'));
  const SU = appendix ? RD.summary.surface : RD.summary.surface_sel, DP = RD.summary.deep, T3 = ['freesurfer', 'synthstrip', 'tigerbx'];
  const three = (o, f) => T3.map((t) => f(o[t])).join(' / ');
  const deepMax = Math.max(...Object.keys(RD.regions).filter((k) => +k < 1000).flatMap((k) => T3.map((t) => RD.regions[k].res[t])));
  const tbBest = SU.dice.tigerbx >= Math.max(SU.dice.freesurfer, SU.dice.synthstrip) && SU.res.tigerbx <= Math.min(SU.res.freesurfer, SU.res.synthstrip);
  const deepSame = Math.max(...T3.map((t) => DP.dice[t])) - Math.min(...T3.map((t) => DP.dice[t])) < 0.001;
  const deepLine = '深層灰質 ' + DP.n_regions / 2 + ' 對（' + DP.n_regions + ' 個結構）：殘留皆 < ' + Math.ceil(deepMax) + ' cm³；Dice ' + three(DP.dice, f4);
  const foot0 = 'VoxelMorph（SVF）於 v3 資料，test ' + RD.n + ' 位之平均；殘留：該區旁之去頭殼殘留（定義同 11/25）；';
  if (appendix) {      // 全部 32 區：SHOW_SELECTION = false 時就是正文那頁
    const s = base(SHOW_SELECTION ? EBA : EB1 + '（p12）', '各腦區 Dice' + (tbBest && deepSame ? '：表面區以殘留最少之 tigerbx 最高；深層灰質平均相同' : '（三種去頭殼方法）'));
    fitImage(s, CH('1209_region_dice.png'), M, 1.38, CW, 4.85, '三種去頭殼方法於表面 32 區與深層灰質之平均 Dice，及各區旁之殘留體積');
    bullets(s, [
      '表面 ' + SU.n_regions + ' 區（平均）：殘留 ' + three(SU.res, (x) => x.toFixed(1)) + ' cm³；Dice ' + three(SU.dice, f4) + '（FreeSurfer / SynthStrip / tigerbx）',
      deepLine,
    ], { x: M, y: 6.3, w: CW, h: 0.62, fontSize: 13, paraSpaceAfter: 2 });
    txt(s, foot0 + '表面 32 區依 atlas 外側面面積選取（不依 Dice），列序依殘留', FOOT);
    return;
  }
  // 入選區中，Dice 最高者＝殘留最少者之區數（make_region_dice.py 算的）；是否都是 tigerbx 另外數
  const tbAll = SEL.labels.filter((l) => { const r = RD.regions[String(l)]; return T3.every((t) => r.dice.tigerbx >= r.dice[t] && r.res.tigerbx <= r.res[t]); }).length;
  const s = base(EB1 + '（p12）', '各腦區 Dice' + (tbAll === SEL.n && deepSame ? '：入選 ' + SEL.n + ' 區皆以殘留最少之 tigerbx 最高；深層灰質相同'
    : '（入選 ' + SEL.n + ' 區與深層灰質）'));
  fitImage(s, CH('1209_region_dice_sel.png'), M, 1.38, CW, 4.55, '三種去頭殼方法於殘留影響明顯之表面區與深層灰質之平均 Dice，及各區旁之殘留體積');
  bullets(s, [
    '入選：表面 ' + RD.summary.surface.n_regions + ' 區各估殘留之受試者內斜率 β（扣除受試者與方法效應），β < 0 且 FDR q < 0.05 → '
      + SEL.n + ' 區（左 ' + SEL.n_L + '、右 ' + SEL.n_R + '；見次兩頁）',
    '入選 ' + SU.n_regions + ' 區（平均）：殘留 ' + three(SU.res, (x) => x.toFixed(1)) + ' cm³；Dice ' + three(SU.dice, f4) + '（FreeSurfer / SynthStrip / tigerbx）',
    deepLine,
  ], { x: M, y: 6.02, w: CW, h: 0.92, fontSize: 13, paraSpaceAfter: 2 });
  txt(s, foot0 + '列序依殘留；表面 ' + RD.summary.surface.n_regions + ' 區之全部結果見附錄', FOOT);
}
regionDiceSlide(!SHOW_SELECTION);
// 12-04 晚：ANTs SyN 版（make_region_dice.py → 1209_region_dice_ants.png、1209_region_dice.json 之 ants 鍵）；殘留與前頁相同（同一批去頭殼影像）
if (SHOW_ANTS && !SHOW_SELECTION) {
  const RD = JSON.parse(fs.readFileSync(CH('1209_region_dice.json'), 'utf8'));
  const T3 = ['freesurfer', 'synthstrip', 'tigerbx'];
  const SA = RD.ants.summary.surface, DA = RD.ants.summary.deep, SV = RD.summary.surface;
  const three = (o, f) => T3.map((t) => f(o[t])).join(' / ');
  const deepMax = Math.max(...Object.keys(RD.regions).filter((k) => +k < 1000).flatMap((k) => T3.map((t) => RD.regions[k].res[t])));
  const tbBest = SA.dice.tigerbx >= Math.max(SA.dice.freesurfer, SA.dice.synthstrip) && SA.res.tigerbx <= Math.min(SA.res.freesurfer, SA.res.synthstrip);
  const dSpread = Math.max(...T3.map((t) => DA.dice[t])) - Math.min(...T3.map((t) => DA.dice[t]));
  const s = base(EB1 + '（p12；p7 傳統方法 ANTs SyN）', '各腦區 Dice（ANTs）' + (tbBest && dSpread < 0.001 ? '：表面區以殘留最少之 tigerbx 最高；深層灰質相近'
    : '（三種去頭殼方法）'));
  fitImage(s, CH('1209_region_dice_ants.png'), M, 1.38, CW, 4.55, 'ANTs SyN：三種去頭殼方法於表面 32 區與深層灰質之平均 Dice，及各區旁之殘留體積');
  bullets(s, [
    '表面 ' + SA.n_regions + ' 區（平均）：殘留 ' + three(SA.res, (x) => x.toFixed(1)) + ' cm³；Dice ' + three(SA.dice, f4) + '（FreeSurfer / SynthStrip / tigerbx）',
    '各區 Dice 最高者即殘留最少者：ANTs ' + SA.n_top_dice_is_least_res + '/' + SA.n_regions + ' 區，VoxelMorph（前頁）' + SV.n_top_dice_is_least_res + '/' + SV.n_regions + ' 區',
    '深層灰質 ' + DA.n_regions / 2 + ' 對（' + DA.n_regions + ' 個結構）：殘留皆 < ' + Math.ceil(deepMax) + ' cm³；Dice ' + three(DA.dice, f4) + '（相差 ' + f4(dSpread) + '）',
  ], { x: M, y: 6.02, w: CW, h: 0.92, fontSize: 13, paraSpaceAfter: 2 });
  txt(s, 'ANTs SyN 於 v3 資料，test ' + RD.n + ' 位之平均；殘留：該區旁之去頭殼殘留（同前頁）；表面 32 區依 atlas 外側面面積選取（不依 Dice），列序依殘留', FOOT);
}
// 統計方法（三）：受試者內斜率 β 與重抽（用於次兩頁）。式編號由 EQNO 決定（12-04 起這頁可單獨放回）
if (SHOW_STATS || SHOW_STAT_BETA) {
  const o = SD.beta, n = SD.n, E = EQNO;
  statSlide(SHOW_STATS ? '（三）受試者內斜率' : '：受試者內斜率', '受試者內斜率 β 與以受試者為單位之重抽（bootstrap）', '1209_stat_beta.png',
    '(a) 示意：合併迴歸與受試者內迴歸；(b) 表面 32 區合併之 β 之重抽分布', ['fe_model', 'fe_beta', 'fe_pool'], [
      '(a) 示意：合併所有受試者迴歸，受試者間差異使斜率反號（' + mn(o.toy_pool, 3).replace(/^(\d)/, '+$1') + '）；受試者內斜率（式 ' + E.fe_beta + '）為 '
        + mn(o.toy_within, 5),
      'β 僅由同一受試者換方法之變化估計；式 ' + E.fe_model + ' 之受試者效應（腦形、年齡、萎縮等）已扣除',
      '(b) 95% CI：以受試者為單位可重複抽取 ' + n + ' 位，重算 ' + o.nb.toLocaleString('en-US') + ' 次，取第 2.5 與 97.5 百分位',
      '表面 ' + o.n_regions + ' 區合併為單一 β（式 ' + E.fe_pool + '：各區式 ' + E.fe_beta + ' 之分子、分母分別加總）：僅一次檢定，避免多重比較',
    ], 'y：第 j 區之 Dice；r：第 j 區旁之殘留體積（cm³）；s：受試者，t：去頭殼方法；a：受試者效應（每位一個）；ε：誤差；(a) 為虛構數值；(b) 為 VoxelMorph（SVF），test ' + n + ' 位', [
      '一般線性迴歸 y = β₀ + βr + ε；共同截距 β₀ 改為每位受試者一個截距 a',
      '最小平方法之斜率 Σ(r − 平均)(y − 平均)／Σ(r − 平均)²；平均改為各受試者自身之平均',
      '各區分子、分母分別加總 ＝ 各區 β 以 D 加權平均（殘留變化大之區權重較大）',
    ]);
}
// 老師（11/25 口頭，12-02 轉述）：研究更好的方法改善 11/25 p10、p11（連線圖＋數人數）→ ASD/v3_surface_slopes.py（1209_surface_slopes.json、1209_surface_tools_L／R.png）
// 同 p10、p11 之版面（每區一格），131 條連線改成三種方法各一點＋受試者內 95% CI＋受試者內斜率 β（只扣受試者效應）
// 12-03：正文只放入選區（1209_surface_tools_L／R_sel.png，每格多一行嚴格版 β）；全部 16 區（原本那兩頁）原樣放附錄
function surfaceSlide(hemi, hname, appendix) {
  const f4m = (x) => x.toFixed(4).replace('-', '−');
  const argmax = (a) => a.indexOf(Math.max(...a));
  const argmin = (a) => a.indexOf(Math.min(...a));
  const ALL = SL.regions.filter((r) => r.name.startsWith(hemi + ' '));
  const RG = appendix ? ALL : ALL.filter((r) => r.selected);
  const nNeg = RG.filter((r) => r.subj.ci[1] < 0).length;
  const tbBest = RG.filter((r) => argmax(r.dice) === 2).length;
  const tbLeast = RG.filter((r) => argmin(r.res) === 2).length;
  const pos = RG.filter((r) => r.subj.ci[0] > 0).map((r) => r.name);
  const ns = RG.filter((r) => r.subj.ci[0] <= 0 && r.subj.ci[1] >= 0).map((r) => r.name);
  // FreeSurfer 殘留多於 SynthStrip、Dice 卻仍較高之區（兩者之差非殘留可解釋）
  const fsHi = RG.filter((r) => r.res[0] > r.res[1]);
  const fsHiDice = fsHi.filter((r) => r.dice[0] > r.dice[1]);
  const line1 = 'tigerbx 殘留於 ' + tbLeast + ' 區最少、' + tbBest + ' 區 Dice 最高；FreeSurfer 殘留多於 SynthStrip 之 ' + fsHi.length + ' 區'
    + (fsHiDice.length ? '中，' + fsHiDice.length + ' 區 FreeSurfer 之 Dice 仍較高' : '，FreeSurfer 之 Dice 皆較低');
  if (appendix) {      // 全部 16 區：SHOW_SELECTION = false 時就是正文那頁
    const P = SL.pooled.subj[hemi];
    // nNeg 數的是 95% CI 整段 < 0 的區（12-03 標題從「斜率 < 0」改成「斜率顯著為負」：右半腦 16 區的 β 都 < 0，其中 14 區 CI 不含 0）
    const s = base(SHOW_SELECTION ? EBA : EB1 + '（p10、p11）', hname + ' ' + RG.length + ' 個表面分區：殘留較多之方法 Dice 較低（' + nNeg + ' 區之斜率顯著為負）');
    fitImage(s, CH('1209_surface_tools_' + hemi + '.png'), M, 1.38, CW, 4.72, hname + '表面分區：三種去頭殼方法之殘留與 Dice（131 位之平均）');
    const exc = pos.length ? '；斜率 > 0：' + pos.join('、') : '';
    bullets(s, [
      line1,
      RG.length + ' 區合併：β = ' + f4m(P.beta) + ' Dice／cm³（95% CI ' + f4m(P.ci[0]) + '～' + f4m(P.ci[1]) + '）' + exc
        + (ns.length ? '；95% CI 含 0：' + ns.join('、') : ''),
    ], { x: M, y: 6.18, w: CW, h: 0.72, fontSize: 13, paraSpaceAfter: 3 });
    txt(s, SHOW_SELECTION
      ? '* = 只扣受試者效應之 β 之 95% CI 不含 0；正文之入選依據為再扣方法效應之 β（FDR q < 0.05）；誤差線：受試者內 95% CI；VoxelMorph（SVF）'
      : '每點：' + SL.n + ' 位之平均；十字：直線＝Dice、橫線＝殘留之受試者內 95% CI'
        + (WS_PAGE ? '（第 ' + WS_PAGE + ' 頁式 ' + EQNO.ws_norm + '、' + EQNO.ws_ci + '）' : '')
        + '；虛線、β：受試者內斜率（式 ' + EQNO.fe_beta + '）；* = β 之 95% CI 不含 0；VoxelMorph（SVF）', FOOT);
    return;
  }
  const PF = SL.pooled.fe[hemi];
  const fb = RG.map((r) => r.fe.beta);
  // 未入選、嚴格版 β 顯著為正之區（左 pars opercularis）：照實寫出
  const posFe = ALL.filter((r) => !r.selected && r.fe.beta > 0 && r.fe.q < 0.05).map((r) => r.name);
  const s = base(EB1 + '（p10、p11）', hname + '：殘留影響明顯之 ' + RG.length + ' 區，殘留較多之方法 Dice 較低');
  fitImage(s, CH('1209_surface_tools_' + hemi + '_sel.png'), M, 1.38, CW, 4.6, hname + '殘留影響明顯之表面分區：三種去頭殼方法之殘留與 Dice（131 位之平均）');
  bullets(s, [
    line1,
    '入選依據：嚴格 β（再扣方法效應）< 0 且 FDR q < 0.05；入選區之嚴格 β 介於 ' + f4m(Math.min(...fb)) + '～' + f4m(Math.max(...fb)) + ' Dice／cm³',
    ALL.length + ' 區（含未入選）合併之嚴格 β = ' + f4m(PF.beta) + ' Dice／cm³（95% CI ' + f4m(PF.ci[0]) + '～' + f4m(PF.ci[1]) + '）'
      + (posFe.length ? '；' + posFe.join('、') + ' 之 β 顯著為正' : '') + '；其餘見附錄',
  ], { x: M, y: 6.02, w: CW, h: 0.92, fontSize: 13, paraSpaceAfter: 2 });
  txt(s, '每點：' + SL.n + ' 位之平均；誤差線：受試者內 95% CI；虛線、β：只扣受試者效應；嚴格：再扣方法效應（重抽 ' + SL.nb.toLocaleString('en-US')
    + ' 次，' + SL.regions.length + ' 區 FDR）；VoxelMorph（SVF）', FOOT);
}
// 12-04 晚：表面分區之 ANTs SyN 版（ASD/v3_surface_slopes.py → 1209_surface_tools_L／R_ants.png、1209_surface_slopes.json 之 ants 鍵）；
// 殘留與 VoxelMorph 那兩頁相同，只換 Dice；β 一樣只扣受試者效應
function surfaceAntsSlide(hemi, hname) {
  const f4m = (x) => x.toFixed(4).replace('-', '−');
  const argmax = (a) => a.indexOf(Math.max(...a));
  const argmin = (a) => a.indexOf(Math.min(...a));
  const RG = SL.ants.regions.filter((r) => r.name.startsWith(hemi + ' '));
  const nNeg = RG.filter((r) => r.subj.ci[1] < 0).length;
  const tbBest = RG.filter((r) => argmax(r.dice) === 2).length;
  const tbLeast = RG.filter((r) => argmin(r.res) === 2).length;
  const pos = RG.filter((r) => r.subj.ci[0] > 0).map((r) => r.name);
  const ns = RG.filter((r) => r.subj.ci[0] <= 0 && r.subj.ci[1] >= 0).map((r) => r.name);
  const fsHi = RG.filter((r) => r.res[0] > r.res[1]);
  const fsHiDice = fsHi.filter((r) => r.dice[0] > r.dice[1]);
  const P = SL.ants.pooled.subj[hemi], PV = SL.pooled.subj[hemi];
  const s = base(EB1 + '（p10、p11；p7 傳統方法 ANTs SyN）', 'ANTs SyN ' + hname + ' ' + RG.length + ' 區：殘留較多之方法 Dice 較低（' + nNeg + ' 區之斜率顯著為負）');
  fitImage(s, CH('1209_surface_tools_' + hemi + '_ants.png'), M, 1.38, CW, 4.72, 'ANTs SyN，' + hname + '表面分區：三種去頭殼方法之殘留與 Dice（131 位之平均）');
  bullets(s, [
    'tigerbx 殘留於 ' + tbLeast + ' 區最少、' + tbBest + ' 區 Dice 最高；FreeSurfer 殘留多於 SynthStrip 之 ' + fsHi.length + ' 區'
      + (fsHiDice.length ? '中，' + fsHiDice.length + ' 區 FreeSurfer 之 Dice 仍較高' : '，FreeSurfer 之 Dice 皆較低'),
    RG.length + ' 區合併：β = ' + f4m(P.beta) + ' Dice／cm³（95% CI ' + f4m(P.ci[0]) + '～' + f4m(P.ci[1]) + '），為 VoxelMorph（' + f4m(PV.beta) + '）之 '
      + (P.beta / PV.beta).toFixed(1) + ' 倍' + (pos.length ? '；斜率 > 0：' + pos.join('、') : '') + (ns.length ? '；95% CI 含 0：' + ns.join('、') : ''),
  ], { x: M, y: 6.18, w: CW, h: 0.72, fontSize: 13, paraSpaceAfter: 3 });
  txt(s, '每點：' + SL.n + ' 位之平均；十字：直線＝Dice、橫線＝殘留之受試者內 95% CI；虛線、β：受試者內斜率（式 ' + EQNO.fe_beta
    + '）；* = β 之 95% CI 不含 0；ANTs SyN（殘留同 VoxelMorph 版）', FOOT);
}
if (SHOW_SURFACE) {
  surfaceSlide('L', '左半腦', !SHOW_SELECTION);
  SURF_PAGES.push(page);
  surfaceSlide('R', '右半腦', !SHOW_SELECTION);
  SURF_PAGES.push(page);
  if (SHOW_ANTS && !SHOW_SELECTION) {
    surfaceAntsSlide('L', '左半腦');
    surfaceAntsSlide('R', '右半腦');
  }
}
// 受試者內比較那頁的條列與頁尾（等表面分區的頁碼）
if (WS_FINISH) WS_FINISH(SURF_PAGES);
// 統計方法（四）（五）：多重比較、穩健方法（用於次兩頁）
if (SHOW_STATS) {
  const o = SD.fdr, n = SD.n;
  statSlide('（四）多重比較校正', '多重比較：' + o.m + ' 區各自檢定時，以 FDR 控制偽陽性之比例', '1209_stat_fdr.png',
    '(a) 皮質 68 區之 p 值與三種門檻；(b) 依顯著之方法對數分組之區數', ['bh', 'q'], [
      o.m + ' 區各以 p < 0.05 判斷：即使殘留無影響，預期仍有 ' + o.m + ' × 0.05 ≈ ' + o.expected_fp.toFixed(1) + ' 區偽陽性',
      '(a) Bonferroni（p < 0.05/' + o.m + '）過於保守；FDR（式 8、9）控制「判為顯著者中偽陽性之比例」≤ 5%：' + o.n_unc + ' → ' + o.n_bh + ' 區',
      '(b) 挑區規則於分析前訂定；惟挑區與分析使用同一批資料，入選之 ' + o.n_selected + ' 區效果可能高估，屬描述性分析',
    ], 'p(i)：由小到大第 i 個 p 值；q < 0.05 即通過式 8；每對方法各自校正（3 對 × ' + o.m + ' 區）；殘留差 vs Dice 差之 Spearman 檢定；VoxelMorph（SVF），test ' + n + ' 位');
}
if (SHOW_STATS) {
  const o = SD.robust;
  statSlide('（五）穩健方法', '穩健方法：以秩次與中位數降低極端值之影響', '1209_stat_robust.png',
    '(a) 一位極端值對最小平方法與 Theil–Sen 之影響；(b) 秩次與 Spearman 相關；(c) 兩點斜率與其中位數', ['spearman', 'theilsen'], [
      '(a) 示意：加入一位極端值後，最小平方法斜率 ' + mn(o.ols4, 4) + ' → ' + mn(o.ols5, 4) + '；Theil–Sen 為 ' + mn(o.ts5, 4),
      '(b) Spearman ρ（式 10）：先將 Δr、Δy 轉為秩次再計算相關；極端值僅為最大之秩次（Pearson ' + mn(o.pearson, 2) + '、Spearman ' + mn(o.spearman, 2) + '）',
      '(c) Theil–Sen 斜率（式 11）：所有兩點斜率之中位數（' + SD.n + ' 位為 ' + o.n_pairs_131.toLocaleString('en-US') + ' 個）；95% CI 由斜率之秩次求得',
    ], 'Δr、Δy：同一位受試者兩種方法之殘留差、Dice 差（前者 − 後者）；(a)～(c) 為虛構數值；後兩頁之 r 為 Spearman、斜率為 Theil–Sen');
}
// 老師（11/25 口頭）：挑幾個殘留對 Dice 影響明顯的區來分析。挑區規則事先定（使用者 12-02：三對方法至少兩對顯著）→ ASD/v3_effect_regions.py
// 12-03 拿掉（SHOW_EFFECT）：三對方法不獨立、「三對中兩對」是自訂規則 → 改成上面表面分區頁的入選（三種方法一起、32 區 FDR）
if (SHOW_EFFECT) {
  const EF = JSON.parse(fs.readFileSync(CH('1209_effect_regions.json'), 'utf8'));
  const SM = EF.summary, RG = EF.regions;
  const f3 = (x) => x.toFixed(4).replace('-', '−');
  const rule = '皮質 68 區中，三對方法至少 ' + EF.rule.min_pairs + ' 對之「殘留差 vs Dice 差」r < 0 且 q < ' + EF.rule.q;
  {
    const s = base(EB1 + '（殘留影響明顯之區）', '殘留影響明顯之 ' + SM.n_selected + ' 區：殘留每多 1 cm³，Dice 約低 ' + Math.abs(SM.slope_median).toFixed(3));
    fitImage(s, CH('1209_effect_forest.png'), M, 1.38, CW, 4.85, '入選各區三對方法之 Spearman r 與 Theil–Sen 斜率');
    bullets(s, [
      '挑區規則（事先訂定）：' + rule + '（FDR）→ ' + SM.n_selected + ' 區，皆屬表面 32 區',
      '斜率中位數 ' + f3(SM.slope_median) + ' Dice／cm³（' + f3(SM.slope_range[0]) + '～' + f3(SM.slope_range[1]) + '）；'
        + SM.n_slope + ' 組中 ' + SM.n_slope_ci_below0 + ' 組之 95% CI 全部 < 0',
    ], { x: M, y: 6.3, w: CW, h: 0.62, fontSize: 13, paraSpaceAfter: 2 });
    txt(s, '挑區與分析使用同一批資料，屬描述性分析；同一位受試者兩套方法相減（前者 − 後者）；Theil–Sen 斜率；VoxelMorph（SVF），test ' + EF.n + ' 位', FOOT);
  }
  {
    const steep = RG.filter((r) => r.effect.every((e, j) => j === 2 || e.slope > r.effect[2].slope)).length;
    const flat = RG.filter((r) => r.effect.every((e, j) => j === 1 || e.slope < r.effect[1].slope)).length;           // FS − TB 最平緩
    const bigRes = RG.filter((r) => r.effect.every((e, j) => j === 1 || e.res_diff < r.effect[1].res_diff)).length;   // FS − TB 殘留差最大
    const sp = RG[0], e1 = sp.effect[1];
    const s = base(EB1 + '（殘留影響明顯之區）', '逐位受試者：殘留較多之方法，該區 Dice 較低');
    fitImage(s, CH('1209_effect_scatter.png'), M, 1.38, CW, 4.85, '入選各區之殘留差與 Dice 差散佈圖（每點一位受試者、一對方法）');
    bullets(s, [
      '以 ' + sp.name + ' 為例：FreeSurfer 比 tigerbx 平均多 ' + e1.res_diff.toFixed(1) + ' cm³ 殘留，Dice 平均低 ' + Math.abs(e1.dice_diff).toFixed(3)
        + '（' + sp.dice.freesurfer.toFixed(3) + ' vs ' + sp.dice.tigerbx.toFixed(3) + '）',
      RG.length + ' 區中 ' + steep + ' 區以 SS − TB 之斜率最陡；FS − TB 之平均殘留差於 ' + bigRes + ' 區最大，斜率則於 ' + flat + ' 區最平緩',
    ], { x: M, y: 6.3, w: CW, h: 0.62, fontSize: 13, paraSpaceAfter: 2 });
    txt(s, 'x：殘留差（cm³）、y：Dice 差，皆為前者 − 後者；線：Theil–Sen 迴歸；VoxelMorph（SVF），test ' + EF.n + ' 位', FOOT);
  }
}

// ═════════════════════════════════════════════ Part 2　合併架構於 v3 資料：架構 2 × 2
// 12-06 使用者：「2 × 2 都放，等單獨 cascade 結果回來再看要怎麼調整」，來不及就留白；只寫事實、不下「能不能相加」的解讀（03，2026-12-06）。
// 數字＝make_arch2x2.py（1209_arch2x2.json）；cascade 單獨（8-B）的 epoch 補進該程式重跑，這頁就會自動填上那一格與比較
const EB2 = 'Part 2　合併架構於 v3 資料';
{
  const A = JSON.parse(fs.readFileSync(CH('1209_arch2x2.json'), 'utf8'));
  const CL = A.cells, PS = A.pairs;
  const has = (k) => CL[k].epoch !== null;
  const NAME = { base: 'VoxelMorph（原版）', casc: 'Cascade（2 級，RCN）', pyr: 'Coarse-to-fine', comb: '合併' };
  const pP = (p) => (p >= 1e7 ? (p / 1e6).toFixed(1) : (p / 1e6).toFixed(2)) + ' M';
  const pX = (p) => { const r = p / CL.base.params; return r < 1.05 ? '' : '（' + r.toFixed(1) + '×）'; };
  const pF = (v) => (v < 1 ? v.toFixed(1) : String(Math.round(v)));
  const cp = PS.comb_pyr.dice_mean;
  const s = base(EB2, '架構 2 × 2（v3）' + (cp.p >= 0.05 ? '：coarse-to-fine 單獨與合併之 Dice 未見差異' : ''));
  // 左：2 × 2 格（列＝有無 cascade、欄＝有無 coarse-to-fine）；還沒結果的格留白
  const g = (k) => (has(k) ? { text: [{ text: NAME[k], options: { fontSize: 12, color: C.MUTED, breakLine: true } },
    { text: 'Dice ' + f4(CL[k].dice), options: { fontSize: 18, bold: true } }], options: { align: 'center' } } : { text: '' });
  const hd = (t) => ({ text: t, options: { bold: true, color: C.MUTED, fontSize: 12, align: 'center' } });
  s.addTable([
    [{ text: '' }, hd('無 coarse-to-fine'), hd('有 coarse-to-fine')],
    [hd('無 cascade'), g('base'), g('pyr')],
    [hd('有 cascade'), g('casc'), g('comb')],
  ], { x: M, y: 1.55, w: 5.4, colW: [1.3, 2.05, 2.05], rowH: [0.45, 1.05, 1.05], fontFace: F.SANS, color: C.INK, valign: 'middle',
    lang: 'zh-TW', border: { type: 'solid', pt: 0.75, color: C.RULE }, fill: { color: C.PAPER }, margin: [0.05, 0.08, 0.05, 0.08] });
  // 右：各指標
  const row = (k) => (has(k) ? [NAME[k], f4(CL[k].dice), f2(CL[k].hd95), f2(CL[k].sdlogj), pF(CL[k].fold_vox), pP(CL[k].params) + pX(CL[k].params)]
    : [NAME[k], '', '', '', '', pP(CL[k].params) + pX(CL[k].params)]);
  table(s, [['方法', 'Dice', 'HD95', 'SDlogJ', 'Folding', '參數量（倍）']].concat(['base', 'casc', 'pyr', 'comb'].map(row)),
    { x: M + 5.75, y: 1.55, w: CW - 5.75, colW: [1.95, 0.75, 0.68, 0.72, 0.75, 1.48], fontSize: 11.5, rowH: 0.42, margin: [0.03, 0.06, 0.03, 0.06] });
  const pb = PS.pyr_base.dice_mean, n = A.n;
  const items = [
    'Coarse-to-fine 單獨 vs 原版：Dice ' + (pb.diff >= 0 ? '+' : '−') + f4(Math.abs(pb.diff)) + '，' + pb.n_a_higher + '/' + n + ' 位較高（' + pval(pb.p) + '）',
    '合併 vs coarse-to-fine 單獨：Dice 差 ' + (cp.diff >= 0 ? '+' : '−') + f4(Math.abs(cp.diff)) + '（合併 ' + cp.n_a_higher + '/' + n + ' 位較高，' + pval(cp.p)
      + '）；HD95、SDlogJ、folding 皆 coarse-to-fine 單獨較小',
  ];
  if (has('casc')) {
    const cb = PS.casc_base.dice_mean;
    items.push('Cascade 單獨 vs 原版：Dice ' + (cb.diff >= 0 ? '+' : '−') + f4(Math.abs(cb.diff)) + '，' + cb.n_a_higher + '/' + n + ' 位較高（' + pval(cb.p) + '）');
  } else items.push('Cascade 單獨（' + CL.casc.run + '）訓練中，結果出來後補上');
  bullets(s, items, { x: M, y: 4.55, w: CW, h: 1.9, fontSize: 15, paraSpaceAfter: 8 });
  txt(s, 'FreeSurfer 組，test ' + n + ' 位；epoch 取 val 最高者'
    + '；配對 Wilcoxon；Dice、HD95（mm）：30 個結構；Folding（voxel／位）、SDlogJ：腦內', FOOT);
}

// ═════════════════════════════════════════════ Part 3　參數量（10/29 會議 p15：「加上 parameter 的大小」）
const EB3 = 'Part 3　各模型之參數量';
const OLD_DATA = '舊資料 mixed_v2，不含 IXI';      // mixed_v2＝ASD、DGM、VNT＋外部 234 位，共 520 位（thesis/methods/data.md）
const MD = PR.models, VS = PR.comb_vs;
const REF = MD.vxm_svf.params;                                  // 倍數以 VoxelMorph 為 1
const fP = (p) => (p >= 1e7 ? (p / 1e6).toFixed(1) : (p / 1e6).toFixed(2)) + ' M';
const fX = (p) => { const r = p / REF; return r < 1.05 ? '' : '（' + (r < 10 ? r.toFixed(1) : r.toFixed(0)) + '×）'; };
const fFold = (v) => (v === 0 ? '0' : v < 1 ? v.toFixed(1) : Math.round(v).toLocaleString('en-US'));
{
  // 12-09 使用者：第 16、17 頁是舊資料，標題要寫出來（免得跟第 15 頁的 v3 搞混）
  const s = base(EB3, '多項指標與參數量（' + OLD_DATA + '，test ' + PR.n + ' 位）');
  const hi = (k) => k === 'comb';
  const cell = (k, text) => (hi(k) ? { text, options: { bold: true, fill: { color: C.HI } } } : text);
  const row = (k) => { const o = MD[k]; return [cell(k, o.name), cell(k, f4(o.dice)), cell(k, f2(o.hd95)), cell(k, fFold(o.fold_vox)),
    cell(k, f2(o.sdlogj)), cell(k, fP(o.params) + fX(o.params))]; };
  const grp = (name, keys) => keys.map((k, i) => (i === 0 ? [{ text: name, options: { rowspan: keys.length, color: C.MUTED, fontSize: 11 } }] : [])
    .concat(row(k)));
  const rows = [['類別', '方法', 'Dice', 'HD95（mm）', 'Folding（voxel／位）', 'SDlogJ', '參數量（倍）']]
    .concat([[{ text: '基準', options: { rowspan: 2, color: C.MUTED, fontSize: 11 } }, 'Affine', f4(PR.affine.dice), f2(PR.affine.hd95), '—', '—', '—']])
    .concat([['ANTs SyN（傳統方法）', f4(PR.ants.dice), '—', fFold(PR.ants.fold_vox), '—', '無（逐對最佳化）']])
    .concat(grp('VoxelMorph 為底\n（本研究之實作）', ['vxm_disp', 'vxm_svf', 'wide', 'casc', 'pyr', 'comb']))
    .concat(grp('原作程式重現', ['rcn_orig', 'dwp_orig']))
    .concat(grp('Transformer', ['tm', 'tm_diff']))
    .concat(grp('半監督 *', ['semi05', 'semi5']));
  table(s, rows, { x: M, y: 1.45, w: CW, colW: [1.75, 3.2, 1.0, 1.4, 1.9, 1.0, 1.88], fontSize: 11.5, rowH: 0.3,
    margin: [0.03, 0.08, 0.03, 0.08] });
  txt(s, '* 半監督：訓練時之標籤項即為評估之 30 個結構，Dice、HD95 不可與其他模型直接比較；參數量與 VoxelMorph 相同', {
    x: M, y: 6.45, w: CW, h: 0.3, fontSize: 12, color: C.MUTED });
  txt(s, 'Dice、HD95：論文之 30 個結構；Folding、SDlogJ：MNI152 腦內；參數量：可訓練參數之總數（sum(p.numel())）；倍數以 VoxelMorph 為 1；ANTs 未計算 HD95、SDlogJ', FOOT);
}
{
  const best = Object.keys(MD).filter((k) => MD[k].group !== 'semi').every((k) => MD[k].dice <= MD.comb.dice);
  const s = base(EB3, (best ? '參數量與 Dice：合併模型以 ' + fP(MD.comb.params) + ' 參數達最高之 Dice'
    : '參數量與 Dice') + '（舊資料 mixed_v2）');      // 寫全 OLD_DATA 會折成兩行、壓到圖例；「不含 IXI」寫在第 16 頁
  fitImage(s, CH('1209_params_scatter.png'), M, 1.4, CW, 4.15, '各模型之參數量（對數刻度）與 Dice');
  const v = (k) => VS[k].n_higher + '/' + PR.n + ' 位，' + pval(VS[k].p);
  bullets(s, [
    '合併（' + fP(MD.comb.params) + '）vs 2× width（' + fP(MD.wide.params) + '）：Dice ' + f4(MD.comb.dice) + ' vs ' + f4(MD.wide.dice)
      + '，合併較高（' + v('wide') + '）→ 提升非來自參數量',
    '合併 vs TransMorph（' + fP(MD.tm.params) + '，為合併之 ' + (MD.tm.params / MD.comb.params).toFixed(0) + ' 倍）：合併較高（'
      + v('tm') + '）；RCN 原作程式（' + fP(MD.rcn_orig.params) + '）' + f4(MD.rcn_orig.dice),
  ], { x: M, y: 5.6, w: CW, h: 1.2, fontSize: 14, paraSpaceAfter: 6 });
  txt(s, 'test ' + PR.n + ' 位；配對 Wilcoxon 檢定；▼：超出縱軸範圍；Affine ' + f4(PR.affine.dice) + '；半監督模型未列入（標籤項即為評估之 30 個結構）', FOOT);
}

// ═════════════════════════════════════════════ Part 4　架構線之問題與下一步（12-09；SHOW_ARCH_NEXT）
// 數字＝make_arch_issues.py（1209_arch_issues.json）；問題整理＝thesis/methods/arch_methods.md H1、H8；correlation＝同檔 I1
// 只寫事實，不下「能不能相加」的解讀（03，2026-12-06）；選擇規則（A5）套到 2 × 2 是推論 → 只放講稿備忘
if (SHOW_ARCH_NEXT) {
  const EB4 = 'Part 4　架構線之問題與下一步';
  const AI = JSON.parse(fs.readFileSync(CH('1209_arch_issues.json'), 'utf8'));
  const T = AI.test, VL = AI.val, PA = AI.params, n = AI.n;
  const pM = (p) => (p / 1e6).toFixed(2) + ' M';
  {
    const d = T.dice_mean, h = T.hd95_mean, sj = T.sdlogj, fo = T.jneg_fg_pct;
    const s = base(EB4, '合併與 coarse-to-fine 單獨：Dice 無顯著差異，其餘三項指標合併較大');
    fitImage(s, CH('1209_arch_2x2_box.png'), M, 1.45, CW, 3.95, '架構 2 × 2 四個模型之 Dice、HD95、SDlogJ、folding（test 每位受試者）');
    bullets(s, [
      'Dice：' + f4(d.pyr_mean) + ' vs ' + f4(d.comb_mean) + '（' + pval(d.p) + '），無顯著差異',
      'HD95 ' + f2(h.pyr_mean) + ' vs ' + f2(h.comb_mean) + ' mm；SDlogJ ' + sj.pyr_mean.toFixed(3) + ' vs ' + sj.comb_mean.toFixed(3)
        + '；folding 每位 ' + fo.pyr_mean.toFixed(1) + ' vs ' + fo.comb_mean.toFixed(1) + ' voxel（皆 p < 0.001）',
      '參數量 ' + pM(PA.pyr) + ' vs ' + pM(PA.comb) + '（2 倍）',
      'mixed_v2（test ' + PR.n + ' 位）合併 ' + f4(MD.comb.dice) + ' 高於 coarse-to-fine ' + f4(MD.pyr.dice) + '；兩份資料之結果不一致，原因未明',
    ], { x: M, y: 5.5, w: CW, h: 1.4, fontSize: 14, paraSpaceAfter: 3 });
    txt(s, 'FreeSurfer 組，test ' + n + ' 位；細線：coarse-to-fine 與合併之每位受試者；◆：平均；p：配對 Wilcoxon（coarse-to-fine vs 合併）；epoch 取 val 最高者', FOOT);
    if (T.dice_mean.p < 0.05 || T.hd95_mean.p >= 0.001 || T.sdlogj.p >= 0.001 || T.jneg_fg_pct.p >= 0.001) throw new Error('Part 4 第一頁的寫法跟 p 值對不上');
  }
  {
    const b = VL.base, py = VL.pyr, cb = VL.comb;
    const s = base(EB4, 'Val 曲線：合併與 coarse-to-fine 自約第 100 輪起交錯，最高值相差 ' + up4(Math.abs(cb.best_dice - py.best_dice)));
    fitImage(s, CH('1209_arch_valcurve.png'), M, 1.45, CW, 4.2, '原版、coarse-to-fine、合併之 val Dice 對 epoch');
    bullets(s, [
      'Val 最高：合併第 ' + cb.best_epoch + ' 輪 ' + f4(cb.best_dice) + '；coarse-to-fine 第 ' + py.best_epoch + ' 輪 ' + f4(py.best_dice)
        + '；原版第 ' + b.best_epoch + ' 輪 ' + f4(b.best_dice),
      '相鄰兩次 val 之起伏約 0.002，與兩者之差同一量級',
    ], { x: M, y: 5.8, w: CW, h: 1.0, fontSize: 14, paraSpaceAfter: 4 });
    txt(s, 'FreeSurfer 組 val；每 5 輪評估一次；30 個結構；test 一律用 val 最高之 epoch', FOOT);
  }
  {
    const s = base(EB4, '下一步：加入 correlation 層（DWP 期刊版），先 coarse-to-fine、再合併');
    fitImage(s, path.join(ROOT, 'thesis_fig', 'arch', 'out', 'fig_corr.png'), M, 1.4, CW, 3.0, 'coarse-to-fine 解碼器一層加入 correlation 層');
    eqRow(s, ['corr'], 4.45, 0.75, null);
    bullets(s, [
      '搬過之移動影像特徵與固定影像特徵於 3×3×3 鄰域逐點內積，得 27 通道，取代搬過之移動影像特徵送入解碼器',
      '加於 1/2～1/16 四層（同原作程式）；參數量 coarse-to-fine ' + pM(PA.pyr) + ' → ' + pM(PA.pyr_corr) + '，合併 ' + pM(PA.comb) + ' → ' + pM(PA.comb_corr),
      'Coarse-to-fine＋correlation 訓練中（預計 12/10 晚間完成）；合併＋correlation 尚未開始',
    ], { x: M, y: 5.35, w: CW, h: 1.5, fontSize: 14, paraSpaceAfter: 4 });
    txt(s, 'c：通道數；d：鄰域位移；邊界補 0；實作依原作程式 rethink-reg（WinCorrTorch、r = 1）；文獻出處待查證', FOOT);
  }
}

// ═════════════════════════════════════════════ 附錄：全部區域（12-03 使用者：正文只放效果明顯之區，全部區域放最後）＝原本的各腦區 Dice、表面分區左右
// 12-04 起不挑區（SHOW_SELECTION = false）：全部區域就在正文，沒有附錄
if (SHOW_SELECTION) {
  regionDiceSlide(true);
  if (SHOW_SURFACE) {
    surfaceSlide('L', '左半腦', true);
    surfaceSlide('R', '右半腦', true);
  }
}

// ── 講稿.md → 每頁備忘稿。標題行「## 第 N 頁　段落 標題 <!-- key -->」，標題要是該頁投影片標題的一部分，對不上就警告
{
  const f = path.join(__dirname, '講稿.md');
  if (fs.existsSync(f)) {
    const notes = [];
    let cur = null;
    for (const line of fs.readFileSync(f, 'utf8').split(/\r?\n/)) {
      const h = line.match(/^## 第 (\d+) 頁\s*(\S+)\s+(.+?)\s*<!--\s*(\w+)\s*-->\s*$/);
      if (h) { cur = { no: +h[1], title: h[3], text: [] }; notes.push(cur); continue; }
      if (/^#{1,2} /.test(line)) { cur = null; continue; }
      if (cur) cur.text.push(line.replace(/\*\*/g, ''));
    }
    if (notes.length !== SLIDES.length) console.warn('[!] 講稿.md 有 ' + notes.length + ' 段，投影片有 ' + SLIDES.length + ' 頁');
    for (const n of notes) {
      const sl = SLIDES[n.no - 1];
      if (!sl) { console.warn('[!] 講稿.md 第 ' + n.no + ' 頁不存在'); continue; }
      if (!sl.title.includes(n.title)) console.warn('[!] 講稿.md 第 ' + n.no + ' 頁「' + n.title + '」對不上投影片標題「' + sl.title + '」');
      sl.s.addNotes(n.text.join('\n').trim());
    }
    console.log('講稿：' + notes.length + ' 段寫進備忘稿');
  } else console.warn('[!] 沒有 講稿.md，備忘稿留空');
}

// pptxgenjs 會在 zip 裡寫出資料夾項目（例如 ppt/），放到雲端硬碟開啟或共同編輯可能失敗 → 只保留檔案項目重新壓一次（同 11-25）
async function dropFolderEntries(file) {
  const JSZip = require(require.resolve('jszip', { paths: [path.join(__dirname, '..', '2026-09_mix_tigerbx', 'node_modules')] }));
  const src = await JSZip.loadAsync(fs.readFileSync(file));
  const dst = new JSZip();
  let dropped = 0;
  for (const n of Object.keys(src.files)) {
    const f = src.files[n];
    if (f.dir) { dropped += 1; continue; }
    dst.file(n, await f.async('nodebuffer'), { createFolders: false, date: f.date });
  }
  fs.writeFileSync(file, await dst.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' }));
  return dropped;
}
pres.writeFile({ fileName: OUT })
  .then(() => dropFolderEntries(OUT))
  .then((k) => console.log('寫出', OUT, '共', page, '頁（去掉 ' + k + ' 個資料夾項目）'));
