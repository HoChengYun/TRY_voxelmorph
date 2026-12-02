// 12/9 meeting 簡報（2026-12-02 開始）。預定內容（使用者 12-02）：
//   11/25 會議之紅字（p1 Bland–Altman、p7 傳統方法 ANTs SyN、p12 深層灰質）＋ v3 合併版之結果＋ 10/29 會議 p15 參數量
//   目前做好：Part 1 複習 11/25 第 7 頁 1 頁（12-02 使用者：老師可能沒看清楚）、各腦區 Dice（p12）1 頁、表面分區（改良 11/25 p10、p11）2 頁、殘留影響明顯之區 2 頁、Part 3 參數量 2 頁；其餘等結果（ANTs FreeSurfer 組約 12-04、v3 合併版約 12-03 晚）再加。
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

const C = { INK: '141A1D', PAPER: 'FFFFFF', RULE: 'D9D9D2', MUTED: '5F6A6B', HI: 'F7E9E7' };
const F = { SANS: 'Microsoft JhengHei', MONO: 'Consolas', SERIF: 'Times New Roman' };
const f4 = (x) => x.toFixed(4);
const f2 = (x) => x.toFixed(2);
const pval = (p) => (p < 0.001 ? 'p < 0.001' : 'p = ' + p.toFixed(3));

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

// ═════════════════════════════════════════════ 封面
{
  const s = pres.addSlide();
  page += 1;
  s.background = { color: C.PAPER };
  SLIDES.push({ s, title: '12/9 會議' });
  txt(s, 'VoxelMorph × ASD', { x: M, y: 2.2, w: 12, h: 0.4, fontSize: 16, bold: true, color: C.MUTED, charSpacing: 2 });
  txt(s, '去頭殼殘留之影響（傳統方法）；合併架構於 v3 資料', { x: M, y: 2.7, w: 12, h: 0.9, fontSize: 34, bold: true });
  txt(s, 'Part 1　11/25 會議之回覆：各腦區 Dice（含深層灰質）、Bland–Altman 圖、傳統方法（ANTs SyN）\nPart 2　合併架構於 v3 資料\nPart 3　各模型之參數量（10/29 會議 p15）',
    { x: M, y: 3.9, w: 12, h: 1.4, fontSize: 16, color: C.INK, paraSpaceAfter: 6 });
  txt(s, DATE, { x: M, y: 6.6, w: 4, h: 0.3, fontFace: F.MONO, fontSize: 12, color: C.MUTED });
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
  const s = base(EB1 + '（複習 11/25 第 7 頁）', same ? '複習：殘留量差異明顯，30 個結構之 Dice 三種方法卻相同' : '複習：配準之整體表現（30 個結構）');
  const hl = (t) => ({ text: t, options: { bold: true, fill: { color: C.HI } } });
  const row = (t) => { const o = MDL[t]; return [TN[t], hl(MK[t].res_med.toFixed(0)), f4(o.aff), hl(f4(o.dice)), f4(o.dk_dice), f2(o.hd95), fold(o.fold_vox), f2(o.sdlogj)]; };
  table(s, [['去頭殼方法', '殘留中位數（cm³）', 'Affine', '配準後 Dice', '皮質 68 區 Dice', 'HD95（mm）', 'Folding（voxel／位）', 'SDlogJ']]
    .concat(T3.map(row)),
  { x: M, y: 1.45, w: CW, colW: [1.65, 1.95, 1.0, 1.45, 1.65, 1.45, 2.0, 0.98], fontSize: 13, rowH: 0.37 });
  // 兩張圖並排：殘留（左）、Dice（右）；同一高度，整組置中
  const IY = 3.05, IH = 2.75, GAP = 0.5;
  const P1 = CH('1209_review_res_box.png'), P2 = CH('1125_v3_dice_box.png');
  const r1 = pngSize(P1), r2 = pngSize(P2);
  const w1 = IH * r1.w / r1.h, w2 = IH * r2.w / r2.h;
  const x1 = M + (CW - w1 - GAP - w2) / 2;
  fitImage(s, P1, x1, IY, w1, IH, '三種去頭殼方法之殘留體積（每位受試者）');
  fitImage(s, P2, x1 + w1 + GAP, IY, w2, IH, '三種去頭殼方法之 Dice（30 個結構；affine 與配準後，每位受試者）');
  const allLess = tbLess.every((n) => n === V.n);
  bullets(s, [
    '殘留：tigerbx 最少（' + (allLess ? V.n + ' 位皆少於另兩者' : '少於另兩者 ' + tbLess.map((n) => n + '/' + V.n).join('、') + ' 位')
      + '）；30 個結構之 Dice：兩兩比較 p ≥ ' + pminDice.toFixed(2) + '（affine 亦同，p ≥ ' + pminAff.toFixed(2) + '）',
    '僅皮質 68 區之平均可見差異：tigerbx ' + f4(MDL.tigerbx.dk_dice) + ' 高於 FreeSurfer ' + f4(MDL.freesurfer.dk_dice) + '、SynthStrip '
      + f4(MDL.synthstrip.dk_dice) + '（' + tbDk.map((n) => n + '/' + V.n).join('、') + ' 位，' + pval(tbDkP) + '）',
    '殘留之影響侷限於殘留附近之皮質；次頁起逐區分析',
  ], { x: M, y: 5.9, w: CW, h: 1.0, fontSize: 13, paraSpaceAfter: 3 });
  txt(s, 'VoxelMorph（SVF），test ' + V.n + ' 位；論文之 30 個結構（皮質併回左右各一）；配對 Wilcoxon 檢定；殘留定義同 11/25；folding：MNI152 腦內 |J| ≤ 0 之 voxel 數（每位平均）', FOOT);
}
// p12「不要用人數比；也可以去看深層區」→ 各腦區之 Dice（三種去頭殼方法並列）。數字＝make_region_dice.py（1209_region_dice.json）
{
  const RD = JSON.parse(fs.readFileSync(CH('1209_region_dice.json'), 'utf8'));
  const SU = RD.summary.surface, DP = RD.summary.deep, T3 = ['freesurfer', 'synthstrip', 'tigerbx'];
  const three = (o, f) => T3.map((t) => f(o[t])).join(' / ');
  const deepMax = Math.max(...Object.keys(RD.regions).filter((k) => +k < 1000).flatMap((k) => T3.map((t) => RD.regions[k].res[t])));
  const tbBest = SU.dice.tigerbx >= Math.max(SU.dice.freesurfer, SU.dice.synthstrip) && SU.res.tigerbx <= Math.min(SU.res.freesurfer, SU.res.synthstrip);
  const deepSame = Math.max(...T3.map((t) => DP.dice[t])) - Math.min(...T3.map((t) => DP.dice[t])) < 0.001;
  const s = base(EB1 + '（p12）', '各腦區 Dice' + (tbBest && deepSame ? '：表面區以殘留最少之 tigerbx 最高；深層灰質平均相同' : '（三種去頭殼方法）'));
  fitImage(s, CH('1209_region_dice.png'), M, 1.38, CW, 4.85, '三種去頭殼方法於表面 32 區與深層灰質之平均 Dice，及各區旁之殘留體積');
  bullets(s, [
    '表面 ' + SU.n_regions + ' 區（平均）：殘留 ' + three(SU.res, (x) => x.toFixed(1)) + ' cm³；Dice ' + three(SU.dice, f4) + '（FreeSurfer / SynthStrip / tigerbx）',
    '深層灰質 ' + DP.n_regions / 2 + ' 對（' + DP.n_regions + ' 個結構）：殘留皆 < ' + Math.ceil(deepMax) + ' cm³；Dice ' + three(DP.dice, f4),
  ], { x: M, y: 6.3, w: CW, h: 0.62, fontSize: 13, paraSpaceAfter: 2 });
  txt(s, 'VoxelMorph（SVF）於 v3 資料，test ' + RD.n + ' 位之平均；殘留：該區旁之去頭殼殘留（定義同 11/25）；表面 32 區依 atlas 外側面面積選取（不依 Dice），列序依殘留', FOOT);
}
// 老師（11/25 口頭，12-02 轉述）：研究更好的方法改善 11/25 p10、p11（連線圖＋數人數）→ ASD/v3_surface_slopes.py（1209_surface_slopes.json、1209_surface_tools_L／R.png）
// 同 p10、p11 之版面（每區一格），131 條連線改成三種方法各一點＋受試者內 95% CI＋受試者內斜率 β（只扣受試者效應）
{
  const SL = JSON.parse(fs.readFileSync(CH('1209_surface_slopes.json'), 'utf8'));
  const f4m = (x) => x.toFixed(4).replace('-', '−');
  const argmax = (a) => a.indexOf(Math.max(...a));
  const argmin = (a) => a.indexOf(Math.min(...a));
  for (const [hemi, hname] of [['L', '左半腦'], ['R', '右半腦']]) {
    const RG = SL.regions.filter((r) => r.name.startsWith(hemi + ' '));
    const nNeg = RG.filter((r) => r.subj.ci[1] < 0).length;
    const tbBest = RG.filter((r) => argmax(r.dice) === 2).length;
    const tbLeast = RG.filter((r) => argmin(r.res) === 2).length;
    const mostLow = RG.filter((r) => argmax(r.res) === argmin(r.dice)).length;
    const pos = RG.filter((r) => r.subj.ci[0] > 0).map((r) => r.name);
    const ns = RG.filter((r) => r.subj.ci[0] <= 0 && r.subj.ci[1] >= 0).map((r) => r.name);
    // FreeSurfer 殘留多於 SynthStrip、Dice 卻仍較高之區（兩者之差非殘留可解釋）
    const fsHi = RG.filter((r) => r.res[0] > r.res[1]);
    const fsHiDice = fsHi.filter((r) => r.dice[0] > r.dice[1]);
    const P = SL.pooled.subj[hemi];
    const s = base(EB1 + '（p10、p11）', hname + ' ' + RG.length + ' 個表面分區：殘留較多之方法 Dice 較低（' + nNeg + ' 區之斜率 < 0）');
    fitImage(s, CH('1209_surface_tools_' + hemi + '.png'), M, 1.38, CW, 4.72, hname + '表面分區：三種去頭殼方法之殘留與 Dice（131 位之平均）');
    const exc = pos.length ? '；斜率 > 0：' + pos.join('、') : '';
    bullets(s, [
      'tigerbx 殘留於 ' + tbLeast + ' 區最少、' + tbBest + ' 區 Dice 最高；FreeSurfer 殘留多於 SynthStrip 之 ' + fsHi.length + ' 區中，'
        + fsHiDice.length + ' 區 FreeSurfer 之 Dice 仍較高',
      RG.length + ' 區合併：β = ' + f4m(P.beta) + ' Dice／cm³（95% CI ' + f4m(P.ci[0]) + '～' + f4m(P.ci[1]) + '）' + exc
        + (ns.length ? '；95% CI 含 0：' + ns.join('、') : ''),
    ], { x: M, y: 6.18, w: CW, h: 0.72, fontSize: 13, paraSpaceAfter: 3 });
    txt(s, '每點：' + SL.n + ' 位之平均；誤差線：受試者內 95% CI；虛線：受試者內斜率 β（受試者固定效應，重抽 ' + SL.nb.toLocaleString('en-US')
      + ' 次）；* = CI 不含 0；各格縱軸範圍不同；VoxelMorph（SVF）', FOOT);
  }
}
// 老師（11/25 口頭）：挑幾個殘留對 Dice 影響明顯的區來分析。挑區規則事先定（使用者 12-02：三對方法至少兩對顯著）→ ASD/v3_effect_regions.py
{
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

// ═════════════════════════════════════════════ Part 3　參數量（10/29 會議 p15：「加上 parameter 的大小」）
const EB3 = 'Part 3　各模型之參數量';
const MD = PR.models, VS = PR.comb_vs;
const REF = MD.vxm_svf.params;                                  // 倍數以 VoxelMorph 為 1
const fP = (p) => (p >= 1e7 ? (p / 1e6).toFixed(1) : (p / 1e6).toFixed(2)) + ' M';
const fX = (p) => { const r = p / REF; return r < 1.05 ? '' : '（' + (r < 10 ? r.toFixed(1) : r.toFixed(0)) + '×）'; };
const fFold = (v) => (v === 0 ? '0' : v < 1 ? v.toFixed(1) : Math.round(v).toLocaleString('en-US'));
{
  const s = base(EB3, '多項指標與參數量（test ' + PR.n + ' 位）');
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
  const s = base(EB3, best ? '參數量與 Dice：合併模型以 ' + fP(MD.comb.params) + ' 參數達最高之 Dice'
    : '參數量與 Dice');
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
