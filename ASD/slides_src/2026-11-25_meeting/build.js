// 11/25 meeting 簡報（2026-11-22 使用者規劃）：
//   Part 1 三種去頭殼方法之比較（使用者 11-22：放最前面；aparc+aseg 看殘留對鄰近小區之影響；tigerbx 未完成，留位置）
//   → 先介紹 RCN、DWP 架構 → 合併後之架構 → 合併時鑽研之四項細節（每一項附架構圖）→ 消融結果與結論
//   Part 1 之數字與圖＝make_v3.py（1125_v3_numbers.json、1125_v3_*.png；資料：ASD/v3_parcel_residue.py）
// 版面、配色、寫法沿用 2026-11-11_meeting。架構圖＝thesis_fig/arch（LaTeX／TikZ，與論文同一份；python thesis_fig\arch\build.py），
// 方程式＝make_eq.py（同字型），DWP 圖切成兩格＝make_crops.py，數字＝make_numbers.py（1125_numbers.json），不手打。
// 給老師之簡報：正式學術用語、每條約一行（條數不設上限：使用者 11-22 取消 ≤ 3 條）、不放 ΔDice、Dice 只用論文 30 結構。
const path = require('path');
const fs = require('fs');
const pptxgen = require(require.resolve('pptxgenjs', {
  paths: [path.join(__dirname, '..', '2026-09_mix_tigerbx', 'node_modules')],
}));

const HERE = __dirname;
const OUT = process.argv[2] || path.join(HERE, 'deck.pptx');
const ROOT = path.join(HERE, '..', '..', '..');
const CH = (n) => path.join(ROOT, 'models', 'deck_charts', n);
const FIG = (n) => path.join(ROOT, 'thesis_fig', 'arch', 'out', n + '.png');
const N = JSON.parse(fs.readFileSync(CH('1125_numbers.json'), 'utf8'));
const DATE = '2026-11-25';            // 會議日期（暫定：11-11 的兩週後）

const C = { INK: '141A1D', PAPER: 'FFFFFF', RULE: 'D9D9D2', MUTED: '5F6A6B', MARK: '6B2C91' };
const F = { SANS: 'Microsoft JhengHei', MONO: 'Consolas', SERIF: 'Times New Roman' };
const f4 = (x) => x.toFixed(4);
const f2 = (x) => x.toFixed(2);
const pval = (p) => (p < 0.001 ? 'p < 0.001' : 'p = ' + p.toFixed(3));
const nn = (o) => o.n + '/' + N.n;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.title = 'RCN、DWP 與合併架構';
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
// 數字表格之底色（同 11-11）：同一欄內比較，較佳 = 深、較差 = 淺；粗體 = 該欄最佳
function heatCol(vals, better, log) {
  const v = vals.map((x) => (log ? Math.log10(x + 0.1) : x));
  const lo = Math.min(...v), hi = Math.max(...v);
  return v.map((x) => { const t = hi > lo ? (x - lo) / (hi - lo) : 0.5; return better === 'high' ? t : 1 - t; });
}
function heatCell(text, t) {
  const a = [0xEE, 0xF3, 0xF8], b = [0x2F, 0x5F, 0x9E];
  const hex = a.map((c, i) => Math.round(c + (b[i] - c) * t).toString(16).padStart(2, '0')).join('').toUpperCase();
  return { text, options: { fill: { color: hex }, color: t > 0.6 ? 'FFFFFF' : C.INK, bold: t > 0.999 } };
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
// 方程式（make_eq.py 的 600 dpi 圖）：一律同一個倍率（圖上 10 pt → 投影片 16 pt），編號 (n) 靠這一列的右邊
const EQ_SCALE = 1.6;
let EQN = 0;
function eq(s, name, x, y, o) {
  o = o || {};
  const p = CH('1125_eq_' + name + '.png');
  if (!fs.existsSync(p)) throw new Error('找不到方程式 ' + p + '（先跑 make_eq.py）');
  const z = pngSize(p);
  const w = z.w / 600 * EQ_SCALE, h = z.h / 600 * EQ_SCALE;
  s.addImage({ path: p, x, y, w, h, altText: o.alt || name });
  if (o.label) txt(s, o.label, { x: M, y: y + h / 2 - 0.15, w: x - M - 0.1, h: 0.3, fontSize: 13, bold: true, color: C.MUTED, valign: 'middle' });
  if (o.nonum) return { w, h, n: null };     // 定義式不編號（11-24 加符號定義頁；後面各式之編號、講稿引用之編號不變）
  EQN += 1;
  const right = o.right || (M + CW);
  txt(s, '(' + EQN + ')', { x: right - 0.8, y: y + h / 2 - 0.17, w: 0.8, h: 0.34, fontFace: F.SERIF, fontSize: 16, align: 'right', valign: 'middle' });
  return { w, h, n: EQN };
}

const S = { svf: N.svf, casc: N.casc, pyr: N.pyr, old: N.comb_old, rep2: N.rep2, rcn: N.rcn, dwp: N.dwp, both: N.both, ms1: N.ms1 };
const P = N.pairs, ST = N.stage;

// ═════════════════════════════════════════════ 封面
{
  const s = pres.addSlide();
  page += 1;
  s.background = { color: C.PAPER };
  SLIDES.push({ s, title: 'RCN、DWP 與合併架構' });
  txt(s, 'VoxelMorph × ASD', { x: M, y: 2.2, w: 12, h: 0.4, fontSize: 16, bold: true, color: C.MUTED, charSpacing: 2 });
  txt(s, '去頭殼方法之比較；RCN、DWP 與合併架構', { x: M, y: 2.7, w: 12, h: 0.9, fontSize: 34, bold: true });
  txt(s, 'Part 1　三種去頭殼方法之比較（皮質 68 區）\nPart 2　基本運算與 RCN（cascade）\nPart 3　DWP（coarse-to-fine）\nPart 4　合併架構：cascade × coarse-to-fine\nPart 5　合併時之四項細節與消融結果',
    { x: M, y: 3.9, w: 12, h: 2.1, fontSize: 16, color: C.INK, paraSpaceAfter: 6 });
  txt(s, DATE, { x: M, y: 6.6, w: 4, h: 0.3, fontFace: F.MONO, fontSize: 12, color: C.MUTED });
}

// ═════════════════════════════════════════════ Part 1　三種去頭殼方法之比較（10/29 會議 p8、p17；使用者 11-22）
// 數字與圖：make_v3.py → 1125_v3_numbers.json、1125_v3_*.png；11-25 tigerbx 模型完成（第 440 輪），配準表與兩兩比較改成三種方法
const V = JSON.parse(fs.readFileSync(CH('1125_v3_numbers.json'), 'utf8'));
const EB0 = 'Part 1　三種去頭殼方法之比較';
const TN = { freesurfer: 'FreeSurfer', synthstrip: 'SynthStrip', tigerbx: 'tigerbx' };
const f0 = (x) => x.toFixed(0);
const f1 = (x) => x.toFixed(1);
const vn = (o) => o.n + '/' + V.n;
const MK = V.mask, MDL = V.model;
{
  const s = base(EB0, '三種去頭殼方法：僅去頭殼工具不同，其餘條件皆相同');
  fitImage(s, CH('1111_p1_masks.png'), M, 1.5, 7.6, 5.25, '三種去頭殼遮罩疊於同一張 orig.mgz（11/11 會議之三位受試者）');
  bullets(s, [
    '標籤一律為 FreeSurfer 之 aparc+aseg（皮質細分為 68 區）；1323 位，train 1061／val 131／test 130（A0131 移出）',
    '各方法以自身去頭殼後之影像計算 affine；模型皆為 VoxelMorph（SVF、λ = 1）、500 輪，以 val 挑選 epoch',
    '比較兩部分：去頭殼之結果（殘留、切除）與配準之結果（Dice）',
  ], { x: 8.45, y: 1.75, w: 4.28, h: 4.9, fontSize: 14.5, paraSpaceAfter: 14 });
  txt(s, '10/29 會議 p8：去頭殼用不同方法、標籤用 FreeSurfer 之結構訓練；p17：以較細之標籤看殘留影響哪一區。圖為 11/11 會議之三位受試者', FOOT);
}
// 第 3 頁（使用者 11-23）：殘留怎麼算的切面示意（make_v3_residue_demo.py → 1125_v3_residue_demo.png／.json）
{
  const R = JSON.parse(fs.readFileSync(CH('1125_v3_residue_demo.json'), 'utf8'));
  const s = base(EB0, '殘留之計算：「球」外之組織，歸給最近之分區');
  fitImage(s, CH('1125_v3_residue_demo.png'), M, 1.35, CW, 4.55, '殘留之計算：標籤補成之球、球外之殘留、歸給最近之分區');
  bullets(s, [
    '某區旁之殘留 = 歸給該區之殘留 voxel 數（全腦加總，1 voxel = 1 mm³）；三種方法標籤相同，僅遮罩不同',
    '示例：L superior parietal 旁之殘留兩方法相差最多之受試者（FreeSurfer ' + f1(R.fs) + '、SynthStrip ' + f1(R.ss)
      + ' cm³；' + R.n + ' 位之中位數 ' + f1(R.fs_med) + '、' + f1(R.ss_med) + ' cm³）',
  ], { x: M, y: 5.95, w: CW, h: 1.0, fontSize: 14, paraSpaceAfter: 6 });
  txt(s, 'FreeSurfer 去頭殼、affine 後之 MNI152 空間，冠狀面；算法同 10/14 會議之殘留體積（skullstrip_volume.py）', FOOT);
}
{
  const p = V.mask_pairs;
  const s = base(EB0, '去頭殼之品質：殘留（切太少）與切除（切太多）');
  fitImage(s, CH('1125_v3_mask_box.png'), M, 1.45, CW, 3.65, '三種方法之殘留與切除體積（每位受試者）');
  bullets(s, [
    '殘留中位數：FreeSurfer ' + f0(MK.freesurfer.res_med) + '、SynthStrip ' + f0(MK.synthstrip.res_med) + '、tigerbx ' + f0(MK.tigerbx.res_med)
      + ' cm³；tigerbx 少於另兩者（' + vn(p.freesurfer_tigerbx.res) + '、' + vn(p.synthstrip_tigerbx.res) + ' 位）',
    '切除中位數：FreeSurfer 0、SynthStrip ' + MK.synthstrip.cut_med.toFixed(2) + '、tigerbx ' + MK.tigerbx.cut_med.toFixed(2)
      + ' cm³，不及殘留之 1/' + Math.floor(MK.tigerbx.res_med / MK.tigerbx.cut_med / 100) * 100 + '；多在顱頂（postcentral、parietal）',
    '兩種錯誤方向相反：殘留為腦外組織留在影像中，切除為腦組織缺失',
  ], { x: M, y: 5.25, w: CW, h: 1.65, fontSize: 14.5, paraSpaceAfter: 8 });
  txt(s, '殘留：遮罩內、aparc+aseg 補成之「球」（closing 5 mm 並補洞）外之體積；切除：FreeSurfer 有標、去頭殼後影像為 0 之體積；affine 後之 MNI152 空間，test 130 位', FOOT);
}
// 第 5 頁（使用者 11-23：怕老師看到分區名稱和腦圖對不起來）：DK 34 區編號對照（make_v3_dk_atlas.py → 1125_v3_dk_atlas.png）
// 11-24 使用者：灰色（非皮質）部分也要放進圖 → 非皮質結構上色、以字母標示，圖變高，框加高、條列下移
{
  const s = base(EB0, '皮質分區（Desikan–Killiany，每側 34 區）與非皮質結構之位置');
  fitImage(s, CH('1125_v3_dk_atlas.png'), M, 1.3, CW, 5.1, 'DK 34 區（數字）與非皮質結構（字母）之位置（左半腦外側面、內側面）');
  bullets(s, [
    '以左半腦為例，右半腦之分區相同（名稱前加 L／R）；皮質分區標數字，非皮質結構標字母',
    '粗體：後述殘留差地圖上有框之分區；後續之腦表面圖皆為同一 atlas、同一投影方式',
  ], { x: M, y: 6.42, w: CW, h: 0.56, fontSize: 13, paraSpaceAfter: 2 });
  txt(s, 'FreeSurfer aparc+aseg（DK 圖譜），MNI152 atlas；顏色為 FreeSurfer 標準配色；內側面：僅留左半腦之標籤，自中線方向投影', FOOT);
}
{
  const s = base(EB0, '殘留之位置：集中於顱頂之背外側皮質與顱底');
  fitImage(s, CH('1125_v3_map_res.png'), M, 1.4, 9.5, 5.45, '各分區旁之平均殘留（腦表面圖）');
  const share = (t) => f0(100 * (1 - MK[t].res_ctx_share));
  bullets(s, [
    '三者皆以 superior frontal、superior parietal、rostral middle frontal 最多（顱頂一帶）',
    'FreeSurfer 於頂葉、枕葉、外側顳葉較多；SynthStrip 於 superior frontal 較多；tigerbx 各區皆少',
    '另約 ' + share('freesurfer') + '%（FreeSurfer）之殘留最近之結構為小腦、腦幹（顱底），未畫於圖中',
  ], { x: M + 9.7, y: 1.65, w: CW - 9.7, h: 5.0, fontSize: 13.5, paraSpaceAfter: 12 });
  txt(s, '顏色 = 130 位之平均殘留（該區為殘留最近之有標結構）；淺灰 = 小腦、腦幹等非皮質；腦表面圖為 MNI152 之 aparc+aseg 沿視線投影，深淺表示遠近', FOOT);
}
{
  // 11-25 tigerbx 練完：兩兩比較改成三組（前者較高之人數、配對 Wilcoxon）；標題依 p 值決定
  const PK = [['freesurfer', 'synthstrip'], ['freesurfer', 'tigerbx'], ['synthstrip', 'tigerbx']].filter(([a, b]) => V.model_pairs[a + '_' + b]);
  const MP = PK.map(([a, b]) => ({ a, b, o: V.model_pairs[a + '_' + b] }));
  const pmin = (k) => Math.min(...MP.map((e) => e.o[k].p));
  const allNS = pmin('dice') >= 0.05;
  const s = base(EB0, '配準之整體表現（30 個結構）：' + (allNS ? (MP.length === 3 ? '三種方法無差異' : 'FreeSurfer 與 SynthStrip 無差異') : '方法之間有差異'));
  const fold = (x) => (x < 1 ? x.toFixed(1) : String(Math.round(x)));
  const row = (t) => {
    const o = MDL[t];
    if (!o) return [TN[t], '—', '訓練中', '—', '—', '—', '—'];
    return [TN[t], f4(o.aff), f4(o.dice), o.hd95 === null ? '—' : f2(o.hd95), fold(o.fold_vox), o.sdlogj === null ? '—' : f2(o.sdlogj), String(o.epoch)];
  };
  table(s, [['去頭殼方法', 'Affine', '配準後 Dice', 'HD95（mm）', 'Folding（voxel／位）', 'SDlogJ', '挑選之 epoch'],
    row('freesurfer'), row('synthstrip'), row('tigerbx')],
  { x: M, y: 1.6, w: CW, colW: [2.4, 1.3, 1.6, 1.5, 2.3, 1.3, 1.73], fontSize: 14, rowH: 0.52 });
  fitImage(s, CH('1125_v3_dice_box.png'), M, 3.85, 6.3, 3.05, '每位受試者之 Dice（affine 與配準後）');
  const tools = ['freesurfer', 'synthstrip', 'tigerbx'].filter((t) => MDL[t]);
  // 皮質 68 區：tigerbx 跟另兩者比，兩組都顯著且 tigerbx 較高時才寫（make_v3.py 的 model_pairs[*].dk）
  const TB = MP.filter((e) => e.b === 'tigerbx' && e.o.dk && e.o.dk.p < 0.05 && e.o.dk.diff < 0);
  bullets(s, [
    '配準後 Dice 兩兩比較（前者較高之人數）：' + MP.map((e) => TN[e.a] + ' vs ' + TN[e.b] + ' ' + vn(e.o.dice)).join('、')
      + '（p ≥ ' + pmin('dice').toFixed(2) + '）',
    'affine 起點亦無差異（兩兩比較 p ≥ ' + pmin('aff').toFixed(2) + '）',
    '殘留差異明顯（tigerbx 最少），30 個結構之平均 Dice 卻相同 → 若有影響，應侷限於殘留附近之分區',
    '皮質 68 區之平均 Dice：' + tools.map((t) => TN[t] + ' ' + f4(MDL[t].dk_dice)).join('、')
      + (TB.length === 2 ? '；tigerbx 較高（' + TB.map((e) => (V.n - e.o.dk.n) + '/' + V.n).join('、') + ' 位，' + pval(Math.max(...TB.map((e) => e.o.dk.p))) + '）' : ''),
  ], { x: 7.1, y: 3.95, w: 5.63, h: 2.95, fontSize: 13, paraSpaceAfter: 6 });
  txt(s, 'test 130 位；論文之 30 個結構（皮質併回左右各一）；配對 Wilcoxon 檢定；folding：MNI152 腦內 |J| ≤ 0 之 voxel 數（每位平均）', FOOT);
}
{
  const cr = V.cross.freesurfer_synthstrip;
  const sig = cr.filter((e) => e.q !== null && e.r !== null && e.q < 0.05);     // null = 算不出相關的區（JS 的 null < 0.05 為真，要先排除）
  const neg = sig.filter((e) => e.r < 0).sort((a, b) => a.r - b.r);
  const pos = sig.filter((e) => e.r > 0);
  const s = base(EB0, '皮質 68 區：各分區旁之殘留差（FreeSurfer − SynthStrip）');
  fitImage(s, CH('1125_v3_map_diff.png'), M, 1.4, CW, 3.95, '各分區旁之殘留差（FreeSurfer − SynthStrip）與 Dice 受影響之分區（腦表面圖）');
  bullets(s, [
    '顏色：分區旁之殘留差（FreeSurfer − SynthStrip，130 位平均）；紅 = FreeSurfer 較多，綠 = SynthStrip 較多',
    '實線框 ' + neg.length + ' 區：殘留差越大之受試者，FreeSurfer 之 Dice 越常低於 SynthStrip；' + V.diff.n_neg_red + ' 區皆為紅色',
    '虛線框 ' + pos.length + ' 區（' + pos.map((e) => e.disp).join('、') + '）方向相反，皆位於內側面；後續改以事先依位置選定之表面分區逐區比較',
  ], { x: M, y: 5.5, w: CW, h: 1.4, fontSize: 14, paraSpaceAfter: 6 });
  txt(s, '殘留差：該區為殘留最近之有標結構者；外框：130 位之殘留差與兩種方法 Dice 之差呈相關（Spearman，FDR q < 0.05，68 區）；同一位受試者比較，不受個體差異影響', FOOT);
}
// 第 7、8 頁（使用者 11-23）：每一點 = 一位受試者、灰線連接同一人之兩種方法；三組折線圖（1125_v3_cross_small.png）改當備用
{
  const big = V.pair_lines_summary.big;
  const s = base(EB0, big.disp + '：同一位受試者，殘留較多之方法 Dice 較低（' + big.n_down + '/' + V.n + ' 位）');
  fitImage(s, CH('1125_v3_pair_big.png'), M, 1.4, 7.6, 5.45, big.disp + '：每位受試者兩種方法之殘留與 Dice');
  bullets(s, [
    '每一點為一位受試者；灰線連接同一人之兩種去頭殼方法（紅 = FreeSurfer、綠 = SynthStrip）',
    '深灰（往右下斜）：殘留較多之方法，此區之 Dice 較低；共 ' + big.n_down + '/' + V.n + ' 位',
    '紅點多位於綠點右側：FreeSurfer 於此區旁之殘留較多（' + big.n_a_more + '/' + V.n + ' 位）',
  ], { x: 8.5, y: 1.75, w: CW - 7.9, h: 4.9, fontSize: 14.5, paraSpaceAfter: 14 });
  txt(s, '同一位受試者比較兩種方法，腦形、年齡等個體差異相同，僅去頭殼之結果不同；殘留：該區為殘留最近之有標結構者', FOOT);
}
// 第 10～12 頁（使用者 11-23：「從裡面挑靠近表面的區域然後拿出來分析，我不希望是為了湊殘留差越大、Dice 差越大這個結果」）：
// 分區只依 atlas 事先選定（外側面看得到之面積，左右平均 ≥ 300 voxel；make_v3.py），與 Dice 無關；選到的區全部畫出。
// 舊版依相關檢定挑出之 12 區（1125_v3_pair_grid.png、1125_v3_dumbbell.png）改當備用，不放投影片
const SF = V.surface;
for (const [hemi, name, lo, hi] of [['L', '左半腦', 1000, 2000], ['R', '右半腦', 2000, 3000]]) {
  const P = SF.parcels.filter((p) => p.lab > lo && p.lab < hi);
  const low = P.filter((p) => p.n_down > p.n / 2);
  const exc = P.filter((p) => p.n_down <= p.n / 2);
  const top = [...P].sort((x, y) => y.n_down - x.n_down)[0];
  const s = base(EB0, name + ' ' + P.length + ' 個表面分區：其中 ' + low.length + ' 區，多數受試者呈現「殘留較多、Dice 較低」');
  const g = fitImage(s, CH('1125_v3_pair_surface_' + hemi + '.png'), M, 1.3, 7.3, 5.65, name + '之表面分區：每位受試者兩種方法之殘留與 Dice');
  // 右上：選到哪幾區（外側面，藍 = 選到，數字 = DK 編號，同左邊小圖之標題）
  const RX = g.x + g.w + 0.3;
  fitImage(s, CH('1125_v3_surface_sel_' + hemi + '.png'), RX, 1.45, M + CW - RX, 2.7, name + '外側面：藍色為選定之 ' + P.length + ' 區');
  txt(s, '藍：選定之 ' + P.length + ' 區（數字 = DK 編號）', { x: RX, y: 4.18, w: M + CW - RX, h: 0.3, fontSize: 11, color: C.MUTED, align: 'center' });
  bullets(s, [
    hemi === 'L' ? '依位置事先選定：外側面看得到之分區（面積 ≥ 300 voxel），未參考 Dice' : '分區與前頁相同（右半腦）',
    '最多為 ' + top.disp + '（' + top.n_down + '/' + top.n + ' 位）',
    exc.length ? '例外：' + exc.map((p) => p.disp + '（' + p.n_down + '/' + p.n + '）').join('、') : '無例外',
  ], { x: RX, y: 4.6, w: M + CW - RX, h: 2.3, fontSize: 13, paraSpaceAfter: 8 });
  txt(s, '每一點為一位受試者，灰線連接同一人之兩種方法；橫軸 = 該區旁之殘留（cm³），縱軸 = 配準後 Dice；括號內為第 5 頁之 DK 編號', FOOT);
}
// 第 12 頁（使用者 11-23：「P12 改這張，然後最多的幫我螢光筆」）：32 區直接比各套工具；
// 右邊兩欄 = 131 位中各套為「殘留最多」「Dice 最高」之人數，螢光 = 該欄最多（make_v3.py）。舊的啞鈴圖（殘留較多／較少）改當備用
{
  const T = V.surface_tool;
  const top = (o) => Object.entries(o).sort((x, y) => y[1] - x[1])[0][0];       // 人數最多的那套
  const resTop = {};
  for (const r of T) resTop[top(r.most_res)] = (resTop[top(r.most_res)] || 0) + 1;
  const bestTop = {};
  for (const r of T) bestTop[top(r.best_dice)] = (bestTop[top(r.best_dice)] || 0) + 1;
  const mismatch = T.filter((r) => top(r.most_res) !== top(r.best_dice)).length;
  const ssRes = T.filter((r) => top(r.most_res) === 'synthstrip').map((r) => r.disp.slice(2)).filter((v, k, a) => a.indexOf(v) === k);
  const hasTB = Object.keys(T[0].best_dice).includes('tigerbx');
  // 11-25 tigerbx 練完：標題改成「殘留最少之 tigerbx 於幾區 Dice 最高」（32 區之平均殘留 tigerbx 皆最少，已查）
  const avgD = (t) => T.reduce((a, r) => a + r.dice[t], 0) / T.length;
  const s = base(EB0, hasTB ? T.length + ' 個表面分區：殘留最少之 tigerbx，於其中 ' + (bestTop.tigerbx || 0) + ' 區 Dice 最高'
    : T.length + ' 個表面分區：其中 ' + mismatch + ' 區，殘留最多的方法 Dice 並非最高');
  fitImage(s, CH('1125_v3_dumbbell_tool.png'), M, 1.3, CW, 4.75, '表面分區：各方法之平均 Dice，以及殘留最多、Dice 最高之人數');
  bullets(s, [
    '殘留最多：FreeSurfer ' + (resTop.freesurfer || 0) + ' 區、SynthStrip ' + (resTop.synthstrip || 0) + ' 區（' + ssRes.join('、') + '）；tigerbx 幾乎不曾殘留最多',
    hasTB ? 'Dice 最高：' + ['freesurfer', 'synthstrip', 'tigerbx'].map((t) => TN[t] + ' ' + (bestTop[t] || 0) + ' 區').join('、')
      + '；32 區之平均 Dice：' + ['freesurfer', 'synthstrip', 'tigerbx'].map((t) => TN[t] + ' ' + avgD(t).toFixed(3)).join('、')
      : 'tigerbx 之模型仍在訓練，Dice 最高目前僅比較 FreeSurfer 與 SynthStrip；完成後重新計算',
  ], { x: M, y: 6.1, w: CW, h: 0.8, fontSize: 14, paraSpaceAfter: 4 });
  txt(s, '每位受試者在每一區比較各方法：殘留最多者、Dice 最高者各計 1 位；螢光 = 該欄人數最多；點 = 130 位之平均 Dice；括號內為 DK 編號', FOOT);
}

// ═════════════════════════════════════════════ Part 2　基本運算與 RCN
const EB1 = 'Part 2　基本運算與 RCN（cascade）';
const PG = {};
// 符號定義（使用者 11-24：簡報裡的代號都要有方程式；Id、ℒ_sim、ℒ_reg、exp 原本只有文字或沒有定義）
{
  const s = base(EB1, '符號定義：恆等映射、相似度、平滑項與積分');
  let y = 1.55;
  for (const [name, label] of [['def_id', 'Id'], ['def_sim', 'ℒsim'], ['def_reg', 'ℒreg'], ['def_exp', 'exp']]) {
    const e = eq(s, name, 2.3, y, { label, nonum: true });
    y += e.h + 0.32;
  }
  bullets(s, [
    'Id：恆等映射，每一點對到自己（不移動）；φ、Φ 為映射，u、U 為位移（φ = Id + u），同 VoxelMorph 論文',
    'ℒsim：局部 NCC（VoxelMorph 論文式 (6)）；pᵢ 為以 p 為中心之 9 × 9 × 9 窗格，f̄、w̄ 為窗格內平均；越相似越大，故取負號',
    'ℒreg：位移之空間梯度平方（VoxelMorph 論文式 (7)）；本研究（SVF）作用於速度場 v，即以 v 代替 u',
    'exp：scaling and squaring，將 v 分為 2⁷ = 128 小步，再自我合成 7 次；每一小步夠小，形變不翻折',
  ], { x: M, y: y + 0.05, w: CW, h: 6.9 - y - 0.05, fontSize: 13.5, paraSpaceAfter: 5 });
  txt(s, '|Ω|：體素數；VoxelMorph 程式之 ℒreg 另對 3 個方向與 3 個通道取平均（÷ 9），僅改變 λ 之尺度', FOOT);
}
{
  const s = base(EB1, '基本運算：以形變取樣（warping）與兩段形變之合成');
  PG.basic = page;
  eq(s, 'warp', 2.3, 1.6, { label: 'Warping' });
  const e2 = eq(s, 'comp', 2.3, 2.15, { label: 'Composition' });
  PG.eqComp = e2.n;
  fitImage(s, FIG('fig_compose'), M, 2.85, CW, 2.95, '一維示意：合成時 φ1 於 φ2 之落點取值');
  bullets(s, [
    '式 (' + e2.n + ')：φ₂ 先作用；φ₁ 須於其落點 p 取值（藍）。位移直接相加（紅）僅於 u₁ 處處相同時成立',
    '合成不可交換、可結合；RCN 於級與級之間、DWP 於層與層之間皆以式 (' + e2.n + ') 串接形變',
  ], { x: M, y: 5.95, w: CW, h: 0.95, fontSize: 14, paraSpaceAfter: 6 });
  txt(s, 'φ、Φ：映射（目的地）；u、U：位移（φ = Id + u，同 VoxelMorph 論文）；一維示意：三條軸由上而下為 f、m∘φ₁、m，灰色箭頭為 u₁', FOOT);
}
// 使用者 11-24：論文都有放自己的網路架構圖 → VoxelMorph U-Net、DWP 各層通道數各一頁（thesis_fig/arch 的 fig_ch_vxm、fig_ch_dwp）
{
  const s = base(EB1, 'VoxelMorph 之 U-Net：RCN 各級之子網路');
  fitImage(s, FIG('fig_ch_vxm'), M, 1.45, 5.9, 5.35, 'VoxelMorph U-Net 各層之通道數');
  bullets(s, [
    '輸入：m、f 沿通道串接（2 通道）；encoder 以 stride 2 之 3×3×3 卷積縮至 1/16',
    'decoder：放大 2 倍後與 encoder 同尺寸之特徵串接（skip connection），最後輸出 3 通道之速度場 v',
    'v 經 exp 得 φ（SVF）；參數約 0.30 M',
    'RCN 之每一級子網路即此網路（本研究 n = 2）',
  ], { x: 6.85, y: 1.65, w: 5.88, h: 4.6, fontSize: 14.5, paraSpaceAfter: 12 });
  txt(s, 'Balakrishnan et al., IEEE TMI 2019；通道數為 VoxelMorph 預設；3×3×3 卷積＋LeakyReLU(0.2)，放大為最近鄰；方塊寬度 ∝ 通道數、高度 ∝ 解析度', FOOT);
}
{
  const s = base(EB1, 'RCN：串接 n 個子網路，每一級修正剩餘之形變');
  PG.rcn = page;
  fitImage(s, FIG('fig_rcn'), M, 1.45, CW, 3.0, 'RCN 之架構');
  eq(s, 'rcn_stage', M, 4.65, { right: M + 6.2 });
  eq(s, 'rcn_comp', M, 5.15, { right: M + 6.2 });
  eq(s, 'rcn_loss', M, 5.6, { right: M + 6.2 });
  bullets(s, [
    '各級權重不共享（θ₁ … θₙ），端到端一起訓練',
    '相似度僅計最終輸出 m∘Φₙ；每一級皆計平滑項',
    '每一級皆以累積之 Φₖ 由原始 m 取樣一次，不重複內插',
  ], { x: 7.2, y: 4.65, w: 5.53, h: 2.1, fontSize: 14.5, paraSpaceAfter: 10 });
  txt(s, 'Zhao et al., ICCV 2019；本研究：n = 2、子網路為 VoxelMorph 之 U-Net、SVF；圖中影像為示意（MNI152 與人工形變，非模型輸出）', FOOT);
}

// ═════════════════════════════════════════════ Part 3　DWP
const EB2 = 'Part 3　DWP（coarse-to-fine）';
{
  const s = base(EB2, 'DWP：雙流 encoder、逐層 warp 特徵、由粗到細合成形變');
  PG.dwp = page;
  fitImage(s, CH('1125_fig_dwp_a.png'), M, 1.45, 5.6, 5.4, 'DWP 之全貌');
  bullets(s, [
    'Dual：m、f 分別經同一個 encoder E，各得 1～1/16 之特徵',
    'Warping：每一層先以上一層之形變 warp m 之特徵，只估計剩餘之形變',
    'Pyramid：1/16 → 1 共 5 層，逐層合成；輸出為最上層之 Φ₀',
  ], { x: 6.75, y: 1.65, w: 5.98, h: 2.3, fontSize: 14.5, paraSpaceAfter: 12 });
  eq(s, 'dwp_enc', 6.75, 4.05);
  txt(s, '同一個 E：兩支權重共用；m 另有一份特徵，才能只 warp m 之特徵',
    { x: 6.75, y: 4.55, w: 5.98, h: 0.6, fontSize: 13, color: C.MUTED });
  txt(s, 'Jian et al., WBIR 2024；本研究以 VoxelMorph 之卷積區塊實作，每一層輸出速度場（SVF），最細層為原尺寸；影像為示意', FOOT);
}
{
  const s = base(EB2, 'DWP 解碼器之一層：放大 → warp m 之特徵 → 估計剩餘形變 → 合成');
  fitImage(s, CH('1125_fig_dwp_b.png'), M, 1.4, CW, 3.7, 'DWP 解碼器之一層');
  eq(s, 'dwp_up', 1.75, 5.25, { label: '放大' });
  eq(s, 'dwp_dec', 1.75, 5.72, { label: '估計' });
  eq(s, 'dwp_comp', 1.75, 6.33, { label: '合成' });
  txt(s, '𝒰：放大 2 倍（位移以三線性內插且 × 2，特徵 h 以最近鄰）；𝒲：warping；[·]：沿通道串接；最粗層（1/16）無上一層，以 Id（不移動）代替', FOOT);
}
{
  const s = base(EB2, 'DWP 各層之通道數：雙流 encoder 與 5 層 decoder');
  fitImage(s, FIG('fig_ch_dwp'), M, 1.4, 4.9, 5.45, 'DWP 各層之通道數');
  bullets(s, [
    'encoder 之通道同 VoxelMorph（16、32、32、32）；m、f 共用權重，各跑一次',
    '每一層 decoder 之輸入：warp 後之 m 特徵、上一層之特徵 h（放大）、f 特徵沿通道串接；輸出特徵 h（32 通道）與速度場 v（3 通道）',
    '最上層（原尺寸）以影像本身代替特徵（1 + 32 + 1 = 34），其後同 VoxelMorph 之最後幾層',
    '參數 0.41 M（VoxelMorph 0.30 M）；每一層各輸出一次速度場',
  ], { x: 5.75, y: 1.65, w: 6.98, h: 4.6, fontSize: 14.5, paraSpaceAfter: 12 });
  txt(s, '本研究之實作（ASD/arch.py VxmPyramid）；3×3×3 卷積＋LeakyReLU(0.2)，向下 stride 2、向上最近鄰放大 2 倍；方塊寬度 ∝ 通道數、高度 ∝ 解析度', FOOT);
}
{
  const s = base(EB2, 'DWP 之損失：最終相似度、各層平滑項，以及粗層之多尺度損失');
  eq(s, 'dwp_loss', 1.2, 1.5);
  eq(s, 'dwp_ms', 1.2, 2.42);
  fitImage(s, FIG('fig_ms'), M, 3.05, 6.4, 3.75, '多尺度損失之示意');
  bullets(s, [
    '多尺度損失：1/4、1/8、1/16 三層，以該層之形變取樣縮小之 m，與縮小之 f 比較',
    '權重 1/4、1/8、1/16，越粗越小；最終輸出之權重為 1',
    '粗層直接受監督，不必僅由最終輸出間接回傳',
  ], { x: 7.3, y: 3.2, w: 5.43, h: 3.3, fontSize: 14.5, paraSpaceAfter: 12 });
  txt(s, '縮小：1/16 層為每 16 × 16 × 16 個 voxel 平均為 1 個（average pooling）；平滑項：本研究作用於各層之速度場，DWP 原作作用於最終之位移場；圖為示意', FOOT);
}

// ═════════════════════════════════════════════ Part 4　合併架構
const EB3 = 'Part 4　合併架構：cascade × coarse-to-fine';
{
  const s = base(EB3, '合併架構：兩級串接（RCN），每一級為 DWP');
  PG.comb = page;
  fitImage(s, FIG('fig_combined_plain'), M, 1.35, CW, 4.0, '合併架構');
  eq(s, 'comb', 1.2, 5.5);
  eq(s, 'comb_loss', 1.2, 5.98);
  txt(s, '兩級權重各自獨立（θ₁、θ₂）；第 2 級之輸入為 m∘Φ⁽¹⁾；多尺度損失僅加於第 1 級（見 ④）；參數量 '
    + (S.ms1.params / 1e6).toFixed(2) + ' M（VoxelMorph 之 ' + (S.ms1.params / S.svf.params).toFixed(1) + ' 倍）；影像為示意', FOOT);
}
{
  const s = base(EB3, '結果：合併後高於單獨之 RCN、DWP');
  const ms = [S.svf, S.casc, S.pyr, S.ms1];          // 底色只比配準後之四個模型；參數量不分好壞、不上色
  const H = { dice: heatCol(ms.map((o) => o.dice), 'high'), hd95: heatCol(ms.map((o) => o.hd95), 'low'),
    fold: heatCol(ms.map((o) => o.fold_vox), 'low', true), sd: heatCol(ms.map((o) => o.sdlogj), 'low') };
  const row = (name, i, extra) => { const o = ms[i]; return [name, heatCell(f4(o.dice), H.dice[i]), extra, heatCell(f2(o.hd95), H.hd95[i]),
    heatCell(o.fold_vox < 1 ? o.fold_vox.toFixed(1) : String(Math.round(o.fold_vox)), H.fold[i]), heatCell(f2(o.sdlogj), H.sd[i]),
    (o.params / 1e6).toFixed(2) + ' M']; };
  table(s, [
    ['方法', 'Dice', '高於 VoxelMorph', 'HD95（mm）', 'Folding（voxel／位）', 'SDlogJ', '參數量'],
    ['Affine', f4(N.affine.dice), '—', '—', '—', '—', '—'],
    row('VoxelMorph（SVF）', 0, '—'),
    row('RCN（cascade，2 級）', 1, nn(P.casc_svf) + '（' + pval(P.casc_svf.p) + '）'),
    row('DWP（coarse-to-fine）', 2, nn(P.pyr_svf) + '（' + pval(P.pyr_svf.p) + '）'),
    row('合併（本研究）', 3, nn(P.ms1_svf) + '（' + pval(P.ms1_svf.p) + '）'),
  ], { x: M, y: 1.6, w: CW, colW: [3.0, 1.1, 2.1, 1.35, 2.0, 1.1, 1.48], fontSize: 13.5, rowH: 0.55 });
  bullets(s, [
    'RCN、DWP 皆 ' + nn(P.casc_svf) + ' 位高於 VoxelMorph（SVF）；兩者無顯著差異（' + pval(P.casc_pyr.p) + '）',
    '合併後高於 RCN（' + nn(P.ms1_casc) + ' 位）、DWP（' + nn(P.ms1_pyr) + ' 位）；SDlogJ 與 folding 略高',
    '合併時須決定四項細節；其中 ④ 之位置決定合併後是否高於單獨兩者（Part 4）',
  ], { x: M, y: 5.1, w: CW, h: 1.7, fontSize: 14.5, paraSpaceAfter: 8 });
  txt(s, 'test 51 位、論文之 30 個結構；配對 Wilcoxon 檢定；folding：MNI152 腦內 |J| ≤ 0 之 voxel 數（每位平均）；底色：同一欄內比較，深 = 較佳', FOOT);
}

// ═════════════════════════════════════════════ Part 5　四項細節
const EB4 = 'Part 5　合併時之四項細節';
{
  const s = base(EB4, '四項細節之位置：①② 源自 RCN，③④ 源自 DWP');
  PG.details = page;
  fitImage(s, FIG('fig_combined'), M, 1.4, CW, 5.05, '合併架構與四項細節之位置');
  txt(s, '①②③ 之位置照原作；④ 原作只有一個金字塔，合併後加於哪一級為本研究之決定（第 1 級）；影像為示意', FOOT);
}
{
  const s = base(EB4, '① 每級輸出乘 1/n：原作乘於子網路之輸出，合併版乘於每一層');
  fitImage(s, FIG('fig_scale'), M, 1.45, CW, 2.2, '① 每級輸出乘 1/n');
  eq(s, 'd1', 1.2, 3.85);
  bullets(s, [
    '目的：訓練初期各級之輸出近似雜訊，n 級合成後形變過大；乘 1/n 使總量與單級相近',
    '表達能力不變（網路可學會輸出 n 倍之值）；平滑項作用於乘後之值，同 RCN 程式',
    '消融：合併版開啟 ①② 後 Dice ' + f4(S.rcn.dice) + '，不開 ' + f4(S.rep2.dice) + '（' + nn(P.rcn_rep2) + ' 位較高，' + pval(P.rcn_rep2.p) + '）：無影響',
  ], { x: M, y: 4.55, w: CW, h: 2.2, fontSize: 14.5, paraSpaceAfter: 10 });
  txt(s, 'RCN 程式之 flow_multiplier = 1/n；n 為級數（本研究 n = 2）。①② 由同一開關控制，一起檢驗', FOOT);
}
{
  const s = base(EB4, '② 取樣位置越界時取邊界值：僅用於兩級之間');
  eq(s, 'd2', 1.2, 1.5);
  fitImage(s, FIG('fig_border'), M, 2.3, 6.3, 4.4, '② 取邊界值');
  bullets(s, [
    'VoxelMorph 之取樣預設補 0：越界之取樣點與 0 內插，影像邊緣之值偏低',
    'RCN 將座標夾回 Ω 內；合併版僅用於兩級之間之 warping 與合成，每一級內部仍補 0',
    '消融：與 ① 一起開啟，Dice 與 HD95 皆與不開打平',
  ], { x: 7.2, y: 2.45, w: 5.53, h: 3.6, fontSize: 14.5, paraSpaceAfter: 12 });
  txt(s, '另：coarse-to-fine 系列之腦外 folding 全在影像最外圈，為每一級內部合成時補 0 所致；推論時改為取邊界值即消失，Dice 不變', FOOT);
}
{
  const s = base(EB4, '③ 合成時 stop-gradient：前向結果相同，僅截斷取樣位置之梯度');
  fitImage(s, FIG('fig_detach'), M, 1.4, CW, 3.6, '③ stop-gradient');
  eq(s, 'd3', 1.2, 5.15);
  bullets(s, [
    'DWP 原作程式有（vxm_pwc.py 第 97 行）、論文未寫，亦未說明原因；推測 ∇Ũ 為內插之斜率、跨格線不連續（未驗證）',
    '消融：保留 ③、僅將 ④ 改加於第 1 級後，Dice 回到 ' + f4(S.ms1.dice) + ' → ③ 不是下降之原因',
  ], { x: M, y: 5.68, w: CW, h: 1.2, fontSize: 14.5, paraSpaceAfter: 6 });
  txt(s, 'sg[·]：stop-gradient，前向等於本身、反向梯度為 0；U、u、Ũ：Φ、φ、Φ̃ 之位移；程式 U = u + warp(U, u.detach())', FOOT);
}
{
  const s = base(EB4, '④ 多尺度損失加於哪一級：加於第 1 級時合併後不再下降');
  eq(s, 'd4', 1.2, 1.45);
  fitImage(s, FIG('fig_ms_place'), M, 2.35, 6.3, 4.5, '④ 多尺度損失加於第 2 級或第 1 級');
  bullets(s, [
    '(a) 依 RCN「相似度僅計最終輸出」加於第 2 級：第 2 級於 1/16 層位移 ' + f2(ST.dwp.s2_16) + ' mm（不開時 ' + f2(ST.rep2.s2_16) + ' mm）',
    '(b) 依 DWP「單一金字塔由原始影像對齊」加於第 1 級：粗對齊由第 1 級完成，第 2 級於 1/16 層僅 ' + f2(ST.ms1.s2_16) + ' mm',
    '(b) ' + nn(P.ms1_dwp) + ' 位高於 (a)（' + pval(P.ms1_dwp.p) + '），與不開打平（' + pval(P.ms1_rep2.p) + '）',
  ], { x: 7.1, y: 2.5, w: 5.63, h: 4.2, fontSize: 14.5, paraSpaceAfter: 12 });
  txt(s, '位移：腦內平均位移之大小（mm），1/16 層為該級最粗一層之總形變；test 51 位；配對 Wilcoxon 檢定', FOOT);
}
{
  const s = base(EB4, '消融結果：下降來自 ④ 之位置，①② 與 ③ 無影響');
  const ms = [S.old, S.rep2, S.rcn, S.dwp, S.both, S.ms1];
  const H = { dice: heatCol(ms.map((o) => o.dice), 'high'), hd95: heatCol(ms.map((o) => o.hd95), 'low'),
    fold: heatCol(ms.map((o) => o.fold_vox), 'low'), sd: heatCol(ms.map((o) => o.sdlogj), 'low') };
  const vs = [nn(P.old_rep2) + '（' + pval(P.old_rep2.p) + '）', '（基準）', nn(P.rcn_rep2) + '（' + pval(P.rcn_rep2.p) + '）',
    nn(P.dwp_rep2) + '（' + pval(P.dwp_rep2.p) + '）', nn(P.both_rep2) + '（' + pval(P.both_rep2.p) + '）', nn(P.ms1_rep2) + '（' + pval(P.ms1_rep2.p) + '）'];
  const sw = [['不開（第 1 次）', '—', '—', '—'], ['不開（重新訓練）', '—', '—', '—'], ['開 ①②', '✓', '—', '—'],
    ['開 ③④', '—', '✓', '第 2 級'], ['開 ①②③④', '✓', '✓', '第 2 級'], ['開 ③④（本研究）', '—', '✓', '第 1 級']];
  table(s, [['合併版之設定', '①②', '③', '④', 'Dice', '高於不開（重新訓練）', 'HD95', 'SDlogJ', 'Folding']].concat(
    ms.map((o, i) => sw[i].concat([heatCell(f4(o.dice), H.dice[i]), vs[i], heatCell(f2(o.hd95), H.hd95[i]),
      heatCell(f2(o.sdlogj), H.sd[i]), heatCell(String(Math.round(o.fold_vox)), H.fold[i])]))),
  { x: M, y: 1.6, w: CW, colW: [2.6, 0.7, 0.6, 1.0, 1.05, 2.4, 1.3, 1.0, 1.48], fontSize: 13, rowH: 0.5 });
  bullets(s, [
    '相同設定重新訓練之差異：test Dice ' + f4(Math.abs(P.rep2_old.diff)) + '（' + nn(P.rep2_old) + ' 位、' + pval(P.rep2_old.p) + '）→ 0.001 左右之差距不視為差異',
    '④ 加於第 2 級時 HD95、SDlogJ 亦較差；改加於第 1 級後 Dice 回復，HD95 回復約一半',
    '①②③④ 全開且 ④ 於第 1 級之模型尚未訓練；①② 於合併版無影響，預期相同',
  ], { x: M, y: 5.25, w: CW, h: 1.6, fontSize: 14.5, paraSpaceAfter: 8 });
  txt(s, 'test 51 位、論文之 30 個結構；HD95 單位 mm；配對 Wilcoxon 檢定；folding：MNI152 腦內 |J| ≤ 0 之 voxel 數（每位平均）；底色：同一欄內比較，深 = 較佳', FOOT);
}
{
  const s = base('總結', '結論與下一步');
  bullets(s, [
    '去頭殼：30 個結構之 Dice 三種方法無差異；皮質則殘留較少者略高（殘留最少之 tigerbx，68 區平均高約 '
      + (-(V.model_pairs.freesurfer_tigerbx.dk.diff + V.model_pairs.synthstrip_tigerbx.dk.diff) / 2).toFixed(3)
      + '；FreeSurfer vs SynthStrip，表面 ' + SF.n_parcels + ' 區中 ' + SF.n_low + ' 區殘留較多者略低）',
    'RCN、DWP 單獨使用皆高於 VoxelMorph（SVF）；合併後再提高（Dice ' + f4(S.ms1.dice) + '）',
    '④ 多尺度損失須加於第 1 級；加於第 2 級時，第 2 級於粗層過度形變，Dice 下降',
    '① 每級乘 1/n、② 越界取邊界值、③ stop-gradient 對合併版無影響',
  ], { x: M, y: 1.6, w: CW, h: 2.4, fontSize: 16, paraSpaceAfter: 12 });
  table(s, [
    ['下一步', '狀態'],
    ['完整合併（①②③④，④ 加於第 1 級）作為 2 × 2 之最後一格', '待定（約 32 小時）'],
    ['三種去頭殼方法各訓練一個模型（10/29 會議 p8，SVF）', '三種皆已完成（Part 1）'],
  ], { x: M, y: 4.3, w: CW, colW: [7.0, 5.13], fontSize: 14.5, rowH: 0.6 });
}

// ═════════════════════════════════════════════ 備用：第 8 頁 68 區之相關係數（使用者 11-24：68 區全部列出，不只列有框者）
// 左、右半腦各一頁；每頁兩張表並排（各 17 區），依 r 由負到正；粗體 = 第 8 頁有外框（q < 0.05）
{
  const cr = V.cross.freesurfer_synthstrip;
  const MINUS = (x) => (x < 0 ? '−' : '') + Math.abs(x).toFixed(2);
  const qs = (q) => (q === null ? '—' : q < 0.001 ? '< 0.001' : q.toFixed(3));
  for (const [hemi, name] of [['L', '左半腦'], ['R', '右半腦']]) {
    const rows = cr.filter((e) => e.disp.startsWith(hemi + ' '))
      .sort((a, b) => (a.r === null) - (b.r === null) || a.r - b.r);
    const s = base('備用　' + EB0.replace(/^Part 1\s*/, 'Part 1 '), name + ' 34 區之相關係數（FreeSurfer vs SynthStrip）');
    txt(s, '粗體：第 8 頁有外框之分區（q < 0.05；r < 0 為實線框，r > 0 為虛線框）；依 r 由負到正排列',
      { x: M, y: 1.42, w: CW, h: 0.3, fontSize: 12, color: C.MUTED });
    const head = ['分區', 'r', 'q', '殘留\nFS', '殘留\nSS', 'Dice\nFS', 'Dice\nSS', '外框'];
    const half = Math.ceil(rows.length / 2);
    [rows.slice(0, half), rows.slice(half)].forEach((part, k) => {
      const body = part.map((e) => {
        const sig = e.q !== null && e.r !== null && e.q < 0.05;
        const o = { bold: sig };
        return [e.disp.slice(2), e.r === null ? '—' : MINUS(e.r), qs(e.q), e.res_a.toFixed(2), e.res_b.toFixed(2),
          e.dice_a.toFixed(3), e.dice_b.toFixed(3), sig ? (e.r < 0 ? '實線' : '虛線') : ''].map((t) => ({ text: t, options: o }));
      });
      table(s, [head].concat(body), {
        x: M + k * 6.13, y: 1.8, w: 6.0, colW: [1.92, 0.55, 0.7, 0.58, 0.58, 0.58, 0.58, 0.51],
        fontSize: 11, rowH: 0.27, margin: [0.02, 0.06, 0.02, 0.06], align: 'left',
      });
    });
    txt(s, 'r：殘留差與 Dice 差（FreeSurfer − SynthStrip）之 Spearman 相關；q：FDR 校正（68 區）；FS／SS：FreeSurfer／SynthStrip；殘留單位 cm³；—：無法計算',
      FOOT);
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

// pptxgenjs 會在 zip 裡寫出資料夾項目（例如 ppt/），放到雲端硬碟（OneDrive 等）開啟或共同編輯可能失敗
// （pptx skill 的 validate.py 提醒）→ 寫完後只保留檔案項目、順序不變，重新壓一次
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
  .then((k) => console.log('寫出', OUT, '共', page, '頁、', EQN, '條方程式（去掉 ' + k + ' 個資料夾項目）'));
