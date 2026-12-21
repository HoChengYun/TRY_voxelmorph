// 12/23 meeting 簡報（2026-12-22 開始；會議日期待確認）。使用者 12-22 指定的內容：
//   一、合併版與 Coarse-to-fine 每一輪的 train／val 曲線（Dice、loss）
//   二、val 從每 5 輪改成每一輪發生了什麼（合併版最佳輪 255 → 352，test Dice 顯著提升；Coarse-to-fine 沒差）
//   三、為何重新訓練、延長到 2000 輪（同資料集他人模型約 150 輪全資料遍歷最佳；Adam 沒存、沒 seed、Colab 精度不一 → 統一條件、混合精度）
//   四、架構線結果表（新 test 為準，沒新跑的用 12-13 舊結果；含 Coarse-to-fine＋correlation）
// 風格：使用者設計的「林益如風格」（artifact，Design System）：黑底、白標題置中、標題下 3pt 灰線、黃色第一層條列、
//   標楷體＋Arial、圖黑底白線（白、青、黃、橘）、一頁最多 5 點、字不小於 22pt（出處 16pt）。字的密度要低（使用者 12-22）。
// 數字＝make_arch_every.py 寫的 models\deck_charts\1223_arch.json，不手打。
// 輸出 deck.pptx；之後 fix_fonts.py 把拉丁字型改成 Arial（pptxgenjs 中英同一字型）。
const path = require('path');
const fs = require('fs');
const pptxgen = require(require.resolve('pptxgenjs', {
  paths: [path.join(__dirname, '..', '2026-09_mix_tigerbx', 'node_modules')],
}));

const HERE = __dirname;
const OUT = process.argv[2] || path.join(HERE, 'deck.pptx');
const ROOT = path.join(HERE, '..', '..', '..');
const CH = (n) => path.join(ROOT, 'models', 'deck_charts', n);
const J = JSON.parse(fs.readFileSync(CH('1223_arch.json'), 'utf8'));
const DATE = '2026-12-23';

// 林益如風格 tokens.json
const C = { GROUND: '000000', INK: 'FFFFFF', ACC: 'FFFF66', MUTED: 'B2B2B2', RULE: 'B2B2B2', ALERT: 'FF5C5C',
            CYAN: '33CCFF', ORANGE: 'FF9933', RAISED: '1A1A1A' };
const KAI = '標楷體';
const PT = 1 / 72;                    // 畫布 960 × 540 pt ＝ 13.333 × 7.5 吋
const W = 960, H = 540, MX = 48, BAND = 96, RULE_W = 3, TOP = BAND + RULE_W + 32;
const i = (pt) => pt * PT;
const f4 = (x) => x.toFixed(4);
const f3 = (x) => x.toFixed(3);
const pval = (p) => (p < 0.001 ? 'p < 0.001' : 'p = ' + p.toFixed(3));

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.title = '架構線：每一輪驗證與重新訓練';
pres.author = 'HoChengYun';
let page = 0;
const SLIDES = [];

function txt(s, text, o) {
  s.addText(text, Object.assign({ fontFace: KAI, color: C.INK, margin: 0, isTextBox: true, valign: 'top', lang: 'zh-TW' }, o));
}
function rule(s, x, y, w) { s.addShape(pres.shapes.RECTANGLE, { x: i(x), y: i(y), w: i(w), h: i(RULE_W), fill: { color: C.RULE }, line: { color: C.RULE, width: 0 } }); }
function base(title, src) {
  const s = pres.addSlide();
  page += 1;
  SLIDES.push({ s, title });
  s.background = { color: C.GROUND };
  txt(s, title, { x: 0, y: 0, w: i(W), h: i(BAND), fontSize: 40, align: 'center', valign: 'middle' });
  rule(s, 0, BAND, W);
  txt(s, String(page), { x: i(MX), y: i(H - 32), w: i(80), h: i(20), fontSize: 16, color: C.MUTED });
  if (src) txt(s, src, { x: i(MX + 100), y: i(H - 32), w: i(W - 2 * MX - 100), h: i(20), fontSize: 16, color: C.MUTED, align: 'right' });
  return s;
}
// 條列：items = [[1, '第一層'], [2, '第二層'], ...]
function bullets(s, items, box) {
  const runs = [];
  items.forEach(([lv, t], k) => {
    const o = lv === 1
      ? { fontSize: 32, color: C.ACC, bullet: { code: '2022', indent: 30 }, paraSpaceBefore: k === 0 ? 0 : 18, lineSpacingMultiple: 1.15 }
      : { fontSize: 26, color: C.INK, bullet: { code: '2013', indent: 30 }, indentLevel: 1, paraSpaceBefore: 4, lineSpacingMultiple: 1.15 };
    if (Array.isArray(t)) t.forEach((r, j) => runs.push({ text: r.text, options: Object.assign({}, o, r.options || {}, j < t.length - 1 ? {} : { breakLine: true }, j > 0 ? { bullet: false } : {}) }));
    else runs.push({ text: t, options: Object.assign({}, o, { breakLine: true }) });
  });
  txt(s, runs, Object.assign({ x: i(MX), y: i(TOP), w: i(W - 2 * MX), h: i(H - TOP - 48) }, box));
}
function image(s, file, x, y, w) {
  const b = fs.readFileSync(CH(file)); const pw = b.readUInt32BE(16), ph = b.readUInt32BE(20);
  s.addImage({ path: CH(file), x: i(x), y: i(y), w: i(w), h: i(w * ph / pw) });
  return y + w * ph / pw;
}
function caption(s, text, y, o) { txt(s, text, Object.assign({ x: i(MX), y: i(y), w: i(W - 2 * MX), h: i(30), fontSize: 22, align: 'center' }, o)); }
// 表格：rows[0] 是表頭；每格可給 {text, options}
function table(s, rows, o) {
  const head = rows[0].map((t) => ({ text: t, options: { color: C.MUTED, fontSize: 22, fill: { color: C.GROUND } } }));
  const body = rows.slice(1).map((r, k) => r.map((c) => {
    const cell = typeof c === 'object' ? c : { text: String(c) };
    cell.options = Object.assign({ fill: { color: k % 2 ? C.RAISED : C.GROUND } }, cell.options || {});
    return cell;
  }));
  s.addTable([head].concat(body), Object.assign({
    x: i(MX), y: i(TOP), w: i(W - 2 * MX), fontFace: KAI, fontSize: 24, color: C.INK, valign: 'middle', align: 'center',
    border: { type: 'solid', pt: 1, color: C.GROUND }, margin: [0.04, 0.06, 0.04, 0.06],
  }, o));
}
function section(no, title, toc) {
  const s = pres.addSlide();
  page += 1;
  SLIDES.push({ s, title });
  s.background = { color: C.GROUND };
  txt(s, no, { x: i(MX), y: i(150), w: i(400), h: i(60), fontSize: 48, color: C.ACC });
  txt(s, title, { x: i(MX), y: i(215), w: i(W - 2 * MX), h: i(70), fontSize: 48 });
  rule(s, MX, 300, W - 2 * MX);
  txt(s, toc, { x: i(MX), y: i(320), w: i(W - 2 * MX), h: i(80), fontSize: 22, color: C.MUTED });
  txt(s, String(page), { x: i(MX), y: i(H - 32), w: i(80), h: i(20), fontSize: 16, color: C.MUTED });
}

const M = J.merged, P = J.pyramid, TP = J.test_pair;

// ── 1 封面 ──
{
  const s = pres.addSlide();
  page += 1;
  SLIDES.push({ s, title: '架構線：每一輪驗證與重新訓練' });
  s.background = { color: C.GROUND };
  txt(s, '架構線：每一輪驗證與重新訓練', { x: i(MX + 24), y: i(170), w: i(860), h: i(70), fontSize: 54, color: C.ACC });
  txt(s, 'Per-epoch validation and retraining', { x: i(MX + 24), y: i(245), w: i(860), h: i(36), fontSize: 26, color: C.ACC, fontFace: 'Arial' });
  rule(s, MX + 24, 300, 220);
  txt(s, 'VoxelMorph 腦部 MRI 配準', { x: i(MX + 24), y: i(322), w: i(860), h: i(32), fontSize: 22 });
  txt(s, '台科大電子所　' + DATE, { x: i(MX + 24), y: i(360), w: i(860), h: i(28), fontSize: 22, color: C.MUTED });
}

// ── 2 章節一 ──
section('一', '每一輪驗證', '驗證曲線　／　挑選規則之影響');

// ── 3 驗證集 Dice（每一輪）──
{
  const s = base('驗證集 Dice（每一輪）', 'Validation 131 位');
  image(s, '1223_val_dice.png', MX - 10, TOP - 6, 540);
  bullets(s, [[1, '約 200 輪後平穩'], [1, '輪與輪起伏大']], { x: i(MX + 550), w: i(W - 2 * MX - 550), y: i(TOP + 40) });
}

// ── 4 訓練與驗證損失 ──
{
  const s = base('訓練與驗證損失（每一輪）', 'Loss ＝ NCC ＋ λ·Grad；Coarse-to-fine 第 1–261 輪之訓練紀錄於續訓時遺失');
  const yb = image(s, '1223_loss.png', MX, TOP - 12, W - 2 * MX);
  caption(s, '訓練與驗證曲線幾乎重合', yb + 10);
}

// ── 5 每 5 輪 → 每一輪 ──
{
  const s = base('每 5 輪驗證 → 每一輪驗證', 'Cascade ＋ Coarse-to-fine，第 200–500 輪');
  image(s, '1223_every_merged.png', MX - 10, TOP - 6, 540);
  bullets(s, [
    [1, '每 5 輪'],
    [2, '第 ' + M.best5 + ' 輪'],
    [2, 'Dice ' + f4(M.best5_val)],
    [1, '每一輪'],
    [2, [{ text: '第 ' + M.best1 + ' 輪', options: { color: C.ALERT } }]],
    [2, 'Dice ' + f4(M.best1_val)],
  ], { x: i(MX + 550), w: i(W - 2 * MX - 550), y: i(TOP + 20) });
}

// ── 6 測試集：挑選規則之影響 ──
{
  const s = base('測試集：挑選規則之影響', 'Test 130 位；p：配對 Wilcoxon（Dice）');
  const m = TP.merged, p = TP.pyramid;
  const hi = { color: C.ACC };
  table(s, [
    ['模型', '挑選', '輪', 'Dice', 'HD95 (mm)', 'SDlogJ'],
    [{ text: 'Cascade ＋\nCoarse-to-fine', options: { rowspan: 2 } }, '每 5 輪', m.a, f4(m.dice.a), f3(m.hd95.a), f3(m.sdlogj.a)],
    ['每一輪', m.b, { text: f4(m.dice.b), options: hi }, f3(m.hd95.b), f3(m.sdlogj.b)],
    [{ text: 'Coarse-to-fine', options: { rowspan: 2 } }, '每 5 輪', p.a, f4(p.dice.a), f3(p.hd95.a), f3(p.sdlogj.a)],
    ['每一輪', p.b, f4(p.dice.b), f3(p.hd95.b), f3(p.sdlogj.b)],
  ], { colW: [i(230), i(120), i(80), i(130), i(150), i(154)], rowH: i(56) });
  caption(s, 'Cascade ＋ Coarse-to-fine：Dice 顯著提升（' + pval(m.dice.p) + '）', TOP + 56 * 5 + 24, { color: C.ACC });
  caption(s, 'Coarse-to-fine：無顯著差異（' + pval(p.dice.p) + '）', TOP + 56 * 5 + 60);
}

// ── 啟示（12-22 使用者：「p7 應該可以拿掉」→ SHOW_LESSON = false；改 true 就放回，講稿在 講稿.md 最後〈已拿掉之頁〉）──
const SHOW_LESSON = false;
if (SHOW_LESSON) {
  const s = base('挑選規則比架構差異還大');
  bullets(s, [
    [1, '挑選規則造成之 Dice 差：約 0.002'],
    [1, '架構之間之 Dice 差：0.0004–0.0010'],
    [1, '比較架構須採同一挑選規則'],
    [2, '架構線一律改為每一輪驗證'],
  ]);
}

// ── 章節二：架構線結果（12-22 使用者：結果移到「測試集：挑選規則之影響」後面）──
section('二', '架構線結果', '測試集　130 位');

// ── 結果表（12-22 使用者：Dice 最大的放最後一列 → 依 Dice 由小到大）──
{
  const s = base('測試集結果（500 輪）', '* 每一輪驗證挑選，其餘為每 5 輪；Cascade（3 stages）兩模型評估中');
  const t = J.table.slice().sort((x, y) => x.dice - y.dice);
  const NAME = { 'VoxelMorph': 'VoxelMorph', 'Cascade': 'Cascade（2 stages）', 'Coarse-to-fine': 'Coarse-to-fine',
                 'Cascade + coarse-to-fine': 'Cascade ＋ Coarse-to-fine', 'Coarse-to-fine + correlation': 'Coarse-to-fine ＋ correlation' };
  const best = Math.max(...t.map((r) => r.dice));
  const rows = [['模型', '輪', 'Dice', 'HD95 (mm)', 'SDlogJ', 'Folding (%)'],
                ['Affine', '—', f4(J.affine_dice), '—', '—', '—']];
  t.forEach((r) => rows.push([NAME[r.name], r.epoch + (r.every1 ? '*' : ''),
    r.dice === best ? { text: f4(r.dice), options: { color: C.ACC } } : f4(r.dice), f3(r.hd95), f3(r.sdlogj), f4(r.fold)]));
  table(s, rows, { colW: [i(310), i(80), i(110), i(130), i(100), i(134)], rowH: i(46), fontSize: 22 });
}

// ── 章節三：重新訓練 ──
section('三', '重新訓練', '訓練量　／　訓練條件之統一　／　六個模型');

// ── 訓練量（12-22 使用者：「筆是 step 嗎」→ 兩邊批次大小都是 1（他人模型也是，使用者 12-22）→ 一律寫「步」）──
{
  const s = base('訓練量：延長至 2000 輪', '兩者批次大小皆為 1（每步 1 筆影像）');
  bullets(s, [
    [1, '同資料集之他人模型'],
    [2, '每輪遍歷全部訓練資料（1061 位）'],
    [2, '約第 150 輪最佳 → 約 16 萬步'],
    [1, '本研究：每輪 100 步'],
    [2, '500 輪 ＝ 5 萬步；2000 輪 ＝ 20 萬步'],
  ]);
}

// ── 訓練條件之統一 ──
{
  const s = base('訓練條件之統一', '混合精度：卷積 float16，積分、warp、loss 維持 float32');
  const hi = { color: C.ACC };
  table(s, [
    ['項目', '先前', '本次'],
    ['Adam 狀態', '續訓時重設', { text: '保存並載回', options: hi }],
    ['隨機種子', '未固定', { text: '固定（42）', options: hi }],
    // 12-22 使用者：「用 AI 來講怪怪的，它是一台電腦，要說用的是哪一種精度」→ 寫 GPU 型號與精度
    ['訓練 GPU', 'TITAN RTX ＋ Colab', { text: '均為 TITAN RTX', options: hi }],
    ['數值精度', 'FP32（Colab 為 TF32）', { text: 'FP16 ＋ FP32 混合', options: hi }],
    ['訓練量', '500 輪', { text: '2000 輪', options: hi }],
  ], { colW: [i(220), i(322), i(322)], rowH: i(58) });
}

// ── 六個模型與時程 ──
{
  const s = base('六個模型與時程', '時程為推估；訓練於 TITAN RTX，驗證於 RTX 5060 Ti 每一輪進行');
  table(s, [
    ['順序', '模型', '起點', '預計完成'],
    ['1', 'Cascade ＋ Coarse-to-fine', '第 0 輪', '12/27'],
    ['2', 'VoxelMorph', '第 0 輪', '12/29'],
    ['3', 'Coarse-to-fine', '第 0 輪', '1/1'],
    ['4', 'Cascade（2 stages）', '第 0 輪', '1/5'],
    ['5', 'Cascade（3 stages）', '第 500 輪', '1/9'],
    ['6', 'Cascade（3）＋ Coarse-to-fine', '第 500 輪', '1/14'],
  ], { colW: [i(100), i(444), i(160), i(160)], rowH: i(50) });
}

// ── 下一步 ──
{
  const s = base('下一步');
  bullets(s, [
    [1, 'TITAN RTX：依序訓練六個模型至 2000 輪'],
    [1, 'RTX 5060 Ti：每一輪驗證'],
    [2, 'Cascade（3 stages）測試約 12/23 完成'],
    [1, '全部完成約 1 月中'],
  ]);
}

// ── 講稿.md → 每頁備忘稿（同 12-09 的做法）──
{
  const f = path.join(HERE, '講稿.md');
  if (fs.existsSync(f)) {
    const notes = []; let cur = null;
    for (const ln of fs.readFileSync(f, 'utf8').split(/\r?\n/)) {
      const h = ln.match(/^## 第 (\d+) 頁　(\S+) (.*?)(\s*<!--.*-->)?$/);
      if (h) { cur = { no: +h[1], title: h[3], text: [] }; notes.push(cur); continue; }
      if (/^## /.test(ln)) { cur = null; continue; }      // 「## 已拿掉之頁」之後不屬於任何一頁
      if (cur) cur.text.push(ln);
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

pres.writeFile({ fileName: OUT }).then(() => console.log('-> ' + OUT + '（' + SLIDES.length + ' 頁）'));
