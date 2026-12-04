# VoxelMorph × IXI 專案交接筆記

> 給 Claude Code 的上下文文件。閱讀本文後應可直接接手任何子任務，無需重新詢問背景。
> 最後更新：**2026-11-30**（11-29：消融第 5 顆（完整合併 `--rcn --dwp --dwp-ms-stage first`）帶回 **0.8188**，照事先定的挑選規則沒選上，**合併版定案用只開 `--rcn`**（0.8200，手冊 §31.14.5）；合併版比單獨的 cascade、pyramid、原版都好（§31.14.6）；下一顆在 v3 FreeSurfer 那組練合併版 `v3_freesurfer_cascade_pyramid_rcn`。ANTs 分工改了：AI 的 freesurfer 11-27 就停了，改到 5060ti；tigerbx 在筆電（待辦 0d p7）。11-17：消融第 4 顆 `mix_cascade_pyramid_dwp_ms1`（`--dwp`，④ 粗層 loss 改加在第 1 級）帶回 **0.8196**：回到不開的水準（rep2 0.8198，p = 0.40），50/51 位高於只開 `--dwp` → **合併版變低的主因是 ④ 放錯級**，③ detach 沒問題（手冊 §31.14.4）；改好之後合併又比單獨兩顆高約 0.003。同日 v3 三種去頭殼（1323 位、aparc+aseg 標籤、切分 1061／131／131）前處理在筆電開跑，見待辦 0c。11-13：合併版變低的消融帶回三顆（手冊 §31.14.1～3）：重練 rep2 **0.8198**（下降是真的；重練一次差 0.0006）、只開 `--rcn` **0.8200**（不是 RCN）、只開 `--dwp` **0.8161**（**是 DWP**）；拆兩級（`ASD/analyze_combo_ablation.py`）：有 `--dwp` 時第 2 級在 1/16、1/8 層多動 2～3 倍、細層少動 → 懷疑 ④「粗層 loss 只加在第 2 級」；第 4 顆 `mix_cascade_pyramid_dwp_ms1`（④ 改加在第 1 級，新選項 `--dwp-ms-stage first`）排上 AI。11-11 meeting 簡報 39 頁（`ASD/slides_src/2026-11-11_meeting/`）；原理筆記重寫、符號統一成 Φ／φ。11-04：11-04：RCN 只換成局部 NCC 帶回 **0.7894**（小腦修好；訓練每隔數千步崩一次），下一顆：RCN 原作只把 VTN 換成 VoxelMorph × 3（操作單 B4）；11-03：RCN 換真人 atlas（sub-0036）帶回：affine 0.6499 → **0.7976**，小腦白質 0.736 → 0.819（50/51 位高於 affine）；小腦比 atlas 暗的人才被撐大（兩個 atlas 都是），手冊 §31.11；11-02：照原作重現帶回 RCN **0.7602**（小腦白質低於 affine、被撐大 1.72 倍）、DWP **0.8104**（val 掃完 60 顆挑第 32 輪；小腦正常），手冊 §31.11；VoxelMorph 對照組改用論文設定的 mix_exp3；10-30：三種去顱骨那份資料 745 位正在虛擬機上跑，輸入 `orig.mgz`；IXI 等 FreeSurfer 跑完再併進 v3；筆電的 FSS_A001 已刪，見待辦 0c；🔴 10-29 meeting 老師紅字 4 頁記在待辦 0c、手冊 §32（p3 p 值定義、p8 只換去頭殼工具各訓練一顆、p15 加參數量、p17 細分標籤看殘留影響哪一區）；RCN、DWP 的原作／重現版／舊設定三方對照記在手冊 §31.10；更正：DWP 原作訓練量其實是 2.5 萬步（每輪 250 步）、平滑實際權重 0.5 × 2 = 1（§31.4、§31.9））
> 10-28 晚：（🔴 **新方法第一步改成「照原作程式重現」，只改逼不得已的**（使用者，手冊 §31）：DWP 原作程式不改、只換資料（`ASD/reproduce/train_dwp.py`，獨立環境 venv_dwp）；
> RCN 從 TF 1.4 逐行翻成 PyTorch（`rcn_torch.py`，`verify_rcn_port.py` 直接執行原作 TF 程式比對，全部相同；RCN 的腦部實驗本來就是 atlas 配準）；TransMorph 兩支改成每輪全部資料洗牌、預設 500 輪（官方）。
> 四顆筆電試跑、評估（`eval_repro.py`）都跑通，**沒有正式訓練**（訓練量不必照原作）；操作單 `ASD/指令_reproduce.md`。之前的 cascade／pyramid 系列、兩顆 TransMorph 註記為舊設定（表上 ⁵）；舊設定跟原作逐項差在哪見手冊 §31.9。兩個 repo 已 push（`228dd12`、TransMorph 專案 `a7f42ca`）。
> 同日稍早：照原作補齊的三顆＋官方 TransMorph-diff 帶回（手冊 §30.6）：mix_cascade_rcn **0.8166**、mix_pyramid_dwp **0.8162**（單獨的都比舊版 +0.001）、
> 但合併 mix_cascade_pyramid_rcn_dwp **0.8149**（舊版 0.8192，只有 3/51 位較高；低於單獨兩顆，差在第 1 級）；TransMorph-diff **0.7143**（官方 MSE 碰上 MNI152 atlas 亮度跟受試者不同，小腦低於 affine）。
> 10/28 簡報換成新三顆、多兩頁，共 24 頁；標題結論改成依數字判斷。TransMorph-diff 加進所有比較圖；🔴 使用者決定 Dice／HD95 只用論文 30 個結構（不放「未參與訓練之結構」），
> 多項指標頁加半監督兩列（標 *）；全份減字（每頁 ≤ 3 條、每條一行、註腳一行，細節放講稿備忘；「每頁 ≤ 3 條」11-22 使用者取消）。
> 同晚再改成 26 頁：⑥ 前加 RCN、DWP 兩篇原作之原理（原文圖＋編號公式，`make_principle.py`）、p11／p21 加半監督、依原作補齊細節移到最後（手冊 §30.6）。
> 公式核對（p11、p12）：跟 arch.py／train_arch.py 一致；標明 exp（SVF）、局部 NCC、λ = 1 是我們的設定（RCN 原文：位移場＋全域相關係數；DWP 原文：位移場、λ = 0.5、另有 Dice loss γ = 0.5）；更正：DWP 子層 loss 論文 Implementation Details 有寫，只有 detach 是程式才有。p14 加半監督（上排同軸、下排另計）。報告沒有雙螢幕 → `make_script.py` 出 `講稿_10-28.pdf`（縮圖＋講稿＋備忘，A4，Edge 列印要從 PowerShell 跑）。
> 10-23：AI 帶回 TransMorph（mixv2，46.8 M 參數）test **0.8139**：比對齊的 mix_exp3 高 0.008，但低於 cascade／pyramid／cascade_pyramid（只有 3/51 位贏 cascade_pyramid），手冊 §30.3。
> 10/14 紅字 p12 做完：tigerbx 的殘留約 FreeSurfer 的 43%，兩套的配準都沒有因殘留變差（§30.1）。挑 epoch 照舊用 val Dice（VoxelMorph 論文、TransMorph 官方程式同做法，§30.2）；
> `test_dice.py` 掃曲線多一欄 val 的 `ncc_loss`。10/28 簡報不放 ΔDice、一律直接比 Dice，16 頁＋論文常見視覺化試作 4 頁（§30.4）；10-27 加第三套工具 SynthStrip＋SynthSeg：殘留五個位置那三頁多一列、標籤 2 頁接在後面，共 22 頁，不算 Dice（§30.5））
> 10-21：（🔴 照原作程式補細節、重跑三顆：cascade 照 RCN（輸出 ×1/n、邊界取邊界值）、pyramid 照 **DWP**（Jian et al.；我們的 pyramid 結構上是 DWP，不是 Dual-PRNet）——合成時 δ detach、粗的層也算相似度；新實驗名 mix_pyramid_dwp／mix_cascade_rcn／mix_cascade_pyramid_rcn_dwp，操作單 `ASD/指令_mix_rcn_dwp.md`，手冊 §29。10-18～21：mix_cascade_pyramid **0.8192**、mix_pyramid_500 0.8185（約 300 輪後持平）、ANTs SyN 0.8043 ≈ mix_exp3（跟論文關係一致）；由粗到細的腦外 folding 是合成時 grid_sample 補 0 造成、全在影像最外圈（手冊 §28.4））
> 10-15：（AI 帶回 mix_pyramid **0.8149**：跟 mix_cascade 打平、參數少 1/3，但 folding 大多在腦外背景（手冊 §28.1）；mix_cascade_pyramid 在 AI 上跑。10/14 meeting 老師紅字（p12、p16、p18，手冊 §28.2）：殘留改用體積（seg 補成「球」、球外非零都算），**配準後的 Dice 跟殘留體積無關，五個模型都一樣**（手冊 §28.3）；下次簡報 `ASD/slides_src/2026-10-28_redpen/` 3 頁）
> 10-11：AI 帶回 mix_cascade 與 mix_exp8／9：🔴 mix_cascade **0.8156**（+0.0105，51/51；沒訓練過的結構、影像 NCC 也都變好）；半監督 mix_exp8／9 Dice 0.900／0.929，但**標籤項＝評估的 30 個結構**，γ = 5 時沒訓練過的結構反而低於 affine（手冊 §27）；10/14 簡報 49 頁（10-12 加參考文獻頁、與原論文實作之比較 2 頁、Step 2 decoder 方塊特寫 1 頁）。
> 10-07：🔴 折疊率跟論文比較改用 folding voxel 數（論文百分比的分母是固定 5.2 M voxel，跟我們不同）；新增 HD95、SDlogJ（`test_dice.py --surface`，手冊 §26）；
> 10/14 簡報 37 頁：全份正式學術用語、補充評估指標兩頁（結果頁為四格圖）、⑥ 架構修改改成架構圖＋編號公式（`make_arch.py`），Step 2 前加一頁跟 U-Net 的對照圖。
> 10-06：改架構第 0 步＋第 1、2 步程式（待辦 5）；10/14 簡報先前 29 頁：⑤ 補每個結構、越難的人、訓練 loss、整片腦大圖＋放大對照；③④ 改標 Dice「起點 → 配準後」、殘留量用 mm、「頭頂殘留厚度怎麼量」四頁附公式；
> 頭頂範圍 25 mm 試過 10～60 mm 結論不變；新增文獻筆記 `文獻/`（LUMIR 排行、SITReg、VFA）。
> 10-05：mix_wide_vel 加寬改速度場 0.8111，跟加寬位移場打平、幾乎不擠爆；老師紅字五件都做完。
> 10-04：mix_exp6／7 速度場平滑權重 2 → 1 +0.0025、再降到 0.5 沒再變好。
> 09-30：mix_exp5 功勞全在解析度；`train_avg` 更正。09-28：mix_wide 完成、去顱骨殘留分析、`--int-downsize` 的真正作用）

---

## 📌 文件定位：本文是唯一事實來源

專案有四份說明文件，另有一份文獻筆記。**歷史文件的新舊順序跟直覺相反**：

| 文件 | 涵蓋範圍 | 內容停在 | 狀態 |
|------|---------|---------|------|
| **`CLAUDE.md`（本文）** | 專案總覽、IXI 主線 | 2026/08，v3 / exp8 | ✅ **唯一事實來源** |
| **`ASD/ASD相關手冊.md`** | **ASD 資料集（老師提供）那條線** | 2026/09，mix / tiger exp2–exp3 | ✅ **ASD 相關一律看這份** |
| `IXI/ixi相關手冊.md` | IXI 操作細節 | 2026/04，v2 / resample 時期 | 🟡 已加更正框，仍需小心 |
| `VoxelMorph_PyTorch_實作指南.md` | VoxelMorph 原理 / OASIS 時期 | 2026/03 | 🔴 最舊，多處失效 |
| `文獻/對位模型文獻筆記.md` | 別人的新模型：LUMIR 比賽排行、熱門程度、模型方塊、SITReg、VFA | 2026-10-06 | ✅ 文獻整理（數字不能跟我們的直接比）|

**該讀哪一份**：
- 要動 **ASD / FreeSurfer 標籤 / Dice** → `ASD/ASD相關手冊.md`
- 要動 **IXI 訓練或調參** → 本文（操作細節可搭 `IXI/ixi相關手冊.md`，但以本文為準）
- 想看 **VoxelMorph 原理** → `VoxelMorph_PyTorch_實作指南.md` §1、§8（其餘章節已失效）
- 想看 **別人的新模型、比賽排行**（SITReg、VFA、TransMorph、uniGradICON…）→ `文獻/對位模型文獻筆記.md`

⚠️ **本文舊版曾寫「先讀 `ixi相關手冊.md`（操作細節最完整）」——那句話是錯的**，
會把人帶去讀一份停在 v2 的文件。已刪除。兩份舊文件的具體問題見文末「舊文件的已知錯誤」。

---

## 專案概要

**任務**：用 VoxelMorph（PyTorch 版）在 **IXI** 腦部 T1 MRI 上做 **scan-to-atlas** 非剛性配準，
atlas 為 **MNI152 ICBM 2009c Asymmetric**（自製，非官方 OASIS atlas）。

**當前狀態**：IXI 線完成 8 組實驗（exp1–exp8），前處理／訓練／評估／視覺化都已跑通。
ASD（老師提供）那條線已擴充成**四包 FreeSurfer 資料（ASD 164 + DGM 54 + VNT 68 + 外部 234 = 520）**，
並加了一組 **tigerbx 標籤**的對照（同一批人、同一個切分）。
現行資料是 `data/mixed_preprocessed_v2`（train 418 / val 51 / test 51）與 `data/tigerbx_preprocessed_v2`：

| 實驗 | 資料 | 基準線 | Dice | 模型貢獻 | 折疊率（分母：atlas 非背景）| folding voxels／位 | HD95（mm）| SDlogJ |
|---|---|---|---|---|---|---|---|---|
| asd_exp1（舊，167 顆清單）| ASD train 149 / test 17 | 0.6760 | 0.7811 | +0.105 | 0.000%¹ | — | — | — |
| **mix_exp1** | 三包 train 258 / test 28，FreeSurfer 標籤 | 0.6753 | **0.7874** | +0.112 | 0.000%¹ | — | — | — |
| **tiger_exp1** | 同一批 286 位，tigerbx 標籤 | 0.7376 | **0.8594** | +0.122 | 0.000%¹ | — | — | — |
| **mix_exp2** | 四包 **train 418 / val 51 / test 51**（80/10/10 重切，test 與 mix_exp1 不同），val 挑 epoch 240 | 0.6882 | **0.7972** | +0.109 | 0% | 0 | 2.44 | 0.351 |
| **mix_exp3** | 同 mix_exp2，**位移場版**（int_steps 0 / int_downsize 1 = 論文 Table I 版本）| 0.6882 | **0.8062** | +0.118 | **0.849%** | **16,420** | 2.45 | 1.983 |
| **mix_exp4** | 位移場 + `--lambda 2.0`（平滑權重補回 2，用來把版本與參數分開）| 0.6882 | **0.8005** | +0.112 | 0.227% | 4,358 | 2.46 | 1.095 |
| **mix_exp5** | 同 mix_exp2，速度場但**全尺寸**積分（int_steps 7 / int_downsize 1 / λ 2.0），val 挑 epoch 150 | 0.6882 | **0.8026** | +0.114 | 0% | 0 | 2.43 | 0.421 |
| **mix_exp6** | 同 mix_exp5，平滑權重降到 **1**（λ 1.0），val 挑 epoch 190 | 0.6882 | **0.8051** | +0.117 | 0.00001% | 0.1 | 2.39 | 0.492 |
| **mix_exp7** | 同 mix_exp5，平滑權重 **0.5**（λ 0.5），val 挑 epoch 250（最後一輪，還在慢慢爬）| 0.6882 | **0.8047** | +0.117 | 0.0005% | 9.7 | 2.42 | 0.576 |
| **mix_wide** | 同 mix_exp3，**U-Net 每層通道數 ×2**（參數 4 倍），val 挑 epoch 225 | 0.6882 | **0.8114** | +0.123 | **0.814%** | **15,422** | 2.40 | 1.944 |
| **mix_wide_vel** | 同 mix_wide，換成**速度場**（= mix_exp6 加寬 2 倍），val 挑 epoch 240 | 0.6882 | **0.8111** | +0.123 | < 0.0001% | 0.1 | **2.36** | 0.495 |
| **mix_cascade**⁵ | 同 mix_exp6，**串兩顆**（cascade，照 RCN：各自的權重、一起訓練），val 挑 epoch 170 | 0.6882 | **0.8156** | +0.127 | 0.0013% | 23 | **2.33** | 0.564 |
| **mix_pyramid**⁵ | 同 mix_exp6，**由粗到細**（coarse-to-fine；結構上是 Jian et al. 的 DWP，見手冊 §29；參數 0.41 M），val 挑 epoch 245 | 0.6882 | **0.8149** | +0.127 | 0.0002% | 4⁴ | **2.33** | 0.535 |
| **mix_cascade_pyramid**⁵ | 串兩顆＋每顆由粗到細（2 × 2 最後一格；參數 0.82 M），val 挑 epoch 140 | 0.6882 | **0.8192** | +0.131 | 0.0036% | 67⁴ | **2.31** | 0.614 |
| **mix_pyramid_500**⁵ | mix_pyramid 從第 250 輪接著練到 500 輪，val 挑 epoch 335 | 0.6882 | **0.8185** | +0.130 | 0.0003% | 5⁴ | **2.31** | 0.547 |
| ANTs SyN（傳統方法）| 論文 §V-A-3 參數，`ASD/ants_syn_baseline.py`；每位 37 分鐘（CPU）| 0.6882 | **0.8043** | +0.116 | 0% | 0 | — | — |
| TransMorph（另一專案 mixv2）⁵ | 設定同 mix_exp3（位移場、λ 1、250 輪），只換成 TransMorph 基本版（46.8 M 參數，155 倍），val 挑 epoch 205 | 0.6882 | **0.8139** | +0.126 | 0.841% | 15,704 | 2.38 | 1.975 |
| **mix_cascade_rcn**⁵ | 同 mix_cascade，照 RCN 原作補細節（`--rcn`：每顆輸出 ×1/n、串接取邊界值），val 挑 epoch 195 | 0.6882 | **0.8166** | +0.128 | 0.0012% | 22 | **2.33** | 0.559 |
| **mix_pyramid_dwp**⁵ | 同 mix_pyramid，照 DWP 原作補細節（`--dwp`：合成時 δ detach、粗的三層也算 loss），val 挑 epoch 205 | 0.6882 | **0.8162** | +0.128 | 0.0006% | 10⁴ | **2.34** | 0.555 |
| **mix_cascade_pyramid_rcn_dwp**⁵ | 同 mix_cascade_pyramid，`--rcn --dwp` 都開，val 挑 epoch 155（之後 val 略降）| 0.6882 | **0.8149** | +0.127 | 0.0038% | 71⁴ | 2.40 | 0.642 |
| **mix_cascade_pyramid_rep2** | 同 mix_cascade_pyramid（都不開），只換隨機起點（消融第 1 顆，11-07），val 挑 epoch 250 | 0.6882 | **0.8198** | +0.132 | 0.0048% | 90⁴ | **2.29** | 0.622 |
| **mix_cascade_pyramid_rcn** | 同上，只開 `--rcn`（消融第 2 顆，11-11），val 挑 epoch 200 | 0.6882 | **0.8200** | +0.132 | 0.0037% | 69⁴ | **2.29** | 0.619 |
| **mix_cascade_pyramid_dwp** | 同上，只開 `--dwp`（消融第 3 顆，11-13），val 挑 epoch 215 | 0.6882 | **0.8161** | +0.128 | 0.0044% | 82⁴ | 2.38 | 0.654 |
| **mix_cascade_pyramid_dwp_ms1** | 同上，`--dwp` 但 ④ 粗層 loss 改加在**第 1 級**（`--dwp-ms-stage first`，消融第 4 顆，11-17），val 挑 epoch 195 | 0.6882 | **0.8196** | +0.131 | 0.0040% | 75⁴ | 2.34 | 0.635 |
| **mix_cascade_pyramid_rcn_dwp_ms1** | 同上再加開 `--rcn`＝照兩篇原作的完整合併（消融第 5 顆，11-29），val 挑 epoch 205 | 0.6882 | **0.8188** | +0.131 | 0.0043% | 81⁴ | 2.33 | 0.632 |
| TransMorph-diff（另一專案 mixv2）⁵ | 官方 TransMorphDiff 照官方訓練方式（機率式 SVF、MSE＋KL、Adamax、lr 遞減、三向翻轉），只把訓練量改成 2.5 萬步，val 挑 epoch 75 | 0.6882 | **0.7143** | +0.026 | 0.916% | 17,101 | 3.83 | 2.342 |
| **orig_rcn_vtn3**（照原作重現）| RCN：affine＋VTN × 3、全域相關係數、batch 4、2.5 萬步（原作 10 萬步），val 挑第 23,000 步 | 0.6882 | **0.7602** | +0.072 | 0.0012% | 22 | 3.12 | 0.500 |
| **orig_dwp**（照原作重現）| DWP 期刊版：局部 NCC、60 輪 = 25,080 步，val 掃完 60 顆挑第 32 輪（第 51 輪 0.8092）| 0.6882 | **0.8104** | +0.122 | 0.31% | 5,810 | 2.33 | 1.262 |
| **rcn_vtn3_ncc**（第二步：RCN 只換成局部 NCC）| 同 orig_rcn_vtn3，相似度改局部 NCC（窗格 9），其餘不動；訓練不穩（每數千步崩一次），val 挑第 12,000 步 | 0.6882 | **0.7894** | +0.101 | < 0.001% | 10 | 2.50 | 0.508 |
| **orig_rcn_vtn3_subj**（照原作重現，atlas 換真人）⁶ | 同 orig_rcn_vtn3，只把 atlas 換成 val 的 sub-0036（原作也是用一位真人當 atlas），val 50 位挑第 23,000 步 | 0.6499⁶ | **0.7976**⁶ | +0.148 | < 0.0001% | 0.08 | 2.21⁶ | 0.414 |
| **mix_exp8** | 同 mix_exp6，**訓練時也用標籤**（γ 0.5），val 挑 epoch 250（還在上升）| 0.6882 | **0.8995**³ | +0.211 | 0.0018% | 34 | 1.54³ | 0.607 |
| **mix_exp9** | 同上，γ 5，val 挑 epoch 245（還在上升）| 0.6882 | **0.9290**³ | +0.241 | 0.077% | 1,481 | 1.44³ | 1.181 |
| **tiger_exp2** | 同一個 520 切分，tigerbx 標籤，速度場版，val 挑 epoch 250 | 0.7453 | **0.8621** | +0.117 | 0%² | 0 | 1.69² | 0.317² |
| **tiger_exp3** | 同上，位移場版，val 挑 epoch 210 | 0.7453 | **0.8714** | +0.126 | **0.980%**² | **18,694** | 1.73² | 2.111² |

🔴 **折疊率跟論文比較一律用 folding voxel 數（2026-10-07 使用者決定）**：論文 Table I 的百分比分母是固定的 **5.2 M voxel**（標題原文 "for our volumes with 5.2 million voxels within the brain"；5.2 公升遠大於真實腦體積，他們的「腦內」包含大量腦外區域）。
我們 atlas 非背景只有 1.87 M、整個影像 8.26 M，**百分比不能直接跟論文的 0.366% 比**；voxel 數（都是 1 mm³）可以直接比：論文 VoxelMorph (CC) **19,077**、VoxelMorph (MSE) 9,606、ANTs SyN 9,662、NiftyReg 41,251。
→ 位移場 λ = 1：mix_exp3 16,420、mix_wide 15,422、tiger_exp3 18,694，**跟論文 VoxelMorph (CC) 相當**；λ = 2 的 mix_exp4 4,358；速度場近 0。
表上的百分比分母改成 atlas 非背景 voxel（`test_dice.py` 的 `jneg_fg_pct`），只拿來比我們自己的模型；舊欄位 `jneg_pct`（分母：整個影像）保留。
HD95、SDlogJ（2026-10-07 加）：`test_dice.py --surface` → `surface_<epoch>.csv`，定義與結果見手冊 §26。
³ **標籤項用的就是評估的 30 個結構，Dice、HD95 不能跟非監督的模型直接比**；沒參與訓練的結構（Accumbens、Inf-Lat-Vent、胼胝體）Dice：mix_exp6 0.653 → mix_exp8 0.665、mix_exp9 **0.442**（affine 0.475），見下面第 8 點與手冊 §27。
⁴ 由粗到細系列腦內只有個位數到幾十個，但**腦外背景每位約 1 萬（pyramid）～5 萬（cascade_pyramid）個**，全在影像最外圈 0～4 格：合成形變時 grid_sample 補 0 造成，推論改 `padding_mode='border'` 就消失、Dice 不變（手冊 §28.4）。用整張影像的 `jneg_pct` 會很難看，一律報腦內。
⁵ **舊設定**（10-28 使用者：「之前跑過的實驗就註記是用舊設定完成的」）：cascade／pyramid 系列是照原作的**機制**自己實作，底層網路與訓練設定對齊 mix_exp6（SVF、局部 NCC、λ 1、lr 固定、25,000 步）；TransMorph 兩顆的訓練量是 25,000 步，tm_mixv2 另外對齊 mix_exp3（lr 固定、不翻轉）。使用者決定新方法**第一步先照原作程式重現**，只改逼不得已的（資料、atlas、影像大小、評估、環境），見手冊 §31（舊設定 vs 原作逐項對照 §31.9；RCN、DWP 加上重現版的三方對照 §31.10）。
⁶ **標準答案是 sub-0036 的標籤**（其他列都是 MNI152 atlas 的標籤）：基準線、Dice、HD95 只能跟自己的 affine 比，不能跟表上其他列比高低（手冊 §31.11）。
¹ 舊定義、未重算（SVF 版近 0，兩種定義都約 0）。² tigerbx 是在筆電上 09-19 更新後的資料算的（29 顆改成不轉正，test 有 2 位；模型當初是在 AI 上舊版評估的，見手冊 §20.9）。

個案見 `D:\MyHome\MRI\FreeSurfer\docs\個案筆記.md`。細節見 `ASD/ASD相關手冊.md` §15（資料把關）、§16（混合訓練）、§17（tigerbx）、§18（跟論文比）、
**§20（第四包資料、三段切分、mix/tiger exp2 與 exp3 的結果，2026-09-16～19）**、
**§21（去顱骨乾不乾淨對配準的影響，2026-09-22）**、
**§22（有沒有 overfit、訓練夠不夠久，2026-09-23）**、
**§23（U-Net 加寬 mix_wide：架構、顯存實測、`--int-downsize` 的真正作用、結果，2026-09-26～28）**。

🔴 **判斷「是不是同一個人」禁止用影像相似度**（使用者 2026-09-16 規定，見手冊 §15.2）。
允許的只有：① 逐張影像內容完全相同 ② DICOM 檔頭欄位（出生日期／性別／年齡／體重／掃描日期）。
標籤 Dice、影像相關係數這類「兩顆腦有多像」的方法一律禁止，相關腳本已刪除，不要重建。
mixed_v2 起切分不做歸戶，每個掃描各自算一位受試者。

🔴 **八件會影響「怎麼解讀結果」的事**（1–5 出自 §20，6 出自 §21，7 出自 §23，8 出自 §27）：
1. **mix_exp1 / tiger_exp1 的最佳 epoch 是在 test 上挑的**（偏樂觀約 0.004 以內，實測見 §20.1）。
   從 mixed_v2 起改成 train / val / test 三段，val 挑 epoch、test 只跑一次。
2. **這台筆電（RTX 4060 Laptop 8 GB）訓練不動這個設定**（25 秒/步，溢位到系統記憶體）。
   要在機器「AI」上跑（§20.4）：**NVIDIA TITAN RTX 24 GB**（2026-09-30 用 `nvidia-smi` 查的），路徑 `D:\chengyun\TRY_voxelmorph`，用 cmd。
3. **mixed_v2 的 test 換人了**（80/10/10 重切），mix_exp2 不能再跟 mix_exp1 的 0.7874 直接比。
4. **tigerbx 的 Dice 高 0.065，但起點也高 0.057**：扣掉起點後模型貢獻只差 +0.008（§20.8）。
   報告時要講「tigerbx 標籤本身比較好對」，不是配準比較準。
   交叉評估（§20.10）再佐證一次：**換去顱骨工具只掉 0.002～0.008**，比標籤差異小一個數量級。
5. ✅ **版本、解析度、參數三件事都拆開了**（mix_exp4 + mix_exp5，§20.5）：exp3 比 exp2 高的 0.009 ＝
   **解析度 +0.0054**（速度場改在全尺寸積分，49/51 變好）＋ **換成位移場 −0.0021**（只有 9/51 較高）
   ＋ **平滑懲罰砍半 +0.0057**（實際權重 = λ × int_downsize）。
   👉 **位移場本身沒有比較好**：同樣全尺寸、平滑權重 2，速度場 0.8026 > 位移場 0.8005，而且折疊 0%。
   以前說的「換成論文的版本 +0.0033」是解析度和版本綁在一起的淨值（09-29 發現綁在一起、09-30 用 mix_exp5 拆開）。
   折疊率（分母：atlas 非背景）：速度場 0%（半解析度、全尺寸都是）→（換成位移場）0.227% →（再砍半懲罰）0.849%；folding voxel 數 0 → 4,358 → 16,420（論文 VoxelMorph (CC) 19,077）。
   **擠爆主要是參數造成的，版本有一點，解析度沒有。**
   ✅ **速度場調平滑權重**（mix_exp6、7，10-04，§20.5）：2 → 1 **+0.0025**（45/51），1 → 0.5 **沒再變好**（−0.0003，p = 0.18）；
   擠爆始終接近 0（權重 0.5 每人平均約 10 個點，位移場約 16,000 個）。速度場最好的權重 1（0.8051）比位移場權重 1（0.8062）少 0.0011。
   權重 0.5 時皮質、白質繼續變好（皮質 0.784，比位移場的 0.771 還高），但脈絡叢、腦脊髓液變差，30 個結構平均打平。
6. **去顱骨殘留對 Dice 幾乎沒影響**（§21）：顱底 0.0004、上緣 0.011（方向符合預期：留越厚模型拉得越少）。
   🔴 但**配準後的絕對 Dice 反而是「沒去乾淨」那組較高**（0.8119 vs 0.8024），那是起點就高帶來的。
   **看模型貢獻欄，不要看絕對值。** 要標 Dice 數值給老師看，一律寫「起點 → 配準後」（手冊 §24.2，10-05 定案）。
7. **U-Net 容量是瓶頸之一**（mix_wide，§23.6）：加寬 2 倍 +0.0053（50/51 位變好），跟平滑權重的 +0.0057 差不多大，
   折疊率沒變高。**越難的人幫越多**：起點最差 10 位 +0.0114、最好 10 位 +0.0024。
   ⚠️ 分組要用「起點 Dice」，用其中一顆模型自己的分數分組會有回歸平均的假象。
   ✅ **加寬改成速度場**（mix_wide_vel，10-05，§23.9）：速度場加寬也 +0.0060（50/51）。加寬之後速度場 vs 位移場 **−0.0004，看不出差別**
   （p = 0.17；預設寬度時是顯著的 −0.0011），擠爆從每人約 15,000 點變成 51 位只有 2 位有、最多 2 點。
   👉 **目前分數最高（跟 mix_wide 打平）又不擠爆的就是這顆。**
   ✅ **10-11 mix_cascade（串兩顆）更好**：0.8156，比 mix_wide_vel 高 0.0045（49/51）、比 Step 0（mix_exp6 連跑兩次）高 0.0020（41/51）；沒訓練過的結構 +0.026、影像 NCC +0.025（都是 51/51，相對 mix_exp6）；代價 SDlogJ 0.49 → 0.56、folding 每位 23 個（手冊 §27.1）。
   ✅ **10-13 mix_pyramid（由粗到細）跟 mix_cascade 打平**：0.8149（−0.0007，p = 0.03，實際上打平），比 mix_exp6 +0.0099（51/51）、比 mix_wide_vel +0.0038（50/51）；沒訓練過的結構 0.680、影像 NCC 0.259 都跟 cascade 一樣或略高，參數只有 cascade 的 2/3、SDlogJ 0.53（手冊 §28.1）。👉 **改架構比單純加寬有效。**
   ✅ **10-23 TransMorph**（另一專案，設定同 mix_exp3、參數 155 倍）0.8139：比 mix_exp3 +0.0077（48/51），但低於 cascade −0.0017、pyramid −0.0011、cascade_pyramid −0.0053（只有 3/51 位較高）（手冊 §30.3）。
   👉 **換成更大的方塊（Transformer）不如對位專用的設計**；⚠️ 架構那幾顆是 10-06 的自己實作（§29），照原作補齊的三顆回來要再比一次。
   ✅ **10-28 照原作補齊的三顆帶回**（手冊 §30.6）：cascade_rcn 0.8166、pyramid_dwp 0.8162（各比舊版 +0.001，34／35 位較高；兩者 p = 0.16 打平），
   但**合併的 cascade_pyramid_rcn_dwp 掉到 0.8149**（舊版 0.8192，3/51 位較高），比單獨兩顆都低（15/51）、HD95 2.40 跟 mix_exp6 打平（小腦白質變差）。
   拆兩級（`make_stage_diag.py`）：差在第 1 級（Dice 0.796 → 0.791），第 1 級位移變多、第 2 級變少；推測是 DWP 的子層 loss 只加在第 2 級。沒做消融（只開 --rcn／只開 --dwp）確認。
   ✅ **11-07～11-17 消融做完，推測成立**（手冊 §31.14）：只開 `--dwp` 就掉（0.8161），把 ④ 粗層 loss 改加在第 1 級（`mix_cascade_pyramid_dwp_ms1`）就回到 **0.8196**（50/51 高於只開 `--dwp`，跟不開打平）→ 合併版變低是 ④ 放錯級；改好之後合併又比單獨兩顆高（cascade_rcn +0.003、41/51；pyramid_dwp +0.003、49/51）。
   11-18 補算 HD95 等指標：第 4 顆的沒參與訓練的結構 0.693，是消融幾顆裡最高的（比不開 +0.005，37/51）；但 HD95 2.34 只修回一半（不開 2.29、只開 `--dwp` 2.38；比不開差，只有 11/51 位較好），SDlogJ 也略高。跟單獨兩顆比 HD95 打平（§31.14.4）。
   ✅ **11-29 第 5 顆（`--rcn --dwp --dwp-ms-stage first`，完整合併）帶回 0.8188**（§31.14.5）：比只開 `--rcn` 低 0.0012（15/51）、HD95 2.33 vs 2.29（7/51 位較好），沒參與訓練的結構一樣（0.688）。照事先定的挑選規則（Dice 差 < 0.001 算打平 → 比 HD95 等次要指標 → 再打平選最簡單的），**v3 的合併版用只開 `--rcn` 那顆的設定（`mix_cascade_pyramid_rcn`）**。
   ✅ **11-29 合併版 vs 單獨的 cascade、pyramid、原版**（§31.14.6）：合併（只開 `--rcn`）的 Dice、HD95、沒參與訓練的結構、影像 NCC 都比單獨的好（Dice 比 cascade_rcn +0.0034，45/51；比 pyramid_dwp +0.0038，49/51；比 mix_exp6 +0.0149，51/51），也不是參數多的關係（mix_wide_vel 約 1.2 M 參數 0.8111，51/51 較低）；兩種設計的好處約 70% 可相加，起點越差的人幫越多。代價是 SDlogJ 0.49 → 0.62、腦內 folding 每位 0.1 → 70。
   👉 **舊版「合併最好、部分可加成」只在舊實作成立**（11-17：④ 改加在第 1 級後又成立）；TransMorph vs 新三顆：低於 cascade、pyramid（13/51），跟合併打平（p = 0.12）。
   🔴 **TransMorph-diff（官方訓練方式）0.7143**，51/51 低於 tm_mixv2、小腦低於 affine（白質 0.717 → 0.500）：官方相似度是 MSE，MNI152 atlas 的小腦比受試者亮（0.87 vs 0.73）。TransMorph 論文 §5.2 在 IXI 也看到同樣的事（TransMorph-diff 0.594 vs TransMorph 0.754，用 MSE 的方法都偏低，作者歸因於 atlas 與受試者腦溝的亮度差異）；以前寫的「官方 atlas 是同批受試者平均、沒這問題」沒有根據，10-28 更正。
   官方積分前沒有除以 2^7（`TransMorph_diff.py:470`），腦內 folding 每位 17,101。要公平比 SVF 版 TransMorph 得改成 NCC＋除以 2^7。
8. 🔴 **半監督（mix_exp8／9）的 Dice 不能直接跟其他模型比**（§27.2）：標籤項（`train_semisup.py`）用的就是 Dice 評估的同一組 30 個結構，等於「訓練目標＝評估指標」。要另外看**沒參與訓練的結構**（`ASD/check_semisup.py`：Accumbens 26/58、Inf-Lat-Vent 5/44、胼胝體 251～255）與**搬過去的影像跟 atlas 的局部 NCC**。γ 0.5：沒訓練過的結構 +0.012（p = 0.002）、NCC 略降；γ 5：沒訓練過的結構 **−0.212，44/51 位低於 affine**，搬過去的影像深部結構變成均勻色塊（標籤內部被放大、邊界被擠成細帶），SDlogJ 1.18、folding 每位 1,481 個。跟論文 §V-G（Fig. 9、10、Table IV）一致；論文建議的 γ = 0.01 對應我們的 0.5（γ／λ 比例相同）。
作者的預訓練模型（`models/vxm_dense_brain_T1_3D_mse.h5`，不是 Table I 那顆）已搬進 PyTorch，
在 4 位 OASIS 上 0.598 → 0.753，見手冊 §19。
⚠️ **折疊率 0% 的那幾顆（asd_exp1、mix_exp1/2、tiger_exp1/2）都是 repo 預設的微分同胚版**
（`int_steps=7`）＋ λ=1.0；mix_exp5（速度場、全尺寸、權重 2）也是 0%。0% 主要來自這個版本，**不代表模型比論文好**
（論文 Table I 是非微分同胚的位移場版，折疊率 0.366%，見手冊 §18）。
🔴 位移場版才是跟論文同一個基準。**跟論文比 folding voxel 數**：mix_exp3 / tiger_exp3 每位 16,420 / 18,694，論文 VoxelMorph (CC) 19,077 → **相當**（2026-10-07 更正：論文百分比的分母是固定 5.2 M voxel，以前拿我們的 0.199%（分母 8.26 M）跟 0.366% 比、以及當天一度改用非背景分母（1.87 M）得到 0.849% 再比，都不對）。

⚠️ **本專案不含 TransMorph**。TransMorph 在 `D:\MyHome\MRI\TransMorph\`，有自己的 `CLAUDE.md`（HW2 時期，混了作業與改過的檔案）。
根目錄的 `TransMorph_Report.docx` 只是報告備份，與本專案程式碼無關。
📌 **2026-10-17 另開乾淨的 TransMorph 專案**：`D:\MyHome\MRI\Transmorph_NewArchitecture\`（使用者 fork 的官方 repo，`github.com/HoChengYun/Transmorph_NewArchitecture`；AI 上在 `D:\chengyun\Transmorph_NewArchitecture`）。
官方程式不改，只加 `mixv2/`：基本版 TransMorph 跑在 mixed_v2 上，資料、訓練量（25,000 步、lr 固定、不翻轉）、評估（算法同 `ASD/test_dice.py`）都跟 mix_exp3 對齊，只差架構；
影像 192×224×192 → Swin 視窗 (6, 7, 6)；參數 4,679 萬（mix_exp3 的 155 倍）。環境是專案裡自己的 `venv/`（筆電 torch 2.10.0+cu130；AI 2.11.0+cu126，AI 驅動最高 CUDA 12.2）。
說明與操作單在該專案的 `mixv2/README_mixv2.md`、`mixv2/指令_AI_訓練.md`；排在 cascade_pyramid 之後，跟 mix_pyramid_500 擇一先跑。
✅ **10-23 帶回**（手冊 §30.3）：val 挑第 205 輪，test **0.8139**、folding 每位 15,704、訓練 17.6 小時。CSV 與 log 複製到 `models\tm_mixv2\` 給簡報程式讀；
該專案 `mixv2/eval_mixv2.py` 加了 `--surface`（HD95、SDlogJ）、`--heldout`（沒參與訓練的結構、影像 NCC），`mixv2/export_vis.py` 給簡報的形變並排圖。
📌 **10-24 下一顆：官方 TransMorph-diff**（微分同胚版；老師比較喜歡 SVF）。使用者選「照官方」：機率式輸出、MSE＋KL、Adamax、lr 遞減、三個方向隨機翻轉都照官方 `IXI/TransMorph/train_TransMorph_diff.py`（Org-Res 設定，全解析度），**只有訓練量改成 2.5 萬步**（同其他模型）。
程式 `mixv2/train_mixv2_diff.py`（新檔）、`verify_diff.py`（筆電全部通過），操作單 `mixv2/指令_AI_訓練_diff.md`，排在 rcn_dwp 三顆之後；細節在該專案 README「TransMorph-diff」一節。
⚠️ 它跟 tm_mixv2 的訓練方式不同，兩顆 TransMorph 的差距不能全算在「位移場 vs 微分同胚」上。
🟡 **tm_mixv2 是舊設定**（使用者 10-24：「不一定要特別和 mix_exp3 一樣」「先不用重練，註記 tm_mixv2 是舊設定就好」）：`train_mixv2.py` 預設改成官方訓練方式（Adam amsgrad、lr 遞減、三向翻轉），舊設定（對齊 mix_exp3）留成 `--legacy`。引用 tm_mixv2 的數字時要寫「訓練方式對齊 mix_exp3」。
🔴 **10-28 兩支都再改成照官方的「每輪 = 全部訓練資料洗牌跑一次」、預設 500 輪**（以前每輪隨機抽 100 位、250 輪；手冊 §31.6）。
舊做法 = `--epochs 250 --steps-per-epoch 100`（tm_diff_mixv2 就是這樣練的）；該專案舊的操作單指令本來就寫了這兩個參數，照抄仍是舊做法。

---

## 執行環境

- **OS**：Windows（原生，非 WSL）
- **虛擬環境**：`vxm_env\`（venv，不進 git）
- **PyTorch**：`2.10.0+cu130`（CUDA 13.0）
- **TensorFlow**：`2.21.0` — 只有 antspynet 去顱骨會用到；**Windows 原生 TF ≥ 2.11 不支援 GPU，去顱骨走 CPU，正常現象**
- **關鍵套件**：`antspyx==0.6.3`、`antspynet==0.3.2`、`neurite==0.2`、`nibabel==5.4.2`、`numpy==2.2.6`
- **GPU 檢查**：`python cuda_cheak.py`
- **另一個環境 venv_dwp**（`D:\MyHome\MRI\orig_repos\venv_dwp`，不進 git）：**只給 DWP 照原作重現用**（原作程式要 monai／mmengine／mmcv／wandb，原作指定的版本 numpy 2.0.1、torch 2.5.1+cu121 跟 vxm_env 不同，裝進來可能動到 VoxelMorph 那邊）；RCN 重現用 vxm_env、TransMorph 用該專案的 venv（手冊 §31.8）

```powershell
cd C:\Users\h4524\claude_cheng
.\vxm_env\Scripts\activate
```

⚠️ `requirements.txt` 裡**沒有 torch**（CUDA wheel 另外裝的，版本號帶 `+cu130`，PyPI 上找不到）。
2026-09-18 重新產生，改成 **UTF-8**，開頭註解寫了 torch 的安裝指令。重建環境：

```powershell
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

---

## 目錄結構

```
C:\Users\h4524\claude_cheng\
├── voxelmorph-code\                    # VoxelMorph 官方 repo（含本地修改）
│   ├── voxelmorph\                     # 套件本體（torch\losses.py、torch\networks.py 在這）
│   ├── data\
│   │   ├── atlas.npz                   # OASIS atlas：keys = vol / seg / train_avg（各標籤平均亮度，沒有程式在用）
│   │   ├── labels.npz                  # ⭐ Dice 評估用的 30 個 FreeSurfer 標籤 ID
│   │   ├── generated_uncond_atlas.npz  prob_atlas.npz
│   │   ├── prob_atlas_T1_stats.npz     prob_atlas_mapping.npz
│   │   └── test_scan.npz
│   └── scripts\torch\
│       ├── train.py                    # 主訓練腳本
│       ├── test_oasis.py               # OASIS 用（需要 seg，IXI 跑會報錯）
│       ├── test_ixi.py                 # ⭐ IXI 用：單一模型 NCC / SSIM → CSV
│       ├── batch_test_ixi.py           # ⭐ 掃全部 .pt，畫 epoch 曲線
│       ├── batch_test_oasis.py         register.py
│       └── train\train_NCCPatchSize.py # 可調 --ncc-win 的訓練變體（⚠️ 目前尚未用它跑過任何實驗）
├── ASD\                                # ⭐ FreeSurfer 這條線的程式與筆記（**不放資料**）
│   ├── ASD相關手冊.md                  # ⭐ 這條線的完整操作手冊，先讀這個
│   ├── img\                            # 手冊用的圖 + 產生它們的 make_*.py（skullstrip_*.png 含受試者切片，使用者同意公開；新增前先問）
│   ├── preprocess_fs.py                # FreeSurfer 產物 → npz（含 seg）
│   ├── verify_seg_transform.py         # 驗證 affine 共用 + 最近鄰內插（已實測 6/6 通過）
│   ├── verify_one_subject.py           # 單顆量化驗證（含左右翻轉檢查）
│   ├── verify_conform_roundtrip.py     # 量 conform 來回的位移（0.0032 voxel）
│   ├── make_padded_atlas_input.py      # atlas 補零成 256³，讓 recon-all 零內插
│   ├── make_atlas_seg.py               # atlas aseg 切回訓練空間
│   ├── make_mixed_set.py               # ⭐ 多資料集併成一份（預設實體複製），給混合訓練
│   ├── check_dataset.py                # 搬到別台機器後驗資料（sha256 manifest + 內容檢查）
│   ├── make_val_split.py               # 從 train 切 val（test 不動、可 --undo）
│   ├── make_split.py                   # ⭐ 整批重切 train/val/test（依來源分層）
│   ├── make_split_v3.py                # v3（三種去頭骨，1323 位）前處理之前先切：同 make_split.py 的抽法，讀 subjects.tsv → split.json（給 preprocess_fs.py --split-from），11-17
│   ├── make_atlas_aparc.py             # atlas 的 aparc+aseg（等）→ 訓練空間 IXI\atlas_mni152_09c_v3_seg_<標籤>.npz；不用 mri_convert（兩個格子只差軸對調），併回 3／42 跟現有 v3 seg 逐體素相同才存，11-17
│   ├── author_model.py                 # 作者的 Keras 模型（.h5）搬進 PyTorch（手冊 §19）
│   ├── orient.py                       # 依 atlas 標籤判斷方向，視覺化前轉成 RAS
│   ├── check_skullstrip.py             # ⭐ 去顱骨殘留：頭頂／顱底／後腦杓掃描 + 對照圖 + 算法說明圖（手冊 §21、§24.3）；--labels 3 42 = 對照圖改用老師的算法（只算皮質，§24.2）
│   ├── skullstrip_label_dice.py        # ⭐ 只平均殘留旁邊的結構的 Dice（老師要的做法，手冊 §24.2）
│   ├── skullstrip_local_dice.py        # 只算殘留附近 25mm 框內的體素（第一版、切空間，§24.2 補充）
│   ├── skullstrip_volume.py            # ⭐ 殘留改用體積（10/14 紅字）：seg closing＋補洞成「球」B，B 外非零 voxel 都算；--scan --analyze --r 5、--show（手冊 §28.3）；--data tigerbx 換成 tigerbx 那一套（10-22，§30.1）
│   ├── check_top_residue.py            # 頭頂的「殘留」是貼在皮質外面的東西還是漏標的皮質：放大圖、亮度剖面（手冊 §24.2 最後）
│   ├── check_folding.py                # 擠爆（|J|≤0）的點落在哪：熱圖、按區域、離腦表面多遠、放大一團（手冊 §24.1）
│   ├── check_bg_folding.py             # 由粗到細系列「腦外背景」的 folding：位置、每一層拆解、推論改 padding_mode='border' 驗證（10-18；接位移時 grid_sample 補 0 造成，全在影像最外圈，不影響 Dice）
│   ├── ants_syn_baseline.py            # 傳統方法對照：ANTs SyN（論文 §V-A-3 參數）對 test 51 位，Dice、folding 跟 test_dice.py 同算法；--subjects --save-dir 存視覺化用的結果
│   ├── test_dice.py                    # ⭐ Dice 評估（--test-dir / --exp-name / --atlas-seg）；--surface 另算 HD95、SDlogJ、論文定義折疊率（手冊 §26）；--model-dir 掃曲線多一欄 val 的 ncc_loss（同訓練的影像項，10-22，§30.2）；CPU 可跑但慢 8～24 倍
│   ├── check_semisup.py                # 半監督的檢查：沒參與訓練的結構 Dice、搬過去的影像 NCC（手冊 §27.2）；加寬版加 --gpu -1
│   ├── test_multipass.py               # 改架構第 0 步：不訓練，同一顆模型連跑 2～3 次、位移接起來再算 Dice（待辦 5）
│   ├── arch.py                         # 改架構用的網路：VxmCascade（串 n 顆，RCN；stage='pyramid' = 每一顆都由粗到細）、VxmPyramid（由粗到細）＋ load_model()（評估腳本都改用它讀 .pt，舊模型照舊）
│   ├── train_arch.py                   # 訓練新架構（run_train.py --arch cascade / pyramid 會改跑這支）；--grad-checkpoint 省顯存；--crop / --max-steps 是筆電試跑用
│   ├── verify_cascade.py               # 串接網路的四項驗證（串 1 顆 = VxmDense、串 2 顆 = 第 0 步連跑兩次、存讀一致、舊模型照舊）
│   ├── verify_pyramid.py               # 由粗到細的驗證（一開始幾乎不動、平移測試、存讀一致）＋疊在一起的驗證（第 5～8 項）
│   ├── verify_rcn_dwp.py               # 10-21 照原作補的開關（--rcn、--dwp）：舊模型改前改後逐 voxel 相同、×1/n、detach、border、各層總形變（手冊 §29）
│   ├── visualize_dice.py               # ⭐ 標籤重疊 / 輪廓 / 逐結構長條圖
│   ├── plot_dice_curve.py              # dice_curve.csv -> Dice 曲線 + 折疊率兩格圖
│   ├── plot_loss_curve.py              # 訓練 log -> 每個 epoch 的 loss 曲線（總 / 影像 / 平滑）
│   ├── run_preprocess.py               # 前處理包裝（--src-dir / --out-dir / --n4 / --group-map）
│   ├── run_train.py                    # 訓練包裝（--train-dir / --exp-name / --check-only / --resume / --enc / --dec / --seg-weight）
│   ├── train_semisup.py                # 訓練時也用 FreeSurfer 標籤（論文式 10，γ·L_seg）；run_train.py --seg-weight > 0 會改跑這支（手冊 §20.5）
│   ├── 指令_mix_wide.md                # mix_wide（U-Net 加寬 2 倍）的操作單，Drive 傳輸站\reg\script\mix_wide\ 也有一份（手冊 §23）
│   ├── 指令_mix_exp5.md                # mix_exp5（速度場＋全解析度，拆開「版本」與「解析度」）的操作單，Drive 傳輸站\reg\script\mix_exp5\ 也有一份（手冊 §20.5）
│   ├── 指令_mix_exp6.md                # mix_exp6（速度場＋全解析度＋平滑權重 1）的操作單，Drive 傳輸站\reg\script\mix_exp6\ 也有一份
│   ├── 指令_mix_exp7.md                # mix_exp7（速度場＋全解析度＋平滑權重 0.5），Drive 傳輸站\reg\script\mix_exp7\ 也有一份
│   ├── 指令_mix_wide_vel.md            # mix_wide_vel（加寬 2 倍＋速度場，老師 p25「改看看速度」），Drive 傳輸站\reg\script\mix_wide_vel\ 也有一份
│   ├── 指令_mix_exp8_9.md              # mix_exp8／9（訓練時也用標籤，γ 0.5／5，基礎同 mix_exp6），Drive 傳輸站\reg\script\mix_exp8_9\ 也有一份
│   ├── 指令_mix_cascade.md             # mix_cascade（改架構第 1 步：串兩顆，基礎同 mix_exp6），Drive 傳輸站\reg\script\mix_cascade\ 也有一份
│   ├── 指令_mix_pyramid.md             # mix_pyramid（改架構第 2 步：由粗到細，基礎同 mix_exp6），Drive 傳輸站\reg\script\mix_pyramid\ 也有一份
│   ├── 指令_mix_cascade_pyramid.md     # mix_cascade_pyramid（串兩顆＋由粗到細疊在一起，2 × 2 最後一格），Drive 傳輸站\reg\script\mix_cascade_pyramid\ 也有一份
│   ├── 指令_mix_pyramid_500.md         # mix_pyramid 接著訓練到 500 輪（新實驗名 mix_pyramid_500，免得蓋掉原本的 log；等 cascade_pyramid 跑完）
│   ├── 指令_mix_cascade_pyramid_500.md # mix_cascade_pyramid 從第 250 輪接著訓練到 500 輪（⏸ 10-21 暫停：舊版本程式）
│   ├── 指令_mix_rcn_dwp.md             # 照原作「機制」補細節重跑三顆（舊設定，手冊 §29，10-28 已帶回）
│   ├── 指令_reproduce.md               # ⭐ 照原作程式重現四顆：DWP、RCN（VTN 3 顆）、TransMorph、TransMorph-diff（照原作／縮短兩種訓練量，手冊 §31）
│   ├── 指令_rcn_ncc.md                 # RCN 只換成局部 NCC（第二步第一顆，`models\rcn_vtn3_ncc`，手冊 §31.11）
│   ├── 指令_mix_cascade_pyramid_ablation.md # 合併版為什麼變低（11-05，手冊 §31.14）：第 1 顆舊設定再練一次（rep2）→ 第 2 顆（只開 --rcn）、第 3 顆（只開 --dwp）都已帶回；第 4 顆 mix_cascade_pyramid_dwp_ms1（--dwp --dwp-ms-stage first，④ 改加在第 1 級，11-13；11-17 帶回 0.8196）；第 5 顆 mix_cascade_pyramid_rcn_dwp_ms1（再加 --rcn，11-29 帶回 0.8188）
│   ├── 指令_v3_skullstrip.md           # v3 三種去頭殼各練一顆（老師 10/29 p8）：原版 train.py、mix_exp6 設定（速度場，11-19 從 mix_exp3 改）、500 輪；v3_{freesurfer,synthstrip,tigerbx}_exp6，一次一顆（11-17）；第 7 節合併版 v3_freesurfer_cascade_pyramid_rcn（架構版 --rcn，11-30）；第 8 節 2 × 2 補兩格 v3_freesurfer_pyramid（不開 --dwp）、v3_freesurfer_cascade_rcn（--rcn），12-02
│   ├── 指令_colab.md                   # Colab 訓練＋評估的操作單（12-03 寫給串 3 顆，原名 指令_colab_cascade3.md；12-04 改成第 1 格選 EXP）：現在跑 8-A v3_freesurfer_pyramid（不省顯存，L4），串 3 顆 v3_freesurfer_cascade3_rcn 延期；Colab 六格＋必跑的 5b「守著」格（不然被當閒置收走）、第 4 格全尺寸試跑 20 步算運算單元；訓練用 ≥ 20 GB 的卡，val、test 換 T4（12-03 使用者）
│   ├── colab_train.py                  # 上面那份的一條龍（12-03 原名 colab_cascade3.py，12-04 加 --exp 選實驗、--smoke 試跑）：EXPS 裡有 v3_freesurfer_pyramid（不省顯存）、v3_freesurfer_cascade3_rcn（< 30 GB 自動 --grad-checkpoint）；訓練（Drive 上最新 .pt 接著練；< 20 GB 擋下）→ 在 ≥ 20 GB 的卡上練完就停（val、test 留給 T4，--eval-here 例外）→ val 每 5 輪分兩半掃 → 挑 epoch → test --surface；做完的步驟跳過；只排順序，計算全在 train_arch.py、test_dice.py
│   ├── analyze_combo_ablation.py       # 合併版消融各顆：拆兩級（第 1 級後／兩級後 Dice、各級位移、每一級每一層的總形變）＋訓練過程圖 → models\combo_ablation\（11-13，手冊 §31.14.2；第 4 顆 11-17 已加入，§31.14.4）
│   ├── v3_parcel_residue.py            # v3 三種去頭殼（11-22）：皮質 68 區（aparc+aseg）配準後 Dice＋每一區旁的殘留（定義同 skullstrip_volume.py，每個殘留點歸給最近的有標結構）→ models\skullstrip_check\v3_parcels\<工具>.csv（要模型；30 結構平均已跟 test_dice.py 的 CSV 對過，每位差 ≤ 1.4e-4）；--mask-only：殘留＋被遮罩切掉的有標 voxel（不要模型，tigerbx 也能算）→ <工具>_mask.csv
│   ├── v3_effect_regions.py            # 老師 11/25（口頭）：挑殘留影響明顯的區來分析（12-02）。規則事先定（使用者選）：皮質 68 區，三對方法至少 2 對「殘留差 vs Dice 差」r < 0 且 q < 0.05（每對各自 FDR）→ 程式自己挑（VoxelMorph 11 區）；Spearman、Theil–Sen 斜率 → models\skullstrip_check\v3_effect_regions\（selection.csv、effect_vxm.csv）＋簡報圖；--ants：同樣那幾區改看 ANTs 的 Dice（FreeSurfer 組 12-04 做完再跑）。🔴 12-03 使用者：三對方法兩兩比較在多方法下不好（三對不獨立、「兩對」是自訂）→ 12/9 簡報拿掉這兩頁，挑區改用 v3_surface_slopes.py 的 selection
│   ├── v3_surface_slopes.py            # 老師 11/25（口頭，12-02 轉述）：研究更好的方法改善 11/25 p10、p11（連線圖＋數人數）。事先選的表面 32 區，受試者內迴歸（固定效應）一次用三種工具：Dice = 受試者效應＋工具效應＋β·殘留，β＝殘留每多 1 cm³ 的 Dice 變化，以受試者重抽 2,000 次得 95% CI；32 區合併成一個 β（一個檢定）。另算只扣受試者效應、三對 Theil–Sen 中位數當敏感度分析 → models\skullstrip_check\v3_surface_slopes\slopes.csv、models\deck_charts\1209_surface_slopes.png／.json；使用者說森林圖看不出各方法差異 → 另出 1209_surface_tools_L／R.png（同 p10、p11 版面，每區三種工具各一點＋受試者內 95% CI＋斜率虛線，每格座標範圍不同）；tools_L／R 放進 12/9 簡報第 4、5 頁（使用者 12-02）。🔴 12-03 加挑區（使用者選）：每區嚴格版 β（扣受試者＋工具效應）的重抽 p → 表面 32 區 BH FDR → β < 0 且 q < 0.05 入選 = 18 區（左 10、右 8）；slopes.csv 多 p_fe／q_fe／selected 欄，json 多 fe.p／fe.q／selected 與頂層 selection；入選版圖 1209_surface_tools_L／R_sel.png（每格多一行「嚴格」β）；原本的圖、數值不變（md5／逐鍵核對過）。⚠️ 規則是看過結果後才選的，18 區屬描述性；事先定的是 16 區合併那個檢定。12-04 晚加 ANTs 版（Dice 換成 ANTs SyN，殘留不變；每區算法抽成 region_stats()、pool()）→ slopes_ants.csv、json 的 ants 鍵、1209_surface_tools_L／R_ants.png；ANTs 只扣受試者的合併 β 左 −0.0020、右 −0.0019（VoxelMorph −0.0011）
│   ├── v3_ants_residue.py              # 🔴 12-04 三組都跑完（結果見待辦 0d p7）；region_r 圖改成點旁標編號、區名列在右下角（原本手調位置會疊字），印出的前 12 區清單修正排序（算不出 r 的區排最後；之前右腦的區被漏掉），數字與 JSON 不變。老師 11/25 p7（12-02）：v3 三種去頭殼換成 ANTs SyN 配準，殘留 vs Dice 的分析跟 VoxelMorph 並排（30 結構、皮質 68 區 Spearman、三群區域、BA）→ models\skullstrip_check\v3_ants\；ANTs 還沒做完的那套自動跳過
│   ├── reproduce\                      # ⭐ 照原作程式重現（10-28，手冊 §31）：train_dwp.py（DWP 原作程式只 import、只換資料；要 venv_dwp，requirements_dwp.txt）、
│   │                                   #   rcn_torch.py（RCN 原作 TF → PyTorch 逐行翻，MIT：LICENSE_RCN.txt）、train_rcn.py、verify_rcn_port.py（直接執行原作 TF 程式比對）、
│   │                                   #   eval_repro.py（DWP、RCN 的評估，算法與 CSV 同 test_dice.py）。原作 repo 不放進來：筆電 D:\MyHome\MRI\orig_repos\、AI D:\chengyun\orig_repos\
│   ├── subjects_final.txt              # 🟡 舊的 ASD 清單（08-23 版）；現行清單是 data\ASD_data\fs_stats\subjects.txt（164）
│   ├── atlas_out\                      # atlas 的 FreeSurfer aseg（256³）與驗證圖
│   ├── fs_check\                       # --only 單顆驗證輸出
│   └── slides_src\                     # meeting 簡報原始碼：舊 25 頁 .dc.html；2026-09_mix_tigerbx\ 是 29 頁 pptx 的產生器；
│                                       #   2026-09-20_cross\ 是 09-30 meeting 那份 31 頁（gather.py 出數字、make_*.py 出圖、build.js 組版）；
│                                       #   2026-10-14_redpen\ 是 10/14 回覆老師紅字的 49 頁（同一套做法＋make_method.py 畫公式頁＋make_arch.py 畫架構圖＋make_metrics.py 畫指標定義＋make_semisup.py 畫 cascade／半監督＋講稿.md 寫進每頁備忘稿，-> meeting報告\ASD_老師紅字回覆_20261014.pptx；⚠️ 10-13 起有老師紅字，不能覆蓋）；
│                                       #   2026-10-28_redpen\ 是下次 meeting（日期暫定）回覆 10/14 紅字，16 頁：③ 殘留 8 頁（含 tigerbx 5 頁：對照 1 頁、同一人冠狀／矢狀／橫切各 5 個位置 3 頁、SVF 配準 1 頁）、⑥ 架構 3 頁（含訓練過程）、⑧ ANTs 5 頁（形變並排冠狀、矢狀、水平各一頁，11 個方法＋各結構 Dice 一頁）、第三套 SynthStrip＋SynthSeg（第 5～7 頁第三列＋標籤 2 頁，make_synthseg.py，只有 sub-0043）；最後 4 頁是論文常見視覺化試作（箱形圖、λ 曲線、誤差圖＋網格＋位移場 RGB（10-27 加，VoxelMorph Fig. 6，各方法同一刻度 ±8 mm）、C2F 各層，make_paper_vis.py，SHOW_TRY）；
│                                       #   TransMorph 併入既有的圖；不放 ΔDice（手冊 §30.4）。make_resvol.py、make_arch_res.py、make_ants_vis.py、make_paper_vis.py 出數字與圖，build.js、講稿.md；三個架構修改模型集中在 deck_models.json，換模型照 換模型.md；10-28 換成照原作的三顆、加 p12 依原作補齊細節（make_stage_diag.py）、p15 TransMorph-diff（make_tmdiff.py），共 24 頁（手冊 §30.6）；make_principle.py（p11、p12 原文圖與公式，原文 PDF 在 文獻/reference）；make_script.py（報告用講稿 PDF）
│                                       #   2026-11-25_meeting\ 是 11/25（日期暫定）26 頁（11-23）：Part 1 三種去頭殼方法 11 頁（使用者 11-22 要放最前面；第 3 頁殘留怎麼算的切面示意（make_v3_residue_demo.py → 1125_v3_residue_demo.png／.json）、第 5 頁 DK 34 區編號對照（make_v3_dk_atlas.py；make_v3_parcel_names.py 是只標 15 區的舊版，沒用）、第 8 頁殘留差地圖、第 9 頁 L superior parietal 每人連線圖、第 10～12 頁 🔴 事先依位置選的 32 個表面分區（使用者 11-23：「不希望是為了湊結果」；atlas 外側面看得到的面積左右平均 ≥ 300 voxel＝16 種，沒選到的最大只有約 52，不看 Dice；第一版用腦外 3 mm 殼層 ≥ 1% 選 13 種，pars 三區剛好差一點，使用者要加進來；右上角小腦圖標出選了哪些（1125_v3_surface_sel_L／R）；左右各一頁連線圖 1125_v3_pair_surface_L／R；第 12 頁 1125_v3_dumbbell_tool＝各套平均 Dice＋131 位中各套「殘留最多」「Dice 最高」的人數（紅綠藍三欄，螢光＝最多；tigerbx 只有殘留，Dice 欄等模型），numbers.json 的 surface／surface_tool；殘留較多／較少的啞鈴圖 1125_v3_dumbbell_surface 改當備用）；依相關檢定挑的 12 區小圖與啞鈴圖（pair_grid、dumbbell）改當備用；三分位折線、各工具散佈圖留作備用；make_v3.py 出 1125_v3_*.png／_numbers.json；tigerbx 模型未完成，配準相關留「訓練中」，練完跑 v3_parcel_residue.py --tools tigerbx 再重跑 make_v3.py）→ 架構說明：基本運算（warping、合成）→ RCN → DWP（全貌、一層、損失）→ 合併架構＋2 × 2 結果 → 四項細節 ①～④ 各一頁（每頁附架構圖）→ 消融總表、結論；
│                                       #   架構圖直接用 thesis_fig\arch\out\（DWP 圖用 make_crops.py 切成兩格），方程式 make_eq.py（同字型，編號由 build.js 補），數字 make_numbers.py → 1125_numbers.json；講稿.md 寫進備忘稿；render.ps1 用 PowerPoint 轉圖檢查
│                                       #   2026-12-09_meeting\ 是 12/9 簡報（12-02 開始）：🔴 **12-04 改成 11 頁（以這個為準）**：使用者「β 都先放寬鬆的」、不挑區 → 第 6 頁各腦區 Dice、第 8、9 頁表面分區回到全部 32 區（1209_region_dice.png、1209_surface_tools_L／R.png，每格只有只扣受試者效應的 β），附錄拿掉（build.js 的 SHOW_SELECTION = false；改 true 回到下面的 13 頁版，截圖在 備用_已拿掉之頁
-04拿掉_*）；受試者內斜率那頁放回第 7 頁給老師看 β 的公式（SHOW_STAT_BETA；式編號改成依放了哪幾頁自動排，這頁是 (3)～(5)；make_stats_demo.py 的 1209_stat_beta.png 圖例拿掉「式 6」，其餘 stat 圖 md5 不變）；講稿.md、文獻\統計教學.md（開頭加 12-04 對照、小抄改 11 頁）已改。12-04 晚：第 2 頁受試者內比較的圖在點旁標平均值（兩圖相同；make_stats_demo.py，只有 1209_stat_within.png 改變），條列加「第 8、9 頁十字之直線即 (b) 之誤差線」；第 8、9 頁頁尾改成「十字：直線＝Dice、橫線＝殘留之受試者內 95% CI（第 2 頁式 1、2）」，拿掉「重抽 2,000 次」免得換行。🔴 **12-04 晚改成 16 頁（以這個為準）**：使用者要加 ANTs SyN（11/25 紅字 p7；build.js 的 SHOW_ANTS，改 false 回到 11 頁版，已核對 false 時跟 11 頁版的 deck.pptx 逐頁 XML 相同）。第 3 頁表格 Dice 兩欄寫「VoxelMorph／ANTs」、右圖改 1209_review_dice_box.png（每種方法 affine、VoxelMorph、ANTs 三個箱；新程式 make_review_dice.py → 1209_review_dice.json）；BA 30 結構、BA 分區、各腦區 Dice 各接一頁 ANTs 版（第 5、7、9 頁），表面分區左右之後接 ANTs 左右（第 13、14 頁），β 公式第 10 頁、參數量第 15、16 頁；ANTs 的圖與數字來自 make_ba.py、make_region_dice.py、ASD/v3_surface_slopes.py 新增的 ants 部分（讀 ANTs 資料用 ASD/v3_ba_deep.py 新加的 load_ants()；VoxelMorph 的圖 md5、JSON 舊鍵都沒變）。「≤」「至多」的數字改成無條件進位（build.js 的 up4）。12-04 下午：第 3 頁拿掉「VoxelMorph 僅皮質 68 區可見差異（94/131、103/131 位）」那條（老師不要人數比；皮質 68 區數字仍在表格），標題改成「三種方法之差至多 0.0011」（同條列的無條件進位）。講稿.md（16 段）、統計教學.md（開頭對照、小抄）已改。以下是 12-03 的紀錄：**12-03 改成 13 頁**＝封面、受試者內比較、複習 11/25 p7、BA 圖 2 頁、各腦區 Dice（入選 18 區＋深層灰質，make_region_dice.py → 1209_region_dice_sel.png、summary.surface_sel）、表面分區左右（入選 10／8 區，1209_surface_tools_L／R_sel.png）、參數量 2 頁、**附錄 3 頁**（原本的各腦區 Dice 32 區、表面分區左右 16 區，原圖原樣）；兩兩比較的「殘留影響明顯之 11 區」2 頁拿掉（SHOW_EFFECT = false，截圖在 備用_已拿掉之頁\12-03拿掉_*）；入選規則＝v3_surface_slopes.py 的 selection（嚴格 β < 0、32 區 FDR q < 0.05，看過結果後才選，屬描述性）；講稿.md、統計教學.md（§3.10 挑區規則）已改成 13 頁版。以下是 12-03 之前的 12 頁版紀錄：目前 12 頁＝封面＋統計方法「受試者內比較」1 頁（12-03 放回）＋Part 1 複習 11/25 第 7 頁 1 頁（使用者 12-02：老師可能沒看清楚；數字照 1125_v3_numbers.json，表格多殘留中位數、皮質 68 區兩欄，make_review_p7.py 從 1125_v3_mask_box.png 裁出殘留那格 → 1209_review_res_box.png）、Bland–Altman 圖 2 頁（11/25 紅字 p1、p12；make_ba.py → 1209_ba_dice30.png（30 結構，affine／配準後）、1209_ba_groups.png（表面 32 區、其他皮質 36 區、深層灰質 14 個結構，顏色＝殘留差）、1209_ba.json；統計直接用 v3_ba_deep.py 的函式、跟 11-27 的 v3_ba_numbers.json 逐項核對；老師說不要用人數比 → 圖上不寫「幾位較高」）、各腦區 Dice 1 頁（make_region_dice.py → 1209_region_dice.png／_all68.png／.json）、表面 32 區 2 頁（1209_surface_tools_L／R.png，12-03 放回；標題改成「n 區之斜率顯著為負」）、殘留影響明顯之 11 區 2 頁（`ASD/v3_effect_regions.py` → 1209_effect_forest.png、1209_effect_scatter.png）＋Part 3 參數量 2 頁（make_params.py → 1209_params.json、1209_params_scatter.png）；build.js、講稿.md 同 11-25 寫法；render 用 ..\2026-11-25_meeting\render.ps1。🔴 12-02 晚使用者：統計方法 5 頁（受試者內比較、配對 Wilcoxon／p 值、受試者內斜率＋bootstrap、FDR／挑區、Spearman／Theil–Sen）與表面 32 區 2 頁（1209_surface_tools_L／R.png）「沒把握能講好」→ 拿掉；程式留著，build.js 的 SHOW_STATS、SHOW_SURFACE 改 true 就放回，講稿留在 講稿.md 最後「已拿掉之頁」；🔴 12-03 使用者把受試者內比較（SHOW_STAT_WITHIN）、表面分區 2 頁放回，β 改在表面分區頁的講稿裡解釋（受試者內斜率那頁仍拿掉）；p02 的圖修過（平均點畫在線上、說明移到右邊空白、(b) 縱軸包含全部 131 條線）；那幾頁用的 make_stats_demo.py → 1209_stat_*.png、make_eq.py → 1209_eq_*.png（pdflatex＋thesis_fig\arch\style.tex，式 (1)～(11)，build.js 的 EQNO 檢查編號）也留著；講解筆記 `文獻/統計教學.md`（頁碼已改成 12 頁版）。Part 1 還要加 ANTs（11/25 紅字 p7，12/4 FreeSurfer 組做完）、Part 2（v3 合併版）等結果再加
├── data\                               # ⭐ **所有資料集**（.gitignore 整個擋掉）。🔴 **11-18 起筆電上沒有這個資料夾了：資料全部在 `D:\MyHome\MRI\Cdisk_voxelmorph\`**（使用者不想放 C 槽，新資料也直接放那裡；11-17 先搬 15 個用不到的，11-18 使用者把剩下的也搬過去，v3 三組用指紋檔核對過）。下面樹裡的 `data\X`，在筆電上就是 `D:\MyHome\MRI\Cdisk_voxelmorph\X`；AI 上照舊是 repo 底下的 `data\X`。分析／簡報程式的預設路徑用 `DATA_ROOT`：D 槽那個資料夾存在就用它，不存在（AI）就用 repo 底下的 `data\`
│   ├── ASD_data\  DGM_data\  VNT_data\ # FreeSurfer 產物：fs_for_vxm\{norm,aseg}\ + fs_stats\subjects.txt
│   ├── tigerbx_data\                   # tigerbx 產物，沿用同樣目錄名（norm 其實是 _tbet，見其 README.txt）
│   ├── tigerbx\atlas\                  # tigerbx 對 atlas 的分割（256³）
│   ├── synthseg_preprocessed_v1\       # 上面那一位照 tigerbx 做法前處理（--n4，test\sub-0043.npz），只給簡報殘留圖用
│   ├── synthseg\test\{norm,aseg}\      # 第三套：SynthStrip 去顱骨＋SynthSeg 2.0 分割（10-27，目前只有 sub-0043；原始空間 192×256×256、原始強度、沒前處理；手冊 §30.5）
│   ├── ASD_preprocessed_v1\            # train 148 / test 16
│   ├── DGM_preprocessed_v1\            # train 49 / test 5（54 個掃描 = 52 人）
│   ├── VNT_preprocessed_v1\            # train 61 / test 7
│   ├── fs_subjects_data\               # 第四包（234 顆，2026-09-16；10-30 刪掉 FSS_A001，剩 233）。⚠️ 沒有 demographics.tsv
│   ├── fs_subjects_preprocessed_v1\    # train 234 / test 0（--test-frac 0）
│   ├── MRS_data\                       # 第五包：**70 個掃描＝70 人**，FreeSurfer 產物（256³、1mm、LIA），沒有年齡表。還沒前處理。
│   │                                   #   原本 130 個：同編號帶 -1/-2/-3 假設是同一人，使用者指定**每人只留最後一次掃描**
│   │                                   #   （MRS0261、-2、-3 只留 -3；MDMP001 可以用）。09-30 使用者整包換好、已照
│   │                                   #   data\MRS_建議拿掉_檔名.txt 核對：60 個都拿掉、70 個都在、沒有多的、fs_stats 一致。
│   │                                   #   **還有其他包新資料要來，等全部到齊再一起**併進來重切成 v3（一人一顆，不用另外歸戶）
│   ├── MRS_preprocessed_v1\            # MRS 70 顆前處理（--test-frac 0，都在 train\ 資料夾）。09-30 只借來做殘留實驗（手冊 §24.2），
│   │                                   #   **沒進過任何訓練**
│   ├── mixed_preprocessed_v1\          # 三包併起來 train 258 / test 28 + mixed_manifest.json
│   ├── mixed_preprocessed_v2\          # ⭐ 四包 train 418 / val 51 / test 51（80/10/10）+ split.json
│   ├── tigerbx_preprocessed_v1\        # tigerbx arm：同一個切分 train 258 / test 28
│   └── tigerbx_preprocessed_v2\        # tigerbx arm 520 顆，沿用 mixed_v2 切分 418/51/51（--n4）
├── IXI\
│   ├── IXI-T1\                         # 原始 IXI T1（581 張 .nii.gz）
│   ├── mni_icbm152_nlin_asym_09c_nifti\ # 下載的 MNI152 2009c
│   ├── make_atlas.py                   # 製作 atlas（→ .npz + .nii.gz）
│   ├── preprocess_ixi.py               # ⭐ 前處理主腳本
│   ├── visualize_preprocess_ixi.py     SeeHeader.m   read_nii_header.py
│   ├── atlas_mni152_09c_v2.{npz,nii.gz}  # resample 版
│   ├── atlas_mni152_09c_v3.{npz,nii.gz}  # crop 版（現行）
│   ├── atlas_mni152_09c_v3_seg.npz         # atlas 的 FreeSurfer 分割（Dice 用）
│   ├── atlas_mni152_09c_v3_seg_tigerbx.npz # atlas 的 tigerbx 分割（tigerbx arm 的 Dice 用）
│   ├── IXI_preprocessed\               # v1（舊，🔴 已不可重現）train 522 / test 59
│   ├── IXI_preprocessed_v2\            # v2       train 522 / test 59
│   ├── IXI_preprocessed_v3\            # v3（現行）train 522 / test 59 + nii\
│   ├── preprocess_vis\                 # --vis 模式輸出
│   ├── verify\                         # 方向 / 前處理驗證腳本 ×3
│   ├── orientation_verify\             NPZtoNII\   orientation_check.png
├── draw-img\
│   ├── visualize_reg_ixi.py            # ⭐ 學術級視覺化 + 存 nii（10-21 起 Jacobian 標題的 folding 只算 atlas 腦內、寫 voxel 數）
│   ├── visualize_reg_oasis.py          plot_epoch_curve.py
├── models\                             # 所有訓練權重（.gitignore，不進 git）
│   ├── exp1\  exp2_IXI\  exp3_IXI\  exp4\ … exp8\
│   ├── tm_mixv2\                           # TransMorph（另一專案）帶回的 CSV、train_log.txt 與筆電補算的 surface／semisup_check（沒有 .pt，.pt 在該專案 runs\tm_mixv2\）
│   ├── asd_exp1\  mix_exp1~9\  mix_wide\  mix_wide_vel\  mix_cascade\  mix_pyramid\  tiger_exp1~3\   # ASD 線（mix_exp2\cross_mix_tiger_exp2_exp3\ 是交叉評估）：最佳 .pt + dice_curve / dice_baseline / dice_<epoch>.csv + vis_*\
│   ├── deck_charts\                        # meeting 簡報用的圖（slides_src\2026-09-20_cross\make_*.py 產生；1014_*.png 是 2026-10-14_redpen\make_charts.py，1014_method_*.png 是同一夾的 make_method.py，1014_arch_{cascade,pyramid}.png 與 1014_arch_*_eq.png 是 make_arch.py；1028_resvol_*.png 是 2026-10-28_redpen\make_resvol.py）
│   ├── skullstrip_check\                   # 去顱骨殘留：520 顆的 CSV + 對照圖（手冊 §21）＋框內 Dice、後腦杓（§24）＋殘留體積 residue_volume_r*（§28.3）；cohorts\ 是各模型對 val、MRS 的 Dice
│   ├── folding_check\                      # 擠爆的點在哪：51 人熱圖、按區域 CSV、放大圖（手冊 §24.1）
│   ├── author_exp1\                        # 作者預訓練模型在 4 位 OASIS 上的視覺化（手冊 §19）
│   ├── atlas_creation_uncond_NCC_1500.h5   # 官方 TF 版預訓練權重
│   └── vxm_dense_brain_T1_3D_mse.h5        # 官方 TF 版預訓練權重
├── share_models\                       # ⭐ 進版控的最佳模型：每顆一個 <實驗>_good\（ASD、mix_exp1～9、mix_wide_vel、mix_cascade、tiger_exp1～3；mix_wide 那份資料夾叫 mix_wide\）
├── log\                                # 訓練 stdout + 當初的指令
├── oasis\                              # OASIS：oasis_npz\（vol + seg35）、prepare_author_check.py（作者模型對照，手冊 §19）
├── meeting報告\                        # 簡報 pptx（.gitignore）
├── 前一AI擔心的\                        # 文件稽核報告（另一個 session 產出）
├── 文獻\                               # 對位模型文獻筆記.md（LUMIR 排行、熱門程度、SITReg、VFA）、cascade與pyramid原理筆記.md（10-21，兩種架構的原理＋我們的數字）＋ img\（make_*.py 畫的教學圖）
├── thesis_fig\arch\                    # ⭐ 論文用架構圖（11-21，LaTeX／TikZ；內文 Times、方程式 newtxmath）：fig_rcn／fig_dwp／fig_combined（①～④ 標出打磨的位置）／fig_detach（③）／fig_ms_place（④ 放哪一級）；11-22 加 fig_compose（合成 ∘）／fig_ms（多尺度損失）／fig_scale（①）／fig_border（②）／fig_combined_plain（不標 ①～④；兩張合併圖的本體在 combined_body.tex）／fig_ch_vxm、fig_ch_dwp（各層通道數：VoxelMorph U-Net vs DWP，方塊寬 ∝ 通道數；PNG 也複製到 文獻\RCN、DWP 與合併架構\img\）.tex → out\*.pdf（向量，論文用）＋ out\*.png（600 dpi，投影片用）；`python thesis_fig\arch\build.py` 全部重編；style.tex 共用樣式（配色、沙漏、立方體、\dwpstage）；make_thumbs.py 產生示意小圖（MNI152 atlas＋人工形變，⚠️ 不是受試者、不是模型輸出）
├── thesis_fig\candidates\              # 論文結果圖候選（12-02）：依章節 ch3_methods／ch4a_arch／ch4b_skullstrip／ch5_discussion，推薦等級與狀態見 README.md；`python thesis_fig\candidates\collect.py` 從 models\ 重新複製＋總覽縮圖。🔴 圖（*.png）在 .gitignore 裡（有些含受試者 MRI 切片），只有 collect.py、README.md 進版控。使用者 12-02：①～④ 消融不在 v3 重做、論文先決定不放；TransMorph、RCN／DWP 重現要不要放論文之後再決定
├── voxelmorph_citations_dev.bib        # 官方 dev 分支的論文清單（作者群的後續論文，文獻筆記 §6）
├── FreeSurfer_到_VoxelMorph_交接.md    # FreeSurfer 端寫的接入說明
├── VoxelMorph_PyTorch_實作指南.md      # 🔴 最舊，見文末
└── IXI\ixi相關手冊.md                  # 🟡 停在 v2，見文末
```

---

## 資料流水線

```
IXI-T1 原始 .nii.gz (581)
  ↓ make_atlas.py：MNI152 2009c → 去顱骨 → clip 1~99% → [0,1] → 調整成 (192,224,192)
  ↓                輸出 atlas .nii.gz（帶 header，給 ANTs）+ .npz（給 train.py）
  ↓ preprocess_ixi.py
  │   ① ants.n4_bias_field_correction()
  │   ② antspynet.brain_extraction()   ← CPU，最慢的一步
  │   ③ ants.registration(type_of_transform='Affine') 對到 atlas
  │   ④ shape 驗證（必須等於 atlas）
  │   ⑤ clip 1~99% percentile → min-max 正規化到 [0,1]
  │   ⑥ np.savez_compressed(vol=img)
  ↓ train/ (522, 90%) + test/ (59, 10%)   seed=42
  ↓ train.py（scan-to-atlas，非監督）
  ↓ batch_test_ixi.py → 挑最佳 epoch
  ↓ visualize_reg_ixi.py → 出圖 + 存 nii
```

**npz 格式**：key 只有 `vol`，shape `(192, 224, 192)`，`float32`，值域 `[0, 1]`。
**目前沒有 `seg`**，所以評估只能用 NCC / SSIM，**報不出 Dice**。

---

## ⚠️ 資料版本：v1 / v2 / v3（最容易搞混的地方）

三個版本的 shape 都是 `(192,224,192)`、key 都只有 `vol`，**從檔案看不出差別**，
差別在 **atlas 是怎麼從 MNI152 原始 (193,229,193) 變成 (192,224,192) 的**：

| 版本 | 日期 | `make_atlas.py --method` | spacing | 說明 |
|------|------|--------------------------|---------|------|
| v1 (`IXI_preprocessed`) | 2026-03 | 早期 `scipy.ndimage.zoom` | 非 1mm | 舊版，🔴 **不可完整重現**（見下）|
| v2 (`IXI_preprocessed_v2`) | 2026-04-27 | `resample` | ≈(1.005, 1.022, 1.005) mm | **exp4–exp8 全部用這版** |
| **v3 (`IXI_preprocessed_v3`)** | 2026-05-19 | **`crop`** | **精確 1mm** | **現行**，裁掉背景而非縮放 |

> `--method crop` 直接裁掉邊緣背景 voxel，**spacing 維持精確 1mm**，
> 不像 `resample` 會把體素稍微拉長。新實驗一律用 v3 + `atlas_mni152_09c_v3.npz`。

🔴 **鐵則：訓練用的 `--atlas` 版本必須跟 `datadir` 的資料版本一致。**
混用會出現 `Sizes of tensors must match` 或（更糟）安靜地訓練出對不準的模型。

⚠️ **v1 不可完整重現**（2026-08-23 更正）：舊版本文寫「atlas 檔案已刪除」——**其實還在**，
在 `IXI/mni_icbm152_nlin_asym_09c_nifti/v1/` 底下：

```
atlas_mni152_09c_v1.npz          (193,229,193)  原始尺寸
atlas_mni152_09c_resize_v1.npz   (192,224,192)  resize 後
```

**但只有 `.npz`，沒有 `.nii.gz`。** `preprocess_ixi.py` 的 ANTs 配準需要帶 header 的
`.nii.gz` 做空間初始化，所以拿這兩個 npz 仍然重現不了 v1 的前處理。
結論不變（不要用 v1），但理由是「缺 header」而不是「檔案不見了」。

---

## 🔬 超參數：λ 的尺度取決於 image-loss（最容易誤判的一點）

**同一個 λ 在 MSE 和 NCC 之間意義完全不同**，因為兩者損失量級差兩個數量級。

論文（TMI 2019）Fig. 7 分兩張圖，**x 軸刻度不一樣**：

| image-loss | 損失量級 | 論文最佳 λ | `train.py` 預設 λ |
|---|---|---|---|
| MSE | ~0.005（影像已正規化到 [0,1]）| **0.01 – 0.02** | 0.01 ✅ 落在最佳區 |
| NCC | ~1（`-mean(cc)`）| **≈ 1 – 2** | 0.01 ❌ 小了兩個數量級 |

用 `log/exp*.txt` 最後一步的損失拆項實測（`train.py` 會印 `loss: 總計 (影像項, 平滑項)`）：

| 實驗 | image-loss | λ | 影像項 | 平滑項 | **平滑佔比** |
|------|-----------|---|--------|--------|------------|
| exp4 | ncc | 0.005 | -0.238 | 0.00282 | 1.17% |
| exp5 | ncc | 0.05 | -0.237 | 0.00799 | 3.26% |
| exp7 | ncc | 0.01 | -0.234 | 0.00301 | 1.27% |
| exp8 | ncc | 0.01 | -0.252 | 0.00201 | 0.79% |
| **exp6** | **mse** | **0.01** | 0.00204 | 0.00066 | **24.53%** |

🔴 **所有 NCC 實驗的平滑項只佔損失 1–3%，形同沒有正則化。**
exp5 把 λ 調大 10 倍也只從 1.2% 變 3.3%。**要用 NCC 的話，λ 應該往 0.5–2 試，不是在 0.05 以下打轉。**

📌 **最舊的 `VoxelMorph_PyTorch_實作指南.md` §6 其實寫對了**：它的範例指令是
`--image-loss ncc --lambda 1.0`，正好命中論文對 CC 的最佳值。
**是後續 exp3–exp8 偏離了這個設定**（改成 0.005 / 0.01 / 0.05），不是文件寫錯。

⚠️ 誠實邊界：論文主模型是非微分同胚（`int_steps=0`），repo 預設多了積分與 `loss_mult`，
所以 λ≈1 不保證能原封不動搬過來。但「差兩個數量級」這點，論文圖與 log 實測互相印證。

---

## 常用指令

全部在 `C:\Users\h4524\claude_cheng` 底下、`vxm_env` 啟動後執行。

### 訓練程式的支線（2026-11-06 整理）

綽號（11-06 使用者要的，講話時用這個）：三條線叫「**VXM 線**」「**重現線**」「**TM 線**」，每支程式的綽號在表格第一欄。
⚠️ 「RCN 重現」（程式）跟 `train_arch.py` 的 `--rcn`（開關）是兩回事：前者是 RCN 原作翻過來的整套，後者只是在我們的串接上補兩個 RCN 的細節。

**1. VXM 線：VoxelMorph 原作程式這一支**（`vxm_env`）：`ASD/run_train.py` 是外殼，依參數交給下面三支之一

| 綽號 | 程式 | 是什麼 | 跑過／要跑的 |
|---|---|---|---|
| **原版** | `voxelmorph-code/scripts/torch/train.py` | 官方原版，原封不動 | mix_exp1～7、mix_wide、mix_wide_vel、tiger_exp1～3；之後 v3 資料的三種去頭殼也用它（mix_exp6 設定＝速度場，11-19 改）|
| **架構版** | `ASD/train_arch.py` | 官方 train.py 加「串接」「由粗到細」（網路在 `ASD/arch.py`），開關 `--arch`、`--stage`、`--rcn`、`--dwp`、`--dwp-ms-stage`（11-13）| mix_cascade 系列、mix_pyramid 系列；第一目標的 `mix_cascade_pyramid_rep2`／`_rcn`／`_dwp`／`_dwp_ms1`／`_rcn_dwp_ms1`（都已帶回，手冊 §31.14）；v3 的合併版 `v3_freesurfer_cascade_pyramid_rcn`（要跑）；v3 的 2 × 2 補格 `v3_freesurfer_pyramid`（8-A，12-04 改在 Colab 練，`ASD/指令_colab.md`）；Colab 上的串 3 顆 `v3_freesurfer_cascade3_rcn`（12-03 開跑、12-04 延期）|
| **標籤版** | `ASD/train_semisup.py` | 官方 train.py 加「訓練時也用標籤」（`run_train.py --seg-weight`）| mix_exp8、mix_exp9 |

**2. 重現線：照原作重現這一支**（`ASD/reproduce/`，手冊 §31）

| 綽號 | 程式 | 是什麼 | 跑過／要跑的 |
|---|---|---|---|
| **RCN 重現** | `train_rcn.py`＋`rcn_torch.py` | RCN 原作 TF 逐行翻成 PyTorch（`vxm_env`）| orig_rcn_vtn3、orig_rcn_vtn3_subj、rcn_vtn3_ncc（`--net_args "sim='ncc'"`）；B3 orig_rcn_vxm1、B4 orig_rcn_vxm2 |
| **DWP 重現** | `train_dwp.py` | 直接 import DWP 原作程式、只換資料（`venv_dwp`）| orig_dwp |

**3. TM 線：TransMorph 這一支**（另一專案 `D:\MyHome\MRI\Transmorph_NewArchitecture\mixv2\`，用該專案自己的 `venv`）

| 綽號 | 程式 | 跑過的 |
|---|---|---|
| **TM** | `train_mixv2.py` | tm_mixv2（`--legacy` = 舊設定，對齊 mix_exp3）|
| **TM-diff** | `train_mixv2_diff.py` | tm_diff_mixv2（官方 TransMorph-diff）|

**沒用過**：**窗格版** `voxelmorph-code/scripts/torch/train/train_NCCPatchSize.py`（可調 NCC 窗格）。
評估：1 用 `ASD/test_dice.py`（`ASD/arch.py` 的 `load_model()` 讀得懂三種）；2 用 `ASD/reproduce/eval_repro.py`；3 用該專案的 `mixv2/eval_mixv2.py`。三支算法與 CSV 格式都同 `test_dice.py`。
▶ **12-03 Colab**：使用者有約 400 個 Colab 運算單元，拿來練串 3 顆 `v3_freesurfer_cascade3_rcn`（v3 FreeSurfer 組、500 輪、`--arch cascade --n-cascades 3 --stage vxm --rcn`，其餘同 8-B；參數 904,233）。使用者確認受試者 MRI 可以放 Google Drive／Colab。筆電驗證：小尺寸顯存 3.11 GB × 8 ≈ 全尺寸 25 GB → A100；`ASD/colab_cascade3.py`（12-04 改名 `ASD/colab_train.py`） 用 2 位迷你資料跑完 val、test，沒訓練的模型 Dice 跟 affine 起點逐位相同。全尺寸推論（val 用）顯存實際 4.44 GB、預留 7.64 GB（筆電 8 GB 會擠爆，每位 13.9 秒）；每位 CPU 那段約 1.3 秒 → 使用者決定 **val、test 換 T4**（約 13～17 小時、約 20 個運算單元；A100 上要 40～70 個），A100 練完程式就停。操作單原名 `ASD/指令_colab_cascade3.md`（12-04 改名 `ASD/指令_colab.md`）。12-03 12:33 在 **L4** 開跑（A100 搶不到；L4 要全部省顯存，實際 8.96 GB、預留 17.46 GB，每步約 5.9 秒 → 約 82 小時、約 220 個單元（每小時 2.7）；GPU 使用率 100%、功耗頂到 72 W 上限，同時再跑一個也不會多做事）；Colab 的 Python ≥ 3.11 拿掉 `inspect.getargspec`，modelio 已改（`c57053c`）。🔴 12-04：第 5 格把程式丟到背景就結束，Colab 會當成閒置收走 → 操作單第 5b 格改成必跑的「守著」格（顯示進度、跑完自動關）。
▶ **12-04 Colab 改練 8-A**：使用者「串 3 顆先延期，8-A `v3_freesurfer_pyramid` 比較重要，放在 Colab 跑，不要省顯存的跑法」。`ASD/colab_train.py` 加 `--exp`（`EXPS`：pyramid 不省顯存；串 3 顆照舊 < 30 GB 自動省顯存）、`--smoke`（第 4 格改呼叫它）；程式改成直接從 clone 的 repo 跑（不用再放上 Drive）。pyramid 指令跟 8-A 經 `run_train.py` 交給 `train_arch.py` 的參數逐項相同（筆電核對）；L4 上估每步 1.8～2.5 秒、約 25～35 小時、約 70～95 個運算單元（以第 4 格為準）。串 3 顆在 Drive 上 `models/v3_freesurfer_cascade3_rcn/` 的 `.pt` 留著，之後第 1 格 `EXP` 改回來就接著練。
▶ **12-04**：AI 12-03 晚練完 `v3_freesurfer_cascade_pyramid_rcn`（AI 的排程 `chengyun_v3cp_train` 已刪；AI 之後給朋友用），每 5 輪一顆共 101 顆 .pt＋log 搬回筆電（md5 核對過），**val 在筆電掃**（scratchpad 的 valscan_v3cp.py：每輪交給 test_dice.py、可續跑，掃完自動挑 val 最高那輪跑 test --surface；要 `PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.85,max_split_size_mb:128`，不加會碎片化 OOM，加不加結果相同）；每輪 7～12 分鐘。✅ **12-04 13:31 掃完、test 跑完**：val 最高第 255 輪（0.8231；第 160 輪 0.8230、第 260 輪 0.8228），test 131 位 **0.8237**（v3_freesurfer_exp6 0.8128，**131/131 位較高**，配對 Wilcoxon p < 0.001；affine 0.6883），HD95 **2.29** vs 2.35 mm（95/131 位較好），SDlogJ 0.62 vs 0.50，folding 每位約 67 個（腦內，jneg_fg_pct 0.0036%）。起點最差 1/3 的人 +0.016、最好 1/3 +0.007。跟 mixed_v2 比：合併版贏原版的幅度 +0.0149 → +0.0109（原版 0.8051 → 0.8128 漲得比合併版 0.8200 → 0.8237 多），優勢還在。結果在 筆電 models3_freesurfer_cascade_pyramid_rcn\（dice_0255.csv、surface_0255.csv、dice_curve_val.csv）。（舊）**現況（12-01）**：AI 上 `v3_freesurfer_cascade_pyramid_rcn` 12-01 10:10 開跑（排程 `chengyun_v3cp_train`，用 `schtasks /create /xml D:\chengyun\night\v3cp_train.xml`，XML 裡時間上限 PT0S＝不限；AI 的 chengyun 不是管理員，PowerShell 的 `Register-ScheduledTask` 會被 CIM 拒絕存取），一開始每步 3.2～3.3 秒，實際平均約 4.2 秒（12-02 15:48 到第 252 輪）→ 預計 12-03 晚上 9 點左右練完，之後 val 掃描（7-3）。筆電實測同架構推論一位 v3 val：實際用量最高 5.9 GB、預留 9.4 GB，筆電 8 GB 會溢位（每位約 25 秒）→ val 在 AI 跑，或筆電關掉用顯卡的程式＋`per_process_memory_fraction:0.85` 再量一次。ANTs（待辦 0d p7）：tigerbx（筆電）12-01 03:01、synthstrip（5060ti）12-01 00:07 都 131/131；freesurfer（5060ti，佇列自動接）12-01 10:00 做到 18/131、12-02 15:06 做到 62/131，每位平均 2,295 秒（約 38 分鐘），估 12-04 上午 11 點左右做完；做完後刪 5060ti 的排程 `chengyun_ants_v3_queue`、`chengyun_ants_v3_synthstrip`。
（舊）AI 排隊（11-30）：消融五顆、v3 三種去頭殼三顆都帶回；第 5 顆照挑選規則沒選上（§31.14.5）→ 下一顆 v3 的合併版 `v3_freesurfer_cascade_pyramid_rcn`（架構版 `--arch cascade --n-cascades 2 --stage pyramid --rcn`、mix_exp6 設定、500 輪，約 52 小時（同架構在 AI 上每步 3.78 秒）；`ASD/指令_v3_skullstrip.md` 第 7 節；對照 `v3_freesurfer_exp6` 0.8128）→ B3 `orig_rcn_vxm1` → B4 `orig_rcn_vxm2`。AI 的 CPU 不再跑 ANTs（11-29 移到 5060ti、筆電，見待辦 0d p7）。
（舊）AI 排隊（11-17）：消融四顆都帶回（第 4 顆 `mix_cascade_pyramid_dwp_ms1` 0.8196，§31.14.4）→ 下一顆 v3 三種去頭殼 `v3_{freesurfer,synthstrip,tigerbx}_exp6`（11-19 改成速度場）（`ASD/指令_v3_skullstrip.md`，使用者 11-17 確認排最前；等筆電前處理跑完、資料搬過去）→ B3 `orig_rcn_vxm1`（RCN 重現，還沒跑）→ B4 `orig_rcn_vxm2`；2 × 2 最後一格要不要補練 `--rcn --dwp --dwp-ms-stage first` 等使用者決定（待辦 5）。
（舊）AI 排隊（11-14）：消融第 1～3 顆已帶回 → 第 4 顆 `mix_cascade_pyramid_dwp_ms1`（架構版，要先 `git pull` 拿到 `--dwp-ms-stage`）→ B3 `orig_rcn_vxm1`（RCN 重現，**還沒跑**，使用者 11-14 確認）→ B4 `orig_rcn_vxm2`（RCN 重現）。B3、B4 是 `指令_reproduce.md` 的節名；消融那幾顆叫「第 1／2／3／4 顆」，不用 A／B／C（11-06 改，免得撞名）。
（舊）AI 排隊（11-06）：B3 `orig_rcn_vxm1`（RCN 重現）→ 消融第 1 顆 `mix_cascade_pyramid_rep2`（架構版）→ 看它決定要不要跑第 2 顆 `_rcn`、第 3 顆 `_dwp`（架構版）→ B4 `orig_rcn_vxm2`（RCN 重現）。B3、B4 是 `指令_reproduce.md` 的節名；消融那三顆叫「第 1／2／3 顆」，不用 A／B／C（11-06 改，免得撞名）。

### 製作 atlas
```powershell
python IXI\make_atlas.py `
    --t1   IXI\mni_icbm152_nlin_asym_09c_nifti\mni_icbm152_t1_tal_nlin_asym_09c.nii `
    --mask IXI\mni_icbm152_nlin_asym_09c_nifti\mni_icbm152_t1_tal_nlin_asym_09c_mask.nii `
    --target-shape 192,224,192 `
    --method crop `
    --out IXI\atlas_mni152_09c_v3
```

### 前處理（全批，數小時；`--skip-done` 預設開啟可續跑）
```powershell
python IXI\preprocess_ixi.py `
    --out-dir IXI\IXI_preprocessed_v3 `
    --atlas   IXI\atlas_mni152_09c_v3.nii.gz `
    --save-nii
```

⚠️ `preprocess_ixi.py` 的 `--target-shape` **已移除**，輸出 shape 直接由 `--atlas` 決定。
（`make_atlas.py` 的 `--target-shape` **仍然存在**，兩者不要混淆。）

### 訓練
```powershell
python voxelmorph-code\scripts\torch\train.py IXI\IXI_preprocessed_v3\train `
    --atlas IXI\atlas_mni152_09c_v3.npz `
    --model-dir models\expN `
    --epochs 500 --gpu 0 `
    --lambda 0.005 --image-loss ncc > .\log\expN.txt 2>&1
```

🔴 **`--image-loss` 預設是 `mse`，不是 ncc。** 想跑 NCC 一定要明寫（exp6 就是沒寫，跑成 MSE）。
其他預設值：`--lr 1e-4`、`--lambda 0.01`、`--steps-per-epoch 100`、`--batch-size 1`、
`--int-steps 7`、`--int-downsize 2`。

⚠️ `datadir` 是**位置參數**，不是 `--datadir`。

⚠️ **`train.py` 沒有 `--ncc-win`**，NCC 窗格永遠是 `9`
（`voxelmorph/torch/losses.py:26`：`win = [9] * ndims if self.win is None`）。
要調 patch size 必須換腳本：
```powershell
python voxelmorph-code\scripts\torch\train\train_NCCPatchSize.py IXI\IXI_preprocessed_v3\train `
    --atlas IXI\atlas_mni152_09c_v3.npz --model-dir models\expN `
    --epochs 250 --gpu 0 --image-loss ncc --ncc-win 5
```

### 評估
```powershell
# 掃全部 epoch，畫四指標曲線（先做這步挑 epoch）
python voxelmorph-code\scripts\torch\batch_test_ixi.py `
    --model-dir models\expN --atlas IXI\atlas_mni152_09c_v3.npz `
    --test-dir IXI\IXI_preprocessed_v3\test --out-dir models\expN --step 1 --gpu 0

# 單一模型詳細評估 → CSV
python voxelmorph-code\scripts\torch\test_ixi.py `
    --model models\expN\0155.pt --atlas IXI\atlas_mni152_09c_v3.npz `
    --test-dir IXI\IXI_preprocessed_v3\test --gpu 0
```

### 視覺化（挑好 epoch 後）
```powershell
python draw-img\visualize_reg_ixi.py `
    --model models\expN\0155.pt --atlas IXI\atlas_mni152_09c_v3.npz `
    --test-dir IXI\IXI_preprocessed_v3\test `
    --out-dir models\expN\0155 --save-nii --gpu 0
```
輸出 5 種圖：triplanar / checkerboard / warped grid / overlay / Jacobian map，
加 `--save-nii` 另存 `warped_*.nii.gz` + `warp_*.nii.gz`。

📌 **ASD 線（有標籤）每位出 8 張**：再加 `ASD\visualize_dice.py` 的標籤重疊 / 輪廓 / 逐結構 3 張。
FreeSurfer 組、tigerbx 組、作者模型的完整指令見 `ASD/ASD相關手冊.md` §13 開頭的「視覺化速查」。

---

## 評估指標

| 指標 | 方向 | 說明 |
|------|------|------|
| **NCC** | 越高越好 | ⚠️ 見下方警告，目前已飽和 |
| **SSIM** | 越高越好 | 結構相似度，比 NCC 接近人眼感知 |
| **%\|J\|≤0** | 越低越好 | Jacobian 非正比例＝形變場**折疊**。⚠️ 判準見下 |
| **Smoothness** | 適中 | 位移場梯度能量。太低＝幾乎沒形變；太高＝形變過激 |
| **Dice** | 越高越好 | ✅ **ASD 這批可以報了**（npz 有 `seg`）。用 `ASD/test_dice.py`，30 個結構。<br>🔴 IXI 那批仍然不行，npz 沒有 `seg` |
| **HD95** | 越低越好（mm）| 2026-10-07 加。每個結構兩個標籤邊界的 95% Hausdorff distance（兩方向各取第 95 百分位、取較大者），30 個結構平均。`test_dice.py --surface`（手冊 §26）|
| **SDlogJ** | 越低越平滑 | 2026-10-07 加。log\|J\| 在 atlas 非背景內的標準差（\|J\| ≤ 0 截為 1e-9）。folding 都是 0 時仍能分出形變多劇烈；位移場版主要被 folding voxel 拉高（log 1e-9 = −20.7）|

📌 **挑 epoch：val Dice 最高的那一輪，test 只跑一次**（ASD 線從 mixed_v2 起）。VoxelMorph 論文原文、TransMorph 官方程式都這樣做（10-22 查證，手冊 §30.2）；
「先平滑 val 曲線再挑」配準論文沒人這樣做，只當穩定性檢查。訓練用 loss，報成績與挑 epoch 用 Dice（loss 低不等於 Dice 高）。

### ⚠️ 報表的 NCC 是會飽和的弱指標

`test_ixi.py:61` 的 `ncc()` 是**整顆 volume 的全域 Pearson 相關，含背景**。
去顱骨又對齊 atlas 之後，背景是大片 0 對 0，貢獻大量「完美相關」。

這跟**訓練損失用的局部窗格 CC²**（論文 Eq. 6，n=9）不是同一個東西
——所以會看到「loss 的 NCC ≈ 0.24，報表的 NCC ≈ 0.99」，兩者不能互相對照。

🔴 **後果：exp4–exp8 的 NCC 全擠在 0.986–0.992，指標已飽和，區分不出模型好壞。**
這正是要接 Dice 的理由。

### ⚠️ %|J|≤0 的合理標準（論文 Table I 實測值）

🔴 **分母**：下表的百分比 = folding voxel 數 ÷ **5.2 M**（Table I 標題寫明，論文自己的「腦內」voxel 數）。我們的影像分母不同（atlas 非背景 1.87 M、整個影像 8.26 M），**百分比不能直接比，要比 voxel 數**（論文 Table I 也有列，見 `ASD/ASD相關手冊.md` §18.1）。

| 方法 | Dice | %\|J_φ\|≤0 |
|---|---|---|
| ANTs SyN (CC) | 0.749 | 0.185% |
| NiftyReg (CC) | 0.755 | 0.793% |
| **VoxelMorph (CC)** | 0.753 | **0.366%** |
| VoxelMorph (MSE) | 0.752 | 0.184% |

論文原文：所有方法都會出現這種小島，但在 **99.4–99.9%** 的 voxel 上仍是微分同胚。

🔴 **本文舊版把 0.10% 標成警訊，那是誤判——0.1% 比論文發表的模型還好。**
真正該避開的是 exp4 ep477 那種 **2.26%**。
⚠️ 2026-10-07 補充：上面 IXI 的 0.10%、2.26%、0.003% 分母是整個影像（192×224×192 = 8.26 M），不能直接跟論文的百分比比；換成 voxel 數：0.10% ≈ 8,300 個（論文 VoxelMorph (CC) 19,077）、2.26% ≈ 187,000 個。IXI 這批沒有重算。
反過來說，ep69 的 **0.003% 低到反常**，比較像形變量太小（欠擬合），不見得是好事
——這點沒有證據下定論，但「NCC 高 + %|J|≤0 越低越好」這個判準的來源不明，別當鐵律。

---

## 實驗記錄

⚠️ **exp4–exp8 全部使用 v2 資料 + v2 atlas**（已從 `log/exp*_script.txt` 逐一確認）。

| 實驗 | 資料 | atlas | epochs | image-loss | λ | NCC win | int-steps | int-downsize | 最佳 epoch |
|------|------|-------|--------|-----------|---|---------|-----------|--------------|-----------|
| exp1 | OASIS | OASIS | 405 存檔 | — | — | — | — | — | — |
| exp2_IXI | v1 | v1 | 105 存檔 | — | — | — | — | — | — |
| exp3_IXI | v1/v2? | — | 300 | ncc | — | 9 | 7 | 2 | 0295 |
| **exp4** | v2 | v2 | 500 | ncc | **0.005** | 9 | 7 | 2 | **0069** |
| exp5 | v2 | v2 | 500 | ncc | **0.05** | 9 | 7 | 2 | 0065 |
| **exp6** | v2 | v2 | 250 | **mse**（預設）| **0.01**（預設）| — | 7 | 2 | 0153 |
| exp7 | v2 | v2 | 250 | ncc | **0.01**（預設）| **9**（預設）| 7 | 2 | 0155 |
| exp8 | v2 | v2 | 250 | ncc | **0.01**（預設）| 9 | **3** | **1** | 0122 |

**ep250/500 的最終指標**：exp5 NCC .988 / SSIM .959 / Jneg .0006%；exp6 .987 / .939 / 3e-5%；
exp7 .989 / .956 / .006%；exp8 .992 / .972 / **.10%**（.10% 屬正常範圍，見上）。

### 🔴 舊版本文對 exp7 / exp8 的描述是錯的

舊版寫「exp7 = NCC patch size 5」「exp8 = NCC patch size 實驗」，**兩者都不對**。
從 `log/exp7_script.txt`、`log/exp8_script.txt`（UTF-8）解出的實際指令：

```
exp7: train.py ... --epochs 250 --gpu 0 --image-loss ncc
exp8: train.py ... --epochs 250 --gpu 0 --image-loss ncc --int-steps 3 --int-downsize 1
```

再從 `.pt` 存的 config 獨立確認（`torch.load(...)['config']`）：exp8 是 `int_steps=3, int_downsize=1`，
其餘全是 `7 / 2`。兩邊一致。

- **exp7** 用的是 `train.py`（**不是** `train_NCCPatchSize.py`），λ 與 win 全走預設 → λ=0.01、win=9
- **exp8** 是**積分參數實驗**，與 patch size 無關

👉 **`train_NCCPatchSize.py` 至今一次都沒用來跑過實驗。** git commit message
「test different ncc patch size」同樣是誤記。

### ⚠️ exp8 一次動了三個變因

`train.py:139` 是 `Grad('l2', loss_mult=args.int_downsize)`。
`--int-downsize 1` 讓 `loss_mult` 從 2 變 1，**等於把平滑懲罰的實際權重砍半**。
所以 exp8 同時改了：積分步數（7→3）、形變場解析度（半解析度→全解析度）、正則化強度（砍半）。
**不是單一變因實驗，結果無法歸因。**

### 🔴 `--int-downsize` 同時改兩件事，位移場版只剩一件（2026-09-26 查原始碼確認）

| | 改什麼 | 哪裡 | 什麼時候有效 |
|---|---|---|---|
| ① | 速度場**先縮小 N 倍再積分**，積完放大回來（省時間，代價是細節少一點）| `networks.py:157` `resize = int_steps > 0 and int_downsize > 1` | **只有 `int_steps > 0`** |
| ② | 平滑懲罰**乘上 N** | `train.py:139` `loss_mult=args.int_downsize` | **永遠有效** |

👉 **位移場版（`--int-steps 0`）根本不積分，① 不存在，`--int-downsize` 只是「藏起來的 λ 倍數」。**
- 要調平滑就調 `--lambda`，位移場版的 `--int-downsize` 一律維持 **1**
- **它省不到顯存**：網路完全沒變（實測加寬版加了 `--int-downsize 2` 還是 13.5 GB）
- 實際平滑權重 = λ × int_downsize，這就是 mix_exp3 比 exp2 「平滑懲罰砍半」的來源

### 📌 exp6 其實是「作者預設跑法」

`log/exp6_script.txt` 的指令一個超參數都沒改，等於 `train.py` 的完整預設值。
舊版本文把它記成「漏寫 `--image-loss ncc` 的失誤」，但從論文角度看，
**exp6 是唯一一個 λ 落在論文建議區間內的實驗**（MSE 最佳 λ=0.01–0.02），
平滑佔比 24.5% 也是唯一像樣的正則化強度。

⚠️ 一個落差：repo 預設 `int_steps=7` 是**微分同胚版本**（速度場參數化，Dalca et al.），
而 TMI 2019 論文 Table I 的主結果是**非微分同胚的位移場版本**（`int_steps=0`）。
「跑作者預設」與「複現論文表格」嚴格說不是同一件事。

### exp4 最佳 epoch 選擇的細節（來自 `ixi相關手冊.md` §9.2）

| 指標 | ep 69（當初選這個）| ep 477（NCC 最高）| ep 494（SSIM 最高）|
|------|---------------|------------------|-------------------|
| NCC | 0.9863 | 0.9905 | 0.9901 |
| SSIM | 0.9455 | — | 0.9645 |
| %\|J\|≤0 | 0.003% | ~2.26% | ~2.26% |

---

## `log/` 實際內容

⚠️ **舊版本文說「exp3–exp6 的指令在 `log/exp*_script.txt`」不準確。** 實際：

```
exp3.txt              ← 只有 stdout，沒有 script log
exp4.txt   exp4_script.txt.txt   ← ⚠️ 副檔名重複，尚未改名
exp5.txt   exp5_script.txt
exp6.txt   exp6_script.txt
exp7.txt   exp7_script.txt       ← 2026-08-23 補上
exp8.txt   exp8_script.txt       ← 2026-08-23 補上
train_IXI.txt   train_oasis.log
```

- **exp3 沒有 script log**，參數仍不明。
- 有 script log 的是 **exp4–exp8**。
- 👉 之後每跑一個實驗，**指令一定要存成 `log/expN_script.txt`**。

🔴 **編碼陷阱**：`log/*.txt` **混用兩種編碼**——
`exp3–exp6` 的 stdout 是 **UTF-16LE**，但 `exp*_script.txt` 和 `mix_*` / `tiger_*` 的 stdout 是 **UTF-8**。
不要假設全部是 UTF-16，用下面這種偵測式讀法：

```python
raw = open(path, 'rb').read()
t = None
for enc in ('utf-16', 'utf-8', 'cp950'):
    try:
        cand = raw.decode(enc)
    except Exception:
        continue
    if '\ufffd' not in cand and 'epoch' in cand:   # ← 兩個條件都要
        t = cand
        break
```

⚠️ **只檢查 `'\ufffd' not in t` 不夠**（2026-09-23 踩到）：UTF-8 的檔案拿 UTF-16 去解，
**不會**產生 `\ufffd`，而是解出一整行看似合法的中日韓亂碼，舊寫法會當成成功、安靜地讀到垃圾。
一定要再檢查「解出來含有預期的字」（訓練 log 就找 `epoch`）。`ASD/plot_loss_curve.py` 已經是對的寫法。

---

## 已知問題 / 踩過的坑

| 問題 | 原因 | 解法 |
|------|------|------|
| `Sizes of tensors must match … Expected 192 but got 193` | atlas npz 與訓練資料版本不一致 | 確認 `--atlas` 跟 `datadir` 是同一版 |
| 訓練跑出來 loss 是正的、很小 | 忘了 `--image-loss ncc`，跑成 MSE | 明寫 `--image-loss ncc`（NCC loss 是負值） |
| NCC 訓練出來會折疊 / 形變過激 | λ 對 NCC 而言小了兩個數量級 | 見「超參數」節，λ 試 0.5–2 |
| `RuntimeError: size XXX not divisible` | 影像維度不能被 16 整除（U-Net 4 層下採樣） | **在 `make_atlas.py` 指定 `--target-shape`**（不是 preprocess_ixi.py，它已移除該旗標） |
| `CUDA out of memory`（OOM ＝顯存不夠）| 192×224×192 在 8GB GPU 上很緊 | `--batch-size 1`，或改用更小的 target shape。**加寬 U-Net 的實測顯存與對策見手冊 §23** |
| 沒報錯，但每步慢 10～20 倍（這台筆電 25 秒/步）| **OOM 的另一種樣子**：Windows 顯示卡驅動偷借系統記憶體硬撐，不會噴錯。⚠️ 看的是 PyTorch **預留**的量（預設寬度約實際用量 1.8 倍、加寬 2 倍約 2.4 倍），不是實際用量（手冊 §23.7）| 看第一個 epoch 的 `time:`；遠超過 1.5～2.5 秒/步就是塞不下。實際用量放得下、只是預留超過的話：訓練前 `set PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.85`（兩顆同時跑各用 0.42）。AI 上 10-02 實測：兩顆同時跑每步 10 幾秒 → 加了之後約 3 秒；10-05 mix_wide_vel 單獨跑加 0.85：每步 2.84 秒（mix_wide 沒加 3.75 秒）|
| `train_semisup.py`、`train_arch.py` 的 log 每步時間只有 0.7～0.9 秒（原版 `train.py` 單獨跑約 1.5～1.8 秒）| CUDA 是非同步的，計時在 `loss.item()` 之前，沒等 GPU 算完（10-11 發現；mix_exp8／9、mix_cascade 的 log 都偏低）| 10-11 已在計時前加 `torch.cuda.synchronize()`；之後的 log 才準。以前那三顆的實際時間要看 AI 上 .pt 的修改時間 |
| `AttributeError: module 'inspect' has no attribute 'getargspec'`（Colab，一建模型就停）| Python ≥ 3.11 拿掉了 `inspect.getargspec`，`voxelmorph-code/voxelmorph/{torch,tf}/modelio.py` 的 `store_config_args` 還在用；筆電、AI 是 3.10 所以沒事 | 12-03 改成 `inspect.getfullargspec(func)[:4]`（前四項相同）；筆電比對改前改後：三種模型的 config、三顆舊 .pt 讀進來的 config 與權重都相同 |
| `--check-only` 通過，開跑還是爆 | 它**只印出卡有多大，不會真的建模型試跑**；警告門檻 7.5 GB 是為預設寬度設的 | 加寬版要自己拿卡的容量對手冊 §23 的表 |
| 視覺化 / 推論卡住很久 | 沒加 `--gpu 0`，走 CPU 跑 3D U-Net | 一律加 `--gpu 0` |
| `test_oasis.py` 讀 `atlas['seg']` 報 KeyError | IXI atlas 沒有 seg | 改用 `test_ixi.py` |
| NCC loss 報 CUDA 錯誤 | `losses.py:28` 的 `sum_filt` 寫死 `.to("cuda")` | NCC 訓練必須有 GPU；評估用 `test_dice.py` 的 `ncc_loss()`（同算法、跟著輸入裝置，10-22）|
| TF Keras 版本衝突 | neurite 預設走 TF backend | 腳本最前面加 `os.environ['NEURITE_BACKEND'] = 'pytorch'` |
| 模型在 CPU 上跑 | 忘了搬到 GPU | `model.to(device)` 要放在 `model.eval()` 之前 |
| antspynet TF GPU warning（Windows）| TF ≥2.11 原生 Windows 無 GPU | 可忽略，去顱骨走 CPU 不影響結果 |
| `tf.function retracing` warning | 各張影像 shape 略有不同 | 可忽略 |
| `--skip-done` 想關掉 | 它預設就是 True | 加 `--no-skip-done` 或刪掉輸出資料夾重跑 |
| 灰白質界面略模糊 | NCC 是 patch-based，對高頻細節不敏感 | 縮小 NCC win（**尚未實驗過**）；或先修正 λ |

### 🔧 給 Claude 的操作注意事項

- **`log/` 的編碼混用兩種**，見上一節。（`requirements.txt` 原本是 UTF-16LE，2026-09-18 已改成 UTF-8。）
- **`models/`、`IXI/`、`draw-img/`、`oasis/`、`meeting報告/` 都在 `.gitignore` 裡**（只保留 `*.py`/`*.md`）。
- `models/exp1` 有 201 個 `.pt`、`exp4` 有 501 個——**不要遍歷讀取**，只讀 `epoch_curve.csv`。
  （exp5–exp8 已清理，各只留最佳 epoch 的 `.pt` + `epoch_curve.csv/png`。）
- 這是 **Windows 原生環境**，路徑用 `\`，指令用 PowerShell 語法（換行用反引號 `` ` ``）。
- **動 git 之前先問使用者。** 文件與 ASD 程式都已進版控（2026-09 起工作樹是乾淨的）。
- **折疊率跟論文比較一律用 folding voxel 數**（論文百分比的分母是固定 5.2 M，跟我們不同）。百分比的分母用 atlas 非背景 voxel（`test_dice.py` 的 `jneg_fg_pct`），只比我們自己的模型；`check_folding.py`、`test_multipass.py` 的百分比是舊定義（分母：整個影像），簡報只用它們的 voxel 數。
- **給老師的簡報不放 ΔDice（Dice 變化），一律直接比 Dice**（2026-10-22 使用者）：每位受試者的 Dice、affine／配準後兩組數值；「幾位較高」可以寫。
- **AI 那台的操作單只放 repo 的 `ASD/指令_*.md`**（AI 用 `git pull` 取得）。2026-10-07 起不再複製到 Google Drive；
  目錄樹裡寫「Drive 傳輸站\reg\script\… 也有一份」的是舊副本，可能落後 repo，以 repo 為準。
- 🔴 **筆電的資料一律放 `D:\MyHome\MRI\Cdisk_voxelmorph\`，不放 C 槽**（2026-11-18 使用者）：筆電上的指令寫完整路徑（例如 `--test-dir D:\MyHome\MRI\Cdisk_voxelmorph\mixed_preprocessed_v2\test`），新的前處理輸出也直接放那裡，不要再建 `C:\Users\h4524\claude_cheng\data\`。文件與舊紀錄裡寫 `data\X` 的，在筆電上就是那個資料夾底下的 X。**AI 的操作單照舊寫 `data\...`**（AI 的資料在它的 repo 底下）。
- **ASD 腳本一律直接給資料路徑**（2026-09-13 起沒有 `--dataset`）：例如 `--test-dir data\mixed_preprocessed_v1\test`。
  `--dataset ASD` 看不出是哪一版，有了 v2 之後還會安靜地拿 v1 去跑。對照表見 `ASD/ASD相關手冊.md` §14 開頭。
- 🔴 **GitHub repo 是公開的：不得出現個資**（出生日期／身高／體重／精確掃描日期）。
  `data/` 整個被 `.gitignore` 擋掉。

---

## 待辦

### 0. ✅ 10/14 meeting 要交的（2026-09-30 meeting 老師的紅字；10-05 五件都做完）

老師寫在 `meeting報告\ASD_520顆與交叉測試_20260920.pptx` 上（使用者 09-30 13:03 存檔）。
⚠️ **那份 pptx 不能再用 build.js 的輸出覆蓋**，紅字會不見；10/14 的簡報另外出一份。

| 頁 | 老師寫的 | 要做的事 | 狀態 |
|---|---|---|---|
| p18 消融 | 確認那些位置是被擠爆的（壞掉的點）| 擠爆（\|J\|≤0）的點落在哪些腦區、哪些位置 | ✅ 09-30（手冊 §24.1）；10-04 補三個方向各 4 刀、5 種設定對照（速度場兩顆沒有熱點）|
| p18 消融 | 速度場 Lambda 去調一下 | 速度場＋全尺寸掃 λ：權重 2 = mix_exp5（已完成）、1 = mix_exp6、0.5 = mix_exp7（操作單都在 `ASD/指令_*.md`）| ✅ 10-04（手冊 §20.5）。2 → 1 +0.0025，再降到 0.5 沒再變好，擠爆都接近 0。⚠️ 兩顆是**同時**在 AI 上跑的，log 每步時間（約 3.2 秒）**不能拿來跟單獨跑的比**。一開始顯存溢位每步 10 幾秒，加了 `per_process_memory_fraction:0.42` 後從頭跑，那段沒留在 log 裡（§23.7）|
| p23 去頭骨 | Dice 只算沒切乾淨附近的區域就好（不想被深層灰質影響）| 只在殘留附近的區域算 Dice，比「沒切乾淨」vs「乾淨」 | ✅ 09-30（手冊 §24.2）|
| p22 去頭骨 | 後腦杓也有沒切乾淨的也去看 | `check_skullstrip.py` 多掃後腦杓的殘留 | ✅ 09-30（手冊 §24.3）|
| p25 加寬 | 改看看速度 | 加寬 2 倍的 U-Net 改成速度場版 = mix_wide_vel（平滑權重 1，跟 mix_wide 只差版本、跟 mix_exp6 只差寬度）。顯存實測外插 14.1 GB，操作單 `ASD/指令_mix_wide_vel.md` | ✅ 10-05（手冊 §23.9）：**0.8111**，跟 mix_wide 打平（−0.0004，p = 0.17），擠爆幾乎沒有（51 位只有 2 位有、最多 2 點）。AI 加了記憶體設定，每步 2.84 秒、19.8 小時 |

**已經看到的結論**（細節在手冊 §24）：
- 擠爆的點沿著腦溝落在皮質和白質裡，每人不一樣，深部結構幾乎沒有
- 老師要的 Dice 是「**只平均殘留旁邊的結構**」（挑結構，不是切空間）。照這樣算：
  **頭頂的殘留確實讓皮質對得比較差**（殘留 vs 模型貢獻 r = −0.57，p < 0.001），30 個結構全部平均時完全看不出來（r = −0.08）；
  顱底、後腦杓沒有影響。**人數加大到 170（test＋val＋MRS）還是成立**：合起來 r = −0.40（p < 0.001），
  MRS 這個新研究也重現（r = −0.37）。✅ 10-01 排除了「FreeSurfer 在頭頂漏標皮質」：紅色都在標到的皮質外面，
  殘留多的人標到的皮質一樣完整、一樣厚，紅色亮度只有皮質的 0.7 倍（腦膜，少數人連脂肪／骨髓都在）

p31（下一步）的「用量子計算模擬 MRS 頻譜、CUDA-Q、QUBO、quantum annealing」是另一個計畫，**使用者說先不管**。

**老師紅字之外的下一步（10-04 使用者同意）**：訓練時也用 FreeSurfer 標籤 = mix_exp8（γ 0.5）、mix_exp9（γ 5），基礎同 mix_exp6。
程式 `ASD/train_semisup.py`、操作單 `ASD/指令_mix_exp8_9.md`。筆電功能測試通過（手冊 §20.5）。✅ **10-11 帶回**：0.8995／0.9290，但 γ 5 損及沒訓練過的結構，見上面第 8 點與手冊 §27.2。
🔴 γ 的尺度跟 λ 一樣取決於 image-loss：論文的 0.01／0.1 是搭 MSE，NCC 要放大約 50 倍 → 0.5／5。

**10/14 簡報**：`ASD/slides_src/2026-10-14_redpen/` → `meeting報告\ASD_老師紅字回覆_20261014.pptx`
（10-01 第一版 14 頁；10-04 補上 mix_exp6、7，加了「為什麼權重 0.5 沒再變好」「形變網格對照」兩頁；
擠爆那頁換成三個方向各 4 刀，再加「不同設定」一頁，共 17 頁；10-05 補上 mix_wide_vel：第 16 頁改成結論、「不同設定」那張多一欄、
多一頁「訓練過程」四顆對照曲線、「下一步」加上訓練時也用標籤；同天再加第 13 頁「同樣 6 位，兩種算法」
（`top_compare.png` 那 6 位改算皮質），③④ 段全部改成標 Dice「起點 → 配準後」、「模型貢獻」改叫「Dice 進步多少」、
殘留量改用 mm／mm³（r 幾乎不變）、第 14 頁三個位置改散佈圖、第 15 頁後腦杓改成跟第 13 頁一樣的 3 對 3、
加顱底的 3 對 3；10-06 加「頭頂殘留厚度怎麼量」四頁（第 12～15 頁，一步一頁：圖＋編號公式 (1)～(5)＋「其中」符號說明，
公式用 LaTeX 字型，`make_method.py`）、三個位置那頁表格附 FreeSurfer 結構名稱與標籤編號；⑤ 補五頁（每個結構、越難的人、訓練 loss、T054 整片腦大圖、同一個位置放大對照，手冊 §23.9），共 29 頁；
同天再加 ⑥ 改架構（紅字之外，待辦 5）；10-07 使用者要求正式學術用語，⑥ 改成五頁：架構修改方向（文獻）、Step 0 test-time recursion、
Step 1 cascade、Step 2 coarse-to-fine（架構圖＋編號公式 (1)～(5)，`make_arch.py`）、2 × 2 實驗設計與進度，共 **34 頁**）。
重建步驟見該資料夾 README。
10-07 再加補充評估指標兩頁與 Step 2 的 U-Net 對照頁（37 頁）；**10-11 加 cascade 結果 1 頁與 ⑦ 半監督 7 頁（結果、各結構、輪廓並排、沒訓練過的結構放大、搬過去的影像、網格＋log|J|、跟論文比），共 45 頁**（`make_semisup.py`，講稿同步）；10-12 最後加「參考文獻」1 頁（cascade 參考 RCN、coarse-to-fine 參考 Dual-PRNet 與 Jian et al.），「與原論文實作之比較」2 頁（第 35、39 頁，手冊 §25.5），以及 Step 2 decoder 第 l 層之特寫 1 頁（第 38 頁，`make_arch.py` 的 `1014_arch_pyramid_box.png`），共 49 頁。
🔴 **給老師的投影片一律用正式學術用語**（2026-10-07 使用者：「正式一點，公式 block 都很重要，不要太口語」）：
英文術語可直接用、架構圖＋編號公式、每頁條列 2～4 行。同天使用者同意 ①～⑤ 與「下一步」也一起改，**全份 34 頁（含圖上的字）都已是正式用語**：
擠爆 → folding、速度場 → SVF、位移場 → displacement field、平滑權重 → λ、加寬 → 2× width、起點 → affine、Dice 進步多少 → ΔDice、
頭頂／後腦杓 → 顱頂／枕部、吸管 → column（完整對照見該資料夾 README）。「沒差」改寫成配對 Wilcoxon 的 p 值（`gather.py` 的 `paired`）。
⚠️ 圖上的 ≤、≥、− Microsoft JhengHei 沒有：畫圖程式把 `font.family` 設成 `['Microsoft JhengHei', 'DejaVu Sans']` 補字；
字串含 `$...$` 時補字無效（會變成 ¤），要寫成 `$\geq$` 這種。
⚠️ 重建後複製過去前，先確認使用者沒在那份 pptx 上改過字、**也沒開著**（鎖檔 `meeting報告\~$...pptx`；用 `grep -F '~$'` 找，
`grep "~\$"` 在 bash 雙引號裡會變成「行尾是 ~」，找不到）。
📌 頭頂殘留的範圍「頭頂往下 25 mm」是設計時定的、沒調過；10-06 試過 10～60 mm，170 人結論都一樣（r = −0.34～−0.44，手冊 §24.2）。
門檻（皮質中位數的一半）會漏掉比它暗一點的殘留（0.20～0.30）；試過 0.3～0.6 倍結論都一樣（r = −0.40～−0.41），使用者決定維持 0.5 倍。

### 0b. 10/14 meeting 老師的紅字（下次 meeting 要交；手冊 §28.2）

老師寫在 `meeting報告\ASD_老師紅字回覆_20261014.pptx`（使用者 10-13 19:51 存檔；備份 `..._紅筆備份_20261013.pptx`）。
⚠️ **這份也不能再用 build.js 的輸出覆蓋。** 只看打字的紅字；手寫筆跡（ink）使用者說不用看。下次的簡報另開 `ASD/slides_src/2026-10-28_redpen/`（日期暫定）。

| 頁 | 老師寫的 | 狀態 |
|---|---|---|
| p12、p18 | seg 以外都當顱骨、看殘留體積；用體積估計；為何只有顱底是體積 | ✅ 10-13 殘留改用體積（`ASD/skullstrip_volume.py`，手冊 §28.3）：seg 補成「球」（closing 半徑 5 mm＋補洞），球外非零都算，不設門檻 |
| p18 | 區域體積圖 | ⏸ 使用者：老師想要一起看，先不分區 |
| p16 | 下次放 dice 數值圖 | ✅ affine、配準後的 Dice 散佈圖 |
| p18 | 不同 model 的效果 | ✅ 10-14 五個模型都做：配準後 Dice 跟殘留無關（r = +0.08～+0.12），ΔDice r = −0.16～−0.21。10-23 補 cascade_pyramid、TransMorph 共七個：cascade_pyramid 配準後 r = **+0.26**（p < 0.001，殘留多的人略高，三批同方向），簡報改說「皆未因殘留而變差」（手冊 §30.4）|
| p12 | 換乾淨的 tbet（tigerbx）看 Dice 差多少 | ✅ 10-22（手冊 §30.1）：用 tigerbx 那一套比。殘留中位數 173 vs 391 cm³（43%），100/100 位較少；mix_exp2 vs tiger_exp2（同設定的 SVF）配準都沒有因殘留變差；兩套 Dice 絕對值不能直接比（標籤不同）|
| p18 | FreeSurfer label 有沒有細分皮質 | ✅ 10-21 回答「有」：`aparc+aseg.mgz`（DK，每側 34 區）等三種，我們交付的 aseg 皮質只有一塊；殘留分析不分區，先不匯出（使用者決定，手冊 §28.2）|

🔴 **殘留的整體結論**（10-15）：影響很小、只在局部——顱頂殘留讓附近皮質配準後的 Dice 低約 0.005（厚度 r = −0.20）；整顆腦的殘留體積、30 個結構平均都看不出影響；ΔDice 的負相關有一部分是起點效應（殘留多的人 affine 起點略高）。都是相關，因果要等 tbet 對照。10-22 tigerbx 對照（§30.1）：殘留少一半以上，結論一樣。

### 0c. 10/29 meeting 老師的紅字（10/28 簡報；手冊 §32）

老師寫在 `meeting報告\ASD_老師紅字回覆_20261028_p14更新.pptx`（使用者 10-29 11:30 存檔；備份 `..._紅筆備份_20261029.pptx`）。
⚠️ **這份也不能再用 build.js 的輸出覆蓋。** 只看打字的紅字，手寫筆跡不看。

| 頁 | 老師寫的 | 要做的事 | 狀態 |
|---|---|---|---|
| p3 不同模型 | 去弄懂 p 值定義 | p 值定義、Spearman、配對 Wilcoxon、p3 的數字寫在手冊 §32.2 | ✅ 10-29 |
| p8 SynthSeg | 去頭殼用不同的方法，seg 用 FreeSurfer 切結構去 train，用不同去頭殼方式的 model | 標籤固定 FreeSurfer，只換去頭殼工具（FreeSurfer／tigerbx／SynthStrip），各訓練一顆比 Dice（以前 tigerbx 那套連標籤都換了）；先解決 aseg 怎麼搬到另兩套影像的空間 | 待辦 |
| p15 多項指標 | 加上 parameter 的大小 | 指標表加參數量一欄 | ✅ 12-02 用 `sum(p.numel())` 數好（手冊 §32.4、`models\model_params.csv`）：VoxelMorph 301,411；由粗到細 408,127；串兩顆 602,822；合併 816,254；加寬 1,197,251；DWP 重現 1,886,796；TransMorph 4,679 萬；RCN 重現 9,909 萬；ANTs 無。12/9 簡報 Part 3 兩頁（多項指標＋參數量表、參數量 vs Dice 散佈圖；`ASD/slides_src/2026-12-09_meeting/`，數字 `make_params.py` → `models\deck_charts\1209_params.json`）|
| p17 ANTs | 之後看 FreeSurfer 其他 label 檔（白質切比較細），看殘留體積 vs Dice 比較靠近哪一部分沒切乾淨 | 推測是 `wmparc.mgz`；逐區算殘留與 Dice，要請 FreeSurfer 那邊重新匯出；跟 10/14「區域體積圖」（⏸）是同一件 | 待辦（「之後」）|

📌 **10-29 使用者的下一步**（p8、p17 一起做）：先擴充資料成新的一版 v3，再用三種去顱骨（FreeSurfer／tigerbx／SynthStrip）各訓練一顆，標籤一律用 FreeSurfer（aseg；另匯出 `wmparc.mgz` 看白質分區）。
- **10-30 FreeSurfer 那邊（虛擬機）正在批次跑 SynthStrip＋SynthSeg**，做法是使用者決定的：
  - 名單 **745 位**：ASD 164、DGM 54、VNT 68、MRS 70、QUANTA 53（sub-0201～0291）、fs_subjects 233、Quanta_086~0200 103（新的一包，recon-all 7.4.1 都跑完）。**IXI 這批先不做**（FreeSurfer 還沒跑完；虛擬機上原檔只有 301 個，不是 581），但 **IXI 還是要併進 v3**（使用者 10-30）：等拿到跑完 FreeSurfer 的 IXI 再一起併、再切；網路上的資料（ABIDE 等）先不加。併好後只切一次，三套共用
  - SynthStrip、SynthSeg 2.0 的輸入都是 `mri/orig.mgz`（conform 後、有頭骨、沒偏場校正，0～255）；SynthSeg 不吃 SynthStrip 的結果，不加 `--parc`／`--robust`／`--crop`
  - 輸出在虛擬機外接硬碟 `/media/cheng/4CCCA1F2CCA1D68C/chengyun/`（還沒傳到筆電）：`synthstrip/norm/`（= orig × SynthStrip 遮罩）、`synthstrip/synthseg/`、`freesurfer_seg/<標籤>/`（aseg、aparc+aseg、aparc.DKTatlas+aseg、aparc.a2009s+aseg、wmparc，只轉格式）、`atlas/<標籤>/`、`orig/`（745 位，逐體素比對過）；全部 256³、1 mm、LIA，跟 FreeSurfer 的 norm／aseg 同一個格子 → **標籤不用搬**
  - 進度（10-30）：SynthSeg 23/745，一顆 7～9 分鐘，估計 11/3 前後跑完
  - ✅ **11-16 FreeSurfer 組、SynthStrip 組到筆電**：`data\skullstrip_compare\`（說明 `README.md`；ssh 傳過來，md5 全部相同）。**1323 位**（IXI 578 已併入，已拿掉 3 位沒掃好的 IXI）：`orig\`、`freesurfer_strip\`（orig × `brainmask.mgz` 非零處）、`synthstrip\norm\`、`freesurfer_seg\<5 種標籤>\`、`atlas\<5 種標籤>\`（256³ LIA，要用 `mri_convert -rl IXI\mni152_09c_t1_padded256.nii.gz -rt nearest` 轉到補零 atlas 的格子）、`synthstrip\synthseg\`（朋友要的，不在比較裡）。
    筆電交叉檢查（11-16）：跟 tigerbx 的 1323 位名單、所屬資料包完全相同；1323 位 × 7 種檔（orig、三套影像、tigerbx 遮罩、aseg、aparc+aseg）大小與 affine 全部跟 orig 相同；每包抽一位，三套腦內亮度都跟 orig 逐體素相同（tigerbx norm = orig × mask）。腦遮罩大小 FreeSurfer ≈ SynthStrip > tigerbx（約少 10%）
- SynthSeg 標籤是使用者的朋友要的；訓練與 Dice 照老師的設計用 FreeSurfer 標籤。SynthSeg（無 `--parc`）33 個標籤、號碼沿用 FreeSurfer LUT；FreeSurfer 有、它沒有的：30／62、31／63、77、85、251～255（胼胝體歸進 2／41）；24（CSF）範圍差很多，互比要排除。標籤表 `data\synthseg\標籤表.tsv`
- FSS_A001：使用者確認跟 ASD 的 A001 是同一人，外接硬碟上 fs_subjects 的 A001 已刪（剩 233）。10-30 使用者說筆電那份也刪：`data\fs_subjects_data` 的 norm、aseg 丟到資源回收筒，`subjects.txt`、`fs_stats\*.tsv` 刪掉那一列（剩 233）。其他副本（`fs_subjects_preprocessed_v1`、`tigerbx_data`、v2 的兩份 val）還在
- 還沒決定：
  - FreeSurfer 這組照舊用 `norm.mgz`（偏場校正＋強度正規化過）的話，跟 SynthStrip 那組（orig × 遮罩）差的不只是遮罩。要只差遮罩：三組都用 `orig.mgz` × 各自的遮罩（FreeSurfer 的遮罩取 `brainmask.mgz` 非零處），再走同一套前處理。→ ✅ **10-30 使用者已請 FreeSurfer 那邊改成 `orig.mgz` × `brainmask.mgz` 的遮罩**，三組都是 orig × 各自的遮罩、只差遮罩（FreeSurfer 組因此跟 v2 的 `norm.mgz` 不同）。⚠️ `orig.mgz` 沒做過偏場校正：我們前處理時三組都要加 `--n4`（三組一起加，條件才一樣）：在筆電做 v3 前處理時，`ASD/run_preprocess.py`（或 `preprocess_fs.py`）多加 `--n4`，線性對位之前先做 `ants.n4_bias_field_correction`（`preprocess_fs.py:523-525`）；不用改程式、不用請 FreeSurfer 那邊做；`tigerbx_preprocessed_v2` 就是這樣做的
  - tigerbx 那組：✅ **11-16 交付 1323 位**，11-17 從 `data\tigerbx_data\fs_for_vxm_1323\` 整個搬到 **`data\skullstrip_compare\tigerbx\`**（跟另外兩組放一起；說明另存一份 `README_tigerbx.txt`）（norm = orig × tigerbx 遮罩、mask、aseg（tigerbx 的 43 標籤）、dgm（tigerbx 原始 1～12，沒換成 FreeSurfer 編號），說明在 `data\tigerbx_data\README.txt` 最後一段）。
    組成：IXI 578、fs_subjects 233、ASD 164、Quanta_086~0200 103、MRS 70、VNT 68、DGM 54、QUANTA 53（名字不重複：sub-0001～0085 是 fs_subjects、0086～0200 Quanta、0201～ QUANTA）。輸入是 FreeSurfer 的 `orig.mgz`，**跟舊的 520 位（原始 .IMA 直轉）來源不同，不能混用**，舊的 `fs_for_vxm\` 沒動。
    筆電抽查（11-16）：ASD／DGM／VNT／MRS／fs_subjects 名單跟我們的 `fs_stats\subjects.txt` 完全相同；各抽一位，affine 跟 FreeSurfer 的 norm 逐元素相同（同一個 256³ LIA 格子，標籤不用搬）；mask 外的 norm 都是 0。7 位 IXI-IOP 的 tigerbx aseg 缺胼胝體前段（254／255），我們訓練、評估用 FreeSurfer 的 aseg，不受影響。**前處理要加 `--n4`**。等 FreeSurfer 組（含 IXI 的 aseg）、SynthStrip 組到齊再一起切
  - ✅ **標籤用 aparc+aseg**（11-17 使用者，老師比較喜歡）。筆電 11-17 驗證：aparc+aseg 把皮質 68 區併回 3／42 後跟 aseg **逐體素相同**（抽 5 位，各包都有），所以論文那 30 個結構的 Dice 照算、數字跟用 aseg 一樣；`preprocess_fs.py` 的 `--seg-dir` 可直接指到 `freesurfer_seg\aparc+aseg`（seg 存 int16，放得下 2035）。atlas 的 aparc+aseg 轉到補零 atlas 格子：兩個格子只差軸對調／翻轉，筆電用 Python 搬，aseg 搬完跟 `ASD\atlas_out\atlas_aseg.nii.gz` 逐體素相同，aseg／aparc+aseg／wmparc 各標籤體素數不變。tigerbx 亮度沒改：使用者 11-17 確認過
  - ▶ **11-17 v3 前處理在筆電開跑**（三組依序，每位約 17～22 秒，估計共 19～24 小時）：切分 `data\skullstrip_compare\split_v3.json`（`ASD/make_split_v3.py`，依資料包分層、seed 42：train 1061／val 131／test 131）；
    atlas 標籤 `IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz`（`ASD/make_atlas_aparc.py`）；輸出 `data\v3_{freesurfer,synthstrip,tigerbx}_preprocessed\`，npz 的 seg 是 aparc+aseg（110 種標籤）；指令在 `log\v3_preprocess_script.txt`、紀錄 `log\v3_preprocess_<組>.txt`。
    試跑 A001、IXI002 × 3 組都正常（標籤 110 → 110）。
    ⏸ **11-17 晚使用者要關機**：FreeSurfer 組跑完後停下，SynthStrip、tigerbx 兩組**還沒開始**；之後照 `log\v3_preprocess_script.txt` 的指令各跑一次（每組約 7 小時）。
    同日改程式（使用者同意）：`test_dice.py` 加 `--merge-cortex`（＋標籤 ≥ 1000 沒加旗標就停），`check_dataset.py` seg 上限 255 → 14175；驗證：舊資料 baseline 跟以前逐值相同、v3 兩位跟獨立計算相同（30 個結構）、防呆兩種情況都擋下。v3 評估一律加 `--atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex`
    ✅ **11-18 三組前處理都跑完**：都是失敗 0，train 1061／val 131／test 131。SynthStrip 那組 07:54 跑完；tigerbx 那組中途因為筆電重開機停過一次，從第 926 位接著跑（先確認停下時正在處理的那位沒有留下沒寫完的 npz），後段紀錄在 `log\v3_preprocess_tigerbx_part2.txt`。三組共約 30 GB，搬到 AI 照 `ASD/指令_v3_skullstrip.md` §0
  - ✅ 三組共用同一個 affine 還是各自算 → **各自算**（11-04 使用者）：每一路用自己的去頭殼影像算 affine，同實際使用情況。示範 3 位 × 3 路（`ASD/slides_src/2026-11-11_meeting/p1_demo_preproc.py`）：affine 的體積縮放 tigerbx 每位都最大（VNT045 FreeSurfer 1.26／tigerbx 1.29／SynthStrip 1.24），差 2～6%（殘留越多、縮放越小）；affine 後 Dice 差 ≤ 0.014 → 三路的差異會包含殘留造成的 affine 差異
  - ✅ **11-22 FreeSurfer、SynthStrip 兩顆帶回**（test 131 位；`v3_freesurfer_exp6` 第 430 輪、`v3_synthstrip_exp6` 第 500 輪，val 最高）：30 結構 Dice **0.8128 vs 0.8130**（FreeSurfer 較高 58/131，p = 0.41，打平；affine 0.6883 vs 0.6879；HD95 2.35 vs 2.34）。
    殘留中位數 FreeSurfer 440、SynthStrip 354、tigerbx 197 cm³（tigerbx 131/131 位最少）；被遮罩切掉的有標腦極少（中位數 0／0.08／0.67 cm³，多在顱頂 postcentral）。
    皮質 68 區（`ASD/v3_parcel_residue.py`）：同一位受試者比兩套，**哪一套在某區旁的殘留較多，那一套在該區的 Dice 較低**，12 區 FDR 顯著（背外側 10 區：superior parietal、caudal／rostral middle frontal、supramarginal、lateral occipital、postcentral；另兩側 entorhinal），L superior parietal 最強（r = −0.51）；反向 3 區都在內側（paracentral、R medial orbitofrontal）。
    ⚠️ 同一套工具內「殘留 vs Dice」會混到萎縮（腦溝寬於 10 mm 時溝裡的 CSF 在 5 mm 補成的球外，被算成殘留；bankssts、insula 就是這樣），所以用兩套之間的比較。顳極 FreeSurfer 較高（123/131）跟殘留、切除都對不上，原因未明。11-23 每人連線圖：12 區中 11 區超過一半的人「殘留較多那套 Dice 較低」（L superior parietal 98/131；L entorhinal 反向 37/131，FreeSurfer 在該區本來就高），兩套差最大也 ≤ 0.03。11-23 改用事先依位置選的 32 個表面分區（外側面看得到的，不看 Dice）：26 區是殘留較多的那套 Dice 較低，131 位裡 91 位在自己的 32 區中超過一半如此（p < 0.001），但平均 Dice 只差約 0.004（0.642 vs 0.646）；例外在顳葉外側（middle／superior temporal）與 pars opercularis。顱底、內側的區方向不一致（temporal pole、entorhinal、paracentral 相反）。結果放進 11/25 簡報 Part 1（11 頁）
  - 🔴 **11-19 使用者改成直接跑速度場（老師比較喜歡 SVF）**：設定同 **mix_exp6**（`--image-loss ncc --lambda 1.0 --int-steps 7 --int-downsize 1`，跟 `log\mix_exp6_script.txt` 逐項對過，只差輪數 500），實驗名改成 `v3_{freesurfer,synthstrip,tigerbx}_exp6`；位移場那三顆（`_exp3`）沒跑過、先不跑。AI 上單獨跑每步約 1.84 秒（mix_exp5 實測）→ 一顆約 26 小時、三顆約 3.2 天。下面兩行是 11-04、11-17 的舊決定，留著當歷史
  - （舊）三組的模型 → **VoxelMorph 原論文設定**（11-04 使用者：「先跑 voxelmorph 原論文設定」）：同 mix_exp3（官方 repo `voxelmorph-code/scripts/torch/train.py`，`--image-loss ncc --lambda 1.0 --int-steps 0 --int-downsize 1`，250 輪 × 100 步 = 2.5 萬步；論文約 15 萬步）。11-04 再確認：**先跑位移場**（不跑速度場；作者的速度場版 VoxelMorph-diff 是機率式 MSE＋KL，PyTorch 版做不到，見 `文獻/對位模型文獻筆記.md` §6）；老師要 SVF 時再加跑 mix_exp6 設定。訓練量可能改成論文的 15 萬步（約 2.6 天／顆），使用者說之後再定
  - ✅ **訓練量 500 輪（5 萬步）**（11-17 使用者）：mix_exp3 第 250 輪 val 還在爬（每 50 輪平均 0.7934 → 0.7970 → 0.7990）、訓練資料變 2.5 倍；AI 上一顆約 21 小時、三顆約 2.6 天（位移場時的估計）。操作單 `ASD/指令_v3_skullstrip.md`，實驗名當時是 `v3_{freesurfer,synthstrip,tigerbx}_exp3`（11-19 改成 `_exp6`）。AI 排在 B3、B4 之前（使用者 11-17 確認）。✅ 評估要用的 `test_dice.py --merge-cortex`、`check_dataset.py` 放寬標籤上限，11-17 已改（見上面 ⏸ 那段）

### 0d. 11/25 meeting 老師的紅字（11-27 使用者告知）

老師寫在 `ASD\slides_src\2026-11-25_meeting\deck.pptx`（11-25 12:05 存檔；備份 `deck_紅筆備份_20261125.pptx`，同資料夾）。
⚠️ **這份不能再用 build.js 的輸出覆蓋。** 只看打字的紅字（另有一筆手寫 ink，不看）。開會用的是 `deck.pptx`（tigerbx 的 Dice 還沒放進去；`deck_tigerbx.pptx` 是後來的版本）。

| 頁 | 老師寫的 | 我們的理解（要做的事）| 狀態 |
|---|---|---|---|
| p1 標題頁 | BA Plot | 兩種方法互比改畫 Bland–Altman 圖（每位受試者：x = 兩套的平均、y = 兩套的差，加平均差與 ±1.96 SD 線），跟 p12「不要用人數比」是同一件 | ✅ 11-27 `ASD/v3_ba_deep.py` → `models\skullstrip_check\v3_ba\`（30 結構 BA、三群區域 BA、每區平均差＋95% CI）；12/9 簡報第 3、4 頁（`make_ba.py`，投影片版、不寫人數）|
| p7 整體配準 | 把 voxelmorph 換成傳統方法，去看看會不會被殘留體積影響，可以用 SyN、SPM | 三種去頭殼的 test 131 位各用傳統方法配準（ANTs SyN：`ASD/ants_syn_baseline.py`，每位約 37 分鐘 CPU → 3 × 131 位約 240 小時；SPM：筆電有 MATLAB R2021a、沒有 SPM12），再做同樣的殘留 vs Dice 分析 | ▶ 11-27 使用者：先只做 SyN、放 AI 的 CPU。`ants_syn_baseline.py` 加 `--merge-cortex`、`--save-seg-dir`（commit 93976ac）；AI 的 CPU（Xeon E5-2630 v4）太慢 → 使用者：AI 只跑 freesurfer；tigerbx 在筆電跑；synthstrip 在新加的「5060ti」那台跑（`ssh 5060ti`，Core Ultra 7 265，18 執行緒）。🔴 **11-29 更正**：AI 的 freesurfer 11-27 20:40 就停了（寫暫存檔失敗，推測 C 槽滿了），只做完 1 位；之前寫的「預計 12/6」沒查證，是錯的。▶ **11-29 起的分工**：5060ti 排程 `chengyun_ants_v3_queue`（沒有時間上限）先把 synthstrip 做完、再自動接 freesurfer（11-29 09:49 synthstrip 64/131，每位約 33 分鐘；freesurfer 估 12/3～12/4）；tigerbx 留在筆電（11-29 晚 75/131，接著跑，每位約 34 分鐘，估 12/1 清晨）；AI 不再跑 ANTs。輸出 `models\ants_syn_v3\<組>\`，過程與指令 `log\ants_syn_v3_script.txt`。SPM 之後再說。▶ **12-02 分析開工**（`ASD/v3_ants_residue.py` → `models\skullstrip_check\v3_ants\`；新程式，現有的 `v3_parcel_residue.py`、`v3_ba_deep.py` 沒改；殘留沿用 VoxelMorph 那次的，ANTs 皮質 68 區存 `v3_parcels\<工具>_ants.csv`）。先做 SynthStrip − tigerbx：ANTs 也被殘留影響，而且比 VoxelMorph 明顯——表面 32 區 Dice 差 −0.0094（VoxelMorph −0.0055）、其他皮質 −0.0049（−0.0013）、深層灰質 +0.0008（+0.0001）；68 區「殘留差 vs Dice 差」顯著負相關 ANTs 22 區、VoxelMorph 15 區、兩者都有 10 區，兩方法 68 區的 r 相關 +0.60（L superior parietal 兩者都最強，r −0.72／−0.74、斜率都約 −0.006／cm³）；ANTs 另外在顳葉內側／顳極（entorhinal、temporal pole）受影響，VoxelMorph 沒有。30 結構平均 ANTs 比 VoxelMorph 低約 0.006（SynthStrip 0.8066 vs 0.8130、tigerbx 0.8072 vs 0.8131）。FreeSurfer 組 12-04 做完再跑一次。✅ **12-04 FreeSurfer 組 ANTs 做完（5060ti，06:08，131/131），三組一起分析**：30 結構 ANTs FreeSurfer 0.8062／SynthStrip 0.8066／tigerbx 0.8072（都比 VoxelMorph 低約 0.006）；ANTs 三套之間有小而顯著的差、順序同殘留（FS − TB −0.0010、SS − TB −0.0006、FS − SS −0.0004，p ≤ 0.044），VoxelMorph 都看不出差（p ≥ 0.37）。表面 32 區 ANTs 受殘留的影響約 VoxelMorph 的 1.7～1.8 倍（FS − TB −0.0108 vs −0.0060）；其他皮質 36 區 ANTs 也被拉低（FS − TB −0.0046、SS − TB −0.0049），VoxelMorph 沒有。68 區顯著負相關 ANTs 26／18／22 區、VoxelMorph 12／10／15 區，兩方法的 r 相關 +0.58～+0.60；L superior parietal 兩者都最強；temporal pole（三對、兩側都顯著）、entorhinal（4/6）、superior frontal（有 FreeSurfer 的兩對）主要是 ANTs。5060ti 的兩個排程 12-04 已刪 |
| p12 32 個表面分區 | 不要用人數比；也可以去看深層區 | 「殘留最多／Dice 最高各幾位」改成連續的比較（BA 圖／配對差）；另看深層結構（視丘、尾核、殼核、蒼白球、海馬、杏仁核等，aseg 的皮質下結構） | ✅ 11-27 同上：深層灰質用 30 結構裡的 7 對（accumbens 不在裡面）。三套在深層灰質的平均都沒有差（平均差 ≤ 0.0001），旁邊幾乎沒有殘留；但個別結構有 ±0.002～0.007 的小差、方向不一（不是殘留造成的 → 兩套之間差這麼多不能歸給殘留）。表面 32 區：tigerbx 比 FreeSurfer、SynthStrip 都高約 0.006（110/131 位），FreeSurfer vs SynthStrip 平均沒差（p = 0.92）。12-02 各腦區 Dice 圖（表面 32 區＋深層灰質，三套並列、附殘留量）：tigerbx 在 32 區殘留都最少、28 區 Dice 最高（平均 0.6439／0.6444／0.6499），深層灰質平均相同。老師口頭「挑幾個殘留影響明顯的區分析」：使用者選「三對方法至少兩對顯著」→ 11 區（都在表面 32 區），斜率中位數 −0.0019 Dice／cm³，33 組中 27 組 95% CI 全 < 0；挑區與分析同一批資料＝描述性。12/9 簡報 p2～p4 |

🟢 **aseg vs aparc+aseg 併皮質**（11-27，1323 位全部比）：1322 位逐體素相同；只有 MRS0100-3（train）差 5 個 voxel（aseg 是 42、aparc+aseg 是 0）→ 用 aparc+aseg 併回 3／42 跟直接用 aseg 算的 Dice 相同，不用重做前處理。

### 1. ✅ 接入 FreeSurfer 標籤 —— 已完成（前處理 → 訓練 → Dice → 視覺化）

> 🔴 **程式已經寫好了，不要重寫。**
> **完整操作細節在 `ASD/ASD相關手冊.md`**，先讀那份；程式是 `ASD/` 底下這兩支。

| 檔案 | 狀態 |
|---|---|
| `ASD/preprocess_fs.py` | ✅ 已完成 |
| `ASD/verify_seg_transform.py` | ✅ 已完成**並實測通過 6/6** |

`preprocess_fs.py` 已實作：
- 不做 N4、不做去顱骨（FreeSurfer 的 `nu.mgz` / `brain.mgz` 已處理過），保留 `--n4` / `--brain-extract` 可強制開啟
- aseg 用**與影像完全相同**的 Affine 變換 + 最近鄰內插搬過去，搬完若出現非整數值直接 raise
- **切分以「受試者」為單位**，歸戶規則做成外部設定檔 `--group-map`（TSV）
- 內建排除清單 `['A043', 'T085', 'A012', 'T065']`
- `--dry-run`（只看歸戶與切分）、`--only <subject>`（先驗 1 顆）、輸出 `split.json`
- 🔒 **執行閘門**：沒有 `--list-is-final` 時**拒絕批次執行**（exit code 2）

**已驗證的事實**（`verify_seg_transform.py`，ANTsPy 0.6.3）：
用同一個 `reg['fwdtransforms']` 把影像與標籤都以 nearestNeighbor 搬過去，
再把搬完的影像重新量化、與搬完的標籤逐 voxel 比對 → **0 / 8,257,536 不一致**。
反證：改用 `linear` 會捏造出 1,536,912 個原標籤集裡沒有的值。

**訓練端相容性也已驗證**：npz 有 `vol` + `seg` 兩個 key 時，
`voxelmorph/py/utils.py:63` 走 `npz[np_var]`（`np_var` 預設 `'vol'`），會正確取到 `vol` 不會拿到 `seg`。
`train.py` 用預設值實跑 2 epoch 正常。**VoxelMorph 那邊不用改。**

**✅ 已解決的**：
- **混掃描全面檢查**：2026-08-23 完成，167 個資料夾、**異常 0**，
  167 × 192 = 32,064 與實際檔案數完全閉合。閘門條件已滿足。
- **最終清單**：167 顆，已複製一份到 `ASD/subjects_final.txt` 進版控。
- **影像來源**：使用者選 `norm.mgz`（不是 `brain.mgz`），167 顆全體一致。

**✅ 前處理已完成（2026-08-23）**：
資料已落地 `data/ASD_data/norm`＋`aseg`（各 167 個，285 MB），
批次前處理跑完 **0 失敗、0 個標籤消失**，輸出 `data/ASD_preprocessed_v1/`
（切分當下 train 150 / test 17；**A016_1 於 QC 後移出 → 實際訓練 149 / 17**，**1.28 GB**）。

**個案**（排除清單、檔頭比對、要問老師的事）：📁 **個案紀錄見 `D:\MyHome\MRI\FreeSurfer\docs\個案筆記.md`**（四包資料唯一的一份，2026-09-17 整併）。
ASD 現行清單 164（train 148 / test 16）。以下「前處理已完成」「149 / 17」等段落是 167 顆清單時期的記錄，保留當歷史。

**清單**：
```
D:\MyHome\MRI\FreeSurfer\docs\ASD_可用清單_FINAL.txt   ★ 最終版（167 個）
D:\MyHome\MRI\FreeSurfer\docs\ASD_全部資料夾清單.txt   （170 個，含壞掉的）
```
⚠️ 舊的 `ASD_可用清單_暫定.txt`（166）**已被刪除**，不要再引用。

用 FINAL 清單 + `--grouping none` 的實跑結果：
**167 個掃描 → 167 位受試者，train 150 人/150 掃描、test 17 人/17 掃描，無人橫跨。**
之後 A016_1 於 QC 移出訓練集，**實際訓練是 149 / 17**。

**✅ Dice 評估腳本已完成：`ASD/test_dice.py`**（三種模式：`--baseline` / `--model` / `--model-dir`）。
視覺化是 `ASD/visualize_dice.py`。用法見 `ASD/ASD相關手冊.md` §13。

用的是 `voxelmorph-code/data/labels.npz`
（已實際載入確認：30 個 FreeSurfer 標籤 ID，`int64`）：
```
[2, 3, 4, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24,
 28, 31, 41, 42, 43, 46, 47, 49, 50, 51, 52, 53, 54, 60, 63]
```
這正好對應論文 Table I 的 30 個結構（收錄標準：在所有測試受試者中體積都 ≥ 100 voxel）。

---

### 2. 🔴 修正 λ 並重跑 NCC 實驗

見「超參數」節。目前所有 NCC 實驗的正則化都形同虛設。
建議在 v3 資料上跑 λ = 0.5 / 1 / 2，與 exp6（作者預設 MSE）對照。

---

### 3. NCC patch size 系統性比較（**一次都還沒做過**）

`train_NCCPatchSize.py` 存在但從未使用。要做的話：
在**同一份資料（v3）+ 同 λ** 下跑 `--ncc-win 5 / 7 / 9`。

---

### 4. （備案）SynthSeg 產生偽標籤

若 FreeSurfer 那批資料延宕，可用 `mri_synthseg` 幾分鐘/張產生 seg 先把 Dice 流程打通。

⚠️ **標籤方法不一致本身就是 confound**：若 IXI 用 SynthSeg、ASD 用 aseg，
兩邊的 Dice **不能直接比較**（差異裡混雜了「配準品質」與「兩套分割方法」，分不開）。
規則：**在哪一批算 Dice，那批就要用同一套標籤方法。**

FreeSurfer 端建議的兩段式設計（**尚未定案，決定權在使用者與老師**）：
- 第一段：IXI 上 train + test，標籤統一用 SynthSeg → 主結果，cohort 一致
- 第二段：ASD 當 **external validation**，明講是跨 cohort / 跨機器

---

### 5. 改架構：一次加一種「對位專用的設計」（2026-10-06 使用者決定先這樣做）

文獻依據見 `文獻/對位模型文獻筆記.md` §3、§6、§7：換方塊（Transformer／Mamba）幫助不大，
有用的是「重複修正」「由粗到細」「兩張影像各自抽特徵」「比對」這類對位專用的設計。

- **規則**：每次只改一個地方，其他都跟 mix_exp6 一樣（速度場、全尺寸、λ 1、mixed_v2、250 輪、val 挑 epoch）；
  也跟 mix_wide_vel 比「改結構 vs. 單純加寬」
- **第 0 步**（不訓練、試水溫）✅ 10-06：現成模型連跑 2～3 次、位移接起來再算 Dice，`ASD/test_multipass.py`（手冊 §25.1）。
  三顆都是跑 2 次 **51/51 變好**（+0.008～0.009），跑 3 次反而變差：mix_exp6 0.8051 → **0.8136**、mix_exp3 0.8061 → 0.8147、
  mix_wide_vel 0.8111 → **0.8188**。擠爆：速度場每人 0.1 → 43 點（加寬 25 點）。**mix_exp6 跑兩次就贏 mix_wide_vel**（+0.0025，38/51，跟正式 test 結果比）
- **第 1 步**：串兩顆 = **mix_cascade**（照 RCN，ICCV 2019：各自的權重、一起訓練、相似度只看最後、每顆都罰平滑）。
  10-06 程式寫好、驗證通過（`ASD/verify_cascade.py` 四項；手冊 §25.2），操作單 `ASD/指令_mix_cascade.md`。
  顯存外插 16.9 GB（要 `set ... per_process_memory_fraction:0.85`）。✅ **10-11 帶回：0.8156**（val 挑 epoch 170），見上面第 7 點與手冊 §27.1
- **第 2 步**：由粗到細 = **mix_pyramid**（`VxmPyramid`：兩張影像各自抽特徵、解碼器從 1/16 起每一層都出形變、先把移動影像的特徵拉過去再修；
  參數 41 萬）。10-06 程式寫好、驗證通過（`ASD/verify_pyramid.py`，含平移測試；手冊 §25.3），操作單 `ASD/指令_mix_pyramid.md`。
  顯存外插 9.7 GB，約 19 小時（筆電公平量：比一顆慢 1.49 倍；串兩顆 1.89 倍）。**一次只跑一顆**。✅ **10-13 帶回：0.8149**（val 挑 epoch 245），跟 mix_cascade 打平，見上面第 7 點與手冊 §28.1
- **兩個疊在一起** = **mix_cascade_pyramid**（`--arch cascade --stage pyramid`：串兩顆、每一顆都由粗到細；2 × 2 的最後一格）。
  10-06 程式寫好、驗證通過（`verify_pyramid.py` 第 5～8 項；手冊 §25.4），操作單 `ASD/指令_mix_cascade_pyramid.md`。
  顯存 19.0 GB（`set ...:0.9`；不夠就加 `--grad-checkpoint`，數字一樣、顯存一半、慢 1.24 倍），約 37 小時。
  **建議等 mix_cascade、mix_pyramid 都有進步再跑** → 兩顆都有進步，📌 **10-15 使用者確認已在 AI 上跑**
- **下一顆（10-16 使用者決定）**：mix_pyramid 接著訓練到 500 輪 = **mix_pyramid_500**（val 最佳在第 245／250 輪，可能還沒練完）。操作單 `ASD/指令_mix_pyramid_500.md`；等 mix_cascade_pyramid 跑完再開始。筆電實測從 0245.pt 接著練正常（第一步 loss −0.2406，跟原本最後一輪同水準；顯存實際 9.6 GB）。⚠️ `run_train.py --resume` 會用寫入模式重開 `log\<實驗名>.txt`，用原本的名字續跑會蓋掉舊 log → 一律換新名字
- 🔴 **10-21 照原作程式補細節、重跑三顆**（手冊 §29；使用者：「要先看過他們原始碼再寫自己程式」「該重跑就重跑」）：讀了 RCN、DWP（Jian et al., github.com/BailiangJ/rethink-reg）、Dual-PRNet++ 的程式。**我們的 pyramid 結構上是 DWP**（共用 encoder＋帶上一層特徵的 decoder），不是 Dual-PRNet → 引用改成「採 DWP，概念源自 Dual-PRNet」。補上：cascade 照 RCN（每顆輸出 ×1/n、串接的 warp 取邊界值，`--rcn`）；pyramid 照 DWP（合成時 δ detach、粗的層 1/16、1/8、1/4 也算影像項＋平滑項、權重 1/16～1/4，`--dwp`）；backbone、loss、λ、SVF 維持 mix_exp6。新實驗名 mix_pyramid_dwp／mix_cascade_rcn／mix_cascade_pyramid_rcn_dwp，操作單 `ASD/指令_mix_rcn_dwp.md`，舊的三顆保留；`verify_rcn_dwp.py` 驗證舊模型改前改後逐 voxel 相同。📌 回來後換掉 10/28 簡報的三顆：改 `ASD/slides_src/2026-10-28_redpen/deck_models.json`，照同一夾的 `換模型.md` 補算、重跑，標題結論與講稿數字要人工重看
- 📌 **10-12 對照過原論文的程式**（RCN、Dual-PRNet，只讀；手冊 §25.5）：核心設計都對上；差異是 RCN 每段輸出乘 1/n、Dual-PRNet warp 特徵時切斷梯度與訓練技巧（暖身、梯度裁剪）。使用者決定程式先不改
- 🔴 **10-28 新方法的第一步改成「照原作程式重現」**（使用者：「第一步是去重現他們的程式，之後熟悉了再去加入我們自己的想法」「逼不得已要改的設定，我們才去動他們的原始碼」；手冊 §31）：
  DWP（期刊版 γ = 0）、RCN（翻成 PyTorch）、TransMorph、TransMorph-diff 都寫好、筆電試跑過，`ASD/指令_reproduce.md`。DWP 訓練量 10-30 定案：60 輪（25,080 步 ≈ 原作 25,000 步）（`--nondeterministic` 實際沒生效，被原作 `set_seed()` 改回 True，11-02 發現；AI 約 29 小時）。上面這些 mix_cascade／mix_pyramid 系列是舊設定（照原作機制、訓練對齊 mix_exp6）。
  合併模型、對齊 mix_exp6 的比較屬第二步。RCN 10-30 定案：VTN 3 顆（論文放出的腦部模型；先開跑的 VoxelMorph 2 顆停掉）、`--round 5000 --save-every 1000` = 2.5 萬步 × batch 4（權重更新次數同其他模型；看過的影像對數是其他模型的 4 倍、原作的 1/4），實際約 16 小時（`models\orig_rcn_vtn3`）。
  ✅ **11-02 兩顆帶回（手冊 §31.11，對照組用 mix_exp3）**：RCN 0.7602，51 位全低於 mix_exp3（0.8062），不是練不夠也不是 overfit；只有它的小腦低於 affine（白質 0.717 → 0.640、體積 1.72 倍）。MNI152 的小腦、腦幹比 51 位受試者都亮，推測是亮 atlas 加全域相關係數造成（未驗證）。DWP 0.8104（val 掃完 60 顆挑第 32 輪；第 51 輪 0.8092），高於 mix_exp3（37/51，p < 0.001），小腦正常（0.824、體積 1.02 倍），順序跟論文一致。
  ✅ **11-03 RCN 換真人 atlas `sub-0036` 帶回**（操作單 B2，手冊 §31.11）：0.6499 → 0.7976（51/51），沒有結構低於 affine；小腦白質 0.736 → 0.819（50/51）、體積中位數 1.12 倍；每多串一顆 Dice 都上升（0.723 → 0.772 → 0.798）。兩顆 RCN 都是受試者小腦越暗（跟大腦白質比）被撐得越大（Spearman r = −0.75／−0.73），MNI152 的小腦比 51 位都相對亮 → 支持「atlas 亮度跟受試者不同＋全域相關係數」的推論；換 atlas 也一起換了形狀與標籤來源，仍不是證明。標準答案不同，不能跟 mix_exp3、DWP 比高低。待做：RCN 程式跑 VoxelMorph（B3）。
  📌 **11-02 使用者決定第二步先做**：RCN 只把相似度換成局部 NCC（`models\rcn_vtn3_ncc`，操作單 `ASD/指令_rcn_ncc.md`；`rcn_torch.py` 加 `sim` 參數，預設＝原作；改了 loss，論文上不能再叫 RCN）
  ✅ **11-04 帶回**（手冊 §31.11）：test **0.7894**（val 挑第 12,000 步），比原作 RCN +0.029（51/51），仍低於 mix_exp3（3/51）、DWP（0/51）。**小腦修好了**：小腦白質 0.640 → 0.810（affine 0.717，0/51 低於 affine）、體積 1.72 → 1.02 倍 → 跟換真人 atlas 那次從兩邊指向同一原因（亮 atlas＋全域相關係數）。剩下的差距在大腦皮質（0.690 vs mix_exp3 0.771）、大腦白質（0.820 vs 0.868），51/51 都較低。訓練不穩：每隔數千步相似度突然掉到接近 0、平滑項與 affine 損失暴增，之後再慢慢回來（val 第 17,000 步 0.339）；每步 4.5 秒、31.7 小時
  📌 **11-04 使用者決定下一顆**：RCN 原作設定不動，只把 VTN 換成 RCN 程式自己的 VoxelMorph × 3（`models\orig_rcn_vxm3`，操作單 `ASD/指令_reproduce.md` B4；原作本來就有 `-b VoxelMorph`，不用改程式）。**同日改成先跑 B3（1 顆，`models\orig_rcn_vxm1`）看會不會壞掉，再跑 B4**。**11-05 B4 改成串 2 顆**（`models\orig_rcn_vxm2`；跟 mix_cascade 同樣顆數，可比原作程式 vs 我們的實作；跟 VTN × 3 同時差網路與顆數；AI 上 10-30 停掉的同名資料夾要先改名）。
  📌 **11-05 第二步路線暫定「同一套訓練方式的 2 × 2」**（手冊 §31.12）：四格都用 VoxelMorph 原作訓練程式＋mix_exp3 設定，`mix_exp3`／`vxm_casc2`（＋RCN 串 2 顆，`--rcn`）／`vxm_pyr`（自己寫的由粗到細 `VxmPyramid`，`--dwp`；使用者選的，不用 DWP 原作網路）／`vxm_pyr_casc2`。就是舊的 2 × 2 把底子從 mix_exp6 換成 mix_exp3，同一支程式、每格只差速度場 → 位移場，不用寫新程式。命名規則 `底子程式_加了什麼`，名字一律照 §31.12 的表。
  🔴 **同日改走速度場**（使用者：老師比較喜歡 SVF；手冊 §31.14）：2 × 2 的底子用 mix_exp6，四格就是已有的 mix_exp6／mix_cascade_rcn／mix_pyramid_dwp／mix_cascade_pyramid_rcn_dwp，上面三顆位移場的不跑；`mix_pyramid_dwp` 的平滑項保留（逐層罰速度場，跟 DWP 罰最後位移場不同，簡報要寫明）。開跑前重讀兩篇原文與程式的逐項對照在手冊 §31.13。
  📌 **第一目標：合併版 mix_cascade_pyramid_rcn_dwp 為什麼變低**。val 第 150～250 輪平均：舊合併 0.8134 vs 新合併 0.8107（單獨那兩組開不開 `--rcn`／`--dwp` 只差 ≤ 0.0005）；訓練影像項從頭就較差。但沒量過換隨機起點的差距 → 先把舊的 mix_cascade_pyramid 原封不動再練一次，再決定要不要做消融。✅ 使用者同意，操作單 `ASD/指令_mix_cascade_pyramid_ablation.md`（第 1 顆 `mix_cascade_pyramid_rep2` → 視結果第 2 顆 `_rcn`、第 3 顆 `_dwp`；排在 B3 之後、B4 之前；筆電小尺寸試跑三種開關組合都正常；程式沒改）。RCN 版 VoxelMorph 一顆 300,547 參數，跟 mix_exp3 幾乎同一個網路（差在解碼器第 5 層放在 1/2 解析度、LeakyReLU 0.1）；平滑項同樣權重 1，RCN 罰得是 VoxelMorph 的 1.5 倍（係數 1/2 vs 1/3）
  ✅ **11-07～11-13 消融帶回**（手冊 §31.14.1）：rep2 0.8198（下降是真的；重練一次 test 差 0.0006、配對檢定仍 p = 0.016 → 差 0.001 左右的結論都不能當真）、只開 `--rcn` 0.8200（不是 RCN）、只開 `--dwp` 0.8161（**是 DWP**；`--dwp` 放在單獨的 pyramid 上不會變差，問題在合併時的規則）。拆兩級（§31.14.2，`ASD/analyze_combo_ablation.py`）：有 `--dwp` 的兩顆第 2 級在 1/16 層動 0.34～0.37 mm（其他 0.12～0.20）、細層少動，第 1 級多動（3.04～3.11 vs 2.75～2.85 mm）；平滑項一直較高（0.016 vs 0.0145）。只開 `--rcn` 的訓練影像項從頭就較差、Dice 卻不變 → 訓練影像項不能當 Dice 下降的證據。
  📌 **11-13 使用者選「選項 1」**：第 4 顆 `mix_cascade_pyramid_dwp_ms1` = `--dwp`，但 ④ 粗層 loss 改加在**第 1 級**（新選項 `--dwp-ms-stage first`；`arch.py` `VxmCascade.forward` 加 `levels_stage`、`train_arch.py`／`run_train.py` 加參數，預設 = 以前的行為，筆電驗證通過；手冊 §31.14.3）。操作單第 4 顆
  ✅ **11-17 第 4 顆帶回**（手冊 §31.14.4）：test **0.8196**（val 挑第 195 輪；val 第 150～250 輪平均 0.8143，五顆裡最高），比只開 `--dwp` 高（50/51，p < 0.001），跟不開（rep2 0.8198，p = 0.40）、只開 `--rcn`（0.8200，p = 0.34）打平；folding 每位 75 個（腦內）。→ **合併版變低的主因是 ④ 放錯級**（③ detach 留著沒關係），事先定的判讀規則選「這顆就是修好的版本」。回來最多的是脈絡叢、腦脊髓液、小腦白質；蒼白球反而低 0.008～0.009。訓練 31.6 小時。
  ⚠️ 這顆只開 `--dwp`。照兩篇原作的合併應是 `--rcn --dwp --dwp-ms-stage first`（沒練過）；`--rcn` 在合併版上沒有影響（0.8200 vs 0.8198），預期相同但沒驗證。2 × 2 最後一格用哪一顆，等使用者決定
  ✅ **11-29 第 5 顆（完整合併）帶回 0.8188**，照挑選規則沒選上，**合併版定案用只開 `--rcn`（`mix_cascade_pyramid_rcn`，0.8200）**；合併版比單獨的 cascade、pyramid、原版都好（手冊 §31.14.5、§31.14.6）。
  📌 **11-30 下一步**：拿這個設定練 v3 FreeSurfer 那組 = `v3_freesurfer_cascade_pyramid_rcn`（500 輪、約 52 小時；操作單 `ASD/指令_v3_skullstrip.md` 第 7 節），跟 `v3_freesurfer_exp6`（0.8128）比，看訓練資料多 2.5 倍、test 131 位時合併版的優勢還在不在。另兩套去頭殼要不要也練合併版，等這顆回來再決定（三顆約 8 天）
  📌 **12-02 使用者：之後資料換成 v3，2 × 2（原版、cascade、pyramid、合併版）都在 v3 上重練**。原版＝`v3_freesurfer_exp6`（設定一字不差，不重練）；補 `v3_freesurfer_pyramid`（`--arch pyramid`，**不開 `--dwp`**：使用者選，跟合併版裡的 pyramid 同一個元件，四格只差有沒有 cascade／pyramid）、`v3_freesurfer_cascade_rcn`（`--arch cascade --stage vxm --rcn`）。操作單 `ASD/指令_v3_skullstrip.md` 第 8 節；排在合併版 val、test 之後，先 pyramid（約 31 小時）再 cascade（約 54 小時）；⏸ 合併版練完之後 AI 換朋友用（12-02 使用者），這兩顆什麼時候練、在哪台練還沒定；▶ 12-04 使用者：8-A pyramid 改在 Colab 練、不省顯存（`ASD/指令_colab.md`），cascade 那顆還沒定。⚠️ v3 的 pyramid 格對應 mixed_v2 的 `mix_pyramid`，不是簡報上的 `mix_pyramid_dwp`
- 🔴 **老師可能不希望改架構**（使用者 10-06 說到時候會講）：所有改動做成「加上去的」——新檔案＋`--arch`，
  不給 `--arch` 就是原本的 VoxelMorph，現有的訓練、評估、結果都不受影響；要撤掉時整組拿掉即可

---

## 舊文件的已知錯誤（尚未修正）

以下問題**都還沒改**，改之前請先問使用者。來源：`前一AI擔心的/前一AI擔心的.md`（我已逐項複驗）。

### `IXI/ixi相關手冊.md`（停在 v2）

| 位置 | 問題 | 嚴重度 |
|---|---|---|
| §6.1 表格 | 把「裁切 cropping」標成 ❌「可能砍到腦組織邊緣」——但 **v3 現行做法就是 `--method crop`**，照做會退回 v2 | 🔴 最危險 |
| 全篇 | 沒有 v1/v2/v3 的概念；atlas 檔名寫 `atlas_mni152_09c.nii.gz` / `_resize.npz`，**兩個都不存在** | 🔴 |
| 全篇 | **完全沒有「atlas 版本必須與資料版本一致」這條鐵則** | 🔴 |
| §4.5 參數表、§6 常見問題 | 還在教 `preprocess_ixi.py --target-shape`，**現在會直接報 unrecognized argument** | 🔴 |
| §5.1 | 訓練指令寫 `--datadir`（實際是位置參數），且 PowerShell 區塊用 `\` 換行（該用反引號） | 🟡 |
| §9.3 | 建議「自己去 train.py 加 --ncc-win」——`train_NCCPatchSize.py` 早就存在 | 🟡 |
| §7 | 結構過舊：`verify_orientation.py` 等三支已移到 `IXI/verify/`；缺 `NPZtoNII/`、`orientation_verify/`、`preprocess_vis/` | 🟢 |
| 4 處 | `test.py` → 應為 `test_oasis.py` | 🟡 |

### `VoxelMorph_PyTorch_實作指南.md`（最舊，停在 OASIS 時期）

| 問題 | 說明 |
|---|---|
| **整份是 Linux 語法** | `source vxm_env/bin/activate` → 應為 `.\vxm_env\Scripts\activate` |
| **腳本全部改名了** | `test.py`→`test_oasis.py`/`test_ixi.py`；`batch_test.py`→`batch_test_*.py`；`visualize_registration.py`→`visualize_reg_*.py`（16 處提到 `test.py`）|
| ~~**`train_avg` 說明錯誤**~~ | ✅ **2026-09-30 已改（指南 §2、`IXI/ixi相關手冊.md` §1.1 一起改）**。它**不是影像，也不是 Dice**，是**各標籤的平均亮度**：`shape=(256,)`，索引 = FreeSurfer 標籤編號。實測 atlas 裡 38 個腦內標籤，`train_avg[編號]` 跟 `vol` 在該標籤內的平均亮度一模一樣（最大差 6.9e-8）：白質 0.39、皮質 0.27、側腦室 0.09、背景 0.016。另有 7 個 atlas 沒有的標籤（72、80、251–255）也有值，來源從檔案看不出來。**沒有任何程式讀它**（`test_oasis.py` 也沒有）。本文舊版寫的「各標籤平均 Dice」是錯的 |
| ~~`--lambda 1.0` 建議值誤導~~ | ✅ **這項不是錯的，反而是對的**。指南 §6 的指令是 `--image-loss ncc --lambda 1.0` 配套出現，正好命中論文對 CC 的最佳 λ（≈1–2）。稽核報告拿 `train.py` 預設 0.01 去比而未考慮損失類型，判斷有誤。**真正的問題是後續 exp3–exp8 偏離了這份最舊文件的正確設定** |
| **沒寫 `--image-loss` 預設是 mse** | 指南的範例有明寫 `ncc`，但沒提「不寫就會變 mse」。exp6 就是踩這個 |
| **完全沒有 IXI 這條線** | 主線早就轉到 IXI + MNI152 |
| **基準線數字矛盾** | §6.3 說未配準基準 0.6565，§6.5 說 Affine only 0.584，沒解釋差別 |
| **§4.3 `SEG35_TO_FS` 只列 7 行就 `...`** | 接 aseg 標籤時完整表會有用 |
| **Markdown 壞掉** | §6.5、§9 問題6 混用 ``` 和 `~~~` 導致巢狀壞掉 |
| **§8 標題打錯字** | 「模型原理y」多一個 y |
| **§6.5 有 AI 回話殘留** | 正文夾了一句「Created batch testing script for VoxelMorph models」 |

### 稽核報告本身的錯誤

`前一AI擔心的/前一AI擔心的.md` §2.5 說「exp7 / exp8 就是用 `train_NCCPatchSize.py` 跑的」
——**這是錯的**，已由 `log/exp*_script.txt` 與 `.pt` config 雙重推翻（見「實驗記錄」節）。
該文件 §4.7 的 git status 也已過時。

該文件 §4.4 判定 `train_avg` 是「各標籤的平均 Dice」——**也是錯的**。它只看了 shape（256）和最大值（0.42）就下結論；
2026-09-30 逐標籤對過，是**各標籤的平均亮度**（見上表）。

---

## 參考

- **VoxelMorph 論文**：Balakrishnan et al., *VoxelMorph: A Learning Framework for Deformable Medical Image Registration*, IEEE TMI 38(8):1788–1800, 2019（PDF 在專案根目錄）
  - Eq. (6) 局部 CC，**n = 9**（對應 `losses.py` 預設 win=9）
  - Eq. (7) 平滑項 = 位移場空間梯度的 L2（對應 `Grad('l2')`）
  - Eq. (4) `L_us = L_sim + λ·L_smooth`
  - Fig. 7 λ 敏感度；Table I 各方法的 Dice 與 %|J|≤0
  - 論文的資料前處理也是「affine + FreeSurfer 去顱骨」，標籤同樣來自 FreeSurfer
- **官方 repo**：https://github.com/voxelmorph/voxelmorph
- **IXI 資料集**：https://brain-development.org/ixi-dataset/
- **MNI152 2009c atlas**：https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/
