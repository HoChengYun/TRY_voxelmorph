# 架構線方法總覽

> 2026-12-06 建，比照 `residue_methods.md`。**用途**：檢查這條線手上有哪些設計、比較方法、指標與分析手法，各在什麼狀態、還能往哪裡發揮。依「方法」排，不照簡報順序。
> 數字的正式出處：v3 是 `thesis/results/v3.md`，舊資料是 `thesis/results/mixed_v2.md`、`thesis/results/reproduction.md`（這裡只抄關鍵數字）；決定的出處是 `thesis/03_decisions.md`；設計細節是 `architecture.md`。
> 狀態是 Claude 依現有檔案與決定整理的，**你還沒逐項確認**；不同意就直接改這份。
> 忘記某個東西在做什麼時，看每張卡片的「忘記時看」：
> - 原理筆記 ＝ `文獻/cascade與pyramid原理筆記.md`（白話原理、mixed_v2 結果、合併版為什麼變低）
> - 文獻筆記 ＝ `文獻/對位模型文獻筆記.md`
> - 手冊 ＝ `ASD/ASD相關手冊.md`
>
> 每張卡片的「**圖**」是做過的相關圖，點了直接開：
> - `models\` 底下的圖**不進 git**，只有這台筆電打得開；`deck_charts\` 是簡報用圖
> - 「10/14」「10/28」「11/11」「12/9」是那次簡報用過的圖；論文候選圖的編號（A01、M06…）見 `thesis_fig/candidates/README.md`
> - 目前**所有架構的圖都是 mixed_v2（test 51 位）**，v3 的架構圖還沒畫

**兩份資料要分清楚**：
- **v3**（主資料，test 131 位）：論文主結果。2 × 2 只完成 2 格
- **mixed_v2**（舊資料，test 51 位）：設計與消融都在這裡做完；2026-12-02 決定主資料換成 v3，舊資料的結果要不要放、放哪還沒全部決定（`01_research_core.md`〈範圍〉）

---

## 研究問題 1 的三個子問題（每張卡片都對到其中一個）

| 代號 | 子問題 |
|---|---|
| (a) | 加入 cascade、coarse-to-fine，能不能提升 VoxelMorph 的準確度？ |
| (b) | 兩種設計的好處能不能相加？ |
| (c) | 代價多大（參數量、平滑度、folding）？ |

子問題的措辭是 Claude 依 `01_research_core.md` 拆的，你還沒確認。

## 狀態的意思

| 狀態 | 意思 |
|---|---|
| 正文 | 論文正文的證據 |
| 附錄 | 檢查、補充，被問到時拿出來 |
| 圖用 | 視覺化用 |
| 待定 | 做過，但要不要放論文還沒決定 |
| 進行中 | 正在跑 |
| 退場 | 不用，最多一句話帶過；要記得為什麼 |
| 未做 | 還沒做的點子或缺口 |

---

## 一頁看完：所有方法

| 編號 | 方法 | 回答 | 狀態 | 資料 |
|---|---|---|---|---|
| A1 | 底子：VoxelMorph SVF（mix_exp6 設定） | 全部的基準 | 正文 | 兩份都有 |
| A2 | 一次只改一處、改動是「加上去的」 | 全部的設計原則 | 正文（方法） | — |
| A3 | v3 的 2 × 2（原版、cascade、pyramid、合併版） | (a)(b) | 正文；3 格做完 | v3 |
| A4 | 挑 epoch：val 最高那輪、test 只跑一次 | 公平比較 | 正文（方法） | 兩份都有 |
| A5 | 合併版挑選規則（事先定） | 合併版用哪個設定 | 正文的說明 | mixed_v2 |
| B1 | 第 0 步：同一顆模型連跑兩三次 | (a) 試水溫 | 待定 | mixed_v2 |
| B2 | cascade（串兩顆，RCN 式） | (a) | v3 未做（沒機器） | 兩份 |
| B3 | coarse-to-fine（由粗到細，DWP 式） | (a) | v3 進行中 | 兩份 |
| B4 | 合併版（串兩顆、每顆由粗到細） | (a)(b) | 正文 | 兩份 |
| B5 | 照原作補的細節 ①～④ | 跟原作對照 | 附錄／一句話 | mixed_v2 |
| B6 | 串 3 顆 | cascade 次數 | 延期 | v3 |
| B7 | 加寬 U-Net（參數 4 倍） | (c)「改結構 vs 單純加大」 | 待定 | mixed_v2 |
| C1 | ANTs SyN | 傳統方法對照 | 正文（殘留線已用） | 兩份 |
| C2 | TransMorph（換大方塊） | 「換方塊 vs 配準專用設計」 | 待定 | mixed_v2 |
| C3 | RCN、DWP 照原作重現 | 跟原作對照 | 待定 | mixed_v2 |
| C4 | TransMorph-diff（官方訓練） | — | 待定 | mixed_v2 |
| C5 | 半監督（mix_exp8／9） | — | 待定 | mixed_v2 |
| D1 | 30 結構 Dice | 主指標 | 正文 | 兩份 |
| D2 | HD95 | 邊界 | 正文 | 兩份 |
| D3 | SDlogJ | (c) 平滑度 | 正文 | 兩份 |
| D4 | folding（腦內 voxel 數） | (c) | 正文 | 兩份 |
| D5 | 參數量 | (c) | 正文 | 兩份 |
| D6 | 沒參與訓練的結構、影像 NCC | 輔助證據 | 附錄 | mixed_v2 |
| E1 | 配對 Wilcoxon（＋幾位較高） | 有沒有差 | 正文 | 兩份 |
| E2 | 重練雜訊（rep2） | 差多少才算數 | 正文的說明 | mixed_v2 |
| E3 | 依起點（affine）分組 | 幫到誰 | 正文／附錄 | 兩份 |
| E4 | 可相加性（合併的好處 ÷ 兩者相加） | (b) | 正文 | mixed_v2；v3 未做 |
| E5 | 拆兩級、各級各層位移 | 合併版的機制 | 不放（12-02） | mixed_v2 |
| E6 | 各結構 Dice（箱形圖、熱圖） | (a) 在哪裡進步 | 正文的圖 | mixed_v2 |
| E7 | 定性圖（誤差圖、變形網格、位移場 RGB） | (a)(c) 看得到 | 正文的圖 | mixed_v2 |
| E8 | 訓練曲線、val 曲線 | 練夠了沒 | 附錄 | 兩份 |
| E9 | folding 在哪裡（腦區、影像邊界） | (c) | 附錄 | mixed_v2 |
| F | 缺口與沒做的點子（9 項） | — | 未做 | — |
| G | 已退場的做法（6 項） | — | 退場 | — |

---

## A　地基：比較的設定

### A1　底子：VoxelMorph SVF（mix_exp6 設定）

- **設定**：速度場（SVF）、全尺寸積分（int_steps 7、int_downsize 1）、局部 NCC、λ 1；v3 練 500 輪
- **為什麼是這個**：
  - 老師比較喜歡速度場（`04_advisor_feedback.md`，10-24、11-05、11-19 你轉述）
  - mixed_v2 拆過：位移場本身沒有比較好；λ 2 → 1 +0.0025，再降到 0.5 沒再變好（`mixed_v2.md`〈解讀時要注意〉第 5 點）
- **關鍵數字**：v3 FreeSurfer 組 test 0.8128（HD95 2.35、SDlogJ 0.50、folding 每位約 0.1）；mixed_v2 0.8051
- **還能發揮**：論文 Table I 的位移場版（mix_exp3 0.8062、folding 每位 16,420，跟論文的 19,077 相當）可以當「我們的實作跟原論文一致」的證據
- **忘記時看**：`training.md`（λ 的尺度、`--int-downsize`）；手冊 §20.5
- **圖**：
  - [1014_ablation.png](../../models/deck_charts/1014_ablation.png)：10/14，一次只改一項因素的消融（版本、解析度、λ）
  - [1014_lambda.png](../../models/deck_charts/1014_lambda.png)、[1014_lambda_struct.png](../../models/deck_charts/1014_lambda_struct.png)：10/14，λ 與 Dice、folding；各結構的變化
  - [1028_try_lambda.png](../../models/deck_charts/1028_try_lambda.png)：10/28，λ 與 Dice、folding（論文候選 A07）

### A2　一次只改一處、改動是「加上去的」

- **做法**：不換方塊（Transformer、Mamba），一次只加一種配準專用的設計，其他設定都跟 A1 一樣；新檔案＋`--arch`，不給就是原本的 VoxelMorph
- **為什麼重要**：這是論文的定位——cascade、coarse-to-fine 都不是新發明，價值在「同一份資料上一次只改一處，把每種設計的貢獻與代價量清楚」（`thesis/literature/_synthesis.md`〈缺口與本研究的定位〉，**論文怎麼寫還沒跟你確認**）
- **決定**：`03`，2026-10-06
- **忘記時看**：`architecture.md`〈原則〉；文獻筆記 §3、§6、§7
- **圖**：[1014_arch_lit.png](../../models/deck_charts/1014_arch_lit.png)：10/14，換 backbone 與加 coarse-to-fine 的比較、LUMIR 2024 排名

### A3　v3 的 2 × 2

- **做法**：v3 FreeSurfer 組上，原版、cascade、pyramid、合併版四格，只差有沒有 cascade／pyramid；pyramid 格不開 `--dwp`，跟合併版裡的 pyramid 同一個元件（`03`，2026-12-02）
- **狀態**（12-06）：

| 格 | 實驗名 | 狀態 |
|---|---|---|
| 原版 | `v3_freesurfer_exp6` | ✅ test 0.8128 |
| pyramid | `v3_freesurfer_pyramid` | ✅ test 0.8238（12-06） |
| cascade | `v3_freesurfer_cascade_rcn` | 12-06 設定好上 Colab L4，試跑通過，約 56 小時（8-B） |
| 合併版 | `v3_freesurfer_cascade_pyramid_rcn` | ✅ test 0.8237 |

- **卡在**：cascade 那格沒練，(b) 在 v3 上答不了
- **忘記時看**：`architecture.md`〈v3 的 2 × 2〉

### A4　挑 epoch：val 最高那輪、test 只跑一次

- **做法**：每 5 輪存一次，val 掃完挑 Dice 最高那輪，test 只跑一次
- **為什麼**：VoxelMorph 原文、TransMorph 官方程式都這樣做（手冊 §30.2）；「先平滑 val 曲線再挑」沒人這樣做，只當穩定性檢查
- **注意**：mix_exp1／tiger_exp1 是在 test 上挑的（偏樂觀約 0.004 以內），mixed_v2 起才改
- **忘記時看**：`evaluation.md`〈評估指標〉下方

### A5　合併版挑選規則（事先定）

- **規則**（11-28，第 5 顆帶回前定好）：Dice 差小於重練雜訊（約 0.001）算打平 → 比 HD95 等次要指標 → 再打平選最簡單、自訂規則最少的
- **結果**：v3 合併版用只開 `--rcn` 的設定（`03`，2026-11-29）
- **論文要寫**：「金字塔沿用 DWP 架構，訓練細節（detach、子層 loss）未採用」
- **還能發揮**：這是「看結果之前先定規則」的好例子，被問「為什麼不用照原作的完整版」時直接拿出來

---

## B　設計（手上的架構）

### B1　第 0 步：同一顆模型連跑兩三次（不用訓練）

- **做法**：受試者先對一次，把搬好的影像再丟進同一顆模型，位移接起來（`ASD/test_multipass.py`）
- **關鍵數字**（mixed_v2）：
  - mix_exp6 跑 1 次 0.8050 → 2 次 **0.8136**（51/51）→ 3 次 0.8115（第 3 次反而變差）
  - 跑兩次（0.8136）贏加寬一次（0.8111），不用訓練、參數只有 1/4
  - 進步集中在皮質；起點越差的人幫越多（r = −0.74～−0.82）
  - RCN 論文同一種測法也是約 +0.008
- **用途**：證明「重複修正」這條路有用，才值得花一天練 cascade；cascade（0.8156）比它高 0.0020（41/51）→ 第二顆真的學會修
- **還能發揮**：可以當 cascade 的「不訓練版」對照，論文一句話帶過；v3 沒做過（只要推論，幾分鐘）
- **忘記時看**：手冊 §25.1；原理筆記 §1
- **圖**：
  - [1014_arch_step0.png](../../models/deck_charts/1014_arch_step0.png)：10/14，連跑 1、2、3 次的 Dice
  - [1014_arch_step0_eq.png](../../models/deck_charts/1014_arch_step0_eq.png)：公式

### B2　cascade（串兩顆，RCN 式）

- **做法**：串兩顆完整的 VoxelMorph，各自的權重、一起訓練；第二顆修第一顆搬好的影像；相似度只看最後，每顆都罰平滑。參數 602,822（2 倍）
- **關鍵數字**（mixed_v2）：0.8156；照 RCN 補 ①② 後 0.8166；腦內 folding 每位約 22、SDlogJ 0.56
- **v3**：沒練（8-B 沒有機器；AI 給朋友用，筆電與 5060ti 只有 8 GB）
- **忘記時看**：原理筆記 §2；手冊 §25.2
- **圖**：
  - [1014_arch_cascade.png](../../models/deck_charts/1014_arch_cascade.png)、[1014_arch_cascade_eq.png](../../models/deck_charts/1014_arch_cascade_eq.png)：10/14，架構圖與公式
  - [1014_cascade_res.png](../../models/deck_charts/1014_cascade_res.png)：10/14，原版、加寬、cascade 的五項指標
  - 論文架構圖：[fig_rcn.png](../../thesis_fig/arch/out/fig_rcn.png)

### B3　coarse-to-fine（由粗到細，DWP 式）

- **做法**：兩張影像各自（共用權重）抽特徵；解碼器從 1/16 起每層都輸出形變，先把移動影像的特徵 warp 過去再修。參數 408,127（1.35 倍）
- **關鍵數字**（mixed_v2）：0.8149；補 ③④ 後 0.8162；練到 500 輪 0.8185（250 輪後還在爬）；腦內 folding 每位個位數、SDlogJ 0.53
- **v3**（12-06 完成）：val 最高第 380 輪 0.8227；test **0.8238**，原版 0.8128（131/131 位較高）。跟合併版 0.8237 打平（p = 0.37），HD95、SDlogJ、folding 都比合併版好（`v3.md` §2.2）
  - 解讀先不做，等 cascade 那格（8-B）回來再研究（`03`，2026-12-06）
- **忘記時看**：原理筆記 §3；手冊 §25.3、§29
- **圖**：
  - [1014_arch_pyramid.png](../../models/deck_charts/1014_arch_pyramid.png)、[1014_arch_pyramid_eq.png](../../models/deck_charts/1014_arch_pyramid_eq.png)、[1014_arch_pyramid_box.png](../../models/deck_charts/1014_arch_pyramid_box.png)：10/14，架構圖、公式、解碼器第 l 層
  - [1014_arch_unet_vs_pyramid.png](../../models/deck_charts/1014_arch_unet_vs_pyramid.png)：10/14，VoxelMorph U-Net 與 coarse-to-fine 的結構比較
  - [1028_try_c2f.png](../../models/deck_charts/1028_try_c2f.png)：10/28，由粗到細各層的形變（A05）
  - [1028_p500.png](../../models/deck_charts/1028_p500.png)：10/28，延長到 500 輪的 val Dice 與訓練損失
  - 論文架構圖：[fig_dwp.png](../../thesis_fig/arch/out/fig_dwp.png)、[fig_ms.png](../../thesis_fig/arch/out/fig_ms.png)、[fig_scale.png](../../thesis_fig/arch/out/fig_scale.png)

### B4　合併版（串兩顆、每顆由粗到細）

- **做法**：`--arch cascade --n-cascades 2 --stage pyramid --rcn`；參數 816,254（2.7 倍）
- **關鍵數字**：
  - **v3**：test **0.8237** vs 原版 0.8128，**131/131 位較高**（p < 0.001）；HD95 2.29 vs 2.35（95/131 較好）；SDlogJ 0.62 vs 0.50；腦內 folding 每位約 67
  - 起點最差的 1/3 高 0.016、最好的 1/3 高 0.007
  - mixed_v2：0.8200（只開 `--rcn`），比 cascade_rcn +0.0034（45/51）、比 pyramid_dwp +0.0038（49/51）、比原版 +0.0149（51/51）
- **v3 vs mixed_v2**：贏原版的幅度 +0.0149 → +0.0109（原版漲得比合併版多），優勢還在
- **忘記時看**：原理筆記 §5；手冊 §31.14
- **圖**：
  - 論文架構圖：[fig_combined.png](../../thesis_fig/arch/out/fig_combined.png)、[fig_combined_plain.png](../../thesis_fig/arch/out/fig_combined_plain.png)、[fig_compose.png](../../thesis_fig/arch/out/fig_compose.png)
  - [1111_p3_combo.png](../../models/deck_charts/1111_p3_combo.png)：11/11，合併版的 val Dice 與訓練相似度
  - 公式：[1125_eq_comb.png](../../models/deck_charts/1125_eq_comb.png)、[1125_eq_comb_loss.png](../../models/deck_charts/1125_eq_comb_loss.png)

### B5　照原作補的細節 ①～④

- **內容**：① 每顆輸出 ×1/n、② 串接 warp 取邊界值（RCN，`--rcn`）；③ 合成時 δ detach、④ 粗層也算 loss（DWP，`--dwp`）
- **關鍵數字**（mixed_v2）：
  - 單獨模型加細節只多約 0.001，跟重練雜訊（0.0006）差不多 → **看不出差別**
  - 合併版只開 `--dwp` 掉到 0.8161；原因是 ④ 放在第 2 級，改到第 1 級回到 0.8196
- **決定**：①～④ 消融不在 v3 重做，論文先不放（`03`，2026-12-02）
- **用途**：論文一句話交代「訓練細節未採用」與理由；被問「為什麼不照原作」時拿出來
- **學到的事**：原作的細節是為原作的架構設計的，拼在一起是兩篇都沒做過的組合（原理筆記 §5.4）
- **忘記時看**：原理筆記 §2.4、§3.4、§5；`architecture.md`〈照原作補的四項細節〉
- **圖**：
  - [1111_detail_rcn.png](../../models/deck_charts/1111_detail_rcn.png)、[1111_detail_dwp.png](../../models/deck_charts/1111_detail_dwp.png)、[1111_detail_comb.png](../../models/deck_charts/1111_detail_comb.png)：11/11，RCN、DWP 原圖上的 ①～④，以及合併版裡各細節的位置
  - [1111_detach.png](../../models/deck_charts/1111_detach.png)：11/11，detach 的示意
  - 論文架構圖：[fig_border.png](../../thesis_fig/arch/out/fig_border.png)、[fig_detach.png](../../thesis_fig/arch/out/fig_detach.png)、[fig_ms_place.png](../../thesis_fig/arch/out/fig_ms_place.png)

### B6　串 3 顆（延期）

- **做法**：`--n-cascades 3 --stage vxm --rcn`，參數 904,233
- **狀態**：12-03 在 Colab 開跑、12-04 延期，改練 pyramid（你：「8-A 比較重要」）；Drive 上的 .pt 留著
- **還能發揮**：mixed_v2 的 RCN 重現（atlas 換真人那顆）每多串一顆都上升（0.723 → 0.772 → 0.798），可以跟 B1「第 3 次反而變差」對照：訓練過的串接 vs 不訓練的連跑

### B7　加寬 U-Net（對照組：單純加大）

- **做法**：每層通道 ×2，參數 1,197,251（4 倍）
- **關鍵數字**（mixed_v2）：速度場加寬 mix_wide_vel 0.8111（+0.0060，50/51）；越難的人幫越多
- **用途**：回答 (c) 的另一面——**改結構比單純加大有效**：cascade 2 倍參數 0.8156、pyramid 1.35 倍 0.8149、合併 2.7 倍 0.8200，都贏加寬 4 倍的 0.8111
- **v3**：沒練；要不要在 v3 補，沒討論過
- **忘記時看**：手冊 §23
- **圖**：
  - [1014_wide_struct.png](../../models/deck_charts/1014_wide_struct.png)：10/14，加寬的效果（各結構）
  - [1014_wide_difficulty.png](../../models/deck_charts/1014_wide_difficulty.png)：10/14，起點 Dice 與加寬的進步
  - [1014_wide_loss.png](../../models/deck_charts/1014_wide_loss.png)：10/14，四個模型的訓練損失

---

## C　比較方法

> 這一類除了 ANTs，**要不要放論文都還沒決定**（`03`，2026-12-02；`01_research_core.md`〈範圍〉）。都只在 mixed_v2 做過。

### C1　ANTs SyN

- **關鍵數字**：mixed_v2 0.8043（每位 37 分鐘 CPU）；v3 三組都做完（FreeSurfer 組 0.8062）
- **用途**：架構表上的傳統方法基準；殘留線已經用它（`residue_methods.md` A4）
- **還能發揮**：v3 已經有數字，2 × 2 的表可以直接加一列，不用再跑
- **圖**：
  - [1028_ants_paper.png](../../models/deck_charts/1028_ants_paper.png)：10/28，論文 Table I 與本研究的 Dice
  - [1028_ants_vis.png](../../models/deck_charts/1028_ants_vis.png)：10/28，ANTs 的配準結果圖（內容沒重看）

### C2　TransMorph（換大方塊）

- **關鍵數字**：0.8139，參數 4,679 萬（155 倍）；比 mix_exp3 +0.0077，但低於 cascade、pyramid，跟合併打平（p = 0.12）
- **用途**：「換成更大的方塊不如配準專用的設計」
- **注意**：訓練方式對齊 mix_exp3（位移場、舊設定），引用時要寫
- **出處**：`reproduction.md`；手冊 §30.3

### C3　RCN、DWP 照原作重現

- **關鍵數字**：
  - DWP 重現 0.8104（高於 mix_exp3，37/51）
  - RCN 重現 0.7602，小腦被撐大（atlas 小腦比受試者亮＋全域相關係數）；只換成局部 NCC 0.7894，小腦修好
- **用途**：證明我們的實作跟原作機制一致、知道原作在我們資料上的表現
- **出處**：`reproduction.md`；手冊 §31.11
- **圖**：[1111_rcn_mech_a.png](../../models/deck_charts/1111_rcn_mech_a.png)、[1111_rcn_atlas.png](../../models/deck_charts/1111_rcn_atlas.png)、[1111_rcn_slices.png](../../models/deck_charts/1111_rcn_slices.png)（11/11，小腦的問題）；[1111_rcn_mech.png](../../models/deck_charts/1111_rcn_mech.png)（小腦被撐大：atlas 亮度＋全域相關係數；D01）；[1111_ncc_result_a.png](../../models/deck_charts/1111_ncc_result_a.png)、[1111_train_ncc.png](../../models/deck_charts/1111_train_ncc.png)（換 NCC 的結果、訓練過程）

### C4　TransMorph-diff（官方訓練方式）

- **關鍵數字**：0.7143，小腦低於 affine；官方相似度是 MSE，跟 RCN 同一個 atlas 亮度問題
- **注意**：跟 C2 的訓練方式不同，兩顆的差距不能全算在「位移場 vs 微分同胚」
- **圖**：[1028_tmdiff.png](../../models/deck_charts/1028_tmdiff.png)

### C5　半監督（mix_exp8／9）

- **關鍵數字**：γ 0.5 0.8995、γ 5 0.9290，但**標籤項就是評估的 30 個結構，不能跟其他模型比**；γ 5 時沒參與訓練的結構 44/51 位低於 affine
- **出處**：`mixed_v2.md`〈解讀時要注意〉第 8 點；手冊 §27.2
- **圖**（10/14）：[1014_semi_res.png](../../models/deck_charts/1014_semi_res.png)（γ 0、0.5、5 與 affine 的五項指標）、[1014_semi_heldout.png](../../models/deck_charts/1014_semi_heldout.png)（Accumbens、Inf-Lat-Vent 放大）、[1014_semi_warped.png](../../models/deck_charts/1014_semi_warped.png)（四個模型搬過去的影像）

---

## D　指標

### D1　30 結構 Dice

- **做法**：論文的 30 個結構，皮質合併（`--merge-cortex`）；`ASD/test_dice.py`
- **注意**：v3 與 mixed_v2 的 test 是不同的人，數字不能跨資料比
- **忘記時看**：`evaluation.md`

### D2　HD95

- **關鍵數字**：v3 合併版 2.29 vs 原版 2.35；mixed_v2 合併 2.29、單獨 2.33
- **用途**：A5 挑選規則的第二順位指標
- **圖**：[1014_metric_demo.png](../../models/deck_charts/1014_metric_demo.png)、[1014_metric_eq.png](../../models/deck_charts/1014_metric_eq.png)：10/14，HD95、SDlogJ、folding 的示意與公式（M06）

### D3　SDlogJ

- **關鍵數字**：原版 0.49～0.50 → pyramid 0.53 → cascade 0.56 → 合併 0.61～0.62（兩份資料一致）
- **用途**：(c) 的主要代價；folding 都接近 0 時仍分得出形變多劇烈

### D4　folding（腦內 voxel 數）

- **關鍵數字**：原版每位約 0.1；pyramid 個位數；cascade 約 22；合併約 67～70
- **報法**：一律報腦內 voxel 數。由粗到細系列在影像最外圈有大量 folding，是 grid_sample 補 0 造成，推論改 `padding_mode='border'` 就消失、Dice 不變（`mixed_v2.md` 註 ⁴；手冊 §28.4）
- **跟論文比**：用 voxel 數，不用百分比（論文分母是固定 5.2 M voxel）
- **忘記時看**：`evaluation.md`〈%|J|≤0 的合理標準〉

### D5　參數量

- **數字**：VoxelMorph 301,411；pyramid 408,127；cascade 602,822；合併 816,254；加寬 1,197,251；DWP 重現 1,886,796；TransMorph 4,679 萬；RCN 重現 9,909 萬
- **來源**：老師 10/29 p15「加上 parameter 的大小」；12/9 簡報 p15、p16
- **圖**：[1209_params_scatter.png](../../models/deck_charts/1209_params_scatter.png)：12/9 p16，參數量與 Dice（A04）

### D6　沒參與訓練的結構、影像 NCC

- **做法**：Accumbens、Inf-Lat-Vent、胼胝體（不在 30 結構裡）的 Dice；搬過去的影像跟 atlas 的局部 NCC
- **關鍵數字**（mixed_v2）：cascade 比原版 +0.026（51/51）；合併版 0.688～0.693
- **用途**：本來是為了半監督（C5）設計的；對架構來說是「不是只對 30 結構過擬合」的輔助證據
- **v3**：沒算過

---

## E　分析手法

### E1　配對 Wilcoxon（＋幾位較高）

- **做法**：逐位受試者配對；簡報報兩個 Dice、p 值、幾位較高
- **注意**：殘留線老師 11/25 說「不要用人數比」，那是指拿人數當主要證據；架構線目前還是附人數（例如 131/131），要不要改成平均差＋CI，沒討論過
- **忘記時看**：`statistics.md`〈兩個模型比 Dice〉；`文獻/統計教學.md` §1

### E2　重練雜訊（rep2）

- **做法**：同設定只換隨機起點重練一次（mix_cascade_pyramid_rep2）
- **關鍵數字**：0.8198 vs 0.8192，差 0.0006，配對 Wilcoxon 卻判顯著（35/51，p = 0.016）
- **用途**：差 0.001 以內的比較不要當真；A5 挑選規則的門檻就是從這裡來
- **限制**：只在 mixed_v2 測過一次；v3 沒測
- **忘記時看**：原理筆記 §5.4

### E3　依起點（affine）分組

- **做法**：用 affine 的 Dice 分組（**不要用其中一顆模型自己的分數分組**，會有回歸平均的假象）
- **關鍵數字**：v3 合併版起點最差 1/3 高 0.016、最好 1/3 高 0.007；第 0 步、加寬也都是越難幫越多
- **用途**：說明架構修改主要幫到難對的人

### E4　可相加性

- **做法**：合併版的進步 ÷（cascade 的進步＋pyramid 的進步）
- **關鍵數字**（mixed_v2）：約 70% 可相加（手冊 §31.14.6）。照 `mixed_v2.md` 的數字算：cascade_rcn +0.0115、pyramid_dwp +0.0111，相加 +0.0226；合併 +0.0149，約 66%
- **限制**：mixed_v2 的單獨兩格有開原作細節、合併版只開 `--rcn`，設定不完全一致；v3 要等 cascade 格
- **還能發揮**：(b) 的直接答案；v3 補齊後可以用受試者重抽算這個比例的 CI（殘留線 D3 的做法）

### E5　拆兩級、各級各層位移

- **做法**：只推論，看第 1 級後的 Dice、各級各層動了多少（`ASD/analyze_combo_ablation.py`）
- **關鍵數字**：有 ③④ 時第 2 級在 1/16 層多動 2～3 倍、細層反而加得少；位移的兩群沒有重疊
- **決定**：不在 v3 重做，論文先不放（A06，12-02）
- **忘記時看**：原理筆記 §5.3
- **圖**：[stage.png](../../models/combo_ablation/stage.png)、[train_curves.png](../../models/combo_ablation/train_curves.png)（A06）

### E6　各結構 Dice（箱形圖、熱圖）

- **用途**：看進步在哪些結構（例如第 0 步、cascade 主要在皮質）
- **圖**：
  - [1028_try_box.png](../../models/deck_charts/1028_try_box.png)：10/28，各結構箱形圖（A02）
  - [1111_p3_struct.png](../../models/deck_charts/1111_p3_struct.png)：11/11，路線上各模型各結構的熱圖
  - [1111_dice_struct_box.png](../../models/deck_charts/1111_dice_struct_box.png)：11/11，重現那幾顆的各結構（D02）
  - [1111_p2_struct.png](../../models/deck_charts/1111_p2_struct.png)：11/11，各結構 Dice 與形變後體積

### E7　定性圖

- **用途**：看得到的差異（誤差、網格、位移場）
- **圖**：
  - [1028_try_errgrid.png](../../models/deck_charts/1028_try_errgrid.png)：10/28，誤差圖、變形網格、位移場 RGB，所有方法（A03b）
  - [1111_p3_deform_cor.png](../../models/deck_charts/1111_p3_deform_cor.png)、[1111_p3_deform_sag.png](../../models/deck_charts/1111_p3_deform_sag.png)：11/11，路線上各模型的形變場（A03）
  - [1111_deform_cor.png](../../models/deck_charts/1111_deform_cor.png)、[1111_deform_sag.png](../../models/deck_charts/1111_deform_sag.png)：11/11，形變場（冠狀面、矢狀面）

### E8　訓練曲線、val 曲線

- **用途**：練夠了沒、有沒有 overfit；pyramid 250 輪後還在爬就是從這裡看出來的
- **檔案**：v3 合併版 `models\v3_freesurfer_cascade_pyramid_rcn\dice_curve_val.csv`
- **圖**：[1028_train_curves.png](../../models/deck_charts/1028_train_curves.png)（10/28，八個模型的訓練損失與 val Dice；A08）、[1111_train_curves.png](../../models/deck_charts/1111_train_curves.png)（11/11，三個模型）

### E9　folding 在哪裡

- **關鍵數字**：由粗到細的腦外 folding 全在影像最外圈 0～4 格（D4）
- **圖**：
  - [1028_bgfold.png](../../models/deck_charts/1028_bgfold.png)：10/28，影像邊界 folding 的成因與驗證（A09）
  - [folding_regions.png](../../models/folding_check/folding_regions.png)：folding 落在哪些腦區（A10）；同資料夾還有 [folding_where.png](../../models/folding_check/folding_where.png)、[folding_depth.png](../../models/folding_check/folding_depth.png)、[folding_params.png](../../models/folding_check/folding_params.png)
  - [1014_folding_regions.png](../../models/deck_charts/1014_folding_regions.png)：10/14，folding voxel 的區域分布

### 整條路線一張圖

- [1111_p3_route.png](../../models/deck_charts/1111_p3_route.png)：11/11，架構修改的路線
- [1111_p3_box.png](../../models/deck_charts/1111_p3_box.png)：11/11，路線上各模型的 Dice 與各項指標
- [1028_arch_2x2.png](../../models/deck_charts/1028_arch_2x2.png)：10/28，每位受試者的 Dice（A01）
- [1028_arch_res.png](../../models/deck_charts/1028_arch_res.png)：10/28，九個模型的 Dice、HD95、SDlogJ、folding

---

## F　缺口與沒做的點子

| 編號 | 缺口 | 補了之後能講 | 成本 | 狀態 |
|---|---|---|---|---|
| F1 | v3 cascade 格（8-B） | v3 的 (a)(b) 完整 | Colab L4 約 56 小時、約 153 個運算單元 | 12-06 試跑通過；正式訓練開跑了沒沒確認 |
| F2 | v3 pyramid 掃完 val、跑 test | v3 的 pyramid 格 | 筆電 | ✅ 12-06 完成（test 0.8238） |
| F3 | v3 的可相加性（E4）＋ CI | (b) 在主資料上的答案 | 等 F1；之後只讀 CSV | 未做 |
| F4 | v3 的重練雜訊 | 「差多少才算數」在 v3 的門檻 | 再練一顆，貴 | 沒討論過 |
| F5 | 2 × 2 的統計方法（例如雙因子分析交互作用，而不是兩兩比） | (b) 用一個檢定回答 | 小，等 F1 | 沒討論過；方法的文獻出處待查證 |
| F6 | v3 的沒參與訓練的結構、影像 NCC（D6）、第 0 步（B1） | 輔助證據補到 v3 | 只要推論 | 未做 |
| F7 | 其他兩套去頭殼也練合併版 | 架構的好處跨去頭殼工具一致 | 約 8 天 | 待確認（`02`） |
| F8 | 比較方法（TransMorph、RCN／DWP 重現、加寬）要不要在 v3 重練 | 表上的比較方法用同一份資料 | 每顆數天 | 待決定 |
| F9 | 沒討論過的點子：NCC 窗格大小、cascade 次數 vs Dice 曲線、簡報的 train／val loss | — | 不一 | `02`〈卡住〉 |

另外：RCN 重現 B3／B4 延後；串 3 顆延期（B6）。

---

## G　已退場的做法（記得為什麼不用）

| 做法 | 以前用在哪 | 為什麼不用 |
|---|---|---|
| 舊設定的 cascade／pyramid 系列（⁵） | 10 月 mixed_v2 | 照原作機制自己實作、訓練設定對齊 mix_exp6（25,000 步）；10-28 改成新方法第一步先照原作重現（`03`，2026-10-28）。數字還能引用，但要註明舊設定 |
| 合併版開 ③④（`--dwp`） | 10-28 的 cascade_pyramid_rcn_dwp | ④ 放在第 2 級會把它拉去做粗對齊（B5、E5） |
| 「單獨模型加原作細節再高 0.001、p < 0.001」 | 10 月的寫法 | 11-11 更正：重練雜訊 0.0006，這 0.001 看不出差別（E2） |
| folding 百分比跟論文比 | 10 月初 | 論文分母是固定 5.2 M voxel，改用 voxel 數（D4） |
| 在 test 上挑 epoch | mix_exp1、tiger_exp1 | 偏樂觀；mixed_v2 起改 val 挑（A4） |
| 只看最後 Dice 判斷合併版好壞 | 11 月初 | 「第 1 級後 Dice」重練就差 0.005，看各級位移比較可靠（E5） |

---

## 還沒解釋的例外（可以發揮，也可能被老師指著問）

| 例外 | 目前的猜測 | 出處 |
|---|---|---|
| v3 pyramid 單獨 test 0.8238，跟合併版 0.8237 打平（p = 0.37），HD95、SDlogJ、folding 都比合併版好 | 先只記事實，等 cascade 單獨（8-B）回來再研究（`03`，2026-12-06）。相關事實：mixed_v2 的 pyramid 練到 500 輪也從 0.8149 爬到 0.8185，合併版 0.8200 | `v3.md` §2.2 |
| v3 合併版贏原版的幅度比 mixed_v2 小（+0.0149 → +0.0109） | 原版從 0.8051 漲到 0.8128，漲得比合併版多；可能是 v3 訓練資料多（1061 vs 418）、練 500 輪 | `v3.md` §2；沒查證 |
| 第 0 步跑第 3 次反而變差 | 模型沒學過「修正」，第 3 次是在已經對好的影像上亂動；訓練過的串接（RCN 重現）每多一顆都上升 | 手冊 §25.1；沒驗證 |
| ③④ 放在單獨 pyramid 沒變差（0.8149 → 0.8162），放在合併版就變差 | 已解釋：④ 放錯級（B5） | 原理筆記 §5 |
| 合併版 ④ 改到第 1 級後，HD95 只修回一半（2.34，不開 2.29） | 沒查 | 手冊 §31.14.4 |

---

## 可以發揮的方向（依成本排，都還沒做、都要你決定）

| 方向 | 成本 | 強化哪個子問題 | 對應卡片 |
|---|---|---|---|
| v3 2 × 2 表加 ANTs 一列 | 數字已有 | 基準 | C1 |
| v3 合併版補沒參與訓練的結構、影像 NCC | 只要推論 | (a) 輔助 | D6、F6 |
| v3 第 0 步（連跑兩次） | 只要推論，幾分鐘 | (a) 對照 | B1、F6 |
| 架構比較改報平均差＋CI（跟殘留線一致） | 只讀 CSV | 方法一致性 | E1 |
| v3 pyramid 掃完、跑 test | 進行中 | (a)(b) | B3、F2 |
| v3 可相加性＋重抽 CI | 等 cascade 格；之後只讀 CSV | (b) | E4、F3 |
| 2 × 2 的交互作用檢定 | 小，等 cascade 格 | (b) | F5 |
| v3 cascade 格 | 約 8 天，沒機器 | (a)(b) | B2、F1 |
| 其他兩套去頭殼練合併版 | 約 8 天 × 2 | 跨工具一致 | F7 |
