# 去頭殼殘留分析方法總覽

> 2026-12-06 建。**用途**：檢查這條線手上有哪些分析方法、各在什麼狀態、還能往哪裡發揮。依「方法」排，不照簡報順序。
> 數字的正式出處是 `thesis/results/v3.md`（這裡只抄關鍵數字）；決定的出處是 `thesis/03_decisions.md`。
> 狀態分級最早是 Claude 12-05 的評估（v3.md §4.4），加上 12-06 的決定；**你還沒逐項確認**，不同意就直接改這份。
> 忘記某個方法在做什麼時，看每張卡片的「忘記時看」：
> - 統計教學 ＝ `文獻/統計教學.md`
> - 白話版 ＝ `thesis/tasks/20261206-residue-metrics/指標講解_白話版.md`（A、B 兩人的例子，七步）
> - 指標講解 ＝ 同資料夾 `指標講解.md`（熟統計的版本、真實數字並排）
>
> 每張卡片的「**圖**」是做過的相關圖，點了直接開（12-06 加）：
> - `models\` 底下的圖**不進 git**，只有這台筆電打得開；`deck_charts\` 是簡報用圖，`skullstrip_check\` 是分析程式直接輸出的圖
> - pN ＝ 12/9 簡報第 N 頁；「11/25」「11/11」是那次簡報用過的圖；論文候選圖的編號（M03、S04…）見 `thesis_fig/candidates/README.md`
> - 已經不用的圖集中在 G 底下的〈退場方法的圖〉

---

## 研究問題 2 的三個子問題（每張卡片都對到其中一個）

| 代號 | 子問題 |
|---|---|
| (a) | 殘留會不會讓配準變差？ |
| (b) | 影響出現在哪裡？ |
| (c) | VoxelMorph 和 ANTs 受影響的程度一樣嗎？ |

## 狀態的意思

| 狀態 | 意思 |
|---|---|
| 正文 | 論文正文的證據 |
| 附錄 | 檢查、補充，被問到時拿出來 |
| 圖用 | 視覺化用，不當檢定 |
| 退場 | 不用，最多一句話帶過；要記得為什麼 |
| 未做 | 還沒做的點子或缺口 |

---

## 一頁看完：所有方法

| 編號 | 方法 | 回答 | 狀態 | 12/9 簡報 |
|---|---|---|---|---|
| A1 | v3 設計：同一人、三種工具、同一套標籤 | 全部的地基 | 正文 | p2 |
| A2 | 殘留定義與每區殘留量 | 全部的基礎 | 正文 | p3 |
| A3 | 被遮罩切掉的有標腦 | 排除其他解釋 | 附錄 | — |
| A4 | ANTs SyN 對照 | (c) 的前提 | 正文 | p3、p5、p7、p9、p13、p14 |
| B1 | 配對 Wilcoxon | (a)(b) 有沒有差 | 正文 | p3～p7 |
| B2 | Bland–Altman 圖（30 結構） | (a) 整體 | 正文 | p4、p5 |
| B3 | 受試者內 95% CI（Cousineau–Morey） | 畫圖 | 圖用 | p2、p11～p14 |
| B4 | 各腦區平均 Dice 並列 | (b) 描述 | 圖用 | p8、p9 |
| B5 | 每區平均差的森林圖 | (b) | 可放附錄 | — |
| B6 | Friedman＋兩兩校正 | (a)(b) 有沒有差 | 未做 | — |
| B7 | 等價性檢定 | (a) 能不能說「一樣」 | 未做（缺口 1） | — |
| C1 | 三群區域（表面 32／其他皮質 36／深層 14） | (b) | 正文 | p6、p7 |
| C2 | 皮質 68 區平均 Dice | (b) 補充 | 附錄 | p3 表格 |
| D1 | 受試者內斜率 β（寬鬆版） | (a)(b) 劑量關係 | 正文 | p10～p14 |
| D2 | 嚴格 β（再扣工具效應） | 排除工具間固定差異 | 附錄 | p10 備忘 |
| D3 | 以受試者為單位重抽（CI、p） | 所有 β、r 的不確定性 | 正文（方法） | p10 |
| D4 | 重複量數相關 r_rm | 補充效果量 | 附錄 | — |
| D5 | within–between LMM | 換常見模型答案一樣 | 附錄 | — |
| D6 | 合併迴歸（不扣人） | 「為什麼要扣人」的反例 | 圖用 | p10 左圖（虛構） |
| D7 | 32 區合併的權重選擇 | 寫論文要講清楚 | 正文的說明 | p10 備忘 |
| E1 | 兩種方法的 β、差值並排（倍數） | (c) | 正文 | p7、p13、p14 |
| E2 | β 差的 CI（同一組重抽） | (c) | 未做 | — |
| E3 | 固定同一顆 VoxelMorph 配三種影像 | (a)(c) | 未做（缺口 2） | — |
| F1 | 同一人把殘留塗黑再跑一次 | 排除其他解釋 | 未做（缺口 3，延後） | — |
| G | 已退場的方法（9 種） | — | 退場 | — |

---

## A　地基：資料設計與量測

### A1　v3 設計：同一人、三種工具、同一套標籤

- **做法**：同一個人分別用 FreeSurfer、SynthStrip、tigerbx 去頭殼，標籤都用 FreeSurfer aparc+aseg，三組只差影像（遮罩）。test 130 位（2026-12-13 A0131 移出，本檔數字已重算，`03`）
- **為什麼重要**：把「人跟人比」變成「同一人跟自己比」，腦大小、年齡、affine 起點這些人跟人的差都排除了
- **關鍵數字**：L superior parietal 人跟人的 SD 0.053，同一人換工具只有 0.016
- **還能發揮**：論文用一段交代「為什麼要建 v3」，舉 mixed_v2 時期人跟人比被起點效應、腦體積干擾的例子（見 G）
- **忘記時看**：統計教學 §0
- **圖**：
  - [1209_stat_within.png](../../models/deck_charts/1209_stat_within.png)：p2，人跟人的差 vs 同一人換工具的差
  - [1111_p1_design.png](../../models/deck_charts/1111_p1_design.png)：11/11，三組的實驗設計
  - [1111_p1_pipeline.png](../../models/deck_charts/1111_p1_pipeline.png)：11/11，三種去頭殼的逐步處理（論文候選 M01）
  - [1111_p1_masks.png](../../models/deck_charts/1111_p1_masks.png)：11/11、11/25，三種遮罩疊在同一張 orig.mgz（M02）
  - [1111_p1_labels.png](../../models/deck_charts/1111_p1_labels.png)：11/11，FreeSurfer 標籤檔

### A2　殘留定義與每區殘留量

- **做法**：標籤補成「球」（closing 5 mm＋補洞），球外、影像不是 0 的 voxel 就是殘留；每個殘留點歸給最近的有標結構 → 每一區旁邊的殘留量
- **關鍵數字**：殘留中位數 FreeSurfer 440、SynthStrip 354、tigerbx 198 cm³；tigerbx 130 位都最少。表面 32 區每區平均 9.5／7.4／4.3 cm³
- **限制**：腦溝寬於 10 mm 時，溝裡的 CSF 在球外，會被算成殘留（混到萎縮）→ 所以只用「同一人換工具」比（`statistics.md`〈解讀時要注意〉）
- **程式**：`ASD/v3_parcel_residue.py` → `models\skullstrip_check\v3_parcels\<工具>.csv`
- **圖**：
  - [1125_v3_residue_demo.png](../../models/deck_charts/1125_v3_residue_demo.png)：11/25，殘留怎麼算（補成球 → 球外 → 歸給最近的分區；M03）
  - [1209_review_res_box.png](../../models/deck_charts/1209_review_res_box.png)：p3 左圖，三種工具的殘留體積
  - [1125_v3_mask_box.png](../../models/deck_charts/1125_v3_mask_box.png)：11/25，每位受試者的殘留與切除體積（S01）
  - [1125_v3_map_res.png](../../models/deck_charts/1125_v3_map_res.png)：11/25，各分區旁的平均殘留（腦表面圖）
  - [1125_v3_map_diff.png](../../models/deck_charts/1125_v3_map_diff.png)：11/25，各分區旁的殘留差（FreeSurfer − SynthStrip）（S08）
  - [1125_v3_dk_atlas.png](../../models/deck_charts/1125_v3_dk_atlas.png)：11/25，DK 34 區編號與位置（M04）
  - [1125_v3_parcel_names.png](../../models/deck_charts/1125_v3_parcel_names.png)：11/25 做的分區名稱對照（只標 15 區，後來改用上一張）

### A3　被遮罩切掉的有標腦

- **做法**：有標籤、卻被遮罩切掉的 voxel（`v3_parcel_residue.py --mask-only`）
- **關鍵數字**：中位數 FreeSurfer 0、SynthStrip 0.08、tigerbx 0.67 cm³，多在顱頂 postcentral
- **用途**：回答「會不會是工具把腦切掉，不是殘留」：量比殘留小幾百倍，而且切最多的 tigerbx Dice 反而最高
- **還能發揮**：目前只有中位數。被問到時可以補「每區切掉多少 vs 該區 Dice」，尤其 4.1 那些「FreeSurfer 殘留多、Dice 卻高」的區（猜測是 SynthStrip 切較多，沒查證）
- **輸出**：`models\skullstrip_check\v3_parcels\<工具>_mask.csv`
- **圖**：
  - [1125_v3_mask_box.png](../../models/deck_charts/1125_v3_mask_box.png)：11/25，右半是切除體積（y 軸對數刻度）
  - [1125_v3_map_cut.png](../../models/deck_charts/1125_v3_map_cut.png)：各分區被切掉多少（腦表面圖，130 位平均）；11/25 程式有畫，簡報沒放

### A4　ANTs SyN 對照

- **做法**：傳統方法，三組 test 都用論文 §V-A-3 的參數配準；跟 VoxelMorph 吃同一份 affine 後的資料、同一份殘留
- **為什麼重要**：ANTs 沒有訓練，三種工具之間只差輸入影像。沒有它就沒辦法回答 (c)
- **關鍵數字**：30 結構 Dice 比 VoxelMorph 低約 0.006（因為深層灰質較低；表面區反而略高）
- **程式**：`ASD/ants_syn_baseline.py`、`ASD/v3_ants_residue.py`
- **圖**：
  - [1209_review_dice_box.png](../../models/deck_charts/1209_review_dice_box.png)：p3 右圖，affine、VoxelMorph、ANTs 三組的 Dice
  - ANTs 版的 BA 圖、各腦區、表面分區見 B2、B4、C1、D1

---

## B　「有沒有差」：比三種工具的 Dice

### B1　配對 Wilcoxon

- **做法**：每人算「A 的 Dice − B 的 Dice」，用名次看差是不是偏向一邊
- **關鍵數字**（30 結構）：VoxelMorph 三對 p = 0.35、0.45、0.65；ANTs 差 −0.0004、−0.0010、−0.0006（p = 0.045、< 0.001、< 0.001），都是殘留多的那套較低
- **限制**：p 大不代表一樣（要 B7）；p 小不代表影響大（差最多 0.001）
- **還能發揮**：三對兩兩比較跟我們淘汰 Spearman 的理由一樣（三對不獨立）→ 見 B6
- **忘記時看**：統計教學 §1
- **圖**：沒有專用的圖，p 值寫在 p3～p7 的表格和圖上。12-02 拿掉的統計方法頁：
  - [1209_stat_wilcoxon.png](../../models/deck_charts/1209_stat_wilcoxon.png)：配對 Wilcoxon 的示意
  - [p03_統計方法二_配對Wilcoxon與p值.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/p03_統計方法二_配對Wilcoxon與p值.png)：整頁的樣子

### B2　Bland–Altman 圖（30 結構）

- **做法**：x＝兩種工具的平均、y＝差；看平均差（附 95% CI）和一致性界限（±1.96 SD）
- **關鍵數字**：VoxelMorph 平均差都在 ±0.0003 以內；界限從 affine 的約 ±0.015～0.021 縮到配準後約 ±0.005～0.006（ANTs 約 ±0.003～0.004）
- **還能發揮**：
  - 「配準縮小了工具之間的差」本身就是一個可以寫的發現
  - 圖上看不出差會不會隨 Dice 高低改變，但沒有檢定（可補「差對平均」的迴歸）
- **程式**：`ASD/v3_ba_deep.py`；簡報版 `make_ba.py`
- **圖**：
  - [1209_ba_dice30.png](../../models/deck_charts/1209_ba_dice30.png)：p4，VoxelMorph
  - [1209_ba_dice30_ants.png](../../models/deck_charts/1209_ba_dice30_ants.png)：p5，ANTs
  - [v3_ba_dice30.png](../../models/skullstrip_check/v3_ba/v3_ba_dice30.png)：11-27 分析版（S03；怎麼看見同資料夾 [README.md](../../models/skullstrip_check/v3_ba/README.md)）
  - [v3_ants_ba_dice30.png](../../models/skullstrip_check/v3_ants/v3_ants_ba_dice30.png)：ANTs 分析版

### B3　受試者內 95% CI（Cousineau–Morey）

- **做法**：每人扣掉自己三種工具的平均、加回總平均，再算一般的 t 信賴區間，乘 √(k/(k−1)) 補回變異
- **用途**：讓圖上看得出三種工具的差（誤差線從 ±0.010 縮到 ±0.003）；**只是畫圖，不是檢定**，也不能跨區比
- **忘記時看**：統計教學 §3.3
- **圖**：
  - [1209_stat_within.png](../../models/deck_charts/1209_stat_within.png)：p2，左 (a) 是一般 95% CI，右 (b) 是受試者內 95% CI
  - p11～p14 每格十字的直線就是這個 CI（圖見 D1）

### B4　各腦區平均 Dice 並列

- **關鍵數字**：表面 32 區 tigerbx Dice 最高的區 VoxelMorph 26/32（131 位時 28/32）、ANTs 31/32
- **限制**：「26/32 區最高」本質上是數區數；推論交給 D1
- **輸出**：`make_region_dice.py`（`1209_region_dice.json`）；皮質 68 區全部的版本 `1209_region_dice_all68.png`（備用）
- **圖**：
  - [1209_region_dice.png](../../models/deck_charts/1209_region_dice.png)：p8，VoxelMorph，表面 32 區＋深層灰質，附各區殘留（S04）
  - [1209_region_dice_ants.png](../../models/deck_charts/1209_region_dice_ants.png)：p9，ANTs
  - [1209_region_dice_all68.png](../../models/deck_charts/1209_region_dice_all68.png)：皮質 68 區全部（備用，S05）

### B5　每區平均差的森林圖

- **做法**：每區一條線，畫平均差和 95% CI（11-27 做的）
- **還能發揮**：比 B4 多了 CI，可以放附錄取代「數區數」
- **輸出**：`models\skullstrip_check\v3_ba\v3_forest_regions.png`（說明在同資料夾 `README.md`）
- **圖**：[v3_forest_regions.png](../../models/skullstrip_check/v3_ba/v3_forest_regions.png)

### B6　Friedman＋兩兩校正（未做）

- **想法**：先用 Friedman 檢定「三種工具有沒有差」一次，有差再兩兩 Wilcoxon，做多重比較校正（例如 Holm）
- **為什麼**：跟淘汰兩兩 Spearman 的理由一致（三對不獨立）
- **出處**：子任務的建議（指標講解 §6 第 1 條），**還沒決定**；Friedman、Holm 的文獻出處待查證

### B7　等價性檢定（未做，缺口 1）

- **想法**：事先定「差多小算一樣」（例如重練雜訊 0.0006，或某個臨床上不重要的差），檢定差是否落在這個範圍內
- **補了之後能講**：VoxelMorph 30 結構「三套一樣」，而不只是「看不出差」
- **卡在**：要先決定「多小算一樣」
- **忘記時看**：統計教學 Q1

---

## C　「在哪裡」：分區

### C1　三群區域

- **做法**：表面 32 區（11/25 依 atlas 外側面面積事先選，不看 Dice）、其他皮質 36 區（多在內側、底面）、深層灰質 14 個結構；各群平均後做 B1、B2
- **關鍵數字**（tigerbx 比另兩者高多少）：

| | VoxelMorph | ANTs |
|---|---|---|
| 表面 32 區 | 0.0060、0.0055 | 0.0109、0.0095 |
| 其他皮質 36 區 | 方向不一（≤ 0.0014） | 約 0.005 |
| 深層灰質 | 看不出差 | ≤ 0.0009，方向不一 |

- **能講**：殘留在哪，影響就在哪；深層灰質旁幾乎沒殘留，是天然的對照組
- **尺度**：0.006 vs 架構修改約 0.01、重練雜訊約 0.0006
- **還能發揮**：深層灰質的「方向不一的小差」（例如 ANTs 兩側 amygdala 約 0.005）可以當「工具差異中跟殘留無關的部分」的大小參考
- **圖**：
  - [1209_ba_groups.png](../../models/deck_charts/1209_ba_groups.png)：p6，VoxelMorph，三群各一排，顏色＝殘留差
  - [1209_ba_groups_ants.png](../../models/deck_charts/1209_ba_groups_ants.png)：p7，ANTs
  - [v3_ba_groups.png](../../models/skullstrip_check/v3_ba/v3_ba_groups.png)：11-27 分析版（S11）
  - [v3_ants_ba_groups.png](../../models/skullstrip_check/v3_ants/v3_ants_ba_groups.png)：ANTs 分析版
  - [v3_ants_groups.png](../../models/skullstrip_check/v3_ants/v3_ants_groups.png)：VoxelMorph vs ANTs，三群的 Dice 差（S10）
  - 表面 32 區是哪些區：[1125_v3_surface_sel_L.png](../../models/deck_charts/1125_v3_surface_sel_L.png)、[1125_v3_surface_sel_R.png](../../models/deck_charts/1125_v3_surface_sel_R.png)（11/25，藍色是選定的區；M05）

### C2　皮質 68 區平均 Dice

- **關鍵數字**：VoxelMorph tigerbx 0.6483 高於另兩者；ANTs 0.6511 vs 0.6435、0.6440
- **用途**：p3 表格的補充。68 區逐區的兩兩 Spearman 已退場（見 G）
- **圖**：[1209_region_dice_all68.png](../../models/deck_charts/1209_region_dice_all68.png)（備用，S05）

---

## D　「殘留越多、Dice 越低」：劑量關係

### D1　受試者內斜率 β（寬鬆版）

- **做法**：Dice₍s,t₎ = a_s + β·殘留₍s,t₎ + ε。每人扣掉自己的平均後，用最小平方法算斜率；表面 32 區的分子、分母各自加總，合併成一個 β、只做一次檢定
- **關鍵數字**：

| 32 區合併 | β（Dice／cm³） | 95% CI |
|---|---|---|
| VoxelMorph | −0.0011 | −0.0013～−0.0009 |
| ANTs | −0.0020 | −0.0023～−0.0017 |

  - 各區顯著為負：VoxelMorph 左 15/16、右 14/16；ANTs 左 15/16、右 16/16
  - 換算實際影響：L superior parietal β −0.0023 × 多 8.5 cm³ ≈ 低 0.02，實際低 0.022
- **例外**：VoxelMorph L pars opercularis β 顯著為正（旁邊殘留只有 1～3 cm³）
- **別名**：等於 rmcorr 的斜率、受試者固定效應迴歸的斜率（子任務驗證）
- **還能發揮**：
  - 每區 β 乘上該區的殘留差，做成「實際掉多少 Dice」的地圖，比「每 cm³」直觀
  - 正文名稱還沒定（候選：「受試者內斜率（受試者固定效應迴歸）」，註明等於 rmcorr 斜率）
- **程式**：`ASD/v3_surface_slopes.py` → `models\skullstrip_check\v3_surface_slopes\slopes.csv`、`slopes_ants.csv`
- **忘記時看**：白話版第 1、2 步；統計教學 §3.1、§3.2、§3.5
- **圖**：
  - [1209_stat_beta.png](../../models/deck_charts/1209_stat_beta.png)：p10，左圖是 A、B 兩人的虛構例子，右圖是 32 區合併 β 的 2,000 次重抽
  - [1209_surface_tools_L.png](../../models/deck_charts/1209_surface_tools_L.png)、[1209_surface_tools_R.png](../../models/deck_charts/1209_surface_tools_R.png)：p11、p12，VoxelMorph，每區一格（x＝殘留、y＝Dice，十字＝受試者內 CI），格內寫 β
  - [1209_surface_tools_L_ants.png](../../models/deck_charts/1209_surface_tools_L_ants.png)、[1209_surface_tools_R_ants.png](../../models/deck_charts/1209_surface_tools_R_ants.png)：p13、p14，ANTs
  - [1209_surface_slopes.png](../../models/deck_charts/1209_surface_slopes.png)：每區 β 的森林圖（12-02 你說「看不出來各個方法差異」，改用上面的格子圖，沒放簡報）
  - 公式圖：[1209_eq_fe_model.png](../../models/deck_charts/1209_eq_fe_model.png)、[1209_eq_fe_beta.png](../../models/deck_charts/1209_eq_fe_beta.png)、[1209_eq_fe_pool.png](../../models/deck_charts/1209_eq_fe_pool.png)（p10 的式子）

### D2　嚴格 β（再扣工具效應）

- **做法**：模型再加每種工具一個 b_t（雙因子固定效應）；只用「同一種工具裡，誰的殘留比別人特別多」
- **關鍵數字**：32 區合併 VoxelMorph −0.0011（−0.0015～−0.0007）、ANTs −0.0022（−0.0028～−0.0018），跟寬鬆版差不多
- **為什麼要有它**：寬鬆 β 的分母有 53%～89%（中位數 73%）來自「三種工具平均殘留本來就不同」，等於大半靠三個平均點；嚴格版把這塊丟掉，答案沒變
- **決定**：放附錄當穩健性檢查（`03`，2026-12-06；子任務原本建議正文並列，沒採用）
- **限制**：只扣掉「對每個人都一樣」的工具差異；因人而異、又剛好跟殘留一起變的差異（例如各自的 affine）扣不掉 → F1
- **忘記時看**：白話版第 4 步；統計教學 §3.6
- **圖**（12-03 只放嚴格 β 入選區的版本，12-04 改回寬鬆版後拿掉）：
  - [1209_surface_tools_L_sel.png](../../models/deck_charts/1209_surface_tools_L_sel.png)、[1209_surface_tools_R_sel.png](../../models/deck_charts/1209_surface_tools_R_sel.png)：入選區的格子圖，每格多一行嚴格 β
  - 整頁的樣子：[12-04拿掉_p07_左半腦_入選10區_嚴格β.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/12-04拿掉_p07_左半腦_入選10區_嚴格β.png)、[12-04拿掉_p08_右半腦_入選8區_嚴格β.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/12-04拿掉_p08_右半腦_入選8區_嚴格β.png)

### D3　以受試者為單位重抽

- **做法**：從 130 人中可重複地抽 130 人，重算 β，做 2,000 次（seed 0），取第 2.5、97.5 百分位
- **為什麼不用套件的公式**：同一人的 32 區、3 種工具綁在一起，而且每個人的斜率不同。套件假設獨立，合併時 CI 太窄：合併 r 的 CI，rmcorr 套件的公式只有重抽的約 1/2.2 寬；合併 β 的 CI，只有隨機截距的 LMM 約 1/3 寬。單一區時差得不多（β 的 CI 中位數差 1.2～1.4 倍），沒有任何一區因此改變顯著與否
- **忘記時看**：白話版第 6 步；統計教學 §3.4
- **圖**：[1209_stat_beta.png](../../models/deck_charts/1209_stat_beta.png) 右圖（p10，2,000 次重抽的 β 分布）

### D4　重複量數相關 r_rm

- **做法**：每人扣掉自己的平均後，所有點的相關係數；β 講「平均掉多少」，r_rm 講「大家照著線走得多整齊」
- **關鍵數字**：32 區合併 VoxelMorph −0.325（−0.368～−0.283）、ANTs −0.447（−0.488～−0.406）；解釋比例看 r²，約 11%、20%
- **限制**：不能拿來比 VoxelMorph 和 ANTs，也不能跨區比（會被殘留變動範圍影響）
- **決定**：附錄表格（`03`，2026-12-06）
- **輸出**：`thesis/tasks/20261206-residue-metrics/out/per_region_*.csv`、`pooled.csv`
- **忘記時看**：白話版第 3 步；指標講解 §3.4

### D5　within–between LMM

- **做法**：殘留拆成「我平常的殘留」和「這次比平常多多少」兩欄放進混合模型，只解讀後者
- **關鍵數字**：受試者內係數跟寬鬆 β 到小數 6 位都一樣（資料平衡時數學上相等）；加工具效應就等於嚴格 β
- **限制**：要加受試者隨機斜率，CI 才接近重抽；每人只有 3 點時，單一區的隨機斜率估不動
- **決定**：附錄一句話（`03`，2026-12-06）
- **待查證**：within–between 拆解（hybrid model、Mundlak）的文獻出處
- **忘記時看**：白話版第 5 步；指標講解 §3.5

### D6　合併迴歸（不扣人）

- **做法**：所有點直接畫一條線，不扣每個人的程度
- **用途**：當「為什麼要扣人」的反例
- **關鍵數字**：真實資料表面 32 區裡，VoxelMorph 有 14 區（131 位時 16 區）、ANTs 有 5 區，畫出來的方向跟寬鬆 β 相反
- **還能發揮**：p10 左圖的 +0.004 是虛構的；可以換成真實的 R caudal middle frontal（VoxelMorph 寬鬆 β −0.0039，合併迴歸 +0.0049），更有說服力（子任務建議，要你決定）
- **忘記時看**：白話版第 1 步；指標講解 §3.7
- **圖**：
  - [1209_stat_beta.png](../../models/deck_charts/1209_stat_beta.png) 左圖（p10，虛構的 A、B）
  - [1125_v3_scatter_backup.png](../../models/deck_charts/1125_v3_scatter_backup.png)：11/25 備用圖，真實資料直接畫線（每人兩點、不扣人），可以參考

### D7　32 區合併的權重選擇

- **事實**：合併 β 等於各區 β 的加權平均，權重是該區殘留在同一人三種工具間的變化量。兩側 superior frontal 占 27%，但它們的 β 是最平的幾個
- **換權重的結果**（VoxelMorph／ANTs）：

| 合併算法 | VoxelMorph | ANTs |
|---|---|---|
| 分子、分母相加（我們的） | −0.00110 | −0.00197 |
| 32 區 β 直接平均 | −0.00144 | −0.00304 |
| 用重抽變異數倒數加權 | −0.00082 | −0.00158 |

- **用途**：三種都是負的，結論不變；但論文要寫清楚是哪一種，不要寫成「32 區的平均斜率」
- **忘記時看**：指標講解 §3.2

---

## E　VoxelMorph vs ANTs

### E1　兩種方法並排（倍數）

- **關鍵數字**：表面區 tigerbx 的優勢 ANTs 約是 VoxelMorph 的 1.7～1.8 倍；合併 β 約 1.7～1.8 倍。ANTs 在 30 結構、其他皮質 36 區也測得到差，VoxelMorph 沒有
- **不能講**：「VoxelMorph 比較不受殘留影響」。VoxelMorph 三顆各自訓練，差異混了訓練雜訊（重練一次約差 0.0006）；倍數也沒有 CI
- **可能的原因**（都是推測、沒驗證）：
  - VoxelMorph 用含殘留的資料訓練，學會部分忽略殘留
  - ANTs 對每對影像直接最佳化相似度，殘留也被拿去對齊
- **圖**：
  - [v3_ants_groups.png](../../models/skullstrip_check/v3_ants/v3_ants_groups.png)：兩種方法三群區域的 Dice 差並排（S10）
  - [v3_ants_region_r.png](../../models/skullstrip_check/v3_ants/v3_ants_region_r.png)：68 區「殘留差 vs Dice 差」的 r，VoxelMorph 對 ANTs（S09；用的是已退場的兩兩 Spearman）
  - 兩種方法的圖對照著看：p4／p5、p6／p7、p8／p9、p11／p13、p12／p14

### E2　β 差的 CI（未做）

- **想法**：用同一組重抽矩陣，每次同時算 β_ANTs 和 β_VoxelMorph，取差（或比值）的 2.5、97.5 百分位
- **成本**：幾行程式，只讀現有 CSV，不用 GPU
- **補了之後能講**：「1.7～1.8 倍」有多準

### E3　固定同一顆 VoxelMorph 配三種影像（未做，缺口 2）

- **想法**：拿同一顆模型（例如 FreeSurfer 那顆）分別配準三種工具的影像，只推論、不訓練；三組只差輸入影像，跟 ANTs 條件一樣。三顆模型都輪流當固定模型（3 × 3）
- **補了之後能講**：去掉訓練雜訊後 VoxelMorph 的 β 多大；配合 E2 算出跟 ANTs 的差的 CI。同時強化 (a)(c)
- **成本**：筆電約 80 分鐘；計畫已寫好（主 session 的計畫檔），**延後執行**
- **v3.md**：§4.4 缺口 2

---

## F　排除其他解釋

先整理「殘留以外，三種工具還有什麼不同」，以及目前誰處理了哪一個：

| 其他解釋 | 誰處理 | 處理到哪 |
|---|---|---|
| 工具把真腦切掉 | A3 | 量極小，而且方向不對 |
| 工具整體比較好或差（對每個人都一樣） | D2 嚴格 β | 扣掉後答案不變 |
| 整顆腦都受影響（不只殘留旁邊） | C1 深層灰質對照 | 深層沒差 |
| 三顆 VoxelMorph 各自訓練的雜訊 | E3 | 未做 |
| 各自的 affine、因人而異的工具差異 | F1 | 未做 |

### F1　同一人把殘留塗黑再跑一次（未做，缺口 3）

- **想法**：同一個人，把殘留的 voxel 塗成 0 再配準一次，其他條件（包括 affine）都不變；直接比較「有殘留 vs 沒殘留」
- **補了之後能講**：殘留本身造成的影響，排除 affine 等所有其他差異
- **狀態**：09-22 你說「先不要」，是**延後不是否決**（手冊 §21.5）
- **注意**：跟已否決的侵蝕模擬方向相反（侵蝕是把遮罩往內削，模擬「切太多」；手冊 §21 寫明否決、不要提）

---

## G　已退場的方法（記得為什麼不用）

| 方法 | 以前用在哪 | 為什麼不用 |
|---|---|---|
| 數人數的連線圖（130 位中幾位較高） | 11/25 p10、p11 | 只看方向不看大小；老師 11/25 p12 說不要用人數比 |
| 皮質 68 區「殘留差 vs Dice 差」Spearman＋FDR | 11/25、12-04 三對都算 | 三對工具不獨立（知道兩對就知道第三對），68 區要多重比較；它其實是「兩種工具版的嚴格 β」換成名次，已被 D1、D2 取代 |
| Theil–Sen 斜率（兩兩） | 12/9 簡報初版 | 也是兩兩比較，一起拿掉 |
| 「三對中兩對顯著」挑 11 區 | 12-03 | 自訂門檻、三對不獨立 |
| 嚴格 β＋FDR 挑 18 區（130 位重算後 17 區） | 12-03 | 挑區規則是看過結果才定的，屬描述性；改成 32 區合併只做一次檢定 |
| 殘留厚度指標（頭頂、後腦杓幾 mm） | 10 月 mixed_v2 | 老師 10/13 紅字 p12、p18 要求改成體積（`04_advisor_feedback.md`） |
| 前 10 位 vs 後 10 位分組、170 位合併、多模型比較、mixed_v2 的 tigerbx 比較 | 9～10 月 mixed_v2（手冊 §21、§24、§28.3、§30.1） | 人跟人比，會被起點效應、腦體積干擾 |
| ΔDice（配準後 − 配準前）的相關 | 9～10 月 | 有一部分是起點效應：殘留多的人 affine 起點較高（手冊 §28.3）；現在直接看配準後的 Dice |
| 交叉評估 | 手冊 §20.10 | 兩套標籤不同，回答的是泛化，不是殘留 |

另外：侵蝕模擬是**否決**，不是退場（見 F1 的注意）。

### 退場方法的圖

被問到「以前那張圖呢」時用；**不要放回正文**。

**數人數、兩兩比較（11/25）**
- [1125_v3_dumbbell_tool.png](../../models/deck_charts/1125_v3_dumbbell_tool.png)：表面分區各方法的平均 Dice，以及殘留最多、Dice 最高的人數（11/25 正式頁）
- [1125_v3_dumbbell_surface.png](../../models/deck_charts/1125_v3_dumbbell_surface.png)、[1125_v3_dumbbell.png](../../models/deck_charts/1125_v3_dumbbell.png)：同類的連線圖（後者是依相關檢定挑 12 區的舊版，備用）
- [1125_v3_pair_big.png](../../models/deck_charts/1125_v3_pair_big.png)：每位受試者兩種方法的殘留與 Dice（灰線連同一人；11/25 p7、p8）
- [1125_v3_pair_surface_L.png](../../models/deck_charts/1125_v3_pair_surface_L.png)、[1125_v3_pair_surface_R.png](../../models/deck_charts/1125_v3_pair_surface_R.png)：左右表面分區，同上的連線散佈
- [1125_v3_pair_grid.png](../../models/deck_charts/1125_v3_pair_grid.png)：依相關檢定挑的 12 區（備用）
- [1125_v3_cross_small.png](../../models/deck_charts/1125_v3_cross_small.png)、[1125_v3_cross_example.png](../../models/deck_charts/1125_v3_cross_example.png)：兩兩比較的折線圖、單區例子（備用）
- [1125_v3_map_cross.png](../../models/deck_charts/1125_v3_map_cross.png)：68 區「殘留差 vs Dice 差」Spearman r 的腦表面圖（外框＝q < 0.05）

**Spearman＋Theil–Sen、FDR 挑區（12/9 初版，12-03、12-04 拿掉）**
- [1209_effect_forest.png](../../models/deck_charts/1209_effect_forest.png)：入選 11 區的 Spearman r 與 Theil–Sen 斜率（S06）
- [1209_effect_scatter.png](../../models/deck_charts/1209_effect_scatter.png)：同上，逐位受試者散佈（S07）
- [1209_region_dice_sel.png](../../models/deck_charts/1209_region_dice_sel.png)：只放嚴格 β 入選區的各腦區 Dice（12-03 是 18 區；12-13 用 130 位重產後是 17 區）
- [1209_stat_fdr.png](../../models/deck_charts/1209_stat_fdr.png)、[1209_stat_robust.png](../../models/deck_charts/1209_stat_robust.png)：統計方法頁「多重比較 FDR」「穩健方法」的示意
- `備用_已拿掉之頁/` 整頁截圖：
  - [12-03拿掉_p09_殘留影響明顯之11區_兩兩比較.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/12-03拿掉_p09_殘留影響明顯之11區_兩兩比較.png)
  - [12-03拿掉_p10_逐位受試者_兩兩比較.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/12-03拿掉_p10_逐位受試者_兩兩比較.png)
  - [12-04拿掉_p06_各腦區Dice_入選18區.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/12-04拿掉_p06_各腦區Dice_入選18區.png)
  - [p06_統計方法三_受試者內斜率.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/p06_統計方法三_受試者內斜率.png)：舊版的 β 方法頁
  - [p07_表面分區_左半腦16區.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/p07_表面分區_左半腦16區.png)、[p08_表面分區_右半腦16區.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/p08_表面分區_右半腦16區.png)：表面分區頁的舊版
  - [p09_統計方法四_多重比較FDR.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/p09_統計方法四_多重比較FDR.png)、[p10_統計方法五_穩健方法.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/p10_統計方法五_穩健方法.png)
  - [p02_統計方法一_受試者內比較.png](../../ASD/slides_src/2026-12-09_meeting/備用_已拿掉之頁/p02_統計方法一_受試者內比較.png)：受試者內比較頁的舊版

**mixed_v2 時期（9～10 月，手冊 §21、§24）**
- 殘留厚度、六位對照：[top_compare.png](../../models/skullstrip_check/top_compare.png)（頭頂）、[back_compare.png](../../models/skullstrip_check/back_compare.png)（後腦杓）、[base_compare.png](../../models/skullstrip_check/base_compare.png)（顱底）；只算皮質的版本 [top_compare_cortex.png](../../models/skullstrip_check/top_compare_cortex.png)、[back_compare_cortex.png](../../models/skullstrip_check/back_compare_cortex.png)、[base_compare_cortex.png](../../models/skullstrip_check/base_compare_cortex.png)
- [how_it_works.png](../../models/skullstrip_check/how_it_works.png)：當時的殘留量法示意（`check_skullstrip.py --show how`）
- 只平均殘留旁結構的 Dice：[label_dice.png](../../models/skullstrip_check/label_dice.png)（test 50 位）、[label_dice_pooled.png](../../models/skullstrip_check/label_dice_pooled.png)（170 位合併）
- [local_dice.png](../../models/skullstrip_check/local_dice.png)：第一版「切空間」，只算 atlas 最上、最下、最後 25 mm
- 頭頂的紅色是什麼：[top_residue_example.png](../../models/skullstrip_check/top_residue_example.png)、[top_residue_profile.png](../../models/skullstrip_check/top_residue_profile.png)（亮度剖面）、[top_residue_zoom.png](../../models/skullstrip_check/top_residue_zoom.png)（放大）
- 殘留體積算法的例子（sub-0043；r3／r5／r8 三種設定，數字在同資料夾 `residue_volume_r*.csv`）：[residue_volume_sub-0043.png](../../models/skullstrip_check/residue_volume_sub-0043.png)、[_r3](../../models/skullstrip_check/residue_volume_sub-0043_r3.png)、[_r5](../../models/skullstrip_check/residue_volume_sub-0043_r5.png)、[_r8](../../models/skullstrip_check/residue_volume_sub-0043_r8.png)
- 已同意放進 repo 的切片圖：[skullstrip_how.png](../../ASD/img/skullstrip_how.png)、[skullstrip_examples.png](../../ASD/img/skullstrip_examples.png)、[skullstrip_effect.png](../../ASD/img/skullstrip_effect.png)

---

## 還沒解釋的例外（可以發揮，也可能被老師指著問）

| 例外 | 目前的猜測 | 出處 |
|---|---|---|
| FreeSurfer 殘留較多、Dice 卻較高的表面區：VoxelMorph 左 2、右 8 區，ANTs 左 3、右 5 區，多在顳葉外側、額葉 | SynthStrip 切除略多，或各自的 affine；沒查證 | v3.md §4.1 |
| FreeSurfer − tigerbx 殘留差最大，L superior parietal 的兩兩斜率卻最平；截距 −0.012 最大（殘留差 0 也存在的工具差） | 沒查 | 指標講解 §3.6 |
| R caudal middle frontal 等區，受試者間斜率為正（平常殘留多的人 Dice 反而高） | 沒查 | 指標講解 §3.7 |
| 其他皮質 36 區：VoxelMorph FreeSurfer 比 SynthStrip 高 0.0014，方向跟殘留相反 | 各自的 affine 或訓練雜訊 | v3.md §4.1 |
| 顳極：FreeSurfer 較高（左 123/130 位），跟殘留、切除都對不上 | 原因未明 | v3.md §4.1 |
| ANTs 深層灰質：兩側 amygdala SynthStrip 比 FreeSurfer 高約 0.005，旁邊殘留差不到 0.1 cm³ | 沒查 | v3.md §4.1 |
| 12/9 簡報 p8 備忘寫「32 區中 22 區」，11/25 的計數是 26 區 | 兩個數的算法差在哪沒查 | v3.md §4.2 |

---

## 可以發揮的方向（依成本排，都還沒做、都要你決定）

| 方向 | 成本 | 強化哪個子問題 | 對應卡片 |
|---|---|---|---|
| β 差的 CI | 幾行程式，不用 GPU | (c) | E2 |
| p10 反例換成真實區 | 改簡報圖 | 說服力 | D6 |
| 每區「實際掉多少 Dice」地圖 | 只讀現有 CSV | (b) | D1 |
| 森林圖放附錄取代數區數 | 圖已有 | (b) | B5 |
| Friedman＋校正 | 小 | (a)(b) 方法一致性 | B6 |
| 等價性檢定 | 小，但要先定範圍 | (a) | B7 |
| 每區切掉的腦 vs Dice | 只讀現有 CSV | 排除其他解釋 | A3 |
| 固定同一顆 VoxelMorph | 約 80 分鐘 GPU | (a)(c) | E3 |
| 塗黑殘留再跑 | 前處理＋配準，最貴 | 排除其他解釋 | F1 |
