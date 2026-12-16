# 架構修改：cascade、coarse-to-fine、合併版

> 架構線有哪些方法、狀態、可發揮處（含圖的連結）：`arch_methods.md`。
> 原理與記號的白話說明：`文獻/cascade與pyramid原理筆記.md`、`文獻/RCN、DWP 與合併架構/index.html`。
> 論文用架構圖：`thesis_fig/arch/out/`（fig_rcn、fig_dwp、fig_combined／_plain、fig_compose、fig_ms、fig_scale、fig_border、fig_detach、fig_ms_place、fig_ch_vxm、fig_ch_dwp）。
> 詳細過程與數字：手冊 §25（設計與驗證）、§29（照原作補細節）、§31.13（重讀原文的逐項對照）、§31.14（合併版消融）。
> 決定的經過：`thesis/03_decisions.md`（2026-10-06 起）。結果：`thesis/results/mixed_v2.md`、`thesis/results/v3.md`。

## 原則

- 不換方塊（Transformer、Mamba），一次只加一種配準專用的設計，其他設定都跟 mix_exp6 一樣（速度場、全尺寸、λ 1）
- 改動都是「加上去的」：新檔案＋`--arch`，不給 `--arch` 就是原本的 VoxelMorph；舊模型照舊能讀
- 新方法的第一步是照原作程式重現（`methods/reproduction.md`）；這裡的實作屬第二步（我們自己的想法）

## 四種設計

| 名稱 | 做法 | 參考的原作 | 程式 |
|---|---|---|---|
| 第 0 步：test-time recursion | 不重新訓練，同一顆模型連跑 2～3 次、位移接起來 | RCN 論文的對照實驗 | `ASD/test_multipass.py` |
| cascade（串接） | 串 n 顆 VoxelMorph（各自的權重、一起訓練）；每顆修前一顆搬好的影像；相似度只看最後、每顆都罰平滑 | RCN（Zhao et al., ICCV 2019） | `ASD/arch.py` 的 `VxmCascade`（`--arch cascade --n-cascades N --stage vxm`） |
| coarse-to-fine（由粗到細） | 兩張影像各自（共用權重）抽特徵；解碼器從 1/16 起每一層都輸出形變，先把移動影像的特徵 warp 過去再修；參數 0.41 M | DWP（Jian et al., WBIR 2024）；概念源自 Dual-PRNet | `ASD/arch.py` 的 `VxmPyramid`（`--arch pyramid`） |
| 合併版 | 串兩顆、每一顆都由粗到細；參數 0.82 M | RCN × DWP | `--arch cascade --n-cascades 2 --stage pyramid` |

## 照原作補的四項細節（①～④）

| 編號 | 細節 | 開關 | 出處 |
|---|---|---|---|
| ① | 每顆輸出 ×1/n | `--rcn` | RCN 程式 |
| ② | 串接時 warp 的邊界取邊界值（border），不補 0 | `--rcn` | RCN 程式；論文 §3.1 |
| ③ | 合成時 δ detach（stop-gradient） | `--dwp` | DWP 程式（`vxm_pwc.py`） |
| ④ | 粗層（1/16、1/8、1/4）也算影像項＋平滑項，權重跟解析度成比例 | `--dwp`；`--dwp-ms-stage {last, first}` 決定合併版加在哪一級 | DWP 論文 Implementation Details、`run_iter.py` |

- 合併版消融（mixed_v2，手冊 §31.14）：只開 `--dwp` 會變低，原因是 ④ 放在第 2 級；改到第 1 級就回來
- **v3 合併版用只開 `--rcn` 的設定**（2026-11-29，依事先定的挑選規則）；論文要寫「金字塔沿用 DWP 架構，訓練細節（detach、子層 loss）未採用」
- v3 的 pyramid 格不開 `--dwp`（2026-12-02），跟合併版裡的 pyramid 同一個元件

## v3 的 2 × 2

| 格 | 實驗名 | 指令 | 狀態（test 130 位，12-13 重算） |
|---|---|---|---|
| 原版 | `v3_freesurfer_exp6` | `voxelmorph-code/scripts/torch/train.py`，mix_exp6 設定 | ✅ test 0.8133 |
| pyramid | `v3_freesurfer_pyramid` | `--arch pyramid`（不開 `--dwp`） | ✅ test 0.8243（ep380；Colab L4 練、筆電掃 val；跟合併版打平，`results/v3.md` §2.2） |
| cascade | `v3_freesurfer_cascade_rcn` | `--arch cascade --n-cascades 2 --stage vxm --rcn` | ✅ test 0.8235（ep480；5060ti 掃 val、跑 test，12-09 晚上完成） |
| 合併版 | `v3_freesurfer_cascade_pyramid_rcn` | `--arch cascade --n-cascades 2 --stage pyramid --rcn` | ✅ test 0.8241 |

另外：串 3 顆 `v3_freesurfer_cascade3_rcn`（`--n-cascades 3 --stage vxm --rcn`，參數 904,233）12-03 在 Colab 開跑、12-04 延期；12-09 14:12 改在 AI 從頭練，同日 17:02 練到第 17 輪時停掉、讓 AI 改練由粗到細＋correlation（`03` 2026-12-09）；.pt 你已刪，log 改名成 `log\v3_freesurfer_cascade3_rcn*_AIstop1209b.txt`（只在 AI）。下次從頭練。

## 第五種設計：correlation 層（2026-12-09 加；由粗到細＋C 12-11 練完）

- 方向：研究「怎麼把串接與由粗到細組合得好」，合併版可以加新模組（`03` 2026-12-09）；候選與證據見 `arch_methods.md`〈I〉
- 做法：照 DWP 期刊版的 C（DWCP；arXiv 2512.01913；原作 `rethink-reg` 的 `correlation.py`、`vxm_pwc.py` 的 `WarpCorrPyramidalDecoder`）：1/2～1/16 四層，固定特徵與搬過的移動特徵在 3×3×3 鄰域逐格做內積（27 個通道），**取代**搬過的移動特徵；原尺寸那層不加
- 開關：`--corr-radius 1`（`ASD/arch.py` 的 `corr_radius`；由粗到細與 `--stage pyramid` 都能用）；預設 0 ＝ 舊行為
- 參數：由粗到細 408,127 → 404,671；合併版 816,254 → 809,342
- 驗證：`ASD/verify_corr_seed.py`（12-09 全部通過；見下方〈驗證程式〉）
- **已練完**：`v3_freesurfer_pyramid_corr`（`--arch pyramid --corr-radius 1 --seed 42`，其他同 8-A 的 pyramid、500 輪），AI 12-09 17:04～12-11 04:32（TITAN RTX 每步約 2.55 秒；顯存約 13 GB）；排程 `chengyun_v3pcorr_train` 已刪。val 最高第 415 輪，test 130 位 Dice 0.8245，結果見 `thesis/results/v3.md` §2.4
- 跟 pyramid（0.8243）比要注意：pyramid 沒固定 seed、在 Colab L4（TF32）練，這顆在 TITAN RTX；差 0.001 上下不能算成 C 的效果
- 合併版＋C 先不練：AI 顯卡讓給同學（`03` 2026-12-10）

## 固定 seed（2026-12-09 加）

- `train_arch.py`／`run_train.py --seed s`：固定初始權重；抽受試者用獨立的亂數產生器、每一輪用 (s, 第幾輪) 重新產生 → 不同架構同一個 s 抽到同一串受試者、`--resume` 後順序不變
- 不會逐位元重現（grid_sample 反向傳播不固定、TF32）；不能取代重練雜訊（換 seed 重練才量得到）
- 原版 VoxelMorph 的 `train.py` 沒有 `--seed`；v3 已練好的幾顆都沒固定 seed

## 驗證程式

- `ASD/verify_cascade.py`：串 1 顆 = VxmDense、串 2 顆 = 第 0 步連跑兩次、存讀一致、舊模型照舊
- `ASD/verify_pyramid.py`：一開始幾乎不動、平移測試、存讀一致；第 5～8 項驗合併版
- `ASD/verify_rcn_dwp.py`：`--rcn`、`--dwp` 改前改後舊模型逐 voxel 相同、×1/n、detach、border、各層總形變
- `ASD/verify_corr_seed.py`（12-09）：舊模型改前改後逐 voxel 相同；`window_corr` 跟原作 `WinCorrTorch` 一致；有 correlation 的網路梯度、存讀、訓練跑得起來；同一個 seed 初始權重逐位元相同、接著練的受試者順序不變；`--corr-radius` 不一致時接著練會擋下來
- `ASD/analyze_combo_ablation.py`：合併版拆兩級（第 1 級後／兩級後 Dice、各級各層位移）
- 顯存：`--grad-checkpoint` 數字一樣、顯存約一半、慢約 1.24 倍
