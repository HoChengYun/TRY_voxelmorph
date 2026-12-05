# Jian et al. 2024 — Mamba? Catch The Hype Or Rethink What Really Helps（DWP）

- **書目**（PDF 第 1 頁核對）：B. Jian, J. Pan, M. Ghahremani, D. Rueckert, C. Wachinger, B. Wiestler. *Mamba? Catch The Hype Or Rethink What Really Helps for Image Registration.* arXiv:2407.19274v1（2024-07-27）。WBIR 2024——會議頁碼：待查證（PDF 抬頭只有 arXiv）
- **PDF**：`文獻/reference/Mamba Catch The Hype Or Rethink What Really Helps for Image Registration.pdf`（18 頁）
- **程式**：論文寫的 github.com/rethink-reg 已打不開；實際在 https://github.com/BailiangJ/rethink-reg（2026-08 更新成期刊擴充版：*Disentangling Architectural Progress in Medical Image Registration*，arXiv 2512.01913，待查證）
- 我們的重現：`ASD/reproduce/train_dwp.py`（直接 import 原作程式）

## 研究問題

VoxelMorph（CNN）→ TransMorph（Transformer）→ MambaMorph（Mamba），每換一種流行的方塊就說自己更好；真的是方塊的功勞嗎？

## 方法（來源：文獻筆記 §6、原理筆記 §3）

- 同一套訓練、5 個腦部資料集（OASIS、ADNI、IXI、LPBA、Mindboggle），公平比兩種改法：換方塊 vs 加對位專用的設計
- 四種對位專用設計：**D**（兩張影像共用 encoder、各自抽特徵）、**WP**（由粗到細＋每層先 warp）、**C**（correlation，半徑 1 的局部比對）、**I**（每層多修幾次）；VoxelMorph 線依序 Dual → DWP → DWCP → DWCPI
- DWP 的兩個細節（我們的 `--dwp`）：合成時 δ detach（`vxm_pwc.py`）；粗層（1/16、1/8、1/4）也算相似度＋平滑項，權重跟解析度成比例（論文 Implementation Details、`run_iter.py`）
- 實驗設定：LUMIR 訓練、λ 0.5、InstanceNorm、雙向、最細到 1/2 解析度；WBIR 版另加 Dice loss（γ 0.5）

## 發現

- LPBA（訓練時沒看過的資料）Dice %：VoxelMorph 67.0；Mamba 67.5、Transformer 67.3；四種設計全加 71.3
- 換方塊幾乎沒進步、多數情況還變差；對位專用的設計約 +1.5%（LPBA 上差更多）
- 作者主張先把每個元件的貢獻拆清楚，不要只追電腦視覺的流行

## 與本研究的關係

- 支持我們「不換方塊、一次加一種對位專用設計」的方向（`thesis/03_decisions.md` 2026-10-06）
- **我們的 pyramid 結構上就是 DWP**（共用 encoder、decoder 帶上一層的特徵），不是 Dual-PRNet
- v3 合併版沒有採用 ③④ 訓練細節（只開 `--rcn`）；論文要寫「金字塔沿用 DWP 架構，訓練細節未採用」
- 還沒做的設計：C（correlation）
- DWP 原作重現（orig_dwp）0.8104，高於 mix_exp3（`thesis/results/reproduction.md`）

## 可引用頁碼

待查證（結果表、Implementation Details 各在第幾頁）
