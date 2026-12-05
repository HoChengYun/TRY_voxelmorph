# Kang et al. 2023 — Dual-stream Pyramid Registration Network（Dual-PRNet）

- **書目**（PDF 第 1 頁核對）：M. Kang, X. Hu, W. Huang, M. R. Scott, M. Reyes. *Dual-stream Pyramid Registration Network.* Medical Image Analysis（PDF 抬頭寫 2023）；arXiv:1909.11966v2（2023-04-01）。卷期頁碼：待查證
  - ⚠️ 舊筆記寫的是「Dual-PRNet：Hu et al., MICCAI 2019；期刊版 Dual-PRNet++（Kang et al., MedIA 2022）」；本機 PDF 是期刊版，抬頭寫 2023，年份待查證
  - 會議版（Hu et al., MICCAI 2019）沒有 PDF：待查證
- **PDF**：`文獻/reference/Dual-Stream Pyramid Registration Network.pdf`（15 頁）
- **程式**：https://github.com/kangmiao15/Dual-Stream-PRNet-Plus（來源：原理筆記〈參考〉）

## 研究問題

VoxelMorph 一次輸出形變；能不能用兩條路分別抽兩張影像的特徵，再用金字塔由粗到細地估計形變，處理大的形變（腦部 MRI、非監督）。

## 方法（來源：原理筆記、舊 CLAUDE.md 10-12 的對照）

- 兩張影像各一條路（每條路一整個 U-Net＋FPN），金字塔每一層只有一層卷積估計形變，由粗到細累加
- warp 特徵時切斷梯度；訓練技巧有暖身、梯度裁剪
- Fig. 6：coarse-to-fine 每一層的形變與對應影像（我們試作過同類的圖）

## 發現

TODO：結果數字待查證（現有筆記沒有整理）

## 與本研究的關係

- 由粗到細的概念來源；但**我們的 pyramid 結構上是 DWP**，不是 Dual-PRNet（引用寫「採 DWP，概念源自 Dual-PRNet」，03：2026-10-21）

## 可引用頁碼

待查證
