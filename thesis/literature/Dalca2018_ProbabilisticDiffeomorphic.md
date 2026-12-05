# Dalca et al. 2018 — VoxelMorph-diff（會議版）

- **書目**（PDF 第 1 頁核對）：A. V. Dalca, G. Balakrishnan, J. Guttag, M. R. Sabuncu. *Unsupervised Learning for Fast Probabilistic Diffeomorphic Registration.* arXiv:1805.04605v2（2018-09-14）。MICCAI 2018（oral）——會議名稱與頁碼：待查證（PDF 抬頭只有 arXiv）
- **PDF**：`文獻/reference/Unsupervised Learning for Fast Probabilistic Diffeomorphic Registration.pdf`（10 頁）
- 期刊擴充版：`Dalca2019_DiffeomorphicImagesSurfaces.md`

## 研究問題

學習式配準快，但多數用受限的形變模型、需要標籤、或不保證微分同胚（不折疊）；能不能有快速、非監督、又微分同胚的機率式配準。

## 方法（來源：文獻筆記 §6，2026-11-04 讀原文 PDF 核對）

- 網路輸出速度場的機率分布，scaling and squaring 積分得到微分同胚的形變
- 這一版的參數化：σ² ≈ 0.035²、λ = 70,000（跟期刊版不同）
- 資料：7,829 位 T1

## 發現

TODO：會議版的數字待查證（文獻筆記只整理了期刊版的 Table 1、2）

## 與本研究的關係

- 速度場版 VoxelMorph（repo 預設 `--int-steps 7`）出自這條線；詳見期刊版筆記

## 可引用頁碼

待查證
