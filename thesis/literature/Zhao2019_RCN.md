# Zhao et al. 2019 — Recursive Cascaded Networks（RCN）

- **書目**（PDF 第 1 頁核對）：S. Zhao, Y. Dong, E. I-C. Chang, Y. Xu. *Recursive Cascaded Networks for Unsupervised Medical Image Registration.* arXiv:1907.12353v3（2019-10-22）。ICCV 2019——會議頁碼：待查證（PDF 抬頭只有 arXiv）
- **PDF**：`文獻/reference/Recursive Cascaded Networks for Unsupervised Medical Image Registration.pdf`（16 頁）
- **程式**：https://github.com/microsoft/Recursive-Cascaded-Networks（TensorFlow 1.4；我們翻成 PyTorch：`ASD/reproduce/rcn_torch.py`）

## 研究問題

一次對不好時，能不能把網路串起來、一段一段修，而且能訓練很深的串接。

## 方法（來源：文獻筆記 §6、原理筆記 §2）

- 把底層網路（VoxelMorph 或 VTN）串起來，每一顆拿「到目前為止搬好的影像」再修一次
- 每一顆有自己的權重、一起訓練；相似度只看最後搬好的影像；每一顆的形變都罰平滑
- 細節（我們的 `--rcn`）：每顆輸出 ×1/n；串接時 warp 的邊界取邊界值（論文 §3.1 有寫）
- 相似度用全域相關係數；腦部實驗是 scan-to-atlas（訓練 ADNI、ABIDE、ADHD，測 LPBA 56 個結構），影像縮成 128³，VoxelMorph 是位移場版

## 發現

- LPBA Dice：VoxelMorph 串 1／2／3／5 顆 = 0.688／0.699／0.706／0.708；VTN 串到 10 顆 0.686 → 0.716（越後面加得越少）
- 測試時連跑好幾次（只訓練一顆）：0.686／0.694／0.695，第 3 次幾乎沒再進步
- 串兩顆 vs 把一顆加寬到參數差不多：0.699 vs 0.689 → 串起來比較好
- 時間：VoxelMorph 1 顆 0.15 秒、5 顆 0.41 秒（肝臟 CT）

## 與本研究的關係

- 我們的 cascade 照這篇（各自的權重、一起訓練）；第 0 步 test-time recursion 對應它的「測試時連跑」實驗；「串兩顆 vs 加寬」對應我們的 cascade vs mix_wide_vel
- 不同的地方：我們每一顆用速度場、全尺寸 192×224×192；RCN 沒有由粗到細
- 照原作重現（orig_rcn_vtn3）時小腦被撐大，推測是亮的 MNI152 atlas＋全域相關係數（`thesis/results/reproduction.md`）

## 可引用頁碼

待查證（§3.1 邊界取值、LPBA 結果表、測試時連跑的實驗各在第幾頁）
