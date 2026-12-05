# Balakrishnan et al. 2019 — VoxelMorph

- **書目**（從 PDF 第 1 頁核對）：G. Balakrishnan, A. Zhao, M. R. Sabuncu, J. Guttag, A. V. Dalca. *VoxelMorph: A Learning Framework for Deformable Medical Image Registration.* IEEE Transactions on Medical Imaging, 38(8), Aug. 2019, pp. 1788–1800（PDF 共 13 頁，從 1788 起）
- **PDF**：repo 根目錄 `IEEEMedImag2019 VoxelMorph A Learning Framework for Deformable Medical Image Registration.pdf`
- **程式**：https://github.com/voxelmorph/voxelmorph（我們用 PyTorch 版，`voxelmorph-code/`）

## 研究問題

傳統配準每一對影像都要各自最佳化，資料一多就很慢；能不能學一個函數，輸入一對影像、直接輸出對齊它們的形變場。

## 方法

- CNN（U-Net 形式）輸入兩張影像，輸出形變；用 spatial transformer 搬影像
- 非監督損失：L_us = L_sim + λ·L_smooth（Eq. 4）
  - 相似度：MSE，或局部 cross-correlation，視窗 n = 9（Eq. 6；對應 `losses.py` 預設 win = 9）
  - 平滑項：位移場空間梯度的 L2（Eq. 7；對應 `Grad('l2')`）
- 半監督：多加標籤的 Dice 項 γ·L_seg（式 10；§V-G）
- 前處理：affine＋FreeSurfer 去頭殼，標籤來自 FreeSurfer
- Table I 的主模型是**位移場版**（非微分同胚）

## 發現（我們會引用的）

- **Table I**：VoxelMorph (CC) Dice 0.753、折疊 0.366%（19,077 voxel）；VoxelMorph (MSE) 0.752、0.184%（9,606）；ANTs SyN (CC) 0.749、0.185%（9,662）；NiftyReg (CC) 0.755、0.793%（41,251）。
  百分比的分母是固定的 5.2 M voxel（標題 "for our volumes with 5.2 million voxels within the brain"）
- 所有方法都有折疊小島，但 99.4–99.9% 的 voxel 仍是微分同胚
- **Fig. 7**（λ 敏感度）：MSE 最佳 λ 約 0.01–0.02；CC 最佳 λ 約 1–2（兩張圖的 x 軸刻度不同）
- 30 個結構：所有測試受試者中體積都 ≥ 100 voxel 的結構（我們的 `labels.npz`）
- §V-G（Fig. 9、10、Table IV）：標籤權重太大時，沒參與訓練的結構會變差；建議 γ = 0.01（MSE 尺度）
- 原文說「很多種架構可能都一樣好，架構不是這篇的重點」；編碼器像影像金字塔，但形變只在最後輸出一次（沒有由粗到細的對位）

## 與本研究的關係

- 我們的基礎模型；mix_exp3＝Table I 的設定（位移場、CC、λ 1）
- 折疊跟論文比用 voxel 數（`thesis/05_glossary.md`）
- 半監督 mix_exp8／9 的 γ 0.5／5 對應論文的 0.01／0.1（γ／λ 比例相同）
- 評估用同樣的 30 個結構

## 可引用頁碼

- 書目頁碼：pp. 1788–1800
- Eq. 4、6、7、式 10、Table I、Fig. 7、§V-G 各在第幾頁：待查證（要從 PDF 核對）
