# Dalca et al. 2019 — VoxelMorph-diff（期刊版）

- **書目**（PDF 第 1 頁核對）：A. V. Dalca, G. Balakrishnan, J. Guttag, M. R. Sabuncu. *Unsupervised Learning of Probabilistic Diffeomorphic Registration for Images and Surfaces.* arXiv:1903.03545v2（2019-07-23）。Medical Image Analysis 2019——卷期頁碼：待查證（PDF 抬頭只有 arXiv）
- **PDF**：`文獻/reference/Unsupervised Learning of Probabilistic Diffeomorphic Registration for Images and Surfaces.pdf`（18 頁）
- 會議版：`Dalca2018_ProbabilisticDiffeomorphic.md`

## 研究問題

同會議版：快速、非監督、微分同胚、有機率解釋的配準；期刊版另外擴充到表面（surfaces）。

## 方法（來源：文獻筆記 §6，2026-11-04 讀原文 PDF 核對）

- 網路輸出**速度場**（stationary velocity field），每兩個 voxel 一個（半解析度），scaling and squaring 積分 **T = 7** 步（原文："trained with T = 7 integration steps"、"The velocity field is computed every two voxels"）
- **機率式**：同時輸出速度場每一點的平均 μ 與對角變異數 Σ；訓練時抽樣（reparameterization），測試時用平均；變異數可當不確定性地圖
- Loss＝影像項（高斯似然＝MSE）＋KL（先驗精度矩陣＝λ × 鄰近格點的 Laplacian），λ = 20
- Adam、lr 1e-4、batch 1；原文沒寫訓練多少步
- 資料：3,731 位 T1；FreeSurfer 去頭殼、affine、裁成 160×192×224；配到 atlas；29 個 FreeSurfer 結構算 Dice

## 發現

- Table 1、2：ANTs SyN（CC）Dice 0.749、折疊 9,060 voxel；VoxelMorph（CC，位移場）0.753、19,077；**VoxelMorph-diff 0.754、0.1** → Dice 一樣，折疊幾乎沒有
- （Table 1 另一欄寫 19,715／0.2，跟 Table 2 略不同，原文就是這樣）

## 與本研究的關係

- repo 預設 `--int-steps 7 --int-downsize 2` 就是這篇的「7 步、半解析度」；mix_exp5～7 與現在的 mix_exp6 設定是全尺寸變體
- **PyTorch 版沒有機率式那部分**（`networks.py:154` `use_probs=True` 會丟 NotImplementedError）；我們的 loss 是 NCC＋梯度平滑，不是論文的 MSE＋KL
- 我們的速度場結果（folding 近 0）跟這篇的方向一致

## 可引用頁碼

待查證（Table 1、2、T = 7 那段各在第幾頁）
