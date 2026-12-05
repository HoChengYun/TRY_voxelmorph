# 評估

> 指標的操作型定義：`thesis/05_glossary.md`〈評估指標〉。定義與結果的細節：手冊 §26。

## 流程

1. 每隔幾輪存一顆 `.pt`；用 `ASD/test_dice.py --model-dir` 掃 val，得到 `dice_curve_val.csv`（多一欄 val 的 `ncc_loss`）
2. 挑 **val Dice 最高**的那一輪（不先平滑曲線；VoxelMorph 論文、TransMorph 官方程式同做法，手冊 §30.2）
3. 那一輪跑 test 一次：`ASD/test_dice.py --model ... --surface`（另算 HD95、SDlogJ） → `dice_<epoch>.csv`、`surface_<epoch>.csv`
4. 基準線：`ASD/test_dice.py --baseline`（只做 affine 的 Dice）
5. 比較兩個模型：逐位受試者配對（配對 Wilcoxon），報兩個 Dice、p 值（簡報上不報 ΔDice、不寫人數，見 `06_style_guide.md`）

- v3 一律加 `--atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex`（沒加旗標、標籤 ≥ 1000 時程式會停）
- 三條線的評估程式算法與 CSV 格式都同 `test_dice.py`：VXM 線用 `ASD/test_dice.py`（`ASD/arch.py` 的 `load_model()` 讀得懂三種模型）；重現線用 `ASD/reproduce/eval_repro.py`；TM 線用該專案的 `mixv2/eval_mixv2.py`
- 筆電掃 val 顯存不夠時：`PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.85,max_split_size_mb:128`（不加會碎片化 OOM，加不加結果相同；12-04 掃 v3 合併版時用的）
- 半監督模型另外看「未參與訓練之結構」與搬過去影像的局部 NCC：`ASD/check_semisup.py`
- ANTs SyN 對照：`ASD/ants_syn_baseline.py`（論文 §V-A-3 參數；`--merge-cortex`、`--save-seg-dir`），每位約 35 分鐘 CPU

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
