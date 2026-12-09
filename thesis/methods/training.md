# 訓練設定與常用指令

## 兩種常用設定

| 名稱 | 指令參數 | 用在哪 |
|---|---|---|
| mix_exp6 設定（**新實驗預設**，速度場） | `--image-loss ncc --lambda 1.0 --int-steps 7 --int-downsize 1` | v3 三種去頭殼（`v3_*_exp6`）、v3 的 2 × 2；老師比較喜歡 SVF（03，2026-11-19） |
| mix_exp3 設定（VoxelMorph 論文 Table I，位移場） | `--image-loss ncc --lambda 1.0 --int-steps 0 --int-downsize 1` | 只在重現論文、跟論文的位移場數字對照時用；重現實驗的 VoxelMorph 對照組（03，2026-10-31）。要用先問 |

- 其他預設：`--lr 1e-4`、`--batch-size 1`、`--steps-per-epoch 100`
- 訓練量：mixed_v2 是 250 輪（2.5 萬步）；v3 是 **500 輪（5 萬步）**（03，2026-11-17）
- 挑 epoch：val Dice 最高的那輪跑一次 test（`methods/evaluation.md`）
- 架構版（cascade、pyramid、合併）用 `ASD/run_train.py --arch ...`，會改跑 `ASD/train_arch.py`（`methods/architecture.md`）
- v3 各顆的完整指令：`ASD/指令_v3_skullstrip.md`（第 7 節合併版、第 8 節 2 × 2 補兩格）、`ASD/指令_colab.md`（Colab）
- 每顆實驗的指令一定要存成 `log/<實驗名>_script.txt`
- `run_train.py --resume`：2026-12-09 起 log 與指令記錄都接在後面寫（commit 46d8472）；以前是寫入模式重開、會蓋掉舊 log
- 固定 seed（2026-12-09 起，只有架構版）：`run_train.py --arch ... --seed s`；固定初始權重與抽受試者的順序，不會逐位元重現（`methods/architecture.md`〈固定 seed〉）。原版 `train.py` 沒有這個參數

## 🔬 超參數：λ 的尺度取決於 image-loss（最容易誤判的一點）

**同一個 λ 在 MSE 和 NCC 之間意義完全不同**，因為兩者損失量級差兩個數量級。

論文（TMI 2019）Fig. 7 分兩張圖，**x 軸刻度不一樣**：

| image-loss | 損失量級 | 論文最佳 λ | `train.py` 預設 λ |
|---|---|---|---|
| MSE | ~0.005（影像已正規化到 [0,1]）| **0.01 – 0.02** | 0.01 ✅ 落在最佳區 |
| NCC | ~1（`-mean(cc)`）| **≈ 1 – 2** | 0.01 ❌ 小了兩個數量級 |

用 `log/exp*.txt` 最後一步的損失拆項實測（`train.py` 會印 `loss: 總計 (影像項, 平滑項)`）：

| 實驗 | image-loss | λ | 影像項 | 平滑項 | **平滑佔比** |
|------|-----------|---|--------|--------|------------|
| exp4 | ncc | 0.005 | -0.238 | 0.00282 | 1.17% |
| exp5 | ncc | 0.05 | -0.237 | 0.00799 | 3.26% |
| exp7 | ncc | 0.01 | -0.234 | 0.00301 | 1.27% |
| exp8 | ncc | 0.01 | -0.252 | 0.00201 | 0.79% |
| **exp6** | **mse** | **0.01** | 0.00204 | 0.00066 | **24.53%** |

🔴 **所有 NCC 實驗的平滑項只佔損失 1–3%，形同沒有正則化。**
exp5 把 λ 調大 10 倍也只從 1.2% 變 3.3%。**要用 NCC 的話，λ 應該往 0.5–2 試，不是在 0.05 以下打轉。**

📌 **最舊的 `VoxelMorph_PyTorch_實作指南.md` §6 其實寫對了**：它的範例指令是
`--image-loss ncc --lambda 1.0`，正好命中論文對 CC 的最佳值。
**是後續 exp3–exp8 偏離了這個設定**（改成 0.005 / 0.01 / 0.05），不是文件寫錯。

⚠️ 誠實邊界：論文主模型是非微分同胚（`int_steps=0`），repo 預設多了積分與 `loss_mult`，
所以 λ≈1 不保證能原封不動搬過來。但「差兩個數量級」這點，論文圖與 log 實測互相印證。

### 🔴 `--int-downsize` 同時改兩件事，位移場版只剩一件（2026-09-26 查原始碼確認）

| | 改什麼 | 哪裡 | 什麼時候有效 |
|---|---|---|---|
| ① | 速度場**先縮小 N 倍再積分**，積完放大回來（省時間，代價是細節少一點）| `networks.py:157` `resize = int_steps > 0 and int_downsize > 1` | **只有 `int_steps > 0`** |
| ② | 平滑懲罰**乘上 N** | `train.py:139` `loss_mult=args.int_downsize` | **永遠有效** |

👉 **位移場版（`--int-steps 0`）根本不積分，① 不存在，`--int-downsize` 只是「藏起來的 λ 倍數」。**
- 要調平滑就調 `--lambda`，位移場版的 `--int-downsize` 一律維持 **1**
- **它省不到顯存**：網路完全沒變（實測加寬版加了 `--int-downsize 2` 還是 13.5 GB）
- 實際平滑權重 = λ × int_downsize，這就是 mix_exp3 比 exp2 「平滑懲罰砍半」的來源

## 常用指令（舊 CLAUDE.md 原文；IXI 線時期寫的，路徑請換成現在的資料）

### 製作 atlas
```powershell
python IXI\make_atlas.py `
    --t1   IXI\mni_icbm152_nlin_asym_09c_nifti\mni_icbm152_t1_tal_nlin_asym_09c.nii `
    --mask IXI\mni_icbm152_nlin_asym_09c_nifti\mni_icbm152_t1_tal_nlin_asym_09c_mask.nii `
    --target-shape 192,224,192 `
    --method crop `
    --out IXI\atlas_mni152_09c_v3
```

### 前處理（全批，數小時；`--skip-done` 預設開啟可續跑）
```powershell
python IXI\preprocess_ixi.py `
    --out-dir IXI\IXI_preprocessed_v3 `
    --atlas   IXI\atlas_mni152_09c_v3.nii.gz `
    --save-nii
```

⚠️ `preprocess_ixi.py` 的 `--target-shape` **已移除**，輸出 shape 直接由 `--atlas` 決定。
（`make_atlas.py` 的 `--target-shape` **仍然存在**，兩者不要混淆。）

### 訓練
```powershell
python voxelmorph-code\scripts\torch\train.py IXI\IXI_preprocessed_v3\train `
    --atlas IXI\atlas_mni152_09c_v3.npz `
    --model-dir models\expN `
    --epochs 500 --gpu 0 `
    --lambda 0.005 --image-loss ncc > .\log\expN.txt 2>&1
```

🔴 **`--image-loss` 預設是 `mse`，不是 ncc。** 想跑 NCC 一定要明寫（exp6 就是沒寫，跑成 MSE）。
其他預設值：`--lr 1e-4`、`--lambda 0.01`、`--steps-per-epoch 100`、`--batch-size 1`、
`--int-steps 7`、`--int-downsize 2`。

⚠️ `datadir` 是**位置參數**，不是 `--datadir`。

⚠️ **`train.py` 沒有 `--ncc-win`**，NCC 窗格永遠是 `9`
（`voxelmorph/torch/losses.py:26`：`win = [9] * ndims if self.win is None`）。
要調 patch size 必須換腳本：
```powershell
python voxelmorph-code\scripts\torch\train\train_NCCPatchSize.py IXI\IXI_preprocessed_v3\train `
    --atlas IXI\atlas_mni152_09c_v3.npz --model-dir models\expN `
    --epochs 250 --gpu 0 --image-loss ncc --ncc-win 5
```

### 評估
```powershell
# 掃全部 epoch，畫四指標曲線（先做這步挑 epoch）
python voxelmorph-code\scripts\torch\batch_test_ixi.py `
    --model-dir models\expN --atlas IXI\atlas_mni152_09c_v3.npz `
    --test-dir IXI\IXI_preprocessed_v3\test --out-dir models\expN --step 1 --gpu 0

# 單一模型詳細評估 → CSV
python voxelmorph-code\scripts\torch\test_ixi.py `
    --model models\expN\0155.pt --atlas IXI\atlas_mni152_09c_v3.npz `
    --test-dir IXI\IXI_preprocessed_v3\test --gpu 0
```

### 視覺化（挑好 epoch 後）
```powershell
python draw-img\visualize_reg_ixi.py `
    --model models\expN\0155.pt --atlas IXI\atlas_mni152_09c_v3.npz `
    --test-dir IXI\IXI_preprocessed_v3\test `
    --out-dir models\expN\0155 --save-nii --gpu 0
```
輸出 5 種圖：triplanar / checkerboard / warped grid / overlay / Jacobian map，
加 `--save-nii` 另存 `warped_*.nii.gz` + `warp_*.nii.gz`。

📌 **ASD 線（有標籤）每位出 8 張**：再加 `ASD\visualize_dice.py` 的標籤重疊 / 輪廓 / 逐結構 3 張。
FreeSurfer 組、tigerbx 組、作者模型的完整指令見 `ASD/ASD相關手冊.md` §13 開頭的「視覺化速查」。
