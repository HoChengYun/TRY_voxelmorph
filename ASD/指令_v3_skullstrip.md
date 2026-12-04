# v3 三種去頭殼各練一顆：操作單（cmd 版）

> **這三顆在問什麼**（老師 10/29 紅字 p8）：標籤固定用 FreeSurfer（aparc+aseg），**只換去頭殼工具**，
> 換工具之後 VoxelMorph 配準得好不好。
>
> - 三組的底圖都是 FreeSurfer 的 `orig.mgz`，影像 = orig × 各自的腦遮罩，**只差遮罩**（`data\skullstrip_compare\README.md`）
> - 前處理三組都一樣：`--n4`、各自算 affine 對到 MNI152（11-04 使用者決定各自算）
> - 切分三組共用：`data\skullstrip_compare\split_v3.json`，train 1061 / val 131 / test 131
> - 模型：**VoxelMorph 官方原版 `train.py`，一行不改**；設定同 **mix_exp6**（**速度場 SVF**、全尺寸積分、局部 NCC、λ 1）
>   🔴 11-19 使用者改成直接跑速度場（老師比較喜歡 SVF）；11-17 原本排的是位移場（mix_exp3 設定、`_exp3`），沒跑過
> - 🔴 **訓練量 500 輪（5 萬步）**（11-17 使用者）：訓練資料變成 2.5 倍（mixed_v2 時 mix_exp3 第 250 輪還在爬）
>
> | 實驗名 | 去頭殼 | 資料 |
> |---|---|---|
> | `v3_freesurfer_exp6` | FreeSurfer（`brainmask.mgz`）| `data\v3_freesurfer_preprocessed\` |
> | `v3_synthstrip_exp6` | SynthStrip | `data\v3_synthstrip_preprocessed\` |
> | `v3_tigerbx_exp6` | tigerbx | `data\v3_tigerbx_preprocessed\` |
>
> 跑的機器：**AI**。指令全部是 **cmd** 語法。**一次只跑一顆**（三顆依序）。
> v3 的資料、標籤、test 都跟 mixed_v2 不同，**數字不能跟 mix_exp6 等舊模型比**，只比這三顆彼此。
>
> 🆕 **11-30 加第 7 節**：FreeSurfer 那組再練一顆合併版 `v3_freesurfer_cascade_pyramid_rcn`，跟 `v3_freesurfer_exp6` 只差架構。
> 前三顆已經帶回，要跑的話直接跳到第 7 節。
>
> 🆕 **12-02 加第 8 節**：資料之後換成 v3，2 × 2 在 v3 上補齊：單獨的 cascade（`v3_freesurfer_cascade_rcn`）、pyramid（`v3_freesurfer_pyramid`），等第 7 節做完再跑。
> 最後更新：2026-12-02

---

## cmd 要注意的三件事

1. **每個指令都是一整行**：整行複製、貼上、按 Enter。看起來換行的地方是畫面自動折行
2. **換磁碟要用 `cd /d`**
3. 虛擬環境啟動成功的話，提示字元前面會多一個 `(vxm_env)`

---

## 0. 筆電這邊先做的（我做，AI 不用跑）

- [x] 三組前處理跑完（`log\v3_preprocess_<組>.txt` 最後一行 `完成！`；tigerbx 後段在 `..._tigerbx_part2.txt`），每組 train 1061 / val 131 / test 131（11-18）
- [x] 產生指紋檔：`check_dataset.py --write-manifest`（三個資料夾各一個 `dataset_manifest.json`；三組各 1323/1323 通過，11-18）。會印「沒有 subjects.txt，跳過對帳」：v3 不是從 fs_stats 來的，正常
- [ ] 要搬到 AI 的東西（共約 30 GB：FreeSurfer 11、SynthStrip 9.9、tigerbx 9.5）：

```
筆電（來源）                                                        →  AI（放這裡）
D:\MyHome\MRI\Cdisk_voxelmorph\v3_freesurfer_preprocessed\           →  D:\chengyun\TRY_voxelmorph\data\v3_freesurfer_preprocessed\
D:\MyHome\MRI\Cdisk_voxelmorph\v3_synthstrip_preprocessed\           →  D:\chengyun\TRY_voxelmorph\data\v3_synthstrip_preprocessed\
D:\MyHome\MRI\Cdisk_voxelmorph\v3_tigerbx_preprocessed\              →  D:\chengyun\TRY_voxelmorph\data\v3_tigerbx_preprocessed\
C:\Users\h4524\claude_cheng\IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz →  D:\chengyun\TRY_voxelmorph\IXI\
```

三個資料夾整個搬（含 split.json、dataset_manifest.json）；atlas 那個檔 `IXI\` 不進 git，要手動複製。筆電的資料 11-18 起都在 D 槽（`CLAUDE.md`），AI 上照舊放 repo 底下的 `data\`，下面的指令都不用改。

---

## 1. 開始前（AI）

```bat
cd /d D:\chengyun\TRY_voxelmorph
vxm_env\Scripts\activate.bat
git pull
```

檢查資料有沒有搬完整（每組約 10 分鐘，算 sha256）：

```bat
python ASD\check_dataset.py --check --dirs data\v3_freesurfer_preprocessed data\v3_synthstrip_preprocessed data\v3_tigerbx_preprocessed
```

（會印「沒有 subjects.txt，跳過對帳」，正常；要看的是最後一行「全部通過」。）

最後要印 `[v] 全部通過。` 才往下。出現 `🔴` 就先停下來跟我說（以前搬過只複製到 191／258 個的情況）。
「沒有 subjects.txt，跳過對帳」那行是正常的（v3 的名單在 split.json 裡）。

---

## 2. 起跑前檢查（不會真的開始訓練）

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_exp6 --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --gpu 0 --check-only
```

確認：訓練資料 **1061** 個、atlas 是 `atlas_mni152_09c_v3.npz`、epochs **500**。

🔴 最容易錯的四個參數：

| 參數 | 要寫 | 漏寫會變成 |
|---|---|---|
| `--int-steps` | **7**（速度場）| 寫成 0 = 位移場（11-17 舊版操作單是 0，照抄會跑錯）|
| `--int-downsize` | **1**（全尺寸積分）| 預設 2 = 半尺寸積分，平滑權重也偷偷變 2 倍 |
| `--lambda` | **1.0** | — |
| `--epochs` | **500** | 預設 250 |

---

## 3. 訓練（三顆依序）

**建議：一行跑完三顆**（前一顆正常結束才會接下一顆；中途出錯會停在那顆）：

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_exp6 --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --gpu 0 && python ASD\run_train.py --train-dir data\v3_synthstrip_preprocessed\train --exp-name v3_synthstrip_exp6 --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --gpu 0 && python ASD\run_train.py --train-dir data\v3_tigerbx_preprocessed\train --exp-name v3_tigerbx_exp6 --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --gpu 0
```

想一顆一顆跑的話，就是上面用 `&&` 隔開的三段，各自一行。

包裝腳本會自己存 `log\<實驗名>.txt`、`log\<實驗名>_script.txt`，權重存在 `models\<實驗名>\`，**不用自己加 `>`**。

**要跑多久**：同設定的速度場（mix_exp5）在 AI 上單獨跑每步 1.84 秒 → 一顆 5 萬步約 **26 小時**，三顆約 **3.2 天**。以第一個 epoch 印出來的 `time:` 為準。
顯存：mix_exp6 實際約 8.7 GB、預留約 15 GB，24 GB 的卡單獨跑放得下，不用設 `PYTORCH_CUDA_ALLOC_CONF`。
⚠️ 每步**超過 5 秒**就是顯存塞不下，先停下來跟我說，不要自己改參數。

**中斷了怎麼辦**：哪一顆斷了，就用那一顆的指令最後加 `--resume`（會從最後一個 `.pt` 接著跑），例如：

```bat
python ASD\run_train.py --train-dir data\v3_synthstrip_preprocessed\train --exp-name v3_synthstrip_exp6 --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --gpu 0 --resume
```

⚠️ `--resume` 會重開 `log\<實驗名>.txt`（覆蓋前面那段 log）。斷掉時先把那個 log 改名備份再續跑。

---

## 4. 用驗證集挑 epoch（每顆練完就可以做，不用等三顆都完）

> 🔴 **這一步要先 `git pull` 拿到 `test_dice.py --merge-cortex`**（11-17 已加，AI 上要 `git pull` 才有）。
> v3 的標籤是 aparc+aseg：皮質分成 68 區（1000～1999、2000～2999），沒有 3／42。
> 不併回去的話，論文 30 個結構裡的左右皮質會**安靜地被跳過**，Dice 變成 28 個結構的平均。

三組各跑一次起點（affine，不用模型）＋整條曲線。以 FreeSurfer 組為例（另兩組把三處 `freesurfer` 換掉）：

```bat
python ASD\test_dice.py --baseline --test-dir data\v3_freesurfer_preprocessed\val --exp-name v3_freesurfer_exp6 --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --gpu 0
python ASD\test_dice.py --model-dir models\v3_freesurfer_exp6 --test-dir data\v3_freesurfer_preprocessed\val --exp-name v3_freesurfer_exp6 --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --step 5 --gpu 0
```

- 輸出 `models\v3_freesurfer_exp6\dice_baseline_val.csv`、`dice_curve_val.csv`（100 個點）
- val 有 131 位（以前 51 位），曲線一顆大概要跑幾個小時
- **挑法**：取 `dice_mean` 最大的那個 epoch。三組各自挑

🔴 **不要拿 test 挑 epoch。** test 只跑一次。

---

## 5. test 評估（只跑一次）

把 `NNNN` 換成第 4 步挑出來的 epoch：

```bat
python ASD\test_dice.py --baseline --test-dir data\v3_freesurfer_preprocessed\test --exp-name v3_freesurfer_exp6 --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --gpu 0
python ASD\test_dice.py --model models\v3_freesurfer_exp6\NNNN.pt --test-dir data\v3_freesurfer_preprocessed\test --exp-name v3_freesurfer_exp6 --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --gpu 0
```

另兩組同樣換掉 `freesurfer` 與 `NNNN`。

---

## 6. 收尾、帶回來的東西

挑好 epoch、test 跑完之後，每組只留最佳那顆 `.pt`（500 個檔案很佔空間）。三組各帶回：

```
models\v3_<組>_exp6\NNNN.pt                 最佳 epoch 的權重
models\v3_<組>_exp6\dice_curve_val.csv      挑 epoch 的依據
models\v3_<組>_exp6\dice_baseline_val.csv   val 起點
models\v3_<組>_exp6\dice_baseline.csv       test 起點
models\v3_<組>_exp6\dice_NNNN.csv           test 結果
log\v3_<組>_exp6.txt                        訓練 stdout
log\v3_<組>_exp6_script.txt                 當初下的指令
```

配對比較、HD95、各結構、殘留體積 vs Dice（老師 p17）我在筆電這邊算。

---

## 7. 合併版：`v3_freesurfer_cascade_pyramid_rcn`（11-30 加）

**這顆在問什麼**：在 mixed_v2 上，合併版比原版 VoxelMorph 高 0.0149，51 位全部較高（手冊 §31.14.6）。現在訓練資料多 2.5 倍、test 131 位，看這個優勢還在不在。

- **架構**：照手冊 §31.14 第 2 顆 `mix_cascade_pyramid_rcn` 的設定，串 2 顆、每顆由粗到細、只開 `--rcn`。這是照 §31.14.5 的挑選規則選出來的。
  - 用架構版 `ASD\train_arch.py`。`run_train.py` 加了 `--arch`，就會改跑它。
- **其他設定**跟 `v3_freesurfer_exp6` 一字不差：同一份資料、mix_exp6 設定、500 輪。兩顆只差架構。
- **只練 FreeSurfer 那組**。另兩組要不要也練，等這顆回來再決定。
- **程式不用改**。訓練不讀標籤，評估一樣加 `--merge-cortex`。

先做第 1 步的 `cd`、啟動虛擬環境、`git pull`。資料第 1 步已經驗過，不用再驗。**不要跟其他訓練同時跑**（同一張卡）。

**7-1 起跑前檢查**（不會真的開始訓練）：

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_cascade_pyramid_rcn --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --arch cascade --n-cascades 2 --stage pyramid --rcn --gpu 0 --check-only
```

確認下面三項，有一項不對就先停下來跟我說：
- 訓練資料是 **1061** 個，epochs 是 **500**。
- `架構` 那一行要有「**串 2 顆由粗到細的網路**」和「**照 RCN 原作：每顆輸出乘 1/2、串接的 warp 取邊界值**」。
- `架構` 那一行**不能有**「照 DWP 原作」。

**7-2 訓練**：

```bat
set PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.9
```

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_cascade_pyramid_rcn --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --arch cascade --n-cascades 2 --stage pyramid --rcn --gpu 0
```

- log 第一行的「架構」跟 7-1 一樣，參數 816,254 個。每一行最後**不會**有 `ms:`，那是 `--dwp` 才有的。
- **要跑多久**：同一個架構在 mixed_v2 上（11-11，AI 單獨跑）每步 3.78 秒。5 萬步約 **52 小時**，約 2.2 天。
  - 以第一個 epoch 印出來的 `time:` 為準。
  - 超過 10 秒就是顯存塞不下，停掉跟我說。
- 噴 `CUDA out of memory`：改用省顯存模式，數字一樣，慢約 1.24 倍。
  - 先 `set PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.85`。
  - 再把上面那行訓練指令後面加 ` --grad-checkpoint --resume --yes`。
- **中斷了**：同一行訓練指令後面加 ` --resume`。
  - `--rcn` 一定要留著，漏了程式會擋。
  - 用過省顯存模式的話，`--grad-checkpoint` 也要留著。
  - ⚠️ `--resume` 會覆蓋 `log\v3_freesurfer_cascade_pyramid_rcn.txt`，先把它改名備份。

**7-3 val 掃每一顆**：

```bat
python ASD\test_dice.py --model-dir models\v3_freesurfer_cascade_pyramid_rcn --test-dir data\v3_freesurfer_preprocessed\val --exp-name v3_freesurfer_cascade_pyramid_rcn --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --step 5 --gpu 0
```

- 每 5 輪一點、共 101 點（含第 0 輪），跟 `v3_freesurfer_exp6` 的挑法一樣。
- 合併版推論比原版慢。照第 5 顆的實測（51 位 × 51 點 2.5 小時）推，131 位 × 101 點**約 13 小時**。
- val 的起點（`dice_baseline_val.csv`）不用再跑：資料一樣，直接用 `v3_freesurfer_exp6` 那份。
- 挑法：`dice_curve_val.csv` 裡 `dice_mean` 最大的 epoch。

**7-4 test（只跑一次）**，`NNNN` 換成 7-3 挑出來的 epoch：

```bat
python ASD\test_dice.py --model models\v3_freesurfer_cascade_pyramid_rcn\NNNN.pt --test-dir data\v3_freesurfer_preprocessed\test --exp-name v3_freesurfer_cascade_pyramid_rcn --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --gpu 0
```

**7-5 帶回來的東西**：

```
models\v3_freesurfer_cascade_pyramid_rcn\NNNN.pt               最佳 epoch 的權重
models\v3_freesurfer_cascade_pyramid_rcn\dice_curve_val.csv    挑 epoch 的依據
models\v3_freesurfer_cascade_pyramid_rcn\dice_NNNN.csv         test 結果
log\v3_freesurfer_cascade_pyramid_rcn.txt                      訓練 stdout
log\v3_freesurfer_cascade_pyramid_rcn_script.txt               當初下的指令
```

- AI 上的 `.pt` 先不要刪。之後可能要拆兩級看，硬碟不夠再跟我說。
- 帶回來之後，我在筆電這邊跟 `v3_freesurfer_exp6` 比：Dice、HD95、SDlogJ、沒參與訓練的結構，以及殘留 vs Dice。

---

## 8. 2 × 2 補兩格：單獨的 cascade、pyramid（12-02 加）

**為什麼要練**（12-02 使用者）：之後資料換成 v3，2 × 2（原版、cascade、pyramid、合併版）都要在 v3 上重練。

| 格子 | 實驗名 | 狀態 |
|---|---|---|
| 原版 | `v3_freesurfer_exp6` | ✅ 已帶回（0.8128），設定跟下面兩顆一字不差，不用重練 |
| cascade | `v3_freesurfer_cascade_rcn` | 這一節（8-B）|
| pyramid | `v3_freesurfer_pyramid` | 這一節（8-A）；▶ 12-04 改在 **Colab** 練（`ASD/指令_colab.md`）|
| 合併 | `v3_freesurfer_cascade_pyramid_rcn` | 第 7 節 |

- **每一格用的元件都跟合併版裡的一樣**，四格只差「有沒有 cascade、有沒有 pyramid」：
  - cascade 開 `--rcn`（合併版也開）。
  - pyramid **不開 `--dwp`**（12-02 使用者選的；合併版定案也沒有 DWP 的 ③④，手冊 §31.14.5）。
  - ⚠️ 所以 pyramid 那格跟 mixed_v2 簡報上那格（`mix_pyramid_dwp`）不同，對應的是 `mix_pyramid`。
- 其他設定同第 7 節：FreeSurfer 那組、mix_exp6 設定、500 輪、架構版 `train_arch.py`。程式不用改。
- **順序**：等第 7 節合併版的 val、test（7-3、7-4）做完再開始，先跑 pyramid（比較快），再跑 cascade。**一次只跑一顆**。
- ⏸ **什麼時候跑還沒定**（12-02 使用者）：合併版練完之後 AI 換朋友用，這兩顆等 AI 再空出來，或改到別台。
- ▶ **12-04 使用者：8-A 比較重要，改在 Colab 練、不要用省顯存的跑法**（L4 22.5 GB 放得下，pyramid 實際約 9.7 GB）。操作單 `ASD/指令_colab.md`（`EXP = 'v3_freesurfer_pyramid'`；訓練、val、test 指令跟這一節相同，只是由 `ASD/colab_train.py` 排順序）。原本在 Colab 練的串 3 顆延期。下面 8-A 的 AI 指令留著當參考。
- 先做第 1 步的 `cd`、啟動虛擬環境、`git pull`。

**8-A pyramid：`v3_freesurfer_pyramid`**

起跑前檢查（不會真的開始訓練）：

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_pyramid --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --arch pyramid --gpu 0 --check-only
```

確認：訓練資料 **1061** 個、epochs **500**；`架構` 那一行是「**由粗到細**」，**不能有**「照 DWP 原作」也不能有「串 2 顆」。

訓練：

```bat
set PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.85
```

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_pyramid --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --arch pyramid --gpu 0
```

- log 第一行參數 **408,127** 個；每一行最後**不會**有 `ms:`（那是 `--dwp` 才有的）。
- **要跑多久**：mixed_v2 的 `mix_pyramid_dwp` 在 AI 上每步 2.00 秒；v3 的原版比 mixed_v2 慢約 1.1 倍 → 約 2.2 秒，5 萬步約 **31 小時**。以第一個 epoch 的 `time:` 為準，超過 6 秒就停掉跟我說。
- 中斷了：同一行訓練指令後面加 ` --resume`；先把 `log\v3_freesurfer_pyramid.txt` 改名備份（`--resume` 會覆蓋）。

val 掃每一顆、挑 epoch（val 起點直接用 `v3_freesurfer_exp6` 那份，不用再跑）：

```bat
python ASD\test_dice.py --model-dir models\v3_freesurfer_pyramid --test-dir data\v3_freesurfer_preprocessed\val --exp-name v3_freesurfer_pyramid --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --step 5 --gpu 0
```

test（只跑一次，`NNNN` 換成 `dice_curve_val.csv` 裡 `dice_mean` 最大的 epoch）：

```bat
python ASD\test_dice.py --model models\v3_freesurfer_pyramid\NNNN.pt --test-dir data\v3_freesurfer_preprocessed\test --exp-name v3_freesurfer_pyramid --atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex --gpu 0
```

**8-B cascade：`v3_freesurfer_cascade_rcn`**

起跑前檢查：

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_cascade_rcn --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --arch cascade --n-cascades 2 --stage vxm --rcn --gpu 0 --check-only
```

確認：訓練資料 **1061** 個、epochs **500**；`架構` 那一行要有「**串 2 顆 VoxelMorph**」和「**照 RCN 原作：每顆輸出乘 1/2、串接的 warp 取邊界值**」，**不能有**「由粗到細」。

訓練：

```bat
set PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.9
```

```bat
python ASD\run_train.py --train-dir data\v3_freesurfer_preprocessed\train --exp-name v3_freesurfer_cascade_rcn --image-loss ncc --lambda 1.0 --epochs 500 --int-steps 7 --int-downsize 1 --arch cascade --n-cascades 2 --stage vxm --rcn --gpu 0
```

- log 第一行參數 **602,822** 個。
- **要跑多久**：mixed_v2 的 `mix_cascade_rcn` 在 AI 上每步 3.57 秒 × 1.1 ≈ 3.9 秒，5 萬步約 **54 小時**。超過 10 秒就停掉跟我說。
- 噴 `CUDA out of memory`：同第 7 節，改 `0.85`、訓練指令後面加 ` --grad-checkpoint --resume --yes`。
- 中斷了：同一行加 ` --resume`（`--rcn` 一定要留著）；先把 `log\v3_freesurfer_cascade_rcn.txt` 改名備份。

val、test 同 8-A，把三處 `v3_freesurfer_pyramid` 換成 `v3_freesurfer_cascade_rcn`。

**8-C 帶回來的東西**（兩顆各一份，同 7-5）：`NNNN.pt`、`dice_curve_val.csv`、`dice_NNNN.csv`、`log\<實驗名>.txt`、`log\<實驗名>_script.txt`。AI 上的 `.pt` 先不要刪。

---

## 怎麼判讀（帶回來之後）

- 三組的 **affine 起點本身就會不同**（11-04 示範：各自算 affine，tigerbx 的縮放每位都最大，affine 後 Dice 差 ≤ 0.014）。
  所以要同時看「起點 → 配準後」兩個數字，不能只看配準後
- 同一套設定重練一次 test 會差約 0.0006（§31.14.1）。三組差在 0.001 以內 → 打平
- 標籤一律是 FreeSurfer 的：三組的差異 = 去頭殼工具（遮罩）＋它造成的 affine 差異，沒有混進標籤差異（以前 tigerbx 那套連標籤都換了）

---

## 注意事項

- 🔴 `--int-steps 7`、`--int-downsize 1`、`--lambda 1.0`、`--epochs 500`、`--image-loss ncc` 都要明寫
- 三組的 `--atlas` 都是預設的 `IXI\atlas_mni152_09c_v3.npz`（前處理時對到的也是它）
- 訓練不讀標籤（`train.py` 只讀 `vol`），所以第 3 步不需要等 `--merge-cortex`
- 📌 跑完把結果補進 `ASD\ASD相關手冊.md`、`CLAUDE.md` 待辦 0c
