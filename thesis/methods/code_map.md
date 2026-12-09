# 程式在哪、做什麼

> 改核心程式前先看 `CLAUDE.md`〈協作規則〉的約法三章。
> 每支程式更細的用法：程式開頭的 docstring、手冊 `ASD/ASD相關手冊.md` 對應的 §、各操作單 `ASD/指令_*.md`。

## 三條訓練支線與評估程式

（舊 CLAUDE.md〈常用指令：訓練程式的支線〉原文，2026-11-06 整理）

### 訓練程式的支線（2026-11-06 整理）

綽號（11-06 使用者要的，講話時用這個）：三條線叫「**VXM 線**」「**重現線**」「**TM 線**」，每支程式的綽號在表格第一欄。
⚠️ 「RCN 重現」（程式）跟 `train_arch.py` 的 `--rcn`（開關）是兩回事：前者是 RCN 原作翻過來的整套，後者只是在我們的串接上補兩個 RCN 的細節。

**1. VXM 線：VoxelMorph 原作程式這一支**（`vxm_env`）：`ASD/run_train.py` 是外殼，依參數交給下面三支之一

| 綽號 | 程式 | 是什麼 | 跑過／要跑的 |
|---|---|---|---|
| **原版** | `voxelmorph-code/scripts/torch/train.py` | 官方原版，原封不動 | mix_exp1～7、mix_wide、mix_wide_vel、tiger_exp1～3；之後 v3 資料的三種去頭殼也用它（mix_exp6 設定＝速度場，11-19 改）|
| **架構版** | `ASD/train_arch.py` | 官方 train.py 加「串接」「由粗到細」（網路在 `ASD/arch.py`），開關 `--arch`、`--stage`、`--rcn`、`--dwp`、`--dwp-ms-stage`（11-13）、`--corr-radius`、`--seed`（12-09）| mix_cascade 系列、mix_pyramid 系列；第一目標的 `mix_cascade_pyramid_rep2`／`_rcn`／`_dwp`／`_dwp_ms1`／`_rcn_dwp_ms1`（都已帶回，手冊 §31.14）；v3 的合併版 `v3_freesurfer_cascade_pyramid_rcn`（要跑）；v3 的 2 × 2 補格 `v3_freesurfer_pyramid`（8-A，12-04 改在 Colab 練，`ASD/指令_colab.md`）；Colab 上的串 3 顆 `v3_freesurfer_cascade3_rcn`（12-03 開跑、12-04 延期）|
| **標籤版** | `ASD/train_semisup.py` | 官方 train.py 加「訓練時也用標籤」（`run_train.py --seg-weight`）| mix_exp8、mix_exp9 |

**2. 重現線：照原作重現這一支**（`ASD/reproduce/`，手冊 §31）

| 綽號 | 程式 | 是什麼 | 跑過／要跑的 |
|---|---|---|---|
| **RCN 重現** | `train_rcn.py`＋`rcn_torch.py` | RCN 原作 TF 逐行翻成 PyTorch（`vxm_env`）| orig_rcn_vtn3、orig_rcn_vtn3_subj、rcn_vtn3_ncc（`--net_args "sim='ncc'"`）；B3 orig_rcn_vxm1、B4 orig_rcn_vxm2 |
| **DWP 重現** | `train_dwp.py` | 直接 import DWP 原作程式、只換資料（`venv_dwp`）| orig_dwp |

**3. TM 線：TransMorph 這一支**（另一專案 `D:\MyHome\MRI\Transmorph_NewArchitecture\mixv2\`，用該專案自己的 `venv`）

| 綽號 | 程式 | 跑過的 |
|---|---|---|
| **TM** | `train_mixv2.py` | tm_mixv2（`--legacy` = 舊設定，對齊 mix_exp3）|
| **TM-diff** | `train_mixv2_diff.py` | tm_diff_mixv2（官方 TransMorph-diff）|

**沒用過**：**窗格版** `voxelmorph-code/scripts/torch/train/train_NCCPatchSize.py`（可調 NCC 窗格）。
評估：1 用 `ASD/test_dice.py`（`ASD/arch.py` 的 `load_model()` 讀得懂三種）；2 用 `ASD/reproduce/eval_repro.py`；3 用該專案的 `mixv2/eval_mixv2.py`。三支算法與 CSV 格式都同 `test_dice.py`。

## 目錄結構與逐檔說明

（舊 CLAUDE.md〈目錄結構〉原文；各次簡報資料夾的逐日修改紀錄已收成一行，原文在 `thesis/_archive/CLAUDE_舊版_2026-12-05.md`）


```
C:\Users\h4524\claude_cheng\
├── voxelmorph-code\                    # VoxelMorph 官方 repo（含本地修改）
│   ├── voxelmorph\                     # 套件本體（torch\losses.py、torch\networks.py 在這）
│   ├── data\
│   │   ├── atlas.npz                   # OASIS atlas：keys = vol / seg / train_avg（各標籤平均亮度，沒有程式在用）
│   │   ├── labels.npz                  # ⭐ Dice 評估用的 30 個 FreeSurfer 標籤 ID
│   │   ├── generated_uncond_atlas.npz  prob_atlas.npz
│   │   ├── prob_atlas_T1_stats.npz     prob_atlas_mapping.npz
│   │   └── test_scan.npz
│   └── scripts\torch\
│       ├── train.py                    # 主訓練腳本
│       ├── test_oasis.py               # OASIS 用（需要 seg，IXI 跑會報錯）
│       ├── test_ixi.py                 # ⭐ IXI 用：單一模型 NCC / SSIM → CSV
│       ├── batch_test_ixi.py           # ⭐ 掃全部 .pt，畫 epoch 曲線
│       ├── batch_test_oasis.py         register.py
│       └── train\train_NCCPatchSize.py # 可調 --ncc-win 的訓練變體（⚠️ 目前尚未用它跑過任何實驗）
├── ASD\                                # ⭐ FreeSurfer 這條線的程式與筆記（**不放資料**）
│   ├── ASD相關手冊.md                  # ⭐ 這條線的完整操作手冊，先讀這個
│   ├── img\                            # 手冊用的圖 + 產生它們的 make_*.py（skullstrip_*.png 含受試者切片，使用者同意公開；新增前先問）
│   ├── preprocess_fs.py                # FreeSurfer 產物 → npz（含 seg）
│   ├── verify_seg_transform.py         # 驗證 affine 共用 + 最近鄰內插（已實測 6/6 通過）
│   ├── verify_one_subject.py           # 單顆量化驗證（含左右翻轉檢查）
│   ├── verify_conform_roundtrip.py     # 量 conform 來回的位移（0.0032 voxel）
│   ├── make_padded_atlas_input.py      # atlas 補零成 256³，讓 recon-all 零內插
│   ├── make_atlas_seg.py               # atlas aseg 切回訓練空間
│   ├── make_mixed_set.py               # ⭐ 多資料集併成一份（預設實體複製），給混合訓練
│   ├── check_dataset.py                # 搬到別台機器後驗資料（sha256 manifest + 內容檢查）
│   ├── make_val_split.py               # 從 train 切 val（test 不動、可 --undo）
│   ├── make_split.py                   # ⭐ 整批重切 train/val/test（依來源分層）
│   ├── make_split_v3.py                # v3（三種去頭骨，1323 位）前處理之前先切：同 make_split.py 的抽法，讀 subjects.tsv → split.json（給 preprocess_fs.py --split-from），11-17
│   ├── make_atlas_aparc.py             # atlas 的 aparc+aseg（等）→ 訓練空間 IXI\atlas_mni152_09c_v3_seg_<標籤>.npz；不用 mri_convert（兩個格子只差軸對調），併回 3／42 跟現有 v3 seg 逐體素相同才存，11-17
│   ├── author_model.py                 # 作者的 Keras 模型（.h5）搬進 PyTorch（手冊 §19）
│   ├── orient.py                       # 依 atlas 標籤判斷方向，視覺化前轉成 RAS
│   ├── check_skullstrip.py             # ⭐ 去顱骨殘留：頭頂／顱底／後腦杓掃描 + 對照圖 + 算法說明圖（手冊 §21、§24.3）；--labels 3 42 = 對照圖改用老師的算法（只算皮質，§24.2）
│   ├── skullstrip_label_dice.py        # ⭐ 只平均殘留旁邊的結構的 Dice（老師要的做法，手冊 §24.2）
│   ├── skullstrip_local_dice.py        # 只算殘留附近 25mm 框內的體素（第一版、切空間，§24.2 補充）
│   ├── skullstrip_volume.py            # ⭐ 殘留改用體積（10/14 紅字）：seg closing＋補洞成「球」B，B 外非零 voxel 都算；--scan --analyze --r 5、--show（手冊 §28.3）；--data tigerbx 換成 tigerbx 那一套（10-22，§30.1）
│   ├── check_top_residue.py            # 頭頂的「殘留」是貼在皮質外面的東西還是漏標的皮質：放大圖、亮度剖面（手冊 §24.2 最後）
│   ├── check_folding.py                # 擠爆（|J|≤0）的點落在哪：熱圖、按區域、離腦表面多遠、放大一團（手冊 §24.1）
│   ├── check_bg_folding.py             # 由粗到細系列「腦外背景」的 folding：位置、每一層拆解、推論改 padding_mode='border' 驗證（10-18；接位移時 grid_sample 補 0 造成，全在影像最外圈，不影響 Dice）
│   ├── ants_syn_baseline.py            # 傳統方法對照：ANTs SyN（論文 §V-A-3 參數）對 test 51 位，Dice、folding 跟 test_dice.py 同算法；--subjects --save-dir 存視覺化用的結果
│   ├── test_dice.py                    # ⭐ Dice 評估（--test-dir / --exp-name / --atlas-seg）；--surface 另算 HD95、SDlogJ、論文定義折疊率（手冊 §26）；--model-dir 掃曲線多一欄 val 的 ncc_loss（同訓練的影像項，10-22，§30.2）；CPU 可跑但慢 8～24 倍
│   ├── check_semisup.py                # 半監督的檢查：沒參與訓練的結構 Dice、搬過去的影像 NCC（手冊 §27.2）；加寬版加 --gpu -1
│   ├── test_multipass.py               # 改架構第 0 步：不訓練，同一顆模型連跑 2～3 次、位移接起來再算 Dice（待辦 5）
│   ├── arch.py                         # 改架構用的網路：VxmCascade（串 n 顆，RCN；stage='pyramid' = 每一顆都由粗到細）、VxmPyramid（由粗到細；corr_radius 加 correlation 層，12-09）＋ window_corr() ＋ load_model()（評估腳本都改用它讀 .pt，舊模型照舊）
│   ├── train_arch.py                   # 訓練新架構（run_train.py --arch cascade / pyramid 會改跑這支）；--grad-checkpoint 省顯存；--crop / --max-steps 是筆電試跑用
│   ├── verify_cascade.py               # 串接網路的四項驗證（串 1 顆 = VxmDense、串 2 顆 = 第 0 步連跑兩次、存讀一致、舊模型照舊）
│   ├── verify_pyramid.py               # 由粗到細的驗證（一開始幾乎不動、平移測試、存讀一致）＋疊在一起的驗證（第 5～8 項）
│   ├── verify_rcn_dwp.py               # 10-21 照原作補的開關（--rcn、--dwp）：舊模型改前改後逐 voxel 相同、×1/n、detach、border、各層總形變（手冊 §29）
│   ├── verify_corr_seed.py             # 12-09 的 --corr-radius（correlation 層，DWCP）與 --seed：舊模型逐 voxel 不變、跟原作 WinCorrTorch 對答案、seed 與接著練的檢查
│   ├── visualize_dice.py               # ⭐ 標籤重疊 / 輪廓 / 逐結構長條圖
│   ├── plot_dice_curve.py              # dice_curve.csv -> Dice 曲線 + 折疊率兩格圖
│   ├── plot_loss_curve.py              # 訓練 log -> 每個 epoch 的 loss 曲線（總 / 影像 / 平滑）
│   ├── run_preprocess.py               # 前處理包裝（--src-dir / --out-dir / --n4 / --group-map）
│   ├── run_train.py                    # 訓練包裝（--train-dir / --exp-name / --check-only / --resume / --enc / --dec / --seg-weight / --corr-radius / --seed）
│   ├── train_semisup.py                # 訓練時也用 FreeSurfer 標籤（論文式 10，γ·L_seg）；run_train.py --seg-weight > 0 會改跑這支（手冊 §20.5）
│   ├── 指令_mix_wide.md                # mix_wide（U-Net 加寬 2 倍）的操作單，Drive 傳輸站\reg\script\mix_wide\ 也有一份（手冊 §23）
│   ├── 指令_mix_exp5.md                # mix_exp5（速度場＋全解析度，拆開「版本」與「解析度」）的操作單，Drive 傳輸站\reg\script\mix_exp5\ 也有一份（手冊 §20.5）
│   ├── 指令_mix_exp6.md                # mix_exp6（速度場＋全解析度＋平滑權重 1）的操作單，Drive 傳輸站\reg\script\mix_exp6\ 也有一份
│   ├── 指令_mix_exp7.md                # mix_exp7（速度場＋全解析度＋平滑權重 0.5），Drive 傳輸站\reg\script\mix_exp7\ 也有一份
│   ├── 指令_mix_wide_vel.md            # mix_wide_vel（加寬 2 倍＋速度場，老師 p25「改看看速度」），Drive 傳輸站\reg\script\mix_wide_vel\ 也有一份
│   ├── 指令_mix_exp8_9.md              # mix_exp8／9（訓練時也用標籤，γ 0.5／5，基礎同 mix_exp6），Drive 傳輸站\reg\script\mix_exp8_9\ 也有一份
│   ├── 指令_mix_cascade.md             # mix_cascade（改架構第 1 步：串兩顆，基礎同 mix_exp6），Drive 傳輸站\reg\script\mix_cascade\ 也有一份
│   ├── 指令_mix_pyramid.md             # mix_pyramid（改架構第 2 步：由粗到細，基礎同 mix_exp6），Drive 傳輸站\reg\script\mix_pyramid\ 也有一份
│   ├── 指令_mix_cascade_pyramid.md     # mix_cascade_pyramid（串兩顆＋由粗到細疊在一起，2 × 2 最後一格），Drive 傳輸站\reg\script\mix_cascade_pyramid\ 也有一份
│   ├── 指令_mix_pyramid_500.md         # mix_pyramid 接著訓練到 500 輪（新實驗名 mix_pyramid_500，免得蓋掉原本的 log；等 cascade_pyramid 跑完）
│   ├── 指令_mix_cascade_pyramid_500.md # mix_cascade_pyramid 從第 250 輪接著訓練到 500 輪（⏸ 10-21 暫停：舊版本程式）
│   ├── 指令_mix_rcn_dwp.md             # 照原作「機制」補細節重跑三顆（舊設定，手冊 §29，10-28 已帶回）
│   ├── 指令_reproduce.md               # ⭐ 照原作程式重現四顆：DWP、RCN（VTN 3 顆）、TransMorph、TransMorph-diff（照原作／縮短兩種訓練量，手冊 §31）
│   ├── 指令_rcn_ncc.md                 # RCN 只換成局部 NCC（第二步第一顆，`models\rcn_vtn3_ncc`，手冊 §31.11）
│   ├── 指令_mix_cascade_pyramid_ablation.md # 合併版為什麼變低（11-05，手冊 §31.14）：第 1 顆舊設定再練一次（rep2）→ 第 2 顆（只開 --rcn）、第 3 顆（只開 --dwp）都已帶回；第 4 顆 mix_cascade_pyramid_dwp_ms1（--dwp --dwp-ms-stage first，④ 改加在第 1 級，11-13；11-17 帶回 0.8196）；第 5 顆 mix_cascade_pyramid_rcn_dwp_ms1（再加 --rcn，11-29 帶回 0.8188）
│   ├── 指令_v3_skullstrip.md           # v3 三種去頭殼各練一顆（老師 10/29 p8）：原版 train.py、mix_exp6 設定（速度場，11-19 從 mix_exp3 改）、500 輪；v3_{freesurfer,synthstrip,tigerbx}_exp6，一次一顆（11-17）；第 7 節合併版 v3_freesurfer_cascade_pyramid_rcn（架構版 --rcn，11-30）；第 8 節 2 × 2 補兩格 v3_freesurfer_pyramid（不開 --dwp）、v3_freesurfer_cascade_rcn（--rcn），12-02
│   ├── 指令_colab.md                   # Colab 訓練＋評估的操作單（12-03 寫給串 3 顆，原名 指令_colab_cascade3.md；12-04 改成第 1 格選 EXP）：現在跑 8-A v3_freesurfer_pyramid（不省顯存，L4），串 3 顆 v3_freesurfer_cascade3_rcn 延期；Colab 六格＋必跑的 5b「守著」格（不然被當閒置收走）、第 4 格全尺寸試跑 20 步算運算單元；訓練用 ≥ 20 GB 的卡，val、test 換 T4（12-03 使用者）
│   ├── colab_train.py                  # 上面那份的一條龍（12-03 原名 colab_cascade3.py，12-04 加 --exp 選實驗、--smoke 試跑）：EXPS 裡有 v3_freesurfer_pyramid（不省顯存）、v3_freesurfer_cascade3_rcn（< 30 GB 自動 --grad-checkpoint）；訓練（Drive 上最新 .pt 接著練；< 20 GB 擋下）→ 在 ≥ 20 GB 的卡上練完就停（val、test 留給 T4，--eval-here 例外）→ val 每 5 輪分兩半掃 → 挑 epoch → test --surface；做完的步驟跳過；只排順序，計算全在 train_arch.py、test_dice.py
│   ├── analyze_combo_ablation.py       # 合併版消融各顆：拆兩級（第 1 級後／兩級後 Dice、各級位移、每一級每一層的總形變）＋訓練過程圖 → models\combo_ablation\（11-13，手冊 §31.14.2；第 4 顆 11-17 已加入，§31.14.4）
│   ├── v3_parcel_residue.py            # v3 三種去頭殼（11-22）：皮質 68 區（aparc+aseg）配準後 Dice＋每一區旁的殘留（定義同 skullstrip_volume.py，每個殘留點歸給最近的有標結構）→ models\skullstrip_check\v3_parcels\<工具>.csv（要模型；30 結構平均已跟 test_dice.py 的 CSV 對過，每位差 ≤ 1.4e-4）；--mask-only：殘留＋被遮罩切掉的有標 voxel（不要模型，tigerbx 也能算）→ <工具>_mask.csv
│   ├── v3_effect_regions.py            # 老師 11/25（口頭）：挑殘留影響明顯的區來分析（12-02）。規則事先定（使用者選）：皮質 68 區，三對方法至少 2 對「殘留差 vs Dice 差」r < 0 且 q < 0.05（每對各自 FDR）→ 程式自己挑（VoxelMorph 11 區）；Spearman、Theil–Sen 斜率 → models\skullstrip_check\v3_effect_regions\（selection.csv、effect_vxm.csv）＋簡報圖；--ants：同樣那幾區改看 ANTs 的 Dice（FreeSurfer 組 12-04 做完再跑）。🔴 12-03 使用者：三對方法兩兩比較在多方法下不好（三對不獨立、「兩對」是自訂）→ 12/9 簡報拿掉這兩頁，挑區改用 v3_surface_slopes.py 的 selection
│   ├── v3_surface_slopes.py            # 老師 11/25（口頭，12-02 轉述）：研究更好的方法改善 11/25 p10、p11（連線圖＋數人數）。事先選的表面 32 區，受試者內迴歸（固定效應）一次用三種工具：Dice = 受試者效應＋工具效應＋β·殘留，β＝殘留每多 1 cm³ 的 Dice 變化，以受試者重抽 2,000 次得 95% CI；32 區合併成一個 β（一個檢定）。另算只扣受試者效應、三對 Theil–Sen 中位數當敏感度分析 → models\skullstrip_check\v3_surface_slopes\slopes.csv、models\deck_charts\1209_surface_slopes.png／.json；使用者說森林圖看不出各方法差異 → 另出 1209_surface_tools_L／R.png（同 p10、p11 版面，每區三種工具各一點＋受試者內 95% CI＋斜率虛線，每格座標範圍不同）；tools_L／R 放進 12/9 簡報第 4、5 頁（使用者 12-02）。🔴 12-03 加挑區（使用者選）：每區嚴格版 β（扣受試者＋工具效應）的重抽 p → 表面 32 區 BH FDR → β < 0 且 q < 0.05 入選 = 18 區（左 10、右 8）；slopes.csv 多 p_fe／q_fe／selected 欄，json 多 fe.p／fe.q／selected 與頂層 selection；入選版圖 1209_surface_tools_L／R_sel.png（每格多一行「嚴格」β）；原本的圖、數值不變（md5／逐鍵核對過）。⚠️ 規則是看過結果後才選的，18 區屬描述性；事先定的是 16 區合併那個檢定。12-04 晚加 ANTs 版（Dice 換成 ANTs SyN，殘留不變；每區算法抽成 region_stats()、pool()）→ slopes_ants.csv、json 的 ants 鍵、1209_surface_tools_L／R_ants.png；ANTs 只扣受試者的合併 β 左 −0.0020、右 −0.0019（VoxelMorph −0.0011）
│   ├── v3_ants_residue.py              # 🔴 12-04 三組都跑完（結果見待辦 0d p7）；region_r 圖改成點旁標編號、區名列在右下角（原本手調位置會疊字），印出的前 12 區清單修正排序（算不出 r 的區排最後；之前右腦的區被漏掉），數字與 JSON 不變。老師 11/25 p7（12-02）：v3 三種去頭殼換成 ANTs SyN 配準，殘留 vs Dice 的分析跟 VoxelMorph 並排（30 結構、皮質 68 區 Spearman、三群區域、BA）→ models\skullstrip_check\v3_ants\；ANTs 還沒做完的那套自動跳過
│   ├── reproduce\                      # ⭐ 照原作程式重現（10-28，手冊 §31）：train_dwp.py（DWP 原作程式只 import、只換資料；要 venv_dwp，requirements_dwp.txt）、
│   │                                   #   rcn_torch.py（RCN 原作 TF → PyTorch 逐行翻，MIT：LICENSE_RCN.txt）、train_rcn.py、verify_rcn_port.py（直接執行原作 TF 程式比對）、
│   │                                   #   eval_repro.py（DWP、RCN 的評估，算法與 CSV 同 test_dice.py）。原作 repo 不放進來：筆電 D:\MyHome\MRI\orig_repos\、AI D:\chengyun\orig_repos\
│   ├── subjects_final.txt              # 🟡 舊的 ASD 清單（08-23 版）；現行清單是 data\ASD_data\fs_stats\subjects.txt（164）
│   ├── atlas_out\                      # atlas 的 FreeSurfer aseg（256³）與驗證圖
│   ├── fs_check\                       # --only 單顆驗證輸出
│   └── slides_src\                     # meeting 簡報原始碼：舊 25 頁 .dc.html；2026-09_mix_tigerbx\ 是 29 頁 pptx 的產生器；
│                                       #   2026-09_mix_tigerbx\、2026-09-20_cross\、2026-10-14_redpen\、2026-10-28_redpen\、2026-11-11_meeting\、2026-11-25_meeting\、2026-12-09_meeting\：每次 meeting 一個資料夾（make_*.py 出圖、build.js 組版、講稿.md 寫進備忘稿）；有老師紅字的 pptx 不能覆蓋，清單見 thesis/04_advisor_feedback.md
│                                       #   各次簡報的逐日修改紀錄：thesis/_archive/CLAUDE_舊版_2026-12-05.md（目錄結構那節）
├── data\                               # ⭐ **所有資料集**（.gitignore 整個擋掉）。🔴 **11-18 起筆電上沒有這個資料夾了：資料全部在 `D:\MyHome\MRI\Cdisk_voxelmorph\`**（使用者不想放 C 槽，新資料也直接放那裡；11-17 先搬 15 個用不到的，11-18 使用者把剩下的也搬過去，v3 三組用指紋檔核對過）。下面樹裡的 `data\X`，在筆電上就是 `D:\MyHome\MRI\Cdisk_voxelmorph\X`；AI 上照舊是 repo 底下的 `data\X`。分析／簡報程式的預設路徑用 `DATA_ROOT`：D 槽那個資料夾存在就用它，不存在（AI）就用 repo 底下的 `data\`
│   ├── ASD_data\  DGM_data\  VNT_data\ # FreeSurfer 產物：fs_for_vxm\{norm,aseg}\ + fs_stats\subjects.txt
│   ├── tigerbx_data\                   # tigerbx 產物，沿用同樣目錄名（norm 其實是 _tbet，見其 README.txt）
│   ├── tigerbx\atlas\                  # tigerbx 對 atlas 的分割（256³）
│   ├── synthseg_preprocessed_v1\       # 上面那一位照 tigerbx 做法前處理（--n4，test\sub-0043.npz），只給簡報殘留圖用
│   ├── synthseg\test\{norm,aseg}\      # 第三套：SynthStrip 去顱骨＋SynthSeg 2.0 分割（10-27，目前只有 sub-0043；原始空間 192×256×256、原始強度、沒前處理；手冊 §30.5）
│   ├── ASD_preprocessed_v1\            # train 148 / test 16
│   ├── DGM_preprocessed_v1\            # train 49 / test 5（54 個掃描 = 52 人）
│   ├── VNT_preprocessed_v1\            # train 61 / test 7
│   ├── fs_subjects_data\               # 第四包（234 顆，2026-09-16；10-30 刪掉 FSS_A001，剩 233）。⚠️ 沒有 demographics.tsv
│   ├── fs_subjects_preprocessed_v1\    # train 234 / test 0（--test-frac 0）
│   ├── MRS_data\                       # 第五包：**70 個掃描＝70 人**，FreeSurfer 產物（256³、1mm、LIA），沒有年齡表。還沒前處理。
│   │                                   #   原本 130 個：同編號帶 -1/-2/-3 假設是同一人，使用者指定**每人只留最後一次掃描**
│   │                                   #   （MRS0261、-2、-3 只留 -3；MDMP001 可以用）。09-30 使用者整包換好、已照
│   │                                   #   data\MRS_建議拿掉_檔名.txt 核對：60 個都拿掉、70 個都在、沒有多的、fs_stats 一致。
│   │                                   #   **還有其他包新資料要來，等全部到齊再一起**併進來重切成 v3（一人一顆，不用另外歸戶）
│   ├── MRS_preprocessed_v1\            # MRS 70 顆前處理（--test-frac 0，都在 train\ 資料夾）。09-30 只借來做殘留實驗（手冊 §24.2），
│   │                                   #   **沒進過任何訓練**
│   ├── mixed_preprocessed_v1\          # 三包併起來 train 258 / test 28 + mixed_manifest.json
│   ├── mixed_preprocessed_v2\          # ⭐ 四包 train 418 / val 51 / test 51（80/10/10）+ split.json
│   ├── tigerbx_preprocessed_v1\        # tigerbx arm：同一個切分 train 258 / test 28
│   └── tigerbx_preprocessed_v2\        # tigerbx arm 520 顆，沿用 mixed_v2 切分 418/51/51（--n4）
├── IXI\
│   ├── IXI-T1\                         # 原始 IXI T1（581 張 .nii.gz）
│   ├── mni_icbm152_nlin_asym_09c_nifti\ # 下載的 MNI152 2009c
│   ├── make_atlas.py                   # 製作 atlas（→ .npz + .nii.gz）
│   ├── preprocess_ixi.py               # ⭐ 前處理主腳本
│   ├── visualize_preprocess_ixi.py     SeeHeader.m   read_nii_header.py
│   ├── atlas_mni152_09c_v2.{npz,nii.gz}  # resample 版
│   ├── atlas_mni152_09c_v3.{npz,nii.gz}  # crop 版（現行）
│   ├── atlas_mni152_09c_v3_seg.npz         # atlas 的 FreeSurfer 分割（Dice 用）
│   ├── atlas_mni152_09c_v3_seg_tigerbx.npz # atlas 的 tigerbx 分割（tigerbx arm 的 Dice 用）
│   ├── IXI_preprocessed\               # v1（舊，🔴 已不可重現）train 522 / test 59
│   ├── IXI_preprocessed_v2\            # v2       train 522 / test 59
│   ├── IXI_preprocessed_v3\            # v3（現行）train 522 / test 59 + nii\
│   ├── preprocess_vis\                 # --vis 模式輸出
│   ├── verify\                         # 方向 / 前處理驗證腳本 ×3
│   ├── orientation_verify\             NPZtoNII\   orientation_check.png
├── draw-img\
│   ├── visualize_reg_ixi.py            # ⭐ 學術級視覺化 + 存 nii（10-21 起 Jacobian 標題的 folding 只算 atlas 腦內、寫 voxel 數）
│   ├── visualize_reg_oasis.py          plot_epoch_curve.py
├── models\                             # 所有訓練權重（.gitignore，不進 git）
│   ├── exp1\  exp2_IXI\  exp3_IXI\  exp4\ … exp8\
│   ├── tm_mixv2\                           # TransMorph（另一專案）帶回的 CSV、train_log.txt 與筆電補算的 surface／semisup_check（沒有 .pt，.pt 在該專案 runs\tm_mixv2\）
│   ├── asd_exp1\  mix_exp1~9\  mix_wide\  mix_wide_vel\  mix_cascade\  mix_pyramid\  tiger_exp1~3\   # ASD 線（mix_exp2\cross_mix_tiger_exp2_exp3\ 是交叉評估）：最佳 .pt + dice_curve / dice_baseline / dice_<epoch>.csv + vis_*\
│   ├── deck_charts\                        # meeting 簡報用的圖（slides_src\2026-09-20_cross\make_*.py 產生；1014_*.png 是 2026-10-14_redpen\make_charts.py，1014_method_*.png 是同一夾的 make_method.py，1014_arch_{cascade,pyramid}.png 與 1014_arch_*_eq.png 是 make_arch.py；1028_resvol_*.png 是 2026-10-28_redpen\make_resvol.py）
│   ├── skullstrip_check\                   # 去顱骨殘留：520 顆的 CSV + 對照圖（手冊 §21）＋框內 Dice、後腦杓（§24）＋殘留體積 residue_volume_r*（§28.3）；cohorts\ 是各模型對 val、MRS 的 Dice
│   ├── folding_check\                      # 擠爆的點在哪：51 人熱圖、按區域 CSV、放大圖（手冊 §24.1）
│   ├── author_exp1\                        # 作者預訓練模型在 4 位 OASIS 上的視覺化（手冊 §19）
│   ├── atlas_creation_uncond_NCC_1500.h5   # 官方 TF 版預訓練權重
│   └── vxm_dense_brain_T1_3D_mse.h5        # 官方 TF 版預訓練權重
├── share_models\                       # ⭐ 進版控的最佳模型：每顆一個 <實驗>_good\（ASD、mix_exp1～9、mix_wide_vel、mix_cascade、tiger_exp1～3；mix_wide 那份資料夾叫 mix_wide\）
├── log\                                # 訓練 stdout + 當初的指令
├── oasis\                              # OASIS：oasis_npz\（vol + seg35）、prepare_author_check.py（作者模型對照，手冊 §19）
├── meeting報告\                        # 簡報 pptx（.gitignore）
├── 前一AI擔心的\                        # 文件稽核報告（另一個 session 產出）
├── 文獻\                               # 對位模型文獻筆記.md（LUMIR 排行、熱門程度、SITReg、VFA）、cascade與pyramid原理筆記.md（10-21，兩種架構的原理＋我們的數字）＋ img\（make_*.py 畫的教學圖）
├── thesis_fig\arch\                    # ⭐ 論文用架構圖（11-21，LaTeX／TikZ；內文 Times、方程式 newtxmath）：fig_rcn／fig_dwp／fig_combined（①～④ 標出打磨的位置）／fig_detach（③）／fig_ms_place（④ 放哪一級）；11-22 加 fig_compose（合成 ∘）／fig_ms（多尺度損失）／fig_scale（①）／fig_border（②）／fig_combined_plain（不標 ①～④；兩張合併圖的本體在 combined_body.tex）／fig_ch_vxm、fig_ch_dwp（各層通道數：VoxelMorph U-Net vs DWP，方塊寬 ∝ 通道數；PNG 也複製到 文獻\RCN、DWP 與合併架構\img\）.tex → out\*.pdf（向量，論文用）＋ out\*.png（600 dpi，投影片用）；`python thesis_fig\arch\build.py` 全部重編；style.tex 共用樣式（配色、沙漏、立方體、\dwpstage）；make_thumbs.py 產生示意小圖（MNI152 atlas＋人工形變，⚠️ 不是受試者、不是模型輸出）
├── thesis_fig\candidates\              # 論文結果圖候選（12-02）：依章節 ch3_methods／ch4a_arch／ch4b_skullstrip／ch5_discussion，推薦等級與狀態見 README.md；`python thesis_fig\candidates\collect.py` 從 models\ 重新複製＋總覽縮圖。🔴 圖（*.png）在 .gitignore 裡（有些含受試者 MRI 切片），只有 collect.py、README.md 進版控。使用者 12-02：①～④ 消融不在 v3 重做、論文先決定不放；TransMorph、RCN／DWP 重現要不要放論文之後再決定
├── voxelmorph_citations_dev.bib        # 官方 dev 分支的論文清單（作者群的後續論文，文獻筆記 §6）
├── FreeSurfer_到_VoxelMorph_交接.md    # FreeSurfer 端寫的接入說明
├── VoxelMorph_PyTorch_實作指南.md      # 🔴 最舊，見文末
└── IXI\ixi相關手冊.md                  # 🟡 停在 v2，見文末
```
