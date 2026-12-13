# 資料

> 各版資料的名稱與「v3」的兩個意思：見 `thesis/05_glossary.md`〈資料版本〉。
> 受試者處理規則（同一人判定、只留最後一次掃描、排除清單）的決定與理由：`thesis/03_decisions.md`。
> 詳細過程：手冊 `ASD/ASD相關手冊.md` §1–§20（ASD 線）；FreeSurfer 那端的說明：`FreeSurfer_到_VoxelMorph_交接.md`；個案紀錄：`D:\MyHome\MRI\FreeSurfer\docs\個案筆記.md`（本機，可能含個資，不進 repo）。

## 現在的主資料：v3 資料集（2026-11 起）

- **1323 位**：IXI 578、fs_subjects 233、ASD 164、Quanta_086~0200 103、MRS 70、VNT 68、DGM 54、QUANTA 53（IXI 已拿掉 3 位沒掃好的；FSS_A001 不含）
- **來源**：FreeSurfer（recon-all）的 `orig.mgz`（conform 後、有頭骨、沒偏場校正），全部 256³、1 mm、LIA，同一個格子 → 標籤不用搬
- **三種去頭殼**，都是 `orig.mgz` × 各自的遮罩，只差遮罩：
  - FreeSurfer：`brainmask.mgz` 非零處
  - SynthStrip
  - tigerbx（遮罩比另兩者小約 10%）
  - 筆電 11-16 交叉檢查過：三組名單、資料包、大小與 affine 都相同；腦內亮度跟 orig 逐體素相同
- **標籤**：FreeSurfer `aparc+aseg`（110 種標籤；併回 3／42 後跟 aseg 逐體素相同，1323 位中只有 MRS0100-3 差 5 個 voxel）；atlas 的標籤 `IXI/atlas_mni152_09c_v3_seg_aparc+aseg.npz`（`ASD/make_atlas_aparc.py`）
- **切分**：依資料包分層、seed 42 → train 1061／val 131／test 131（`ASD/make_split_v3.py` → `skullstrip_compare\split_v3.json`）；三組共用同一個切分。2026-12-13 起 test 130：A0131 目視掃描沒掃好，`test\A0131.npz` 搬到資料夾外的 `v3_excluded\<工具>\`，`split.json` 標 `excluded`（`03` 2026-12-13）。下面 11 月的進度紀錄保留當時的 131 位數字
- **前處理**（`ASD/preprocess_fs.py`，三組都加 `--n4`）：N4 偏場校正 → 各自用自己的去頭殼影像算 affine 對到 atlas → 正規化；標籤用同一個 affine＋最近鄰內插
  - 輸出：`D:\MyHome\MRI\Cdisk_voxelmorph\v3_{freesurfer,synthstrip,tigerbx}_preprocessed\`（11-18 三組都跑完，失敗 0）
  - 指令：`log\v3_preprocess_script.txt`；紀錄：`log\v3_preprocess_<組>.txt`
- **評估**：`test_dice.py` 一律加 `--atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex`
- 原始交付：`D:\MyHome\MRI\Cdisk_voxelmorph\skullstrip_compare\`（`README.md`；`synthstrip\synthseg\` 是朋友要的，不在比較裡）
- SynthSeg 的標籤（33 個）跟 FreeSurfer 不同（沒有 30／62、31／63、77、85、251～255；24 CSF 範圍差很多），訓練與 Dice 一律用 FreeSurfer 標籤

### v3 建置的完整紀錄（舊 CLAUDE.md〈待辦 0c〉原文）

📌 **10-29 使用者的下一步**（p8、p17 一起做）：先擴充資料成新的一版 v3，再用三種去顱骨（FreeSurfer／tigerbx／SynthStrip）各訓練一顆，標籤一律用 FreeSurfer（aseg；另匯出 `wmparc.mgz` 看白質分區）。
- **10-30 FreeSurfer 那邊（虛擬機）正在批次跑 SynthStrip＋SynthSeg**，做法是使用者決定的：
  - 名單 **745 位**：ASD 164、DGM 54、VNT 68、MRS 70、QUANTA 53（sub-0201～0291）、fs_subjects 233、Quanta_086~0200 103（新的一包，recon-all 7.4.1 都跑完）。**IXI 這批先不做**（FreeSurfer 還沒跑完；虛擬機上原檔只有 301 個，不是 581），但 **IXI 還是要併進 v3**（使用者 10-30）：等拿到跑完 FreeSurfer 的 IXI 再一起併、再切；網路上的資料（ABIDE 等）先不加。併好後只切一次，三套共用
  - SynthStrip、SynthSeg 2.0 的輸入都是 `mri/orig.mgz`（conform 後、有頭骨、沒偏場校正，0～255）；SynthSeg 不吃 SynthStrip 的結果，不加 `--parc`／`--robust`／`--crop`
  - 輸出在虛擬機外接硬碟 `/media/cheng/4CCCA1F2CCA1D68C/chengyun/`（還沒傳到筆電）：`synthstrip/norm/`（= orig × SynthStrip 遮罩）、`synthstrip/synthseg/`、`freesurfer_seg/<標籤>/`（aseg、aparc+aseg、aparc.DKTatlas+aseg、aparc.a2009s+aseg、wmparc，只轉格式）、`atlas/<標籤>/`、`orig/`（745 位，逐體素比對過）；全部 256³、1 mm、LIA，跟 FreeSurfer 的 norm／aseg 同一個格子 → **標籤不用搬**
  - 進度（10-30）：SynthSeg 23/745，一顆 7～9 分鐘，估計 11/3 前後跑完
  - ✅ **11-16 FreeSurfer 組、SynthStrip 組到筆電**：`data\skullstrip_compare\`（說明 `README.md`；ssh 傳過來，md5 全部相同）。**1323 位**（IXI 578 已併入，已拿掉 3 位沒掃好的 IXI）：`orig\`、`freesurfer_strip\`（orig × `brainmask.mgz` 非零處）、`synthstrip\norm\`、`freesurfer_seg\<5 種標籤>\`、`atlas\<5 種標籤>\`（256³ LIA，要用 `mri_convert -rl IXI\mni152_09c_t1_padded256.nii.gz -rt nearest` 轉到補零 atlas 的格子）、`synthstrip\synthseg\`（朋友要的，不在比較裡）。
    筆電交叉檢查（11-16）：跟 tigerbx 的 1323 位名單、所屬資料包完全相同；1323 位 × 7 種檔（orig、三套影像、tigerbx 遮罩、aseg、aparc+aseg）大小與 affine 全部跟 orig 相同；每包抽一位，三套腦內亮度都跟 orig 逐體素相同（tigerbx norm = orig × mask）。腦遮罩大小 FreeSurfer ≈ SynthStrip > tigerbx（約少 10%）
- SynthSeg 標籤是使用者的朋友要的；訓練與 Dice 照老師的設計用 FreeSurfer 標籤。SynthSeg（無 `--parc`）33 個標籤、號碼沿用 FreeSurfer LUT；FreeSurfer 有、它沒有的：30／62、31／63、77、85、251～255（胼胝體歸進 2／41）；24（CSF）範圍差很多，互比要排除。標籤表 `data\synthseg\標籤表.tsv`
- FSS_A001：使用者確認跟 ASD 的 A001 是同一人，外接硬碟上 fs_subjects 的 A001 已刪（剩 233）。10-30 使用者說筆電那份也刪：`data\fs_subjects_data` 的 norm、aseg 丟到資源回收筒，`subjects.txt`、`fs_stats\*.tsv` 刪掉那一列（剩 233）。其他副本（`fs_subjects_preprocessed_v1`、`tigerbx_data`、v2 的兩份 val）還在
- 還沒決定：
  - FreeSurfer 這組照舊用 `norm.mgz`（偏場校正＋強度正規化過）的話，跟 SynthStrip 那組（orig × 遮罩）差的不只是遮罩。要只差遮罩：三組都用 `orig.mgz` × 各自的遮罩（FreeSurfer 的遮罩取 `brainmask.mgz` 非零處），再走同一套前處理。→ ✅ **10-30 使用者已請 FreeSurfer 那邊改成 `orig.mgz` × `brainmask.mgz` 的遮罩**，三組都是 orig × 各自的遮罩、只差遮罩（FreeSurfer 組因此跟 v2 的 `norm.mgz` 不同）。⚠️ `orig.mgz` 沒做過偏場校正：我們前處理時三組都要加 `--n4`（三組一起加，條件才一樣）：在筆電做 v3 前處理時，`ASD/run_preprocess.py`（或 `preprocess_fs.py`）多加 `--n4`，線性對位之前先做 `ants.n4_bias_field_correction`（`preprocess_fs.py:523-525`）；不用改程式、不用請 FreeSurfer 那邊做；`tigerbx_preprocessed_v2` 就是這樣做的
  - tigerbx 那組：✅ **11-16 交付 1323 位**，11-17 從 `data\tigerbx_data\fs_for_vxm_1323\` 整個搬到 **`data\skullstrip_compare\tigerbx\`**（跟另外兩組放一起；說明另存一份 `README_tigerbx.txt`）（norm = orig × tigerbx 遮罩、mask、aseg（tigerbx 的 43 標籤）、dgm（tigerbx 原始 1～12，沒換成 FreeSurfer 編號），說明在 `data\tigerbx_data\README.txt` 最後一段）。
    組成：IXI 578、fs_subjects 233、ASD 164、Quanta_086~0200 103、MRS 70、VNT 68、DGM 54、QUANTA 53（名字不重複：sub-0001～0085 是 fs_subjects、0086～0200 Quanta、0201～ QUANTA）。輸入是 FreeSurfer 的 `orig.mgz`，**跟舊的 520 位（原始 .IMA 直轉）來源不同，不能混用**，舊的 `fs_for_vxm\` 沒動。
    筆電抽查（11-16）：ASD／DGM／VNT／MRS／fs_subjects 名單跟我們的 `fs_stats\subjects.txt` 完全相同；各抽一位，affine 跟 FreeSurfer 的 norm 逐元素相同（同一個 256³ LIA 格子，標籤不用搬）；mask 外的 norm 都是 0。7 位 IXI-IOP 的 tigerbx aseg 缺胼胝體前段（254／255），我們訓練、評估用 FreeSurfer 的 aseg，不受影響。**前處理要加 `--n4`**。等 FreeSurfer 組（含 IXI 的 aseg）、SynthStrip 組到齊再一起切
  - ✅ **標籤用 aparc+aseg**（11-17 使用者，老師比較喜歡）。筆電 11-17 驗證：aparc+aseg 把皮質 68 區併回 3／42 後跟 aseg **逐體素相同**（抽 5 位，各包都有），所以論文那 30 個結構的 Dice 照算、數字跟用 aseg 一樣；`preprocess_fs.py` 的 `--seg-dir` 可直接指到 `freesurfer_seg\aparc+aseg`（seg 存 int16，放得下 2035）。atlas 的 aparc+aseg 轉到補零 atlas 格子：兩個格子只差軸對調／翻轉，筆電用 Python 搬，aseg 搬完跟 `ASD\atlas_out\atlas_aseg.nii.gz` 逐體素相同，aseg／aparc+aseg／wmparc 各標籤體素數不變。tigerbx 亮度沒改：使用者 11-17 確認過
  - ▶ **11-17 v3 前處理在筆電開跑**（三組依序，每位約 17～22 秒，估計共 19～24 小時）：切分 `data\skullstrip_compare\split_v3.json`（`ASD/make_split_v3.py`，依資料包分層、seed 42：train 1061／val 131／test 131）；
    atlas 標籤 `IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz`（`ASD/make_atlas_aparc.py`）；輸出 `data\v3_{freesurfer,synthstrip,tigerbx}_preprocessed\`，npz 的 seg 是 aparc+aseg（110 種標籤）；指令在 `log\v3_preprocess_script.txt`、紀錄 `log\v3_preprocess_<組>.txt`。
    試跑 A001、IXI002 × 3 組都正常（標籤 110 → 110）。
    ⏸ **11-17 晚使用者要關機**：FreeSurfer 組跑完後停下，SynthStrip、tigerbx 兩組**還沒開始**；之後照 `log\v3_preprocess_script.txt` 的指令各跑一次（每組約 7 小時）。
    同日改程式（使用者同意）：`test_dice.py` 加 `--merge-cortex`（＋標籤 ≥ 1000 沒加旗標就停），`check_dataset.py` seg 上限 255 → 14175；驗證：舊資料 baseline 跟以前逐值相同、v3 兩位跟獨立計算相同（30 個結構）、防呆兩種情況都擋下。v3 評估一律加 `--atlas-seg IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz --merge-cortex`
    ✅ **11-18 三組前處理都跑完**：都是失敗 0，train 1061／val 131／test 131。SynthStrip 那組 07:54 跑完；tigerbx 那組中途因為筆電重開機停過一次，從第 926 位接著跑（先確認停下時正在處理的那位沒有留下沒寫完的 npz），後段紀錄在 `log\v3_preprocess_tigerbx_part2.txt`。三組共約 30 GB，搬到 AI 照 `ASD/指令_v3_skullstrip.md` §0
  - ✅ 三組共用同一個 affine 還是各自算 → **各自算**（11-04 使用者）：每一路用自己的去頭殼影像算 affine，同實際使用情況。示範 3 位 × 3 路（`ASD/slides_src/2026-11-11_meeting/p1_demo_preproc.py`）：affine 的體積縮放 tigerbx 每位都最大（VNT045 FreeSurfer 1.26／tigerbx 1.29／SynthStrip 1.24），差 2～6%（殘留越多、縮放越小）；affine 後 Dice 差 ≤ 0.014 → 三路的差異會包含殘留造成的 affine 差異
  - ✅ **11-22 FreeSurfer、SynthStrip 兩顆帶回**（test 131 位；`v3_freesurfer_exp6` 第 430 輪、`v3_synthstrip_exp6` 第 500 輪，val 最高）：30 結構 Dice **0.8128 vs 0.8130**（FreeSurfer 較高 58/131，p = 0.41，打平；affine 0.6883 vs 0.6879；HD95 2.35 vs 2.34）。
    殘留中位數 FreeSurfer 440、SynthStrip 354、tigerbx 197 cm³（tigerbx 131/131 位最少）；被遮罩切掉的有標腦極少（中位數 0／0.08／0.67 cm³，多在顱頂 postcentral）。
    皮質 68 區（`ASD/v3_parcel_residue.py`）：同一位受試者比兩套，**哪一套在某區旁的殘留較多，那一套在該區的 Dice 較低**，12 區 FDR 顯著（背外側 10 區：superior parietal、caudal／rostral middle frontal、supramarginal、lateral occipital、postcentral；另兩側 entorhinal），L superior parietal 最強（r = −0.51）；反向 3 區都在內側（paracentral、R medial orbitofrontal）。
    ⚠️ 同一套工具內「殘留 vs Dice」會混到萎縮（腦溝寬於 10 mm 時溝裡的 CSF 在 5 mm 補成的球外，被算成殘留；bankssts、insula 就是這樣），所以用兩套之間的比較。顳極 FreeSurfer 較高（123/131）跟殘留、切除都對不上，原因未明。11-23 每人連線圖：12 區中 11 區超過一半的人「殘留較多那套 Dice 較低」（L superior parietal 98/131；L entorhinal 反向 37/131，FreeSurfer 在該區本來就高），兩套差最大也 ≤ 0.03。11-23 改用事先依位置選的 32 個表面分區（外側面看得到的，不看 Dice）：26 區是殘留較多的那套 Dice 較低，131 位裡 91 位在自己的 32 區中超過一半如此（p < 0.001），但平均 Dice 只差約 0.004（0.642 vs 0.646）；例外在顳葉外側（middle／superior temporal）與 pars opercularis。顱底、內側的區方向不一致（temporal pole、entorhinal、paracentral 相反）。結果放進 11/25 簡報 Part 1（11 頁）
  - 🔴 **11-19 使用者改成直接跑速度場（老師比較喜歡 SVF）**：設定同 **mix_exp6**（`--image-loss ncc --lambda 1.0 --int-steps 7 --int-downsize 1`，跟 `log\mix_exp6_script.txt` 逐項對過，只差輪數 500），實驗名改成 `v3_{freesurfer,synthstrip,tigerbx}_exp6`；位移場那三顆（`_exp3`）沒跑過、先不跑。AI 上單獨跑每步約 1.84 秒（mix_exp5 實測）→ 一顆約 26 小時、三顆約 3.2 天。下面兩行是 11-04、11-17 的舊決定，留著當歷史
  - （舊）三組的模型 → **VoxelMorph 原論文設定**（11-04 使用者：「先跑 voxelmorph 原論文設定」）：同 mix_exp3（官方 repo `voxelmorph-code/scripts/torch/train.py`，`--image-loss ncc --lambda 1.0 --int-steps 0 --int-downsize 1`，250 輪 × 100 步 = 2.5 萬步；論文約 15 萬步）。11-04 再確認：**先跑位移場**（不跑速度場；作者的速度場版 VoxelMorph-diff 是機率式 MSE＋KL，PyTorch 版做不到，見 `文獻/對位模型文獻筆記.md` §6）；老師要 SVF 時再加跑 mix_exp6 設定。訓練量可能改成論文的 15 萬步（約 2.6 天／顆），使用者說之後再定
  - ✅ **訓練量 500 輪（5 萬步）**（11-17 使用者）：mix_exp3 第 250 輪 val 還在爬（每 50 輪平均 0.7934 → 0.7970 → 0.7990）、訓練資料變 2.5 倍；AI 上一顆約 21 小時、三顆約 2.6 天（位移場時的估計）。操作單 `ASD/指令_v3_skullstrip.md`，實驗名當時是 `v3_{freesurfer,synthstrip,tigerbx}_exp3`（11-19 改成 `_exp6`）。AI 排在 B3、B4 之前（使用者 11-17 確認）。✅ 評估要用的 `test_dice.py --merge-cortex`、`check_dataset.py` 放寬標籤上限，11-17 已改（見上面 ⏸ 那段）

🟢 **aseg vs aparc+aseg 併皮質**（11-27，1323 位全部比）：1322 位逐體素相同；只有 MRS0100-3（train）差 5 個 voxel（aseg 是 42、aparc+aseg 是 0）→ 用 aparc+aseg 併回 3／42 跟直接用 aseg 算的 Dice 相同，不用重做前處理。

## 之前的資料：mixed_v2（2026-09～11）

- 四包 FreeSurfer 資料 520 位（ASD 164、DGM 54、VNT 68、外部 234），train 418／val 51／test 51（80／10／10，依來源分層）：`D:\MyHome\MRI\Cdisk_voxelmorph\mixed_preprocessed_v2\`
- 影像用 FreeSurfer 的 `norm.mgz`，標籤 `aseg`；前處理不做 N4、不做去頭殼
- tigerbx 對照：`tigerbx_preprocessed_v2`（同一個切分，tigerbx 去頭殼＋tigerbx 標籤，`--n4`）
- 細節：手冊 §14–§20；實驗結果：`thesis/results/mixed_v2.md`

### ASD 線接入 FreeSurfer 標籤（舊 CLAUDE.md〈待辦 1〉原文）

> 🔴 **程式已經寫好了，不要重寫。**
> **完整操作細節在 `ASD/ASD相關手冊.md`**，先讀那份；程式是 `ASD/` 底下這兩支。

| 檔案 | 狀態 |
|---|---|
| `ASD/preprocess_fs.py` | ✅ 已完成 |
| `ASD/verify_seg_transform.py` | ✅ 已完成**並實測通過 6/6** |

`preprocess_fs.py` 已實作：
- 不做 N4、不做去顱骨（FreeSurfer 的 `nu.mgz` / `brain.mgz` 已處理過），保留 `--n4` / `--brain-extract` 可強制開啟
- aseg 用**與影像完全相同**的 Affine 變換 + 最近鄰內插搬過去，搬完若出現非整數值直接 raise
- **切分以「受試者」為單位**，歸戶規則做成外部設定檔 `--group-map`（TSV）
- 內建排除清單 `['A043', 'T085', 'A012', 'T065']`
- `--dry-run`（只看歸戶與切分）、`--only <subject>`（先驗 1 顆）、輸出 `split.json`
- 🔒 **執行閘門**：沒有 `--list-is-final` 時**拒絕批次執行**（exit code 2）

**已驗證的事實**（`verify_seg_transform.py`，ANTsPy 0.6.3）：
用同一個 `reg['fwdtransforms']` 把影像與標籤都以 nearestNeighbor 搬過去，
再把搬完的影像重新量化、與搬完的標籤逐 voxel 比對 → **0 / 8,257,536 不一致**。
反證：改用 `linear` 會捏造出 1,536,912 個原標籤集裡沒有的值。

**訓練端相容性也已驗證**：npz 有 `vol` + `seg` 兩個 key 時，
`voxelmorph/py/utils.py:63` 走 `npz[np_var]`（`np_var` 預設 `'vol'`），會正確取到 `vol` 不會拿到 `seg`。
`train.py` 用預設值實跑 2 epoch 正常。**VoxelMorph 那邊不用改。**

**✅ 已解決的**：
- **混掃描全面檢查**：2026-08-23 完成，167 個資料夾、**異常 0**，
  167 × 192 = 32,064 與實際檔案數完全閉合。閘門條件已滿足。
- **最終清單**：167 顆，已複製一份到 `ASD/subjects_final.txt` 進版控。
- **影像來源**：使用者選 `norm.mgz`（不是 `brain.mgz`），167 顆全體一致。

**✅ 前處理已完成（2026-08-23）**：
資料已落地 `data/ASD_data/norm`＋`aseg`（各 167 個，285 MB），
批次前處理跑完 **0 失敗、0 個標籤消失**，輸出 `data/ASD_preprocessed_v1/`
（切分當下 train 150 / test 17；**A016_1 於 QC 後移出 → 實際訓練 149 / 17**，**1.28 GB**）。

**個案**（排除清單、檔頭比對、要問老師的事）：📁 **個案紀錄見 `D:\MyHome\MRI\FreeSurfer\docs\個案筆記.md`**（四包資料唯一的一份，2026-09-17 整併）。
ASD 現行清單 164（train 148 / test 16）。以下「前處理已完成」「149 / 17」等段落是 167 顆清單時期的記錄，保留當歷史。

**清單**：
```
D:\MyHome\MRI\FreeSurfer\docs\ASD_可用清單_FINAL.txt   ★ 最終版（167 個）
D:\MyHome\MRI\FreeSurfer\docs\ASD_全部資料夾清單.txt   （170 個，含壞掉的）
```
⚠️ 舊的 `ASD_可用清單_暫定.txt`（166）**已被刪除**，不要再引用。

用 FINAL 清單 + `--grouping none` 的實跑結果：
**167 個掃描 → 167 位受試者，train 150 人/150 掃描、test 17 人/17 掃描，無人橫跨。**
之後 A016_1 於 QC 移出訓練集，**實際訓練是 149 / 17**。

**✅ Dice 評估腳本已完成：`ASD/test_dice.py`**（三種模式：`--baseline` / `--model` / `--model-dir`）。
視覺化是 `ASD/visualize_dice.py`。用法見 `ASD/ASD相關手冊.md` §13。

用的是 `voxelmorph-code/data/labels.npz`
（已實際載入確認：30 個 FreeSurfer 標籤 ID，`int64`）：
```
[2, 3, 4, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24,
 28, 31, 41, 42, 43, 46, 47, 49, 50, 51, 52, 53, 54, 60, 63]
```
這正好對應論文 Table I 的 30 個結構（收錄標準：在所有測試受試者中體積都 ≥ 100 voxel）。

## IXI 線（早期，2026-03～05）

IXI 這批本身沒有標籤，只能看 NCC／SSIM；IXI 線已停，v3 改用 FreeSurfer 跑過的 IXI 578 位。現在所有實驗用的 atlas（`atlas_mni152_09c_v3.npz`）是這條線做的。

### 資料流水線

```
IXI-T1 原始 .nii.gz (581)
  ↓ make_atlas.py：MNI152 2009c → 去顱骨 → clip 1~99% → [0,1] → 調整成 (192,224,192)
  ↓                輸出 atlas .nii.gz（帶 header，給 ANTs）+ .npz（給 train.py）
  ↓ preprocess_ixi.py
  │   ① ants.n4_bias_field_correction()
  │   ② antspynet.brain_extraction()   ← CPU，最慢的一步
  │   ③ ants.registration(type_of_transform='Affine') 對到 atlas
  │   ④ shape 驗證（必須等於 atlas）
  │   ⑤ clip 1~99% percentile → min-max 正規化到 [0,1]
  │   ⑥ np.savez_compressed(vol=img)
  ↓ train/ (522, 90%) + test/ (59, 10%)   seed=42
  ↓ train.py（scan-to-atlas，非監督）
  ↓ batch_test_ixi.py → 挑最佳 epoch
  ↓ visualize_reg_ixi.py → 出圖 + 存 nii
```

**npz 格式**：key 只有 `vol`，shape `(192, 224, 192)`，`float32`，值域 `[0, 1]`。
**目前沒有 `seg`**，所以評估只能用 NCC / SSIM，**報不出 Dice**。


### ⚠️ 資料版本：v1 / v2 / v3（最容易搞混的地方）

三個版本的 shape 都是 `(192,224,192)`、key 都只有 `vol`，**從檔案看不出差別**，
差別在 **atlas 是怎麼從 MNI152 原始 (193,229,193) 變成 (192,224,192) 的**：

| 版本 | 日期 | `make_atlas.py --method` | spacing | 說明 |
|------|------|--------------------------|---------|------|
| v1 (`IXI_preprocessed`) | 2026-03 | 早期 `scipy.ndimage.zoom` | 非 1mm | 舊版，🔴 **不可完整重現**（見下）|
| v2 (`IXI_preprocessed_v2`) | 2026-04-27 | `resample` | ≈(1.005, 1.022, 1.005) mm | **exp4–exp8 全部用這版** |
| **v3 (`IXI_preprocessed_v3`)** | 2026-05-19 | **`crop`** | **精確 1mm** | **現行**，裁掉背景而非縮放 |

> `--method crop` 直接裁掉邊緣背景 voxel，**spacing 維持精確 1mm**，
> 不像 `resample` 會把體素稍微拉長。新實驗一律用 v3 + `atlas_mni152_09c_v3.npz`。

🔴 **鐵則：訓練用的 `--atlas` 版本必須跟 `datadir` 的資料版本一致。**
混用會出現 `Sizes of tensors must match` 或（更糟）安靜地訓練出對不準的模型。

⚠️ **v1 不可完整重現**（2026-08-23 更正）：舊版本文寫「atlas 檔案已刪除」——**其實還在**，
在 `IXI/mni_icbm152_nlin_asym_09c_nifti/v1/` 底下：

```
atlas_mni152_09c_v1.npz          (193,229,193)  原始尺寸
atlas_mni152_09c_resize_v1.npz   (192,224,192)  resize 後
```

**但只有 `.npz`，沒有 `.nii.gz`。** `preprocess_ixi.py` 的 ANTs 配準需要帶 header 的
`.nii.gz` 做空間初始化，所以拿這兩個 npz 仍然重現不了 v1 的前處理。
結論不變（不要用 v1），但理由是「缺 header」而不是「檔案不見了」。

