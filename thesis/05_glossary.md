# 術語中英對照與操作型定義

> 寫論文（英文）用 English 欄；跟你講話、寫筆記用中文。新術語照 `/thesis:handoff` 加在對應的段落。
> 前 6 張是術語表，欄位照 thesis plugin 的範本（中文｜English｜本研究的定義｜來源）；最後三張（資料版本、綽號、簡報用語）是對照表。
> 來源的簡寫：手冊 §＝`ASD/ASD相關手冊.md`；`literature/`、`methods/`、`results/`、`03`、`04`、`06` 都在 `thesis/` 底下。

## 配準基本

| 中文 | English | 本研究的定義 | 來源 |
|---|---|---|---|
| 配準 | registration | 把移動影像變形，對到固定影像。本研究是 scan-to-atlas：受試者影像（moving，已做 affine）→ MNI152 atlas（fixed） | `01_research_core.md` |
| 移動影像／固定影像 | moving image m／fixed image f | m＝受試者（affine only），f＝MNI152 atlas | `literature/Balakrishnan2019_VoxelMorph.md` |
| atlas | atlas (template) | MNI152 ICBM 2009c Nonlinear Asymmetric，去頭殼、裁切成 192×224×192、1 mm（`IXI/atlas_mni152_09c_v3.npz`；標籤 `IXI/atlas_mni152_09c_v3_seg_aparc+aseg.npz`） | `methods/data.md` |
| 仿射對齊 | affine registration | 前處理用 ANTs 做的線性對齊。結果表的「affine」＝只做仿射時的 Dice（起點、基準線） | `methods/data.md` |
| 映射 | mapping φ、Φ | φ(x)＝f 上的點 x 對到 m 上的位置（「目的地」）；Φ＝多段合成後的總映射；起點 Φ₀ = Id | `06`〈數學記號〉 |
| 位移場 | displacement field u、U | 「要走幾格」：φ = Id + u、Φ = Id + U | `06`〈數學記號〉 |
| 速度場 | stationary velocity field (SVF) | 網路輸出速度場 v，除以 2⁷ 後自己接自己 7 次（scaling and squaring，int_steps 7）得到 φ，幾乎不會折疊；int_downsize 1＝全尺寸積分 | 手冊 §20.5；`literature/Dalca2019_DiffeomorphicImagesSurfaces.md` |
| 微分同胚 | diffeomorphic | 平滑、可逆、不折疊的變形；SVF 版近似做到 | `literature/Dalca2019_DiffeomorphicImagesSurfaces.md` |
| 搬影像 | warping | (m∘φ)(x) = m(φ(x))；不要寫成 m(x + φ(x)) | `06`〈數學記號〉 |
| 合成 | composition ∘ | (φ₁∘φ₂)(x) = φ₁(φ₂(x))；位移 U = u₂ + u₁(x + u₂)；∘ 只用在映射上 | `06`〈數學記號〉 |
| 局部 NCC | local normalized cross-correlation | 訓練的影像相似度項，9×9×9 視窗（`losses.py` 預設）；loss 是負的 | `literature/Balakrishnan2019_VoxelMorph.md`（Eq. 6） |
| 全域相關係數 | global correlation coefficient | RCN 原作用的相似度（整張影像算一個） | `literature/Zhao2019_RCN.md` |
| 平滑項、λ | smoothness regularization, λ | 位移（或速度場）空間梯度的 L2；實際權重 = λ × int_downsize | `literature/Balakrishnan2019_VoxelMorph.md`（Eq. 4、7）；`methods/training.md` |
| γ | segmentation loss weight | 半監督的標籤 Dice 項權重；NCC 尺度下的 0.5／5 ≈ 論文 MSE 尺度的 0.01／0.1 | 手冊 §20.5；`03`（2026-10-04） |

## 架構

| 中文 | English | 本研究的定義 | 來源 |
|---|---|---|---|
| 串接 | cascade (RCN) | 串 n 顆網路，各自的權重、一起訓練；每顆修前一顆搬好的影像；相似度只看最後、每顆都罰平滑 | `literature/Zhao2019_RCN.md`；`methods/architecture.md` |
| 由粗到細 | coarse-to-fine (multi-resolution pyramid) | 從 1/16 起每一層都輸出形變，先把移動影像的特徵 warp 過去再修。我們的 pyramid 結構上是 DWP（Jian et al.），概念源自 Dual-PRNet | `literature/Jian2024_DWP.md`；手冊 §29 |
| 雙流編碼器 | dual-stream encoder | 兩張影像各自（共用權重）抽特徵 | `literature/Jian2024_DWP.md` |
| 測試時遞迴 | test-time recursion | 不重新訓練，同一顆模型連跑幾次、位移接起來（改架構第 0 步） | 手冊 §25.1 |
| 合併版 | combined (cascade × coarse-to-fine) | 串兩顆、每一顆都由粗到細；v3 用只開 `--rcn` 的設定 | 手冊 §31.14；`03`（2026-11-29） |
| 2 × 2 | 2 × 2 design | 原版、cascade、pyramid、合併版四格 | `methods/architecture.md` |
| `--rcn` | RCN details | ① 每顆輸出 ×1/n；② 串接時 warp 的邊界取邊界值（border） | 手冊 §29 |
| `--dwp` | DWP details | ③ 合成時 δ detach（stop-gradient）；④ 粗層（1/16、1/8、1/4）也算影像項＋平滑項，權重跟解析度成比例 | 手冊 §29 |
| ①～④ | four implementation details | ① ×1/n、② border、③ detach、④ 粗層 loss；`--dwp-ms-stage` 決定 ④ 加在第幾級 | 手冊 §31.14 |
| 加寬 | 2× width | U-Net 每層通道數 ×2（參數約 4 倍） | 手冊 §23 |
| 舊設定 | legacy setting（表上 ⁵） | 照原作「機制」自己實作、訓練對齊 mix_exp6 的 cascade／pyramid 系列，以及兩顆 TransMorph | 手冊 §31.9；`results/mixed_v2.md` 註 ⁵ |

## 去頭殼與殘留

| 中文 | English | 本研究的定義 | 來源 |
|---|---|---|---|
| 去頭殼 | skull stripping | v3 比三種：FreeSurfer（`brainmask.mgz` 非零處）、SynthStrip、tigerbx；三組都是 `orig.mgz` × 各自的遮罩 | `methods/data.md` |
| 殘留 | residue (residual non-brain tissue) | 去頭殼後留下的腦外組織。操作型定義（2026-10-13 起）：FreeSurfer seg 做 closing（半徑 5 mm）＋補洞成「球」B，B 外所有非零 voxel；單位 cm³。v3 把每個殘留點歸給最近的有標結構 → 各區殘留 | 手冊 §28.3；`ASD/skullstrip_volume.py`、`ASD/v3_parcel_residue.py` |
| 被遮罩切掉的有標腦 | over-stripped labeled brain | 有標籤、卻被去頭殼遮罩切掉的 voxel | `ASD/v3_parcel_residue.py`（`--mask-only`） |
| 頭頂殘留厚度 | vertex residue thickness | v2 時期（09-22～10-06）的量法：頭頂往下 25 mm、門檻＝皮質中位數 0.5 倍；10-13 起改用體積 | 手冊 §21、§24.2 |

## 標籤與分區

| 中文 | English | 本研究的定義 | 來源 |
|---|---|---|---|
| 30 個結構 | 30 structures | 論文 Table I 的 30 個 FreeSurfer 標籤（`voxelmorph-code/data/labels.npz`）：2, 3, 4, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 28, 31, 41, 42, 43, 46, 47, 49, 50, 51, 52, 53, 54, 60, 63 | `literature/Balakrishnan2019_VoxelMorph.md`（Table I） |
| aparc+aseg | aparc+aseg | FreeSurfer 分割，皮質分成 DK 每側 34 區（1000／2000 號）；併回 3／42 後跟 aseg 逐體素相同 | `methods/data.md` |
| `--merge-cortex` | — | `test_dice.py` 選項：評估前把皮質 68 區併回 3／42；v3 評估一律加 | `ASD/test_dice.py`；`methods/evaluation.md` |
| 皮質 68 區 | DK cortical parcels | aparc+aseg 的 68 區 | `ASD/v3_parcel_residue.py` |
| 表面 32 區 | surface parcels | 事先依位置選：atlas 外側面看得到的面積左右平均 ≥ 300 voxel 的 16 種 × 左右（2026-11-23） | `03`（2026-11-23） |
| 其他皮質 36 區 | other cortical parcels | 68 區扣掉表面 32 區（多在內側、底面） | `ASD/v3_ba_deep.py` |
| 深層灰質 14 個結構 | deep gray matter | 30 結構裡的 7 對：視丘 10／49、尾核 11／50、殼核 12／51、蒼白球 13／52、海馬 17／53、杏仁核 18／54、腹側間腦 28／60 | `ASD/v3_ba_deep.py`（`DEEP`） |
| 未參與訓練之結構 | held-out structures | 半監督時沒放進標籤項的結構：Accumbens 26／58、Inf-Lat-Vent 5／44、胼胝體 251～255 | 手冊 §27.2 |

## 評估指標

| 中文 | English | 本研究的定義 | 來源 |
|---|---|---|---|
| Dice | Dice coefficient | 2\|A∩B\|／(\|A\|+\|B\|)；30 結構平均，再平均受試者 | `ASD/test_dice.py`；`methods/evaluation.md` |
| HD95 | 95th-percentile Hausdorff distance | 每個結構兩個標籤邊界的距離，兩個方向各取第 95 百分位、取較大者；30 結構平均（mm）；`test_dice.py --surface` | 手冊 §26 |
| SDlogJ | standard deviation of log Jacobian determinant | log\|J\| 在 atlas 非背景內的標準差；\|J\| ≤ 0 截成 1e-9；越低越平滑 | 手冊 §26 |
| 折疊 | folding (\|J\| ≤ 0) | Jacobian 行列式 ≤ 0 的 voxel。報 atlas 非背景內每位平均的 voxel 數；跟論文比一律用 voxel 數（論文百分比的分母是固定 5.2 M voxel）。`jneg_fg_pct` 的分母＝atlas 非背景 1,867,705 voxel | 手冊 §26；`03`（2026-10-07） |
| 影像 NCC（評估） | warped-image local NCC | 搬過去的影像跟 atlas 的局部 NCC（`ASD/check_semisup.py`）。⚠️ IXI 線報表的 NCC 是整張影像的全域 Pearson，會飽和，不能用 | 手冊 §27.2；`methods/evaluation.md` |
| 重練雜訊 | retraining noise | 同設定換隨機起點重練一次，test 差約 0.0006（mixed_v2 合併版）→ 差 0.001 左右的結論不能當真 | 手冊 §31.14.1 |

## 統計

| 中文 | English | 本研究的定義 | 來源 |
|---|---|---|---|
| 受試者內比較 | within-subject comparison | 同一個人比三種方法，扣掉人跟人的差異 | `文獻/統計教學.md` §0 |
| 受試者內 95% CI | Cousineau–Morey CI | 每人的值先扣掉自己三種方法的平均、再加回全體平均，算 CI 後乘 √(k/(k−1))（k = 3）；只能比同一區的三種方法 | `文獻/統計教學.md` §3.3 |
| β（寬鬆版） | within-subject slope (subject fixed effects) | Dice₍s,t₎ = a_s + β·殘留₍s,t₎ + ε；殘留每多 1 cm³ 的 Dice 變化；12/9 簡報用這個 | `文獻/統計教學.md` §3.2；`03`（2026-12-04） |
| β（嚴格版） | + tool fixed effects | Dice₍s,t₎ = a_s + b_t + β·殘留₍s,t₎ + ε；只看「同一種工具裡，殘留比平常多的人」 | `文獻/統計教學.md` §3.6 |
| 以受試者重抽 | subject-level bootstrap | test 130 位有放回抽 130 次、重複 2,000 次，取第 2.5、97.5 百分位當 95% CI | `文獻/統計教學.md` §3.4 |
| Bland–Altman 圖 | Bland–Altman (BA) plot | x＝兩方法的平均、y＝兩方法的差；畫平均差（附 95% CI）與一致性界限（±1.96 SD） | `ASD/v3_ba_deep.py`；`04`（2026-11-25 p1） |
| 配對 Wilcoxon | Wilcoxon signed-rank test | 兩方法逐人配對的無母數檢定 | `文獻/統計教學.md` §1 |
| FDR、q 值 | false discovery rate (Benjamini–Hochberg) | 一次檢定很多區時的多重比較校正 | `文獻/統計教學.md` §4.2 |
| Theil–Sen 斜率 | Theil–Sen estimator | 所有兩點斜率的中位數 | `文獻/統計教學.md` §4.4 |
| Spearman 相關 | Spearman's rank correlation | 用名次算的相關係數 | `文獻/統計教學.md` §4.1 |

## 資料版本（「v3」有兩個意思）

| 名稱 | 說明 |
|---|---|
| IXI v1／v2／v3 | IXI 線（2026-03～05）的資料版本，差在 atlas 怎麼從 193×229×193 變成 192×224×192；v3＝crop（精確 1 mm）。**現在所有實驗用的 atlas 就是這個 v3** |
| mixed_v1 | 三包 286 位（train 258／test 28） |
| mixed_v2 | 四包 520 位（train 418／val 51／test 51），2026-09～11 的主資料 |
| tigerbx_preprocessed_v2 | 同 520 位，tigerbx 去頭殼＋tigerbx 標籤（舊對照，連標籤都換了） |
| v3 資料集 | 2026-11 起的 1323 位、三種去頭殼、aparc+aseg 標籤；train 1061／val 131／test 130（原本 131，2026-12-13 A0131 移出）。⚠️ 跟 IXI v3 不同 |

## 程式與實驗的綽號

| 名稱 | 說明 |
|---|---|
| VXM 線 | VoxelMorph 原作程式這一支：原版（`train.py`）、架構版（`ASD/train_arch.py`）、標籤版（`ASD/train_semisup.py`）、窗格版（`train_NCCPatchSize.py`，沒用過） |
| 重現線 | 照原作重現：RCN 重現（`ASD/reproduce/train_rcn.py`）、DWP 重現（`train_dwp.py`） |
| TM 線 | TransMorph 那個 repo：TM（`train_mixv2.py`）、TM-diff（`train_mixv2_diff.py`） |
| 「RCN 重現」vs `--rcn` | 前者是 RCN 原作翻過來的整套程式；後者只是在我們的串接上補兩個 RCN 細節 |
| mix_expN | mixed_v2 上的 VoxelMorph 實驗；mix_exp3＝論文設定（位移場、λ 1），mix_exp6＝速度場、λ 1 |
| v3_<工具>_exp6 | v3 三種去頭殼各一顆（mix_exp6 設定、500 輪） |
| 8-A、8-B | `ASD/指令_v3_skullstrip.md` 第 8 節：v3 的 pyramid、cascade 兩格 |
| pyramid＋C、合併＋C | 加了 correlation 層（`--corr-radius 1`）的由粗到細、合併版；前者是 `v3_freesurfer_pyramid_corr`（`results/v3.md` §2.4），後者沒練（`03` 2026-12-10） |
| 第 N 顆 | 合併版消融的第 1～5 顆（手冊 §31.14） |
| B3、B4 | `ASD/指令_reproduce.md` 的節名（RCN 程式跑 VoxelMorph 1 顆、2 顆） |

## 簡報的正式用語對照

2026-10-07 你認可的對照（完整版在 `ASD/slides_src/2026-10-14_redpen/README.md`）：

| 口語 | 正式 |
|---|---|
| 串兩顆 | Cascade（2 stages）、Stage 1／Stage 2 |
| 由粗到細 | Coarse-to-fine（multi-resolution pyramid） |
| 先拉過去／接成一個 | warp／compose |
| 兩張影像各自抽特徵 | Dual-stream encoder |
| 同一顆多跑一次 | Test-time recursion（不重新訓練） |
| 擠爆 | Folding（\|J\| ≤ 0） |
| 原始／目標 atlas | Moving（affine only）／Fixed（MNI152） |
| 速度場、位移場 | SVF、displacement field |
| 平滑權重 | λ |
| 加寬 | 2× width |
| 起點 | affine |
| 頭頂、後腦杓 | 顱頂、枕部 |
| 格子 | voxel |
| 吸管 | column |
| 老師的算法 | 會議建議方法 |
| 「沒差」 | 寫 p 值 |
