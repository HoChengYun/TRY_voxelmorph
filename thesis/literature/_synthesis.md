# 文獻地圖

> 只整理現有檔案裡的文獻（`文獻/對位模型文獻筆記.md`（2026-10-06 查）、`文獻/cascade與pyramid原理筆記.md`、本機 PDF）。
> 單篇筆記：本資料夾的 `作者年份_關鍵字.md`，目前只做本機有 PDF 的 8 篇（`文獻/reference/`、根目錄的 VoxelMorph PDF）。
> 沒有 PDF、或只在筆記裡提過的，列在最後，一律標「待查證」，引用前要先找到原文。
> ⚠️ 別人論文的 Dice 不能跟我們的直接比（資料、標籤、結構數、配準方向都不同），只看排名與趨勢。

## 學派與脈絡

| 路線 | 代表 | 重點 | 單篇筆記 |
|---|---|---|---|
| 傳統迭代法 | ANTs SyN、NiftyReg、deedsBCV | 每一對影像各自最佳化，慢但穩；ANTs SyN 是我們的傳統方法對照 | 待查證（沒有 PDF） |
| 學習式、一次輸出形變 | VoxelMorph | CNN 直接輸出形變，非監督（相似度＋平滑），也可以加標籤（半監督） | `Balakrishnan2019_VoxelMorph.md` |
| 微分同胚、機率式 | VoxelMorph-diff | 速度場＋scaling and squaring，幾乎不折疊；機率式輸出 | `Dalca2018_ProbabilisticDiffeomorphic.md`、`Dalca2019_DiffeomorphicImagesSurfaces.md` |
| 換方塊 | TransMorph（Transformer）、MambaMorph／VMambaMorph（Mamba） | 把 CNN 換成「看得比較遠」的方塊 | `Chen2022_TransMorph.md`；Mamba 系待查證 |
| 對位專用設計：重複修正 | RCN、DLIR | 串好幾段網路，每段修前一段的結果 | `Zhao2019_RCN.md`；DLIR 待查證 |
| 對位專用設計：由粗到細 | Dual-PRNet、LapIRN、DWP、SITReg、VFA | 先在小尺寸對大方向，再到大尺寸修細節；每層先 warp 再修 | `Kang2023_DualPRNet.md`、`Jian2024_DWP.md`、`Honkamaa2024_SITReg.md`；LapIRN、VFA 待查證 |
| 架構上保證不折疊、對稱 | SITReg | 每一步有上限、正反向一致，不靠平滑懲罰 | `Honkamaa2024_SITReg.md` |
| 用比對找對應點 | VFA、DWP 的 correlation（C） | 兩張影像各自抽特徵，再比對附近的格點 | 待查證 |
| 基礎模型 | uniGradICON、multiGradICON、SynthMorph | 大量資料訓練、不用再訓練就能用 | 待查證 |

## 觀點論文（對我們的方向最有關）

- **Mamba? Catch the Hype or Rethink What Really Helps**（Jian et al.）：同一套訓練下公平比較，換方塊（Mamba、Transformer、大卷積核）幾乎沒進步；對位專用的設計（雙流編碼器、由粗到細＋每層 warp、correlation、每層多修幾次）才有進步。作者呼籲把每個元件的貢獻拆清楚。→ `Jian2024_DWP.md`
- **Magic or Mirage?**（Jena et al., NeurIPS 2024，待查證）：不用標籤時，能對多準受限於「亮度能透露多少標籤資訊」；訓練時用標籤才真正有幫助，但換資料分布時深度學習容易掉分。（來源：文獻筆記 §6）
- **LUMIR 2024**（Learn2Reg 腦部 MRI 比賽，待查證）：VoxelMorph Dice 0.714、折疊 1.22%，總排名最後；第 1 名 SITReg。（來源：文獻筆記 §1）

## 缺口與本研究的定位

> 下面是 2026-10-06 文獻筆記裡寫的定位，**論文要怎麼寫還沒跟你確認**（見 `thesis/01_research_core.md`）。

1. **架構**：cascade（RCN）與 coarse-to-fine（Dual-PRNet、DWP 等）都不是新發明。筆記寫的價值是：在同一份資料上一次只改一個地方，把每種設計各貢獻多少、代價多少量清楚，跟加寬、調 λ 放在同一張表比——正是 Mamba 那篇呼籲的「把貢獻拆清楚」。另外把兩種設計合併（2 × 2），看好處加不加得起來。（文獻筆記 §6「把網路串起來」最後一段）
2. **去頭殼殘留**：現有文獻筆記沒有整理「去頭殼殘留對學習式配準的影響」的相關研究 → TODO：要找文獻（待查證），目前不能宣稱是缺口

## 沒有單篇筆記的文獻（待查證）

只在現有筆記裡提過，沒有 PDF；引用前要找到原文核對：

- 比賽：LUMIR 總結論文（*Beyond the LUMIR challenge*，arXiv 2505.24160）、Learn2Reg 2025、LUMIR25 第 1 名（arXiv 2602.06292）
- 方法：VFA（Liu et al., *Journal of Medical Imaging* 11(6), 2024）、uniGradICON、multiGradICON、SynthMorph（2022、2024）、HyperMorph、AtlasMorph（arXiv 2511.13609）、DARE（arXiv 2510.19353）、VCoR（arXiv 2602.00211）、MambaMorph、VMambaMorph、DLIR（de Vos et al., MedIA 2019）、LapIRN（MICCAI 2020）、Dual-PRNet 會議版（Hu et al., MICCAI 2019）、DWP 期刊版（*Disentangling Architectural Progress in Medical Image Registration*，arXiv 2512.01913）、PWC-Net（Sun et al., CVPR 2018）
- 觀點：Magic or Mirage（NeurIPS 2024）、pTVreg（arXiv 2608.02248）
- 作者群其他論文：`voxelmorph_citations_dev.bib`（12 筆，VoxelMorph 官方 repo 的清單）
- **工具與資料（論文方法章一定會引用，目前都沒有原文）**：FreeSurfer、SynthStrip、SynthSeg、tigerbx、ANTs／SyN、MNI152 ICBM 2009c（Fonov et al.）、IXI 資料集、N4 偏場校正
- **統計方法**：Bland–Altman、Wilcoxon signed-rank、Benjamini–Hochberg FDR、Theil–Sen、Cousineau–Morey 受試者內 CI
