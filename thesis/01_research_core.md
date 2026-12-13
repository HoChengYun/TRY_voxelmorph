# 研究核心

> 穩定內容：研究問題、假設、範圍、預期貢獻。改動前先跟你確認。
> 標「推測，待確認」的段落是 Claude 依現有檔案整理的，**你還沒確認**；確認或改寫後把標記拿掉。

## 論文題目

TODO：暫定題目（英文）＋中文。

> 推測，待確認（2026-12-05 整理）：以串接（cascade）與由粗到細（coarse-to-fine）兩種配準專用設計改良 VoxelMorph，用於腦部 T1 MRI 對 MNI152 atlas 的配準，並分析不同去頭殼工具留下的殘留對配準準確度的影響。

## 研究問題

兩條都在研究，**兩條並重**（2026-12-05 你確認）；章節規劃也是這樣分（`thesis_fig/candidates/README.md`）：

1. **架構**：在非監督的 scan-to-atlas 配準中，加入串接（RCN 式）與由粗到細（DWP 式）兩種配準專用設計，能不能提升 VoxelMorph 的準確度？兩種設計的好處能不能相加？代價（參數量、平滑度、folding）多大？
2. **去頭殼殘留**：不同去頭殼工具留下的腦外殘留，會不會影響配準準確度？影響集中在哪些腦區？深度學習（VoxelMorph）和傳統方法（ANTs SyN）受影響的程度一不一樣？

> 待確認：兩條底下的子問題是 Claude 依現有檔案寫的措辭，你還沒逐句確認。

## 假設

TODO

## 範圍

已確定的（有檔案根據）：

- **任務**：腦部 T1 MRI、scan-to-atlas、非監督（訓練不用標籤；標籤只用來評估）
- **atlas**：MNI152 ICBM 2009c Nonlinear Asymmetric，去頭殼、裁成 192×224×192、1 mm
- **主資料**：v3 資料集，1323 位（IXI 578、fs_subjects 233、ASD 164、Quanta_086~0200 103、MRS 70、VNT 68、DGM 54、QUANTA 53），依資料包分層切成 train 1061／val 131／test 131（2026-12-13 A0131 掃描沒掃好、移出 test → test 130，`03`）；三種去頭殼（FreeSurfer、SynthStrip、tigerbx）各一組、只差遮罩；標籤用 FreeSurfer aparc+aseg（見 `methods/data.md`）
- **模型設定**：VoxelMorph 速度場版（mix_exp6 設定：局部 NCC、λ 1、int_steps 7、int_downsize 1）、500 輪；val Dice 最高的那輪去跑 test 一次
- **評估**：論文的 30 個結構的 Dice、HD95、SDlogJ、folding（見 `methods/evaluation.md`）
- **架構比較**：v3 FreeSurfer 組上的 2 × 2（原版、cascade、pyramid、合併版）
- **殘留分析**：v3 三組 test 130 位，VoxelMorph 與 ANTs SyN

還沒決定的：

- mixed_v2（舊資料，test 51 位）的結果要不要放、放哪：
  - ①～④ 消融已決定不放（2026-12-02）
  - 比較方法（TransMorph、RCN／DWP 原作重現）之後再決定
  - 半監督（mix_exp8／9）還沒決定
- 其他兩套去頭殼要不要也練合併版
- TODO：其他範圍限制（例如族群、年齡、疾病組別要不要分析）

## 預期貢獻

TODO：請你寫或口述，Claude 不自己編。
