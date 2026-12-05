# Chen et al. 2022 — TransMorph

- **書目**（PDF 第 1 頁核對）：J. Chen, E. C. Frey, Y. He, W. P. Segars, Y. Li, Y. Du. *TransMorph: Transformer for unsupervised medical image registration.* Medical Image Analysis 82 (2022) 102615
- **PDF**：`文獻/reference/transmorph.pdf`（34 頁）
- **程式**：官方 repo；我們 fork 在 `D:\MyHome\MRI\Transmorph_NewArchitecture\`（github.com/HoChengYun/Transmorph_NewArchitecture），只加 `mixv2/`

## 研究問題

把 Transformer（Swin）用在非監督的醫學影像配準上，能不能比 CNN 看得更遠、對得更準。

## 方法（來源：文獻筆記 §3、舊 CLAUDE.md〈TransMorph〉）

- 混合架構：縮小那半用 Swin Transformer，放大那半還是 CNN
- 有位移場版（TransMorph）與機率式微分同胚版（TransMorph-diff）
- TransMorph-diff 官方程式積分前沒有除以 2⁷（`TransMorph_diff.py:470`）

## 發現（我們引用過的）

- §5.2 IXI：TransMorph-diff 0.594 vs TransMorph 0.754；用 MSE 的方法都偏低，作者歸因於 atlas 與受試者腦溝的亮度差異
- 新論文幾乎都拿它當比較對象（文獻筆記 §2：被引用 715 次，2026-10-06 查）
- LUMIR 2024：Dice 0.762、折疊 0.3621%，總排名第 11（文獻筆記 §1）

## 與本研究的關係

- 比較方法：tm_mixv2（舊設定，對齊 mix_exp3）test 0.8139；TransMorph-diff 照官方訓練 0.7143，小腦低於 affine（官方相似度 MSE＋MNI152 小腦比受試者亮）（`thesis/results/reproduction.md`）
- 參數 4,679 萬（mix_exp3 的 155 倍），仍低於我們的 cascade、pyramid → 換成更大的方塊不如對位專用的設計
- 要不要放論文：之後再決定（03：2026-12-02）

## 可引用頁碼

待查證（§5.2 那段、Table 各在第幾頁）
