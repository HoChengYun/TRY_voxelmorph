# 結果：IXI 線早期實驗（2026-03～08，exp1–exp8）

> IXI 這批沒有標籤，只能看 NCC／SSIM（全域 NCC 會飽和，見 `thesis/methods/evaluation.md`）；IXI 線已停。
> 資料版本：`thesis/methods/data.md`〈IXI 線〉；`--int-downsize` 的機制：`thesis/methods/training.md`。

## 實驗記錄

⚠️ **exp4–exp8 全部使用 v2 資料 + v2 atlas**（已從 `log/exp*_script.txt` 逐一確認）。

| 實驗 | 資料 | atlas | epochs | image-loss | λ | NCC win | int-steps | int-downsize | 最佳 epoch |
|------|------|-------|--------|-----------|---|---------|-----------|--------------|-----------|
| exp1 | OASIS | OASIS | 405 存檔 | — | — | — | — | — | — |
| exp2_IXI | v1 | v1 | 105 存檔 | — | — | — | — | — | — |
| exp3_IXI | v1/v2? | — | 300 | ncc | — | 9 | 7 | 2 | 0295 |
| **exp4** | v2 | v2 | 500 | ncc | **0.005** | 9 | 7 | 2 | **0069** |
| exp5 | v2 | v2 | 500 | ncc | **0.05** | 9 | 7 | 2 | 0065 |
| **exp6** | v2 | v2 | 250 | **mse**（預設）| **0.01**（預設）| — | 7 | 2 | 0153 |
| exp7 | v2 | v2 | 250 | ncc | **0.01**（預設）| **9**（預設）| 7 | 2 | 0155 |
| exp8 | v2 | v2 | 250 | ncc | **0.01**（預設）| 9 | **3** | **1** | 0122 |

**ep250/500 的最終指標**：exp5 NCC .988 / SSIM .959 / Jneg .0006%；exp6 .987 / .939 / 3e-5%；
exp7 .989 / .956 / .006%；exp8 .992 / .972 / **.10%**（.10% 屬正常範圍，見上）。

### 🔴 舊版本文對 exp7 / exp8 的描述是錯的

舊版寫「exp7 = NCC patch size 5」「exp8 = NCC patch size 實驗」，**兩者都不對**。
從 `log/exp7_script.txt`、`log/exp8_script.txt`（UTF-8）解出的實際指令：

```
exp7: train.py ... --epochs 250 --gpu 0 --image-loss ncc
exp8: train.py ... --epochs 250 --gpu 0 --image-loss ncc --int-steps 3 --int-downsize 1
```

再從 `.pt` 存的 config 獨立確認（`torch.load(...)['config']`）：exp8 是 `int_steps=3, int_downsize=1`，
其餘全是 `7 / 2`。兩邊一致。

- **exp7** 用的是 `train.py`（**不是** `train_NCCPatchSize.py`），λ 與 win 全走預設 → λ=0.01、win=9
- **exp8** 是**積分參數實驗**，與 patch size 無關

👉 **`train_NCCPatchSize.py` 至今一次都沒用來跑過實驗。** git commit message
「test different ncc patch size」同樣是誤記。

### ⚠️ exp8 一次動了三個變因

`train.py:139` 是 `Grad('l2', loss_mult=args.int_downsize)`。
`--int-downsize 1` 讓 `loss_mult` 從 2 變 1，**等於把平滑懲罰的實際權重砍半**。
所以 exp8 同時改了：積分步數（7→3）、形變場解析度（半解析度→全解析度）、正則化強度（砍半）。
**不是單一變因實驗，結果無法歸因。**


### 📌 exp6 其實是「作者預設跑法」

`log/exp6_script.txt` 的指令一個超參數都沒改，等於 `train.py` 的完整預設值。
舊版本文把它記成「漏寫 `--image-loss ncc` 的失誤」，但從論文角度看，
**exp6 是唯一一個 λ 落在論文建議區間內的實驗**（MSE 最佳 λ=0.01–0.02），
平滑佔比 24.5% 也是唯一像樣的正則化強度。

⚠️ 一個落差：repo 預設 `int_steps=7` 是**微分同胚版本**（速度場參數化，Dalca et al.），
而 TMI 2019 論文 Table I 的主結果是**非微分同胚的位移場版本**（`int_steps=0`）。
「跑作者預設」與「複現論文表格」嚴格說不是同一件事。

### exp4 最佳 epoch 選擇的細節（來自 `ixi相關手冊.md` §9.2）

| 指標 | ep 69（當初選這個）| ep 477（NCC 最高）| ep 494（SSIM 最高）|
|------|---------------|------------------|-------------------|
| NCC | 0.9863 | 0.9905 | 0.9901 |
| SSIM | 0.9455 | — | 0.9645 |
| %\|J\|≤0 | 0.003% | ~2.26% | ~2.26% |
