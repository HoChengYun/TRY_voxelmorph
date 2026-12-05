# Honkamaa & Marttinen 2024 — SITReg

- **書目**（PDF 第 1 頁核對）：J. Honkamaa, P. Marttinen. *SITReg: Multi-resolution architecture for symmetric, inverse consistent, and topology preserving image registration.* Journal of Machine Learning for Biomedical Imaging (MELBA) 2024:026, vol. 2, pp. 2148–2194（arXiv:2303.10211v5）
- **PDF**：`文獻/reference/SITReg.pdf`（47 頁）
- **程式**：https://github.com/honkamj/SITReg

## 研究問題

傳統配準常用的對稱、反向一致、保持拓撲（不折疊）這些性質，學習式方法能不能從架構上直接保證，而不是靠損失函數去罰。

## 方法（來源：文獻筆記 §4）

- **每一步有上限**：網路在粗的控制點上輸出位移，三次 B-spline 插值到全尺寸；控制點的值經 tanh 壓在 γ = 0.99 × 1/K 以內 → 相鄰兩點的位移差小於兩點距離，這一步一定可逆
- **由粗到細走很多步**：不會翻的變換接起來還是不會翻
- **對稱**：兩張各走一半、在中間會合（δ = u(z₁, z₂) ∘ u(z₂, z₁)⁻¹）；反函數用 fixed-point iteration＋Anderson 加速，反向傳播用隱式微分

## 發現

- Dice：OASIS（先 affine）0.818、OASIS（沒對齊）0.813、LPBA40 0.720，都高於 ByConstructionICON、cLapIRN、SYMNet
- 折疊：OASIS 0.0081%、LPBA40 0.0024%（不是剛好 0，每層重新取樣有數值誤差）；「完整版」兩個資料集都是 0%
- 代價：5 層要算 8 次反函數，推論 0.37 秒（RTX 3090）
- LUMIR 2024 第 1 名：Dice 0.785、折疊 0.0025%（文獻筆記 §1）

## 與本研究的關係

- 概念跟我們的速度場很像（很多小步接起來），但我們每一小步沒有硬性上限、要靠平滑懲罰；λ 降到 0.5（mix_exp7）就開始有約 10 個折疊點
- 如果之後想把 λ 再往下調又完全不要折疊，「每步上限」是架構上的解法

## 可引用頁碼

待查證（結果表、γ 上限的推導各在第幾頁）
