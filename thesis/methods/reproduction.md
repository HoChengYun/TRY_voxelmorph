# 照原作重現（重現線）

> 2026-10-28 起的原則：新方法第一步照原作程式重現，只改逼不得已的（資料、atlas、影像大小、評估、執行環境）；
> 原作有選項或代價大的（方向、版本、訓練量）先問你。跟 mix_exp6 對齊、加自己的想法是第二步（`methods/architecture.md`）。
> 詳細：手冊 §31（原作 vs 重現版 vs 舊設定的逐項對照：§31.9、§31.10；結果：§31.11）。操作單：`ASD/指令_reproduce.md`、`ASD/指令_rcn_ncc.md`。
> 結果：`thesis/results/reproduction.md`。

| 名稱 | 怎麼重現 | 環境 | 程式 |
|---|---|---|---|
| RCN 重現 | RCN 原作是 TensorFlow 1.4，逐行翻成 PyTorch；`verify_rcn_port.py` 直接執行原作 TF 程式比對，全部相同 | `vxm_env` | `ASD/reproduce/rcn_torch.py`、`train_rcn.py`（MIT 授權：`LICENSE_RCN.txt`） |
| DWP 重現 | 直接 import DWP 原作程式（期刊版 γ = 0），只換資料 | `venv_dwp`（`D:\MyHome\MRI\orig_repos\venv_dwp`，原作指定的套件版本跟 vxm_env 不同） | `ASD/reproduce/train_dwp.py` |
| TM | 官方 TransMorph 基本版，只加 `mixv2/`（影像 192×224×192 → Swin 視窗 (6, 7, 6)；參數 4,679 萬） | 該專案的 `venv` | `D:\MyHome\MRI\Transmorph_NewArchitecture\mixv2\train_mixv2.py`（舊設定 `--legacy`） |
| TM-diff | 官方 TransMorph-diff（機率式 SVF、MSE＋KL、Adamax、lr 遞減、三向翻轉），只改訓練量 | 同上 | `mixv2/train_mixv2_diff.py` |

- 評估：`ASD/reproduce/eval_repro.py`（RCN、DWP）、該專案的 `mixv2/eval_mixv2.py`（TM），算法與 CSV 同 `test_dice.py`
- 跟 VoxelMorph 比時，對照組用論文設定的 **mix_exp3**（2026-10-31）
- 原作 repo 不放進這個 repo：筆電 `D:\MyHome\MRI\orig_repos\`、AI `D:\chengyun\orig_repos\`
- 重現版分數偏低時，不要急著改 loss、改程式；先比設定還差哪裡、怎麼貼近論文（2026-10-31 你：「先用相同設定和論文跑出差不多的感覺，再開始爆改程式」）
- 對照原作時每一項標「照原作／逼不得已／我們自己定的／沒查過」，主動列出沒查過的
- 還沒跑：B3 `orig_rcn_vxm1`（RCN 程式跑 VoxelMorph 1 顆）、B4 `orig_rcn_vxm2`（串 2 顆）
