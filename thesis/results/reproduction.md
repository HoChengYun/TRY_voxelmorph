# 結果：照原作重現與比較方法（mixed_v2，test 51 位）

> 做法：`thesis/methods/reproduction.md`；詳細：手冊 §30.3、§30.6、§31.11。
> 數字也在 `thesis/results/mixed_v2.md` 總表（orig_rcn_vtn3、orig_dwp、rcn_vtn3_ncc、orig_rcn_vtn3_subj、TransMorph、TransMorph-diff 那幾列）。
> 對照組：VoxelMorph 論文設定 mix_exp3（0.8062）。
> 這些要不要放論文：之後再決定（2026-12-02）。

## RCN、DWP（照原作重現）

- **orig_rcn_vtn3**（RCN：affine＋VTN × 3、全域相關係數、2.5 萬步 × batch 4）：**0.7602**，51 位全低於 mix_exp3；不是練不夠、也不是 overfit
  - 只有它的小腦低於 affine（小腦白質 0.717 → 0.640、體積 1.72 倍）；MNI152 的小腦、腦幹比 51 位受試者都亮
- **orig_dwp**（DWP 期刊版、局部 NCC、60 輪）：**0.8104**（val 掃完 60 顆挑第 32 輪），高於 mix_exp3（37/51，p < 0.001），小腦正常；順序跟論文一致
- **orig_rcn_vtn3_subj**（RCN，atlas 換成 val 的 sub-0036）：0.6499 → **0.7976**（51/51），沒有結構低於 affine；小腦白質 0.736 → 0.819；每多串一顆 Dice 都上升（0.723 → 0.772 → 0.798）
  - ⚠️ 標準答案是 sub-0036 的標籤，不能跟其他列比高低
  - 兩顆 RCN 都是受試者的小腦越暗（跟大腦白質比）被撐得越大（Spearman r = −0.75／−0.73）→ 支持「atlas 亮度跟受試者不同＋全域相關係數」的推論（換 atlas 也一起換了形狀與標籤，仍不是證明）
- **rcn_vtn3_ncc**（第二步：RCN 只把相似度換成局部 NCC）：**0.7894**（val 挑第 12,000 步），比原作 RCN +0.029（51/51），仍低於 mix_exp3（3/51）、DWP（0/51）
  - 小腦修好了：小腦白質 0.640 → 0.810、體積 1.72 → 1.02 倍 → 跟換 atlas 那次從兩邊指向同一個原因
  - 剩下的差距在大腦皮質（0.690 vs mix_exp3 0.771）、大腦白質（0.820 vs 0.868）
  - 訓練不穩：每隔數千步相似度突然掉到接近 0，之後再慢慢回來

## TransMorph（另一個 repo）

（舊 CLAUDE.md 原文）

⚠️ **本專案不含 TransMorph**。TransMorph 在 `D:\MyHome\MRI\TransMorph\`，有自己的 `CLAUDE.md`（HW2 時期，混了作業與改過的檔案）。
根目錄的 `TransMorph_Report.docx` 只是報告備份，與本專案程式碼無關。
📌 **2026-10-17 另開乾淨的 TransMorph 專案**：`D:\MyHome\MRI\Transmorph_NewArchitecture\`（使用者 fork 的官方 repo，`github.com/HoChengYun/Transmorph_NewArchitecture`；AI 上在 `D:\chengyun\Transmorph_NewArchitecture`）。
官方程式不改，只加 `mixv2/`：基本版 TransMorph 跑在 mixed_v2 上，資料、訓練量（25,000 步、lr 固定、不翻轉）、評估（算法同 `ASD/test_dice.py`）都跟 mix_exp3 對齊，只差架構；
影像 192×224×192 → Swin 視窗 (6, 7, 6)；參數 4,679 萬（mix_exp3 的 155 倍）。環境是專案裡自己的 `venv/`（筆電 torch 2.10.0+cu130；AI 2.11.0+cu126，AI 驅動最高 CUDA 12.2）。
說明與操作單在該專案的 `mixv2/README_mixv2.md`、`mixv2/指令_AI_訓練.md`；排在 cascade_pyramid 之後，跟 mix_pyramid_500 擇一先跑。
✅ **10-23 帶回**（手冊 §30.3）：val 挑第 205 輪，test **0.8139**、folding 每位 15,704、訓練 17.6 小時。CSV 與 log 複製到 `models\tm_mixv2\` 給簡報程式讀；
該專案 `mixv2/eval_mixv2.py` 加了 `--surface`（HD95、SDlogJ）、`--heldout`（沒參與訓練的結構、影像 NCC），`mixv2/export_vis.py` 給簡報的形變並排圖。
📌 **10-24 下一顆：官方 TransMorph-diff**（微分同胚版；老師比較喜歡 SVF）。使用者選「照官方」：機率式輸出、MSE＋KL、Adamax、lr 遞減、三個方向隨機翻轉都照官方 `IXI/TransMorph/train_TransMorph_diff.py`（Org-Res 設定，全解析度），**只有訓練量改成 2.5 萬步**（同其他模型）。
程式 `mixv2/train_mixv2_diff.py`（新檔）、`verify_diff.py`（筆電全部通過），操作單 `mixv2/指令_AI_訓練_diff.md`，排在 rcn_dwp 三顆之後；細節在該專案 README「TransMorph-diff」一節。
⚠️ 它跟 tm_mixv2 的訓練方式不同，兩顆 TransMorph 的差距不能全算在「位移場 vs 微分同胚」上。
🟡 **tm_mixv2 是舊設定**（使用者 10-24：「不一定要特別和 mix_exp3 一樣」「先不用重練，註記 tm_mixv2 是舊設定就好」）：`train_mixv2.py` 預設改成官方訓練方式（Adam amsgrad、lr 遞減、三向翻轉），舊設定（對齊 mix_exp3）留成 `--legacy`。引用 tm_mixv2 的數字時要寫「訓練方式對齊 mix_exp3」。
🔴 **10-28 兩支都再改成照官方的「每輪 = 全部訓練資料洗牌跑一次」、預設 500 輪**（以前每輪隨機抽 100 位、250 輪；手冊 §31.6）。
舊做法 = `--epochs 250 --steps-per-epoch 100`（tm_diff_mixv2 就是這樣練的）；該專案舊的操作單指令本來就寫了這兩個參數，照抄仍是舊做法。
