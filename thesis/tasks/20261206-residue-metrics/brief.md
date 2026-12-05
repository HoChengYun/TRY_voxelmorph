# 派工單：殘留分析的劑量關係指標在做什麼

- 派工時間：2026-12-06
- 狀態：已合併（2026-12-06）
- 派工的 session：主 session（12-05～12-06，整理去頭殼殘留這條線的分析方法）

## 目標

讓使用者搞懂「殘留越多、Dice 越低」（劑量關係）可以用哪些指標來講：每個指標回答什麼問題、怎麼算、跟我們現在用的受試者內斜率 β 有什麼關係、各自的優缺點。最好再用現有的 CSV 實際算一次，讓使用者看到同一份資料換不同指標時，數字長什麼樣子。

## 背景

（子任務看不到主 session 的對話，以下是跟任務有關、但還沒寫進任何檔案的內容）

- 去頭殼殘留是論文兩條並重的研究問題之一（`thesis/01_research_core.md`）。研究問題 2 有三個子問題：(a) 殘留會不會讓配準變差；(b) 影響在哪裡；(c) VoxelMorph 和 ANTs SyN 受影響的程度一不一樣。
- 使用者問：「一定要用 β 才能講清楚我們要的分析嗎？有什麼其他常見的指標？」另一個 side chat 討論後的結論如下，**這些是 Claude 的整理，還沒查證、使用者也還沒確認**：
  1. 「換工具 Dice 有沒有差」「差在哪」用 BA 平均差＋CI、Wilcoxon（或 Friedman／重複量數 ANOVA）、分區平均差就夠了；只有劑量關係才需要 β 這類指標。
  2. 可以拿來講劑量關係的三個指標：
     - **重複量數相關 rmcorr**：Dice = a_s + β·殘留 + ε（受試者當因子）。斜率就是我們的寬鬆 β，只是多報一個 r_rm。r_rm = sign(β)·√(殘留解釋的變異 ／（殘留解釋的變異＋誤差）)，扣掉每人平均後算。β 講影響多大；r_rm 講同一人換工具時，Dice 的變化有幾成能由殘留解釋（沒有單位，可以跨區、跨 VoxelMorph／ANTs 比較）。文獻 Bakdash & Marusich 2017 不在使用者的資料裡，標「待查證」。
     - **線性混合模型 LMM**：Dice = β₀ + β·殘留 + u_s + ε（u_s 是隨機截距），可以再加工具效應、區域效應、區域的隨機斜率。這是最常見的做法，但會混進人與人之間的資訊，要做 within–between 拆解（把殘留拆成「每人平均」加「偏離自己平均的量」），只解讀後者，結果應該接近 rmcorr。
     - **配對差值相關**（兩種工具的殘留差 vs Dice 差，Spearman）：就是 `thesis/results/v3.md` §4.2 皮質 68 區那組分析。三對不獨立、要做多重比較、只有 r 沒有斜率，所以已經退場。
  3. side chat 的建議：正文用 rmcorr 的名稱來報寬鬆 β（斜率＋r），嚴格 β 寫成「再加工具因子的雙因子固定效應模型」放附錄，另附一個 within–between LMM 當對照。只有三種工具，β 有一部分是被工具的殘留排序帶出來的，所以嚴格版很重要（換成哪個指標都有這個限制）。
  4. β 只有寬鬆、嚴格兩種。12/9 簡報 p10 左圖「合併所有受試者迴歸」的 +0.004 是虛構的反例；side chat 把它寫成 Dice = β₀ + β·殘留 + ε，這條公式不在簡報或任何檔案裡，實際資料也沒算過。
- 主 session 對上面的結論補了兩點，也請一併確認：
  - rmcorr 是「一個區、一條共同斜率」。我們的「32 區合併 β」是每區各自扣受試者效應，再把分子、分母相加，標準的 rmcorr 沒有這一步。所以每區的 β 可以叫 rmcorr 斜率，合併 β 不能直接套用這個名稱。
  - rmcorr 套件預設假設誤差獨立來算 p，但同一個人的 32 區、三種工具不獨立。p 值與 CI 建議繼續用以受試者為單位的重抽（同 `ASD/v3_surface_slopes.py`）；r_rm 的 CI 也用同一組重抽來算。

## 要先讀的檔案

- `CLAUDE.md`：協作規則
- `文獻/統計教學.md` §0、§3、§4：β、受試者內 CI、重抽、32 區合併、嚴格版、差值的 Spearman 已經講過的部分。**講解要接在這份後面，不要重講一遍**
- `thesis/methods/statistics.md`
- `thesis/results/v3.md` §3.3（β 的數字）、§4.2（68 區 Spearman）、§4.4（方法分級）
- `ASD/v3_surface_slopes.py`：`region_stats()`、`pool()`、`fe_parts()`、重抽矩陣 W 的做法（seed 0、2,000 次、第 0 列是原始資料）
- `ASD/v3_ba_deep.py`：`load()`、`load_ants()`（讀 CSV 的方式）

## 可以寫入的位置

- **只有** `thesis/tasks/20261206-residue-metrics/`（講解、腳本、輸出都放這裡）
- 不改任何既有的程式、筆記、`thesis/` 的其他檔案；不寫 `models\`；不跑 GPU；不動 git

## 產出

1. `thesis/tasks/20261206-residue-metrics/指標講解.md`，至少包含：
   - 每個指標（寬鬆／嚴格 β、32 區合併 β、受試者重抽 CI、rmcorr 與 r_rm、LMM 與 within–between 拆解、配對差值 Spearman）：回答什麼問題、公式（先用小例子講懂，再給公式）、跟我們的 β 是什麼關係、優缺點、適不適合放進論文
   - 一張總表：指標 × 回答哪個子問題 × 現在有沒有在用 × 建議放正文／附錄／不用
   - 對 side chat 結論（背景第 1～4 點）和主 session 補充的兩點，逐條寫「對／不對／要修正」，附理由
2. 用現有的 CSV 實際算（腳本放任務資料夾，例如 `calc_metrics.py`）：
   - 表面 32 區、VoxelMorph 與 ANTs：每區的 r_rm、寬鬆 β（要跟 `models\skullstrip_check\v3_surface_slopes\slopes.csv`、`slopes_ants.csv` 的 β 一模一樣，當作對答案）
   - 至少一個 within–between LMM（例如 32 區合併或 L superior parietal 一區），跟寬鬆 β 對照
   - 用同一組重抽算 r_rm 的 95% CI
   - 需要的套件（例如 statsmodels、pingouin）如果 `vxm_env` 沒有，先問使用者再裝；不能裝就改成自己用 numpy 寫，並說明
3. 文獻只能引用使用者資料裡有的（`文獻/` 底下）；沒有的一律標「待查證」，不要編

## 怎樣算完成

- 使用者讀完 `指標講解.md` 之後，能用自己的話講出每個指標在做什麼、為什麼我們的 β 等於 rmcorr 的斜率、LMM 為什麼要做 within–between 拆解
- 寬鬆 β 重算後跟 `slopes.csv`、`slopes_ants.csv` 一致
- 背景裡的每一條結論都有「對／不對／要修正」的判斷
- `result.md` 寫好

## 完成後

依下面的格式寫 `thesis/tasks/20261206-residue-metrics/result.md`。不要執行 `/thesis:handoff`，不要改 `thesis/02_progress.md`。使用者會回到主 session 執行 `/thesis:merge`。

### result.md 格式

```
# 回報：殘留分析的劑量關係指標

- 完成時間：
- 狀態：完成／部分完成／卡住

## 做了什麼
（產出檔案的路徑，每個一行說明）

## 主要結論
（三到五點；side chat 結論與主 session 補充裡要修正的地方特別標出來）

## 建議主 session 更新的地方
（例如 文獻/統計教學.md 要加哪一節、thesis/methods/statistics.md、thesis/results/v3.md 哪裡要改；只寫建議，不要自己改）

## 待查證／沒做完的
```
