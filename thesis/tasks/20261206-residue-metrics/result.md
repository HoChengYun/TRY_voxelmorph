# 回報：殘留分析的劑量關係指標

- 完成時間：2026-12-06
- 狀態：完成

## 做了什麼
- `thesis/tasks/20261206-residue-metrics/指標講解_白話版.md`：**給使用者讀的版本**（使用者說原本那份看不懂，12-06 補寫）。全程用 A、B 兩人的例子、幾乎沒有公式，七步講完 β、rmcorr、嚴格 β、LMM、重抽、兩兩 Spearman，最後附口試答法。要改寫進 `文獻/統計教學.md` 時以這份的講法為準
- `thesis/tasks/20261206-residue-metrics/指標講解.md`：詳細版（數字的出處）。接在 `文獻/統計教學.md` §3、§4 後面，講每個指標在做什麼、彼此的關係、真實數字並排、總表（§5）、逐條檢查 side chat 4 點＋主 session 2 點（§6）、論文寫法建議（§7）、待查證（§8）
- `thesis/tasks/20261206-residue-metrics/calc_metrics.py`：計算腳本（只讀現有 CSV，透過 `v3_ba_deep.load()`、`load_ants()`；同一個重抽矩陣：seed 0、2,000 次、第 0 列＝原始資料）。用 `vxm_env` 現有的 numpy、scipy、pandas、statsmodels；pingouin 沒有裝，也不需要（rmcorr 照公式自己寫）
- `out/per_region_vxm.csv`、`out/per_region_ants.csv`：32 區的寬鬆／嚴格 β、r_rm（重抽 CI 與套件式 p／CI）、嚴格 r、合併迴歸斜率、受試者間斜率、分母中工具平均占比
- `out/pooled.csv`：32 區、左右各 16 區的合併 β、合併 r（重抽 CI 與「當獨立」的 CI）、等權平均與倒數變異數加權
- `out/lmm.csv`：LMM 各版本（沒拆、within–between、＋工具、兩層隨機效應、＋受試者隨機斜率；含優化器與是否收斂）
- `out/pairs.csv`：L superior parietal 三對工具，兩兩比較跟 β／r 的等式驗證
- `out/log.txt`：完整輸出
- **對答案**：寬鬆 β、嚴格 β 與兩者的 95% CI，32 區 × VoxelMorph／ANTs 都跟 `slopes.csv`、`slopes_ants.csv` 6 位小數完全一致

## 主要結論
1. **寬鬆 β ＝ rmcorr 的斜率；LMM 做 within–between 拆解後的受試者內係數「完全等於」寬鬆 β**（不是接近；資料平衡時數學上相等），加工具效應就完全等於嚴格 β。32 區合併 β 也是 rmcorr 斜率——把「人×區」（4,192 個）當重複單位、共用一條斜率（程式驗證 −0.001104）。⚠️ **主 session 補充 1 要修正**：合併 β 不是「多了 rmcorr 沒有的一步」，問題在 4,192 個單位不獨立，所以不能直接用 rmcorr 套件的 p 值；名稱建議正文叫「受試者內斜率（受試者固定效應迴歸）」，再註明等於 rmcorr 斜率
2. **CI 繼續用重抽是對的**（主 session 補充 2 對）：只有隨機截距的 LMM，32 區合併的 CI 窄成約 1/3；合併 r 套件式 CI 窄 2.2 倍。要加**受試者隨機斜率**才接近重抽（ANTs −0.00228～−0.00176 vs 重抽 −0.00223～−0.00170）；單一區加隨機斜率估不動（每人 3 點，換優化器答案就變）。⚠️ **side chat 的 LMM 建議少了受試者隨機斜率**；「結果應該接近 rmcorr」要改成「完全相等」
3. **寬鬆 β 的分母有 53%～89%（中位數 74%）來自三種工具平均殘留的差**。⚠️ **side chat 第 3 點「一部分」低估了**；所以我建議嚴格 β 跟寬鬆並列放正文，不是只放附錄（side chat 建議放附錄，這點我不同意，要你決定）
4. **r_rm**：⚠️ **side chat 要修正兩處**——「有幾成能由殘留解釋」是 r_rm²（L superior parietal −0.646 → 42%）；「沒單位所以可以跨區、跨方法比」不對：r 受殘留變動範圍影響（pars orbitalis β 最陡、r 普通），跨 VoxelMorph／ANTs 會混到 Dice 其他起伏，(c) 要比 β 不是比 r。r_rm 的重抽 CI 已算（VoxelMorph 每區中位數 −0.30、ANTs −0.47）
5. **兩兩比較的差值相關＝兩種工具的嚴格版**：差值 Pearson ＝那兩種工具的嚴格 r、差值一般迴歸斜率＝嚴格 β（程式驗證）。⚠️ **side chat「只有 r 沒有斜率」不對**（當時就有 Theil–Sen）。⚠️ **side chat 第 4 點兩處要修正**：合併迴歸的公式寫成方程式的確沒有，但 `make_stats_demo.py` 第 177 行算的就是它；「實際資料沒算過」不對（統計教學 §3.1、Q12 有 L superior parietal），這次 32 區全算：VoxelMorph 16 區、ANTs 5 區跟寬鬆 β 反號（例 R caudal middle frontal：寬鬆 −0.0040、合併迴歸 +0.0049）

## 建議主 session 更新的地方
- `文獻/統計教學.md`：
  - 加一節（例如 §3.11）「β、rmcorr、LMM 的關係」：可以直接拿 `指標講解.md` §3.2～§3.5 精簡
  - Q9（為什麼不用混合模型）改寫：現在有數字了——ICC 0.92、受試者間只混進 1.5%；拆了以後完全等於 β；只放隨機截距 CI 太窄
  - §3.6 的「61%」補上 32 區的範圍（53%～89%、中位數 74%）
  - §4.1 可補一句：差值 Pearson ＝兩種工具的嚴格 r
- `thesis/methods/statistics.md`〈殘留對 Dice 的影響〉：加一行「寬鬆 β ＝ rmcorr 斜率＝ within–between LMM 的受試者內係數；嚴格 β ＝ 雙因子固定效應；p／CI 用重抽，因為套件與只有隨機截距的 LMM 會低估（數字見任務 20261206-residue-metrics）」
- `thesis/results/v3.md`：
  - §3.3 可補合併 r（VoxelMorph −0.325、ANTs −0.447，重抽 CI）與 ANTs 32 區合併（寬鬆 −0.00196、嚴格 −0.00224；目前表格那格是空的）
  - §4.4 方法分級：LMM within–between 放「附錄，一句話」；r_rm 放「附錄表格」；嚴格 β 要不要從「附錄的穩健性檢查」升到正文，等你決定
  - §4.5 的「FS − TB 斜率最平」可補：FS − TB 差值迴歸的截距 −0.012 最大（Dice 差有一大塊不是殘留差解釋的），原因仍沒查
- `thesis/03_decisions.md`（等你決定後）：劑量關係在論文的報法（名稱、嚴格版放哪、要不要報 r_rm）
- 可考慮的後續（都是新分析，要你說要不要做）：用同一個 W 算 β_ANTs − β_VoxelMorph 的 CI（補「1.7～1.8 倍」缺的 CI）；三種工具先做 Friedman 再兩兩比較；p10 虛構例子換成真實的區

## 待查證／沒做完的
- 文獻：rmcorr（Bakdash & Marusich 2017）、within–between／hybrid model（Mundlak）、Friedman、Holm 都不在 `文獻/`；「LMM 是最常見的做法」沒有資料可以確認
- rmcorr 套件的 r_rm 參數 CI（Fisher z）標準誤分母沒有對過原始碼（腳本用 1/√(df − 1)），只影響 `r_rm_lo_param`、`r_rm_hi_param` 兩欄；pingouin 沒裝，所以 rmcorr 沒跟套件對答案（斜率已跟 `slopes.csv` 對過）
- LMM 的隨機斜率：單一區不收斂；32 區合併 VoxelMorph 用 lbfgs 的 CI 跟 powell 差很多（powell 的跟重抽相近），只當參考
- R caudal middle frontal 等區「受試者間斜率為正」的原因沒查
- 沒有改任何既有的程式、筆記、`thesis/` 其他檔案；沒寫 `models\`；沒動 git

## 合併紀錄
- 合併時間：2026-12-06（主 session，/thesis:merge）
- 範圍檢查：只寫了任務資料夾，沒有範圍外的改動；主 session 抽查 L superior frontal 的寬鬆／嚴格 β 跟 `slopes.csv` 一致
- 採用：r_rm 放附錄表格、within–between LMM 放附錄一句話 → `03_decisions.md`（2026-12-06）
- 修改後採用：嚴格 β 放附錄當穩健性檢查（子任務建議正文並列，使用者選附錄）→ `03_decisions.md`（2026-12-06）
- 不採用：正文名稱叫「受試者內斜率（受試者固定效應迴歸）」並註明＝ rmcorr 斜率（使用者沒說理由，沒寫進 03；名稱之後再定）
- 寫回：`thesis/methods/statistics.md`〈殘留對 Dice 的影響〉加三行（指標關係、CI 用重抽的理由、論文放法）；`thesis/results/v3.md` §3.3 補 32 區合併 CI、ANTs 32 區合併 β、合併 r、分母占比，§4.4 輔助加 r_rm／LMM；`thesis/02_progress.md`
- 暫不改：`文獻/統計教學.md`（等使用者讀完白話版再改，以白話版的講法為準）
- 產出留在任務資料夾，沒有搬
- 待查：result.md 提到「v3.md §4.5 的『FS − TB 斜率最平』」，v3.md 沒有 §4.5，出處沒對到
