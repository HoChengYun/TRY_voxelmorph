# _archive：被取代的舊檔備份

| 檔案 | 內容 | 進 git |
|---|---|---|
| `CLAUDE_舊版_2026-12-05.md` | 2026-12-05 改寫前的 `CLAUDE.md`（1,104 行），原樣複製 | 是（內容本來就公開在 repo） |
| `memory_backup.md` | 2026-12-05 整理前的 auto memory 全部 26 個檔（MEMORY.md＋25 則），原文 | **否**（含機器 IP、金鑰檔名、同事帳號） |

- 程式註解、操作單、講稿裡寫的「CLAUDE.md 待辦 5」「CLAUDE.md『編碼陷阱』」「CLAUDE.md 待辦 0c」這類舊引用，指的都是 `CLAUDE_舊版_2026-12-05.md` 裡的那一節（程式沒改）
- 舊 CLAUDE.md 各節搬到哪裡：見下表

## 舊 CLAUDE.md 各節的去向

| 舊的節 | 現在在哪 |
|---|---|
| 開頭「最後更新」流水帳 | 只留在這份備份；決定已抽進 `thesis/03_decisions.md` |
| 文件定位 | `CLAUDE.md`〈檔案地圖〉 |
| 專案概要、實驗總表、註腳 | `thesis/results/mixed_v2.md`；任務範圍 → `thesis/01_research_core.md` |
| 八件會影響解讀的事 | `thesis/results/mixed_v2.md`〈解讀時要注意的事〉 |
| TransMorph | `thesis/results/reproduction.md`、`thesis/methods/reproduction.md` |
| 執行環境、log／編碼、已知問題、操作注意事項 | `thesis/methods/environment.md`；硬規矩 → `CLAUDE.md`〈協作規則〉 |
| 目錄結構 | `thesis/methods/code_map.md`（各次簡報的修改紀錄收成一行） |
| 資料流水線、資料版本（IXI） | `thesis/methods/data.md`〈IXI 線〉 |
| λ 的尺度 | `thesis/methods/training.md` |
| 常用指令、訓練程式支線 | `thesis/methods/training.md`、`thesis/methods/code_map.md` |
| 評估指標 | `thesis/methods/evaluation.md`、`thesis/05_glossary.md` |
| IXI 實驗記錄 | `thesis/results/ixi_early.md`；int-downsize → `thesis/methods/training.md` |
| 待辦 0、0b、0c、0d（老師紅字） | `thesis/04_advisor_feedback.md`；v3 建置 → `thesis/methods/data.md`；結果 → `thesis/results/v3.md` |
| 待辦 1（接入 FreeSurfer 標籤） | `thesis/methods/data.md` |
| 待辦 2、4 | 過時（03：2026-12-05），只留在這份備份 |
| 待辦 3（NCC 窗格比較） | `thesis/02_progress.md`〈卡住／待確認〉 |
| 待辦 5（改架構） | `thesis/03_decisions.md`、`thesis/methods/architecture.md`、`thesis/results/` |
| 舊文件的已知錯誤 | 只留在這份備份；`CLAUDE.md` 檔案地圖把那兩份舊文件標「已過時」 |
| 參考 | `thesis/literature/Balakrishnan2019_VoxelMorph.md`；資料來源 → `thesis/methods/data.md` |

## auto memory 各則的去向

| 記憶 | 現在在哪 |
|---|---|
| reply-in-chinese | 留在 auto memory |
| read-original-code-first | 行為部分留在 auto memory；「新方法第一步照原作重現」→ `03`（2026-10-28） |
| report-every-code-change、ai-machine-only-touch-d-chengyun、reference-pdfs-stay-local、quantum-project-is-not-mine | `CLAUDE.md`〈協作規則〉 |
| no-similarity-based-identity-matching | `CLAUDE.md`〈協作規則〉＋`03`（2026-09-16） |
| meeting-2026-10-14 | 規矩 → `CLAUDE.md`；紅字清單 → `04`；抓紅字的做法 → `methods/environment.md` |
| notes-images-in-img-folder、formal-slides-for-teacher、no-delta-dice-in-slides、notation-paper-style、paper-style-figures、deck-paper-style-visuals | `06_style_guide.md`（術語對照 → `05`） |
| deck-add-loss-curves | `02`〈卡住／待確認〉 |
| ai-machine-sheets-use-cmd、google-drive-transfer-folder、data-on-d-drive、ssh-to-ai-machine、ssh-to-5060ti | `methods/environment.md`（不含 IP、金鑰檔名） |
| same-series-same-data、voxelmorph-baseline-is-mix-exp3、v3-is-main-dataset | `03` |
| teacher-prefers-svf | `04`〈口頭意見〉＋`03`（2026-11-19） |
| deck-model-swap | 已完成，不留（只在 `memory_backup.md`） |
