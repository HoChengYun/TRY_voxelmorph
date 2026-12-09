# 碩士論文專案：VoxelMorph 腦部 MRI 配準

> 這份是入口：我的背景、目前進度、檔案地圖、記憶分工、協作規則。**研究內容一律在 `thesis/`，不寫在這裡。**
> 2026-12-05 改寫；舊版（1,104 行的專案交接筆記）原樣備份在 `thesis/_archive/CLAUDE_舊版_2026-12-05.md`。

## 我的背景

- 國立臺灣科技大學（台科大）電子工程研究所，碩士班二年級
- 指導教授：林益如老師
- 預計口試：6 月（2027 年）
- 程式與醫學影像背景：TODO
- 論文用英文寫，另附一份中文對照（`thesis/06_style_guide.md`）

## 論文一句話

TODO：還沒定（推測的版本與研究問題在 `thesis/01_research_core.md`，標「推測，待確認」）

## 目前進度

@thesis/02_progress.md

## 檔案地圖

動手前先讀跟這次工作有關的 thesis/ 檔案（例如跑實驗前看 `methods/training.md` 和 `03_decisions.md`，做簡報前看 `06_style_guide.md`、`04_advisor_feedback.md`）。

**論文記憶（`thesis/`）**
- `thesis/01_research_core.md`：題目、研究問題、假設、範圍、預期貢獻
- `thesis/02_progress.md`：目前狀態、下次第一步、進行中的工作、卡關（上面已匯入）
- `thesis/03_decisions.md`：決策紀錄（只追加）
- `thesis/04_advisor_feedback.md`：老師的紅字原文與口頭意見、我們的回應；**有紅字、不能覆蓋的 pptx 清單**
- `thesis/05_glossary.md`：術語中英對照、操作型定義、資料版本（「v3」有兩個意思）、程式綽號
- `thesis/06_style_guide.md`：論文、簡報、圖、數學記號、筆記的寫法規則
- `thesis/literature/`：`_synthesis.md`（文獻地圖）＋單篇筆記 `作者年份_關鍵字.md`
- `thesis/methods/`：`data.md`、`environment.md`（機器、操作單、踩過的坑）、`code_map.md`（程式在哪）、`training.md`、`architecture.md`、`evaluation.md`、`statistics.md`、`residue_methods.md`（去頭殼殘留分析方法總覽：狀態、可發揮處）、`arch_methods.md`（架構線方法總覽：狀態、可發揮處）、`reproduction.md`
- `thesis/results/`：`v3.md`（主結果）、`mixed_v2.md`（舊資料總表）、`reproduction.md`、`ixi_early.md`
- `thesis/drafts/`：論文草稿（英文＋中文對照；**不進 git**）
- `thesis/sessions/`：每次交接的文件 `YYYY-MM-DD-HHMM.md`
- `thesis/tasks/`：派給其他 session 的子任務，每個一個資料夾 `YYYYMMDD-名稱/`（`brief.md` 派工單、`result.md` 回報單；`/thesis:dispatch` 建立、`/thesis:merge` 收回）
- `thesis/_archive/`：被取代的舊檔（`memory_backup.md` **不進 git**）；各舊段落搬到哪見 `thesis/_archive/README.md`

**原地不搬的詳細紀錄**（thesis/ 只寫摘要，引用時註明出處）
- `ASD/ASD相關手冊.md`：ASD 線的詳細實驗紀錄（§1–§32；程式註解、講稿都用「手冊 §x」引用）
- `models/README.md`：每個模型資料夾是什麼
- `ASD/指令_*.md`：給 AI、Colab 跑的操作單（AI 用 git pull 拿）
- `ASD/slides_src/<日期>/`：每次 meeting 的簡報產生器（`build.js`、`make_*.py`、`講稿.md`）
- `文獻/`：`對位模型文獻筆記.md`、`cascade與pyramid原理筆記.md`、`統計教學.md`；論文 PDF 在 `文獻/reference/`（只留本機）
- `thesis_fig/`：論文圖（`arch/` 是 TikZ 架構圖、`candidates/` 是結果圖候選）
- `log/<實驗名>_script.txt`：每顆實驗當初下的指令

**程式**：`ASD/`（前處理、訓練、評估、分析）、`voxelmorph-code/`（官方 repo＋本地修改）；細節 `thesis/methods/code_map.md`

**資料與其他位置**（都不在 repo）
- 資料集：筆電 `D:\MyHome\MRI\Cdisk_voxelmorph\`；AI、5060ti 在各自 repo 底下的 `data\`
- 模型與分析輸出：`models\`（不進 git）；有老師紅字的簡報：`meeting報告\` 與 `ASD\slides_src\2026-11-25_meeting\deck.pptx`
- 個案紀錄：`D:\MyHome\MRI\FreeSurfer\docs\個案筆記.md`（可能含個資，不進 repo）
- TM 線：`D:\MyHome\MRI\Transmorph_NewArchitecture\`；RCN、DWP 原作程式：`D:\MyHome\MRI\orig_repos\`

**已過時，勿當依據**：`IXI/ixi相關手冊.md`（停在 v2）、`VoxelMorph_PyTorch_實作指南.md`（OASIS 時期）、`前一AI擔心的/`、`更動記錄.txt`

## 記憶分工

每種資訊只放一個地方：

- **CLAUDE.md**（本檔）：穩定的背景與協作規則；不放研究內容
- **auto memory**（`MEMORY.md`，在 `C:\Users\h4524\.claude\projects\C--Users-h4524-claude-cheng\memory\`，只存在這台筆電）：只記我對協作方式的偏好與糾正；不放進度、決策或研究內容
- **thesis/**：所有研究內容、進度、決策
  - `02_progress.md` 每次交接整份覆寫（40 行內）；`03_decisions.md` 只追加；老師的意見追加到 `04_advisor_feedback.md`
  - 決定延後的事記在 `03`；近期要做的、待確認的記在 `02`
- 原地不搬的詳細紀錄（手冊、文獻筆記等）只在原檔更新；thesis/ 寫摘要並註明出處
- 機器的 IP、金鑰、帳號不寫進任何 repo 檔案（在筆電的 `~/.ssh/config`）
- 指令來自 thesis plugin（跟著 Claude 帳號同步，不在 repo）：交接 `/thesis:handoff`；需要討論的平行工作 `/thesis:dispatch` → 子任務 session 做完 → `/thesis:merge`；範圍明確的小工作用內建的 `/subtask`
- 如果這個 session 是依照 `thesis/tasks/` 底下的派工單工作，你就是子任務 session：只寫派工單允許的位置，完成後寫該任務的 `result.md`，不執行 `/thesis:handoff`

## 協作規則

**你指定的**
- 不可以編造文獻。引用只能來自我提供的資料，無法確認的標「待查證」。
- 用繁體中文，術語第一次出現時附上英文。
- 如果建議跟 `thesis/03_decisions.md` 裡已否決的選項衝突，先指出來。
- session 結束時我會執行 `/thesis:handoff`。
- 挑戰我的論點，不要只是附和。

**改程式與檔案（約法三章，2026-10-30）**
- 改核心程式（前處理、訓練、評估、模型、資料處理）前先用白話說要改什麼；改完逐項列出：哪個檔案、改了哪裡、為什麼
- 只改你要求的範圍；看到別的地方也該改，先問，不要順手改
- 資料檔、筆記的更動也照樣講清楚（刪了什麼、放到哪）
- 照論文實作新方法前，先讀原作程式；第一步照原作重現，只改逼不得已的（`thesis/methods/reproduction.md`）

**git 與公開 repo**
- 動 git（commit、push、pull）之前先問
- commit 時逐檔 `git add`，不用 `git add -A`；`文獻/reference/`（論文 PDF）不 commit
- GitHub repo 是公開的：不得出現受試者個資（出生日期、身高、體重、精確掃描日期）；受試者一律用代號
- 含受試者腦部切片的圖，放進 repo 前先問（`ASD/img/skullstrip_*.png` 那幾張 2026-09-26 已同意）
- 機器 IP、金鑰檔名、帳號、同事的名字不寫進 repo

**資料與研究的硬規矩**
- 判斷「是不是同一人」只准用：逐張影像完全相同、DICOM 檔頭欄位；禁止任何影像相似度（標籤 Dice、相關係數等），相關腳本不要重建（理由見 `03`，2026-09-16）
- 同一系列實驗用同一份資料；發現資料問題先記下來，換新一版時再一起改

**有老師紅字的簡報**
- 清單在 `thesis/04_advisor_feedback.md`；這些 pptx 一律不能用 build.js 的輸出覆蓋
- 重建簡報後要複製到既有檔之前，先比對（cmp、修改時間）、看有沒有 `~$` 鎖檔；不一樣就先問
- 老師的紅字只看打字的紅字，手寫筆跡（ink）不看

**其他機器**
- AI 是實驗室共用電腦：只能動 `D:\chengyun\` 和 `C:\Users\chengyun\`；排程只建、跑、刪 `chengyun_` 開頭的；只停自己開的程式、而且你說要停才停；GPU 被別人占用就回報，不搶
- AI、5060ti：看進度、讀 log 可以直接連；git pull、刪檔、覆蓋模型或 log、開訓練這類會改東西的先問
- `D:\MyHome\MRI\Quantum\`（量子計畫）不是這個專案：不讀、不改、不在那裡跑東西；你提到量子計畫時先確認是不是要問我

**環境**
- Windows 原生：路徑用 `\`；給你的指令用 PowerShell；給 AI 的操作單用 cmd（`thesis/methods/environment.md`）
- 筆電的資料一律放 `D:\MyHome\MRI\Cdisk_voxelmorph\`，不建 C 槽的 `data\`
