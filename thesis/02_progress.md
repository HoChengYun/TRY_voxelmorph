# 目前進度（更新：2026-12-16 17:02）

## 目前狀態
- v3 test 改成 130 位（A0131 移出，`03` 2026-12-13）。架構五顆 Dice：原版 0.8133、串接單獨 0.8235、由粗到細 0.8243、合併版 0.8241、pyramid＋C 0.8245（`thesis/results/v3.md` §2）；解讀「好處能不能相加」還沒開始，只記事實
- 12/10 meeting 開完，紅字 4 則在 `04`；`ASD/slides_src/2026-12-09_meeting/deck.pptx` 有紅字，不能再用 build.js 覆蓋
- 三台機器目前都沒有在跑的訓練或評估；AI 顯卡讓給同學（`03` 2026-12-10）
- git：都已 commit、push（到 b3ff52a），這次交接的 02、03、05、交接檔除外

## 下次第一步
- 焦點：評估能不能把 val 併進 train 程式一起跑。先讀交接檔〈下一個 session 的焦點〉；⚠️ 這會推翻 `03` 2026-12-16「訓練程式不改」，動手前先跟你確認

## 進行中的工作
- 5060ti 排程 `chengyun_val_every`（4 個模型每一輪的 val）：12-16 停掉，做完合併版第 0～2 輪、cascade 單獨第 0～1 輪；排程、`night\val_every.cmd` 留著，重新執行會接著跑
- 5060ti repo 的 `ASD/test_dice.py` 是沒 commit 的新版（內容應同 131eb0e），舊版在 `night\test_dice_before1216.py`；那台 git pull 前先處理（先問）
- 12/10 紅字待改：p11 縱軸格子比例相同、p14 ANTs vs voxel 改報 β 差值＋重抽 CI（`04`）
- 11/25、12/9 兩份講稿.md 與新簡報備忘稿的數字還是 131 位
- 你要做：models\ 改過的資料夾、`thesis_fig\candidates\` 同步到 NAS；NAS 上刪 `ants_syn_v3\<工具>\seg\A0131.npz`
- `thesis/01_research_core.md`、`06_style_guide.md` 的 TODO 待你補

## 卡住／待確認
- 研究問題 1 (b)「好處能不能相加」：四格都有了，要不要開始研究等你決定；`arch_methods.md` 第 124 行、H2 的「等 8-B」已過時，改了就等於開始解讀，先沒動
- 多重比較校正（Claude 建議，你還沒同意）：五顆兩兩比 × 3 指標都沒校正；Dice 差 0.0004～0.0010 跟重練雜訊（約 0.0006）同一級
- 每一輪的 val 是否必要（Claude 提問）：每 5 輪的 `dice_curve_val.csv` 已有，全部掃完約 9 天
- AI 上 `_stopped1209` 檔和 `D:\chengyun\night\pull_backup_1209\` 要不要刪
- 延後：串 3 顆（下次從頭練）、合併＋C、缺口 2 固定同一顆 VoxelMorph、wmparc／SPM、另兩套去頭殼練合併版、RCN 重現 B3／B4
- `文獻/統計教學.md` 等你讀完再改；β 的正文名稱未定；v3.md「§4.5」出處待查
- 沒討論過的點子：NCC 窗格大小比較、cascade 次數 vs Dice 曲線
- `thesis/literature/` 有 29 處「待查證」；`03` 有 13 處「待確認」

## 外包中的工作
- 無

## 最新交接
thesis/sessions/2026-12-16-1702.md
