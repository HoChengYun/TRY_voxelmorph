# 目前進度（更新：2026-12-05 20:19）

## 目前狀態
- 12/9 meeting 簡報 16 頁做好了（`ASD/slides_src/2026-12-09_meeting/deck.pptx`，已加 ANTs SyN 頁），已 push（`1bf9d3f`）
- v3 合併版 `v3_freesurfer_cascade_pyramid_rcn` 練完：test 0.8237（原版 `v3_freesurfer_exp6` 0.8128，131/131 位較高；`thesis/results/v3.md`）
- v3 三組去頭殼的 ANTs SyN 都做完（12-04），分析結果在 `thesis/results/v3.md`
- 2026-12-05 建立論文記憶架構（`CLAUDE.md` 改寫成入口、`thesis/`），commit `466e7c9`、`9df7a83`（未 push）；交接改用 thesis plugin 的 `/thesis:handoff`，專案內的舊 skill 已刪

## 下次第一步
- 看 Colab 8-A `v3_freesurfer_pyramid` 練到第幾輪：Drive `vxm_colab/models/v3_freesurfer_pyramid/` 最新的 .pt 與 `_pipeline.txt`。斷線就照 `ASD/指令_colab.md` 重跑第 1、2、3、5、5b 格（會自己從最新讀得進來的 .pt 接著練）；練完 `0500.pt` 就換 T4 掃 val、跑 test

## 進行中的工作
- Colab 8-A `v3_freesurfer_pyramid`（L4、不省顯存）：12-05 約 16:12 斷線後從第 261 輪接著練（約 52%），剩 239 輪；那個對話估每輪約 4 分鐘 → 約 16 小時後練完，程式會停下等換 T4（來源：「Colab 上執行」對話）。不要在兩個分頁同時跑第 5 格
- 12/9 meeting：簡報完成，等開會；講稿在同資料夾 `講稿.md`
- `thesis/`：01、06 的 TODO 待你補（題目、研究問題、假設、貢獻、引用格式、學校格式）

## 卡住／待確認
- 8-B `v3_freesurfer_cascade_rcn` 沒有機器：AI 已給朋友用，筆電與 5060ti 都只有 8 GB
- 另兩套去頭殼（SynthStrip、tigerbx）要不要也練合併版（約 8 天）
- 12/9 簡報要不要加 v3 合併版的結果
- Colab 串 3 顆 `v3_freesurfer_cascade3_rcn` 延期，Drive 上的 .pt 留著
- 待確認的點子：NCC 窗格大小比較（從沒做過）、cascade 次數 vs Dice 曲線、簡報的 train／val loss 兩條線（不確定 11/25、12/9 是否已做）
- 延後：SPM（11/25 p7）、wmparc 白質分區（10/29 p17「之後」）、RCN 重現 B3／B4
- 簡報第 3 頁第 1 條仍寫「131 位皆少於另兩者」（人數寫法），要不要改成「每位皆少於另兩者」

## 外包中的工作
- 無

## 最新交接
- 尚無（第一次執行 `/thesis:handoff` 時建立 `thesis/sessions/YYYY-MM-DD-HHMM.md`）
