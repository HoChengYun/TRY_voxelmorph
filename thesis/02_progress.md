# 目前進度（更新：2026-12-05 20:24）

## 目前狀態
- 12/9 meeting 簡報 16 頁做好了，已加 ANTs SyN 頁（`ASD/slides_src/2026-12-09_meeting/deck.pptx`），等開會
- v3 合併版 `v3_freesurfer_cascade_pyramid_rcn` test 0.8237（原版 0.8128，131/131 位較高）；v3 三組的 ANTs SyN 都做完（`thesis/results/v3.md`）
- 子任務 `20261206-residue-metrics` 12-06 合併：寬鬆 β ＝ rmcorr 斜率 ＝ within–between LMM 的受試者內係數；嚴格 β、r_rm、LMM 放附錄（`03`）；講解在任務資料夾的 `指標講解_白話版.md`，`文獻/統計教學.md` 等你讀完再改；正文名稱未定
- 論文記憶架構 12-05 建好，交接改用 thesis plugin 的 `/thesis:handoff`；commit `466e7c9`、`9df7a83`、`242ea59` 未 push，這次交接改的檔還沒 commit

## 下次第一步
- 焦點：繼續研究 3 種去頭殼工具的效能，用 12/9 簡報資料夾 `ASD/slides_src/2026-12-09_meeting/` 裡的分析方法（受試者內比較、BA 圖、各腦區 Dice、受試者內斜率 β、ANTs 對照；對照表在交接檔）。先讀交接檔與 `thesis/results/v3.md` §1、§3、§4，列出接下來可以做的分析讓使用者挑

## 進行中的工作
- Colab 8-A `v3_freesurfer_pyramid`（L4、不省顯存，由「Colab 上執行」對話負責）：12-05 約 16:12 從第 261 輪接著練，剩 239 輪、約 16 小時；練完 `0500.pt` 換 T4 掃 val、跑 test（`ASD/指令_colab.md`；Drive `vxm_colab/models/v3_freesurfer_pyramid/`）
- 12/9 meeting：開會後照 `thesis/methods/environment.md`〈抓老師紅字〉抓新紅字，追加到 `thesis/04_advisor_feedback.md`
- `thesis/01_research_core.md`、`06_style_guide.md` 的 TODO 待使用者補（題目、研究問題、假設、貢獻、引用格式、學校格式）

## 卡住／待確認
- 去頭殼這條線還沒做的：白質分區 wmparc（老師 10/29 p17「之後」）、SPM（11/25 p7）
- 另兩套去頭殼（SynthStrip、tigerbx）要不要也練合併版（約 8 天）
- 8-B `v3_freesurfer_cascade_rcn` 沒有機器（AI 給朋友用，筆電與 5060ti 只有 8 GB）
- 12/9 簡報要不要加 v3 合併版的結果；第 3 頁第 1 條「131 位皆少於另兩者」要不要改成不寫人數
- Colab 串 3 顆 `v3_freesurfer_cascade3_rcn` 延期（Drive 上的 .pt 留著）；RCN 重現 B3／B4 延後
- 沒討論過的點子：NCC 窗格大小比較、cascade 次數 vs Dice 曲線、簡報的 train／val loss 兩條線（不確定是否已做）
- `thesis/literature/` 有 29 處「待查證」（多是頁碼）；`thesis/03_decisions.md` 有 12 條標「待確認」

## 外包中的工作
- 無

## 最新交接
thesis/sessions/2026-12-05-2024.md
