# 目前進度（更新：2026-12-09 14:44）

## 目前狀態
- 12/9 meeting 改到 12/10 開；簡報 17 頁（`ASD/slides_src/2026-12-09_meeting/deck.pptx`），第 15 頁加架構 2 × 2，cascade 單獨那格留白，日期不改
- v3 架構 2 × 2（FreeSurfer 組，test 131 位）：原版 0.8128、pyramid 0.8238、合併版 0.8237（跟 pyramid 打平，p = 0.37），cascade 單獨在跑；解讀先不做，只記事實（`thesis/results/v3.md` §2、`03`）
- 殘留線：方法總覽 `thesis/methods/residue_methods.md`（含圖連結）；架構線：`thesis/methods/arch_methods.md`；兩份的分級你都還沒逐項確認
- 還沒 commit：v3.md、architecture.md、arch_methods.md、residue_methods.md、CLAUDE.md、03、04、02、交接檔、簡報的 build.js／講稿.md／make_arch2x2.py、log/ 的 pyramid 與串 3 顆 log

## 下次第一步
- 焦點：繼續完成訓練。先 `ssh 5060ti` 看 `C:\Users\user\workspace\night\crcn_eval_console.txt`：cascade 單獨（8-B）val＋test 跑完了沒（預計 12-09 23 點）；跑完照交接檔〈下一個 session 的焦點〉第 1 項拿回 CSV、做 2 × 2 比較

## 進行中的工作
- 5060ti 排程 `chengyun_crcn_eval`：`v3_freesurfer_cascade_rcn` 掃 val → 自動挑最高那輪跑 test --surface；跑完要刪排程（先問）
- AI 排程 `chengyun_v3pcorr_train`：由粗到細＋correlation `v3_freesurfer_pyramid_corr`（seed 42）12-09 17:04 開跑，每步約 2.0 秒，預計 12-10 21 點左右練完；練完刪排程、掃 val、跑 test（先問）。串 3 顆 12-09 17:02 停掉、排程已刪，下次從頭練（`03`）
- 12/10 開會後：照 `thesis/methods/environment.md`〈抓老師紅字〉抓紅字，追加到 `thesis/04_advisor_feedback.md`；之後 deck.pptx 不能再用 build.js 覆蓋
- `thesis/01_research_core.md`、`06_style_guide.md` 的 TODO 待你補（題目、假設、貢獻、引用格式、學校格式）

## 卡住／待確認
- 研究問題 1 (b)「好處能不能相加」：等 cascade 單獨結果；arch_methods.md 拆的三個子問題措辭你還沒確認
- cascade 單獨結果出來後，簡報要另存新檔放上去，還是下次 meeting 再放
- AI 上 `_stopped1209` 檔和 `D:\chengyun\night\pull_backup_1209\` 要不要刪
- 延後：缺口 2 固定同一顆 VoxelMorph（計畫檔見 `03` 2026-12-05）；wmparc、SPM 先不做；另兩套去頭殼要不要練合併版（約 8 天）；RCN 重現 B3／B4
- `文獻/統計教學.md` 等你讀完再改；β 的正文名稱未定；v3.md「§4.5」出處待查（子任務 result.md 提到，v3.md 沒有這節）
- 沒討論過的點子：NCC 窗格大小比較、cascade 次數 vs Dice 曲線、train／val loss 兩條線
- `thesis/literature/` 有 29 處「待查證」；`03` 有 12 條標「待確認」

## 外包中的工作
- 無

## 最新交接
thesis/sessions/2026-12-09-1444.md
