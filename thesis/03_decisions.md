# 決策紀錄（只追加）

> 格式：2026-12-05 以前的第一批是一行一條「日期｜決定｜理由｜放棄的選項｜來源」；之後新加的照 thesis plugin 的範本寫（`## YYYY-MM-DD｜（決定）`，底下分行寫理由、放棄的選項、來源），兩種格式並存
> - 舊條目不改；推翻舊決定時新增一條，寫明推翻的是哪一條（用「日期＋決定的開頭幾個字」指）
> - 依日期排列，新的加在最後
> - 「來源」的寫法：
>   - 舊 CLAUDE.md〈節名〉＝`thesis/_archive/CLAUDE_舊版_2026-12-05.md`
>   - 手冊 §＝`ASD/ASD相關手冊.md`
>   - 記憶＝`thesis/_archive/memory_backup.md` 裡的檔名（這個檔不進 git，只在筆電）
> - 2026-12-05 以前的條目是第一批，從舊檔案整理出來；標「推測，待確認」的是 Claude 從檔案推的，確認後新增一條即可
> - 照老師要求直接做的事記在 `04_advisor_feedback.md`；這裡只記「從幾種做法中選了一種」的決定
> - 寫作、簡報、圖的規則在 `06_style_guide.md`；協作與安全規矩在 `CLAUDE.md`

- 2026-08-23｜ASD 影像用 FreeSurfer 的 norm.mgz，不用 brain.mgz｜使用者選；167 顆全部一致｜brain.mgz｜舊 CLAUDE.md〈待辦 1〉
- 2026-08-23（日期推測，待確認）｜ASD 內建排除清單 A043、T085、A012、T065；A016_1 於 QC 後移出｜資料品質問題（細節在本機的個案筆記）｜—｜舊 CLAUDE.md〈待辦 1〉、手冊 §2
- 2026-09-13｜ASD 腳本一律直接給資料路徑，不用 --dataset｜--dataset 看不出是哪一版，有了 v2 之後會安靜地拿 v1 去跑｜--dataset｜舊 CLAUDE.md〈給 Claude 的操作注意事項〉
- 2026-09-16｜判斷「是不是同一人」只准用兩種：逐張影像完全相同、DICOM 檔頭欄位（出生日期、性別、年齡、體重、掃描日期）；禁止任何影像相似度判定，相關腳本已刪、不重建｜相似度判定反覆推翻、門檻沒有定論，產出的清單老師看不懂也用不了，耗掉大量時間｜標籤 Dice、影像相關係數、相似度門檻與連通分量做歸戶｜記憶 no-similarity-based-identity-matching、手冊 §15.2
- 2026-09-16｜mixed_v2 起切分不做歸戶，每個掃描各自算一位受試者｜同上｜依相似度歸戶｜記憶 no-similarity-based-identity-matching、舊 CLAUDE.md〈專案概要〉
- 2026-09-16｜改成 train／val／test 三段（80／10／10）：val 挑 epoch、test 只跑一次｜mix_exp1、tiger_exp1 是在 test 上挑 epoch，偏樂觀約 0.004｜在 test 上挑 epoch｜舊 CLAUDE.md〈八件事 1〉、手冊 §20.1
- 2026-09-26（日期推測，待確認）｜位移場版的 --int-downsize 一律設 1；要調平滑只調 λ｜位移場不積分，int-downsize 只剩「藏起來的 λ 倍數」（平滑權重 = λ × int_downsize），也省不到顯存｜—｜舊 CLAUDE.md〈int-downsize〉、手冊 §23
- 2026-09-30｜同一系列實驗用完全相同的資料（含 val）；資料上的問題先記下來，等換資料（新一版）時一起改｜中途改資料就不能公平比較（例：val 裡的 FSS_A001 跟 A001 是同一顆腦）｜發現就改｜記憶 same-series-same-data
- 2026-09-30｜新資料併進來一起訓練，等全部到齊再一起重切成新一版｜理由：推測，待確認（記憶只記了選擇）｜當外部測試集；每來一包就做一版｜記憶 same-series-same-data
- 2026-09-30｜同一人有多次掃描（檔名同編號帶 -1／-2／-3）只留最後一次，只看檔名判斷｜使用者指定｜品質檢查、影像相似度｜記憶 same-series-same-data
- 2026-10-04｜做半監督 mix_exp8（γ 0.5）、mix_exp9（γ 5），基礎同 mix_exp6｜使用者同意（老師紅字之外的下一步）；γ 照 NCC 的尺度放大約 50 倍（γ／λ 比例同論文）｜直接照抄論文的 0.01／0.1｜舊 CLAUDE.md〈待辦 0〉、手冊 §20.5
- 2026-10-06｜頭頂殘留的範圍（往下 25 mm）與門檻（皮質中位數 0.5 倍）維持不變｜試過 10～60 mm、0.3～0.6 倍，結論都一樣｜改範圍或門檻｜舊 CLAUDE.md〈待辦 0〉、手冊 §24.2
- 2026-10-06｜改架構：不換方塊，一次只加一種配準專用設計（cascade、coarse-to-fine），其餘同 mix_exp6，並跟 mix_wide_vel（單純加寬）比｜文獻：換成 Transformer／Mamba 幫助不大，有用的是重複修正、由粗到細等對位專用設計｜換成 Transformer／Mamba 方塊；單純加寬｜舊 CLAUDE.md〈待辦 5〉、文獻/對位模型文獻筆記.md §3、§6、§7
- 2026-10-06｜架構改動做成「加上去的」：新檔案＋--arch，不給 --arch 就是原本的 VoxelMorph｜老師可能不希望改架構，要能整組撤掉而不影響其他實驗｜直接改原版程式｜舊 CLAUDE.md〈待辦 5〉
- 2026-10-07｜folding 跟論文比一律用 voxel 數；百分比的分母用 atlas 非背景，只拿來比我們自己的模型｜論文 Table I 百分比的分母是固定的 5.2 M voxel，跟我們的影像不同｜直接比百分比（分母 8.26 M 或 1.87 M）｜舊 CLAUDE.md〈專案概要〉、手冊 §26
- 2026-10-07｜評估新增 HD95、SDlogJ｜folding 都是 0 時仍能分出形變多劇烈（推測，待確認）｜—｜手冊 §26
- 2026-10-12｜對照原論文程式（RCN、Dual-PRNet）後，程式先不改｜理由待確認｜照原作補細節｜舊 CLAUDE.md〈待辦 5〉、手冊 §25.5
- 2026-10-13｜殘留改用體積：FreeSurfer seg 做 closing（半徑 5 mm）＋補洞成「球」，球外所有非零 voxel 都算殘留，不設門檻｜回應老師 10/13 meeting「用體積估計」；這是我們選的做法｜頭頂厚度、亮度門檻｜手冊 §28.3
- 2026-10-21｜殘留分析先不分區、不匯出 aparc+aseg｜理由待確認｜分區分析｜手冊 §28.2
- 2026-10-21｜推翻 2026-10-12「程式先不改」：照原作程式補細節、重跑三顆（--rcn、--dwp）；pyramid 的引用改成「採 DWP，概念源自 Dual-PRNet」｜使用者：「要先看過他們原始碼再寫自己程式」「該重跑就重跑」；我們的 pyramid 結構上是 DWP｜維持不改｜手冊 §29、記憶 read-original-code-first
- 2026-10-22｜挑 epoch：val Dice 最高的那一輪，不先平滑曲線｜VoxelMorph 論文、TransMorph 官方程式都這樣做｜先平滑 val 曲線再挑；用 loss 挑｜手冊 §30.2
- 2026-10-24｜TransMorph-diff 照官方訓練方式（機率式 SVF、MSE＋KL、Adamax、lr 遞減、三向翻轉），只把訓練量改成 2.5 萬步｜使用者選「照官方」；老師比較喜歡 SVF｜對齊 mix_exp3｜舊 CLAUDE.md〈TransMorph〉
- 2026-10-24｜tm_mixv2 不重練、註記為舊設定；train_mixv2.py 預設改成官方訓練方式，舊設定留成 --legacy｜使用者：「不一定要特別和 mix_exp3 一樣」「先不用重練，註記 tm_mixv2 是舊設定就好」｜重練｜舊 CLAUDE.md〈TransMorph〉
- 2026-10-28｜Dice、HD95 只用論文的 30 個結構；「未參與訓練之結構」不放簡報｜使用者：「就拿論文裡 30 個結構就好」｜加放未參與訓練之結構｜記憶 formal-slides-for-teacher
- 2026-10-28｜新方法第一步改成照原作程式重現，只改逼不得已的（資料、atlas、影像大小、評估、環境）；之前的 cascade／pyramid 系列與兩顆 TransMorph 註記為「舊設定」｜使用者：「第一步是去重現他們的程式，熟悉了再加入我們自己的想法」「有哪些是逼不得已要改的設定，我們才去動他們的原始碼」｜一開始就跟 mix_exp6 對齊｜記憶 read-original-code-first、手冊 §31
- 2026-10-28｜TransMorph 兩支程式改成每輪全部訓練資料洗牌跑一次、預設 500 輪｜照官方｜每輪隨機抽 100 位、250 輪｜手冊 §31.6
- 2026-10-29｜先擴充資料成新一版 v3，再用三種去頭殼工具（FreeSurfer、tigerbx、SynthStrip）各訓練一顆，標籤一律用 FreeSurfer｜回應老師 10/29 p8「只換去頭殼工具」｜沿用舊的 tigerbx 對照（連標籤都換）｜舊 CLAUDE.md〈待辦 0c〉
- 2026-10-30｜v3 三組都用 orig.mgz × 各自的遮罩（FreeSurfer 組取 brainmask.mgz 非零處），三組只差遮罩；前處理三組都加 --n4｜norm.mgz 做過偏場校正與強度正規化，跟另兩組差的不只是遮罩；orig.mgz 沒做偏場校正｜FreeSurfer 組照舊用 norm.mgz｜舊 CLAUDE.md〈待辦 0c〉
- 2026-10-30｜SynthStrip、SynthSeg 的輸入都用 orig.mgz；SynthSeg 不吃 SynthStrip 的結果；不加 --parc／--robust／--crop｜使用者決定（理由待確認）｜—｜舊 CLAUDE.md〈待辦 0c〉
- 2026-10-30｜FSS_A001 跟 ASD 的 A001 是同一人，從 fs_subjects 刪除（v3 名單不含它）｜使用者確認｜—｜舊 CLAUDE.md〈待辦 0c〉、記憶 same-series-same-data
- 2026-10-30｜IXI 要併進 v3（等 FreeSurfer 跑完）；網路上的資料（ABIDE 等）先不加｜理由待確認｜加入 ABIDE 等｜舊 CLAUDE.md〈待辦 0c〉
- 2026-10-30｜DWP 重現訓練 60 輪（25,080 步）；RCN 重現用 VTN × 3、2.5 萬步 × batch 4｜接近原作的 2.5 萬步；權重更新次數跟其他模型相同｜RCN 先開跑的 VoxelMorph × 2（停掉）｜舊 CLAUDE.md〈待辦 5〉
- 2026-10-31｜重現實驗跟 VoxelMorph 比時，對照組用論文設定的 mix_exp3，不用 mix_exp6｜使用者：「還是拿 VoxelMorph 論文上的設定來比，我有跑過」；比調過的版本會讓比較不乾淨｜mix_exp6｜記憶 voxelmorph-baseline-is-mix-exp3
- 2026-11-02｜第二步先做：RCN 只把相似度換成局部 NCC（rcn_vtn3_ncc）｜使用者決定（推測：想驗證小腦被撐大是不是來自全域相關係數，待確認）｜—｜舊 CLAUDE.md〈待辦 5〉
- 2026-11-04｜v3 三組各自算 affine（用各自的去頭殼影像）｜跟實際使用情況相同｜三組共用一個 affine｜舊 CLAUDE.md〈待辦 0c〉
- 2026-11-04｜下一顆 RCN：VTN 換成 RCN 程式自己的 VoxelMorph；同日改成先跑 1 顆（B3）再跑多顆（B4）；11-05 B4 改成串 2 顆｜先看會不會壞掉；串 2 顆跟 mix_cascade 同顆數，可以比原作程式與我們的實作｜VoxelMorph × 3｜舊 CLAUDE.md〈待辦 5〉
- 2026-11-04｜v3 三組先跑 VoxelMorph 原論文設定（mix_exp3，位移場）｜使用者：「先跑 voxelmorph 原論文設定」｜速度場｜舊 CLAUDE.md〈待辦 0c〉
- 2026-11-05｜第二步的 2 × 2 走速度場：底子用 mix_exp6，四格＝mix_exp6／mix_cascade_rcn／mix_pyramid_dwp／合併｜老師比較喜歡 SVF｜同日稍早暫定、用 mix_exp3 當底子的位移場 2 × 2（vxm_casc2 等）｜手冊 §31.12、§31.14
- 2026-11-05｜第一目標是查合併版為什麼變低：先把舊的 mix_cascade_pyramid 原封不動重練一次（rep2），再決定要不要消融｜沒量過換隨機起點的差距｜直接做消融｜手冊 §31.14
- 2026-11-13｜消融第 4 顆：--dwp 的粗層 loss（④）改加在第 1 級（--dwp-ms-stage first），使用者選「選項 1」｜拆兩級看到第 2 級在粗層多動、細層少動｜只開 ③ 不加 ④；④ 兩級都加｜手冊 §31.14.2、§31.14.3
- 2026-11-17｜v3 標籤改用 aparc+aseg（推翻 2026-10-21「先不分區、不匯出 aparc+aseg」）｜老師比較喜歡；併回 3／42 後跟 aseg 逐體素相同，30 結構的 Dice 不變｜aseg｜舊 CLAUDE.md〈待辦 0c〉
- 2026-11-17｜v3 切分：依資料包分層、seed 42 → train 1061／val 131／test 131｜沿用 make_split.py 的抽法（推測，待確認）｜—｜舊 CLAUDE.md〈待辦 0c〉
- 2026-11-17｜v3 訓練量 500 輪（5 萬步）｜mix_exp3 第 250 輪 val 還在爬，訓練資料變成 2.5 倍｜250 輪；論文的 15 萬步｜舊 CLAUDE.md〈待辦 0c〉
- 2026-11-19｜推翻 2026-11-04「v3 三組先跑原論文設定」：新的 VoxelMorph 實驗預設速度場（mix_exp6 設定：NCC、λ 1、int_steps 7、int_downsize 1）；v3 三組改成 v3_*_exp6｜老師比較喜歡 SVF；使用者：「還是直接做速度場的阿，老師喜歡」｜位移場（mix_exp3 設定）｜記憶 teacher-prefers-svf
- 2026-11-23｜表面 32 區事先依位置選：atlas 外側面看得到的面積左右平均 ≥ 300 voxel 的 16 種 × 左右，不看 Dice；pars 三區加進來｜使用者：「不希望是為了湊結果」｜依相關檢定挑的 12 區（改當備用）；腦外 3 mm 殼層 ≥ 1% 選出的 13 種｜舊 CLAUDE.md〈目錄結構：slides_src 2026-11-25〉
- 2026-11-27｜老師 11/25 p7 給的傳統方法（SyN、SPM）先只做 ANTs SyN，SPM 之後再說｜理由待確認（筆電有 MATLAB、沒有 SPM12）｜SPM｜舊 CLAUDE.md〈待辦 0d〉
- 2026-11-28｜合併版挑選規則（第 5 顆帶回前定好）：Dice 差小於重練雜訊（約 0.001）算打平 → 比 HD95 等次要指標 → 再打平選最簡單、自訂規則最少的；另訂例外（第 5 顆 HD95 跟第 2 顆打平且未參與訓練結構較高才選第 5 顆）｜事先定規則，避免看結果挑；使用者：「先照你的做法」｜—｜手冊 §31.14.5
- 2026-11-29｜依 2026-11-28 的規則，v3 合併版用只開 --rcn 的設定（mix_cascade_pyramid_rcn）；論文要寫「金字塔沿用 DWP 架構，訓練細節（detach、子層 loss）未採用」｜例外條件不成立（HD95 只有 7/51 位較好，未參與訓練的結構一樣）｜完整合併 --rcn --dwp --dwp-ms-stage first（0.8188）｜手冊 §31.14.5
- 2026-11-30｜拿合併版設定練 v3 FreeSurfer 組（v3_freesurfer_cascade_pyramid_rcn）；另兩套去頭殼要不要也練，等結果再決定｜看訓練資料多 2.5 倍、test 131 位時，合併版的優勢還在不在｜—｜舊 CLAUDE.md〈待辦 5〉
- 2026-12-02｜主資料換成 v3；2 × 2（原版、cascade、pyramid、合併版）都在 v3 FreeSurfer 組重練，原版沿用 v3_freesurfer_exp6｜論文主結果要在 v3，消融也要用同一份資料｜沿用 mixed_v2 的 2 × 2｜記憶 v3-is-main-dataset
- 2026-12-02｜v3 的 pyramid 格不開 --dwp｜跟合併版裡的 pyramid 同一個元件，四格只差有沒有 cascade／pyramid｜開 --dwp（對應簡報用過的 mix_pyramid_dwp）｜記憶 v3-is-main-dataset
- 2026-12-02｜①～④ 消融不在 v3 重做，論文先不放；比較方法（TransMorph、RCN／DWP 重現）要不要放論文之後再決定；半監督要不要寫還沒決定｜理由待確認｜在 v3 重做消融｜thesis_fig/candidates/README.md
- 2026-12-02｜老師 11/25 口頭「挑殘留影響明顯的區」：規則事先定為三對方法中至少兩對「殘留差 vs Dice 差」r < 0 且 q < 0.05（得 11 區）｜使用者選的規則｜—｜舊 CLAUDE.md〈目錄結構：v3_effect_regions.py〉
- 2026-12-03｜推翻 2026-12-02「三對中至少兩對」：拿掉兩兩比較的挑區與簡報那兩頁｜三對不獨立（FS−TB =（FS−SS）＋（SS−TB）），「三對中兩對」是自訂規則｜—｜舊 CLAUDE.md〈目錄結構：v3_effect_regions.py〉
- 2026-12-03｜改用嚴格版 β（扣受試者效應＋工具效應）挑區：表面 32 區做 FDR，β < 0 且 q < 0.05（18 區）｜一區一個模型、三種方法一起檢定；⚠️ 規則是看過結果才選的，屬描述性｜兩兩比較｜舊 CLAUDE.md〈目錄結構：v3_surface_slopes.py〉
- 2026-12-03｜在 Colab 練串 3 顆 v3_freesurfer_cascade3_rcn；訓練用 ≥ 20 GB 的卡，val、test 換 T4｜省運算單元（val、test 在 A100 上要 40～70 個）｜val、test 也在 A100 上跑｜舊 CLAUDE.md〈常用指令：12-03 Colab〉
- 2026-12-04｜12/9 簡報的 β 一律用只扣受試者效應的寬鬆版，不挑區，32 區全放（推翻 2026-12-03「改用嚴格版 β 挑區」在簡報上的用法）｜使用者：「β 都先放寬鬆的」｜嚴格 β 挑 18 區｜舊 CLAUDE.md〈目錄結構：slides_src 2026-12-09〉
- 2026-12-04｜12/9 簡報加 ANTs SyN 版：第 3 頁表格寫兩個數（VoxelMorph／ANTs）、Dice 圖加 ANTs 箱；BA、各腦區、表面分區各接一頁 ANTs｜回應老師 11/25 p7；版面是使用者從選項選的｜表面分區「同一格疊兩種」；第 3 頁「表格多三列 ANTs」「第 3 頁不動、ANTs 另開一頁」｜本次對話（2026-12-04）
- 2026-12-04｜串 3 顆延期；Colab 改練 8-A v3_freesurfer_pyramid，不用省顯存的跑法｜使用者：「8-A 比較重要」｜繼續練串 3 顆；省顯存跑法｜舊 CLAUDE.md〈常用指令：12-04 Colab 改練 8-A〉
- 2026-12-05｜論文記憶改成固定架構：CLAUDE.md 當入口、thesis/ 放研究內容與進度、session 結束跑 /thesis-handoff｜讓之後每個 session、換 agent 都接得上｜繼續用一份 1,104 行的 CLAUDE.md 包全部｜本次對話（2026-12-05）
- 2026-12-05｜thesis/ 大部分進 git，只擋 drafts/ 與 _archive/memory_backup.md｜草稿公開可能被論文比對系統比到自己的草稿；備份原文含 IP、金鑰檔名、同事帳號｜全部進 git；全部不進｜本次對話（2026-12-05）
- 2026-12-05｜新增 thesis/results/ 放實驗結果｜原本的架構沒有放結果的位置｜放在 methods/experiments.md｜本次對話（2026-12-05）
- 2026-12-05｜手冊、文獻筆記、統計教學、models/README.md、操作單留在原地不改；thesis/ 寫摘要並註明出處｜程式註解、講稿用路徑和 § 號引用它們，搬了會斷；複製一份就變成兩個地方｜搬進 thesis/｜本次對話（2026-12-05）
- 2026-12-05｜機器連線細節（IP、金鑰檔名、管理員權限、同事帳號）不寫進 repo，只寫別名（ssh ai、ssh 5060ti）；原文只在不進 git 的備份｜repo 是公開的；IP 與金鑰本來就在 ~/.ssh/config｜寫進 methods/environment.md；留在 auto memory｜本次對話（2026-12-05）
- 2026-12-05｜論文用英文撰寫，另附一份中文對照｜使用者：「英文，但我想看懂也翻一份中文」｜—｜本次對話（2026-12-05）
- 2026-12-05｜舊待辦 2（IXI 線修正 λ、重跑 NCC）與舊待辦 4（SynthSeg 備案、「IXI 當主結果＋ASD 當外部驗證」的兩段式設計）視為過時，不再追｜已被 mixed_v2 的 λ 掃描（mix_exp5～7）與 v3（IXI 已併入、標籤用 FreeSurfer）取代｜繼續照舊待辦做｜本次對話（2026-12-05）

## 2026-12-05｜交接改用 thesis plugin 的 /thesis:handoff，刪掉專案內的 /thesis-handoff（.claude/skills/thesis-handoff/）；需要討論的平行工作用 /thesis:dispatch、/thesis:merge（thesis/tasks/），小工作用內建的 /subtask
- 理由：plugin 的 handoff 包含舊 skill 的全部步驟，另外會保留 02 的「外包中的工作」、處理子任務 session、研究核心有變時先問；兩份並存時，舊的覆寫 02 會把外包中的工作洗掉
- 放棄的選項：保留專案內的 /thesis-handoff 當備援；用 /thesis-task skill 派工（2026-12-05 試過，發現有內建 /subtask 後刪掉）
- 來源：自己（本次對話，2026-12-05）

## 2026-12-05｜改用 plugin 範本後，03、04 的舊條目維持原格式、新條目照範本寫；05 的六張術語表補「來源」欄、改成四欄
- 理由：03、04 是只追加的檔，舊條目不改；05 不是只追加，補欄位才不會讓之後照範本加的四欄列把三欄的表格弄壞
- 放棄的選項：把 03、04 的舊條目全部改成範本格式；改 plugin 的範本去配合現有檔案
- 來源：自己（本次對話，2026-12-05）

## 2026-12-06｜殘留的劑量關係：嚴格 β（再扣工具效應）放附錄當穩健性檢查，正文用寬鬆 β
- 理由：使用者選擇。子任務算出寬鬆 β 的分母有 53%～89%（中位數 74%）來自三種工具平均殘留的差；32 區合併後兩版結論一致（VoxelMorph 寬鬆 −0.0011、嚴格 −0.0011；ANTs −0.0020、−0.0022）
- 放棄的選項：嚴格 β 跟寬鬆並列放正文（子任務建議）
- 來源：子任務 20261206-residue-metrics

## 2026-12-06｜重複量數相關 r_rm 放附錄表格；within–between LMM 放附錄、一句話帶過
- 理由：LMM 做 within–between 拆解後的受試者內係數完全等於寬鬆 β，加工具效應就等於嚴格 β，不提供新資訊；r_rm 可以補充「同一人換工具時，Dice 的變化有多少跟殘留有關」（r_rm² 才是解釋比例），但不適合跨 VoxelMorph／ANTs 比較，子問題 (c) 要比 β
- 放棄的選項：r_rm 放正文；LMM 當主要分析
- 來源：子任務 20261206-residue-metrics

## 2026-12-06｜v3 pyramid 單獨跟合併版打平：先只記事實，解讀等 cascade 單獨（8-B）回來再研究
- 理由：使用者：「我們就記錄事實就好，之後再研究看看」。pyramid test 0.8238、合併版 0.8237（p = 0.37），HD95、SDlogJ、folding 都是 pyramid 較好；cascade 單獨那格還沒結果，分不出「cascade 沒用」還是「好處跟 pyramid 重疊」
- 放棄的選項：現在就把研究問題 1 (b)「好處能不能相加」寫成「不能」（Claude 12-06 提的解讀）
- 來源：自己（本次對話，2026-12-06）

## 2026-12-06｜架構結果的呈現：2 × 2 四格都放（原版、cascade、pyramid、合併版），等 cascade 單獨的結果回來再決定怎麼調整
- 理由：使用者：「我想要 2*2 都放，等我們的單獨 cascade 結果回來再看要怎麼調整」；只報合併版會被問「pyramid 單獨呢」
- 放棄的選項：只報合併版對原版
- 來源：自己（本次對話，2026-12-06）

## 2026-12-05｜研究問題兩條（架構、去頭殼殘留）並重
- 理由：使用者：「研究問題裡寫的 2 個都是我在研究的」「兩條並重」；已寫進 01_research_core.md（commit a104f16）
- 放棄的選項：一條主線、一條附帶
- 來源：自己（本次對話，2026-12-05）

## 2026-12-05｜去頭殼線先不做 wmparc、SPM 等新分析，先整理現有分析方法（12/9 一次報給老師）
- 理由：使用者轉述老師現在主要看 aparc+aseg；使用者：「先都不做」「我想先整理目前有的分析」（04，2026-12-05 轉述）
- 放棄的選項：照老師 10/29 p17 做白質分區 wmparc；11/25 p7 的 SPM
- 來源：自己（本次對話，2026-12-05）

## 2026-12-05｜「固定同一顆 VoxelMorph 配三種影像」（v3.md §4.4 缺口 2）延後執行
- 理由：使用者：「想法可以先留著，之後在執行」；計畫檔在筆電 `C:\Users\h4524\.claude\plans\valiant-tumbling-deer-of-d3e839ef-06cb-45fc-85c2-ab9ae10a639e.md`（不在 repo；新增 ASD/v3_fixed_model.py、v3_fixed_model_slopes.py，筆電約 80 分鐘）
- 放棄的選項：12/9 前做完
- 來源：自己（本次對話，2026-12-05）

## 2026-12-06｜12/9 簡報加第 15 頁 Part 2「架構 2 × 2（v3）」，cascade 單獨來不及就留白；會議 12-09 改到 12/10，簡報不改日期、也不補 cascade 那格
- 理由：使用者：「是 12/9 的 meeting，如果來不及就先留白吧」；改期後：「沒關係不用改」。數字由 ASD/slides_src/2026-12-09_meeting/make_arch2x2.py 從 test CSV 算
- 放棄的選項：等 cascade 結果出來再放；改期後補上 cascade 那格、封面改 12/10
- 來源：自己（本次對話，2026-12-06、12-09）

## 2026-12-09｜串 3 顆 v3_freesurfer_cascade3_rcn 在 AI 上從頭練（推翻 2026-12-04「串 3 顆延期」），不接 Colab 練到一半的 .pt；訓練程式改成存讀 Adam 狀態，論文不特別寫
- 理由：使用者決定（分支 session「訓練工頭」12-09 回報）；接 Colab 的 .pt 時 Adam 狀態會重設
- 放棄的選項：接 Colab 的 .pt 繼續練；論文註明 Adam 有恢復
- 來源：自己（分支 session，2026-12-09）

## 2026-12-09｜架構線往「怎麼把串接與由粗到細組合得好」發展，合併版可以加入新模組
- 理由：使用者：「我比較想做這件事」「我的合併版不排斥加入新的模組或是架構」。背景是 v3 合併版跟 pyramid 打平（`methods/arch_methods.md` H1）
- 放棄的選項：無（研究問題 1 (b) 照舊等 cascade 單獨 8-B 的結果；`01_research_core.md` 的措辭還沒改）
- 來源：自己（本次對話，2026-12-09）

## 2026-12-09｜第一個加入的模組是 correlation 層（DWP 期刊版的 C），照原作：1/2～1/16 四層用 correlation 取代搬過的移動特徵
- 理由：候選裡只有它在腦部資料上有單獨消融（DWP → DWCP），原作程式在筆電上；使用者：「我覺得可以照原作」（新方法先照原作重現，`methods/reproduction.md`）
- 放棄的選項：保留搬過的移動特徵、三者都放（我們自己的變體，第一步做完再試）；VFA 輸出頭、SITReg 等其他候選先不做（`methods/arch_methods.md` I）
- 來源：自己（本次對話，2026-12-09）

## 2026-12-09｜train_arch.py 加 --seed：固定初始權重；抽受試者用獨立亂數產生器、每一輪用 (seed, 第幾輪) 重新產生
- 理由：使用者：「我還想加入固定 SEED」；做法是 Claude 提的：不同架構同一個 seed 抽到同一串受試者，`--resume` 後順序不變
- 放棄的選項：共用 torch／numpy 的全域亂數（不同架構初始化用掉的亂數不同，受試者順序會錯開）；開 `torch.use_deterministic_algorithms`（grid_sample 3D 的反向傳播在 CUDA 上沒有固定版本，會直接報錯）
- 來源：自己（本次對話，2026-12-09）

## 2026-12-09｜AI 停掉串 3 顆（練到第 17 輪），改練由粗到細＋correlation（v3_freesurfer_pyramid_corr，seed 42）；串 3 顆下次從頭練
- 理由：使用者：「我想要先停掉AI 電腦上的訓練，換成我們現在pyramid＋C」「下次練CASCADE *3就從頭來練」；串 3 顆的 .pt 使用者自己刪了
- 放棄的選項：串 3 顆練完（約 87 小時）再練 pyramid＋C；保留第 17 輪的 .pt 之後接著練
- 來源：自己（本次對話，2026-12-09）

## 2026-12-09｜解除「改架構不換方塊」（推翻 2026-10-06 那條的前半；「一次只加一種設計、其餘同 mix_exp6」照舊）：Transformer、Mamba、MLP 這類方塊之後可以當候選
- 理由：使用者（12/9 簡報 Part 4 討論時）：「這規則可以刪掉了」。背景是架構線改往「怎麼把串接與由粗到細組合得好」、合併版可以加新模組（本檔 2026-12-09）
- 放棄的選項：維持 2026-10-06 的「不換方塊」
- 來源：自己（本次對話，2026-12-09）

## 2026-12-09｜12/10 簡報補上 cascade 單獨那格（推翻 2026-12-06「不補 cascade 那格」的後半；日期仍不改）
- 理由：cascade 單獨（8-B，`v3_freesurfer_cascade_rcn`）12-09 晚上評估完，val 最高第 480 輪，test Dice 0.8230；使用者：「直接覆蓋原本的12/10簡報」。第 15 頁 2 × 2 那格與表、第 18 頁四格圖都補上；只報事實，「能不能相加」仍不下解讀（本檔 2026-12-06）
- 放棄的選項：另存新檔；下次 meeting 再放
- 來源：自己（本次對話，2026-12-09）

## 2026-12-10｜AI 只把 pyramid＋C（v3_freesurfer_pyramid_corr）練完 500 輪，之後顯卡讓給同學；合併＋C 先不練
- 理由：老師說練到 500 epoch（使用者 12-10 轉述，`04_advisor_feedback.md` 口頭意見）；使用者：「我只能練完pyramid＋C就好了，要把顯卡讓給同學」
- 放棄的選項：pyramid＋C 練完後在 AI 上自動接著練合併＋C（v3_freesurfer_cascade_pyramid_rcn_corr，500 輪、seed 42）；接力排程 `chengyun_v3pccorr_train` 12-10 已停掉、刪除，啟動檔 `D:\chengyun\night\pccorr_train.cmd` 留著，之後要練可以參考
- 來源：自己（本次對話，2026-12-10）

## 2026-12-13｜A0131 移出 v3 test（131 → 130 位），三種去頭殼都移；train、val 不動，不重練
- 理由：使用者用 MRI 軟體目視，A0131 掃描沒掃好（使用者提供的三視角截圖）。使用者：「比較幸運他是在test，就跟你說的一樣只是那些數據要重算而已不用重train」。跟 CLAUDE.md「同一系列實驗用同一份資料；發現資料問題先記下來，換新一版時再一起改」衝突，使用者知道後仍決定現在改
- 做法：`test\A0131.npz` 搬到資料夾外的 `v3_excluded\<工具>\`（筆電 `D:\MyHome\MRI\Cdisk_voxelmorph\`、AI `D:\chengyun\TRY_voxelmorph\data\`、5060ti `C:\Users\user\workspace\TRY_voxelmorph\data\`）；`split.json` 的 A0131 標 `excluded`、寫進 `excluded` 與 `excluded_reason`；`dataset_manifest.json` 拿掉那一筆；兩個 json 改前的原檔備份成 `v3_excluded\<工具>\*_before_A0131.json`。`verify_corr_seed.py`、`verify_rcn_dwp.py` 的 `--subject` 預設改 A022（commit 5a05032）
- 後續：v3 所有 test 結果（Dice 平均、配對 Wilcoxon、殘留線 β、LMM、ANTs SyN）都要拿掉 A0131 重算
- 放棄的選項：留到換新一版資料時再改；刪掉 A0131 檔案（改用搬走，可還原）
- 來源：自己（本次對話，2026-12-13）

## 2026-12-16｜test_dice.py 記下各種 loss；train／val 對照只用總 loss、影像項、平滑項三項，test 不補算 loss，訓練程式不改
- 做法：每位多跑一次訓練模式，`ncc_loss`、`grad_loss`（串接為各顆加總）、`total_loss`（影像項 ＋ λ × 平滑項）、`grad_1…n` 寫在 dice／dice_curve CSV 最後幾欄，舊欄位不動；新參數 `--lambda`、`--int-downsize`，預設 1（commit 131eb0e）。`grad_k` 留著但不拿來對照
- 例外：開 `--dwp` 的模型，訓練總 loss 多一項 ms，val 沒算，兩條線不能直接比
- 放棄的選項：test 也補算 loss；改訓練程式
- 來源：自己（分支 session「工頭」轉述使用者決定，2026-12-16）

## 2026-12-16｜5060ti 上 4 個模型每一輪的 val（排程 chengyun_val_every）先停，改天再做
- 理由：使用者：「先把 val 停下，改天再做」（分支 session「工頭」轉述）
- 狀態：已完成合併版第 0～2 輪、cascade 單獨第 0～1 輪（`models\<模型>\val_every\dice_NNNN_val.csv`）；排程與啟動檔 `night\val_every.cmd` 留著，重新執行會跳過做過的輪；全部跑完約 9 天（每輪約 6.5 分鐘）
- 放棄的選項：（停之前的）一路跑完 4 個模型
- 來源：自己（分支 session「工頭」轉述，2026-12-16）

## 2026-12-16｜最佳輪改成「每一輪的 val 都比過再挑」；先只掃合併版，推翻同日「每一輪的 val 先停」的合併版部分
- 做法：每一輪都用 `test_dice.py`（131eb0e，帶 loss 欄位）掃 val 131 位，挑 val Dice 最高的那一輪，再用新版跑那一輪的 test。test 結果另外放（例如 `models\<模型>\test_loss\`），不覆蓋 12-13 的 `dice_<輪>.csv`
- 理由：使用者：「我要這個」（Claude 提的兩種做法裡，選「等 val 跑完、挑出新的最高輪再跑 test」）；接著：「先做這個就好吧，每個 epoch 都 val 現在只有合併版有做而已」
- 範圍：先只做合併版。5060ti 排程 `chengyun_val_merged`（`night\val_merged.cmd`，12-16 17:30 開跑，每輪約 7.1 分鐘）；cascade 單獨、pyramid、原版、pyramid＋C 先不做（啟動檔 `night\val_rest.cmd` 留著，排程已刪）
- ⚠️ 其他四顆還是每 5 輪挑的；合併版如果挑出新的最高輪，五顆挑法就不一致，`results/v3.md` §2 先不改，等決定其他四顆怎麼辦
- pyramid＋C：.pt 只在筆電（790 MB），5060ti repo 停在 93976ac、沒有 correlation 層；使用者：「先不用做」
- 放棄的選項：test 照舊跑每 5 輪挑出的那一輪、只為了補 loss 欄位；四顆排在合併版後面接著掃（排了又刪）
- 來源：使用者（2026-12-16）

## 2026-12-16｜原版、pyramid、cascade 單獨、合併版重練：2000 輪（20 萬步）、seed 42、同一台（AI）；先準備好，不開跑
- 做法：四顆都用 `ASD/run_train.py --seed 42 --epochs 2000`，其餘參數同舊的那四顆（ncc、λ 1、int_steps 7、int_downsize 1；cascade 兩顆照舊 `--rcn`）。原版改走 `train_arch.py` 的 `--arch cascade --n-cascades 1 --stage vxm`（verify_cascade 驗過「串 1 顆 = VxmDense」；訓練迴圈逐項比過：抽樣、NCC、Grad、Adam 與 `train.py` 相同，多了存 Adam 狀態）。新資料夾 `models\<舊名>_s42_2000`，舊的不動
- AI 上已備好（未建排程）：`D:\chengyun\night\s42_train.cmd`（四顆依序：合併版 → 原版 → pyramid → cascade 單獨，使用者：「順序是合併版先」；中斷後再執行會從最後一顆 .pt 接著練，有 2000.pt 的跳過）、`s42_train.xml`（排程設定）、`s42_check.cmd`（`--check-only`，12-16 四顆都通過）
- 理由：使用者：「我覺得我訓練量太少了」；輪數、seed 個數、原版走法由使用者在 Claude 給的選項裡選（2000＋固定 seed、一個 seed 42、用 train_arch 串 1 顆、只準備等通知）
- ⚠️ 跟老師衝突：12/10 老師說「練到 500 epoch」（`04`）；推翻 2026-11-17「v3 訓練量 500 輪」與 2026-12-10「顯卡讓給同學」（開跑前要先跟同學喬）
- 預估（run_train 估的、AI 獨占）：原版約 79 小時、pyramid 125、cascade 單獨 158、合併版 238，共約 25 天；.pt 共約 16 GB（AI D 槽剩 150 GB）
- val：每 5 輪掃一次（使用者：「每 5 輪掃一次」），做法同 `val_every`：每第 5 輪用 `test_dice.py --model` 各存一份 CSV（中斷不會白做；使用者：「這樣好」），每顆 401 點；在 5060ti 每顆約 43 小時。這四顆不套用同日「每一輪的 val 都比過再挑」
- pyramid＋C 先不照這套重練（使用者：「這個先不用」）；它是 500 輪、不同 seed 條件，跟這四顆不可直接比
- 待決定：只有一個 seed 量不到重練雜訊
- 放棄的選項：1000 輪、1500 輪（論文 15 萬步）、500 輪＋固定 seed；改 train.py 加 --seed；原版不固定 seed；三個 seed；改在 5060ti 練；每一輪都掃 val（約 36 天）
- 來源：使用者（2026-12-16）

## 2026-12-16｜train_arch.py、run_train.py 加 --amp（混合精度），先在筆電驗證、AI 實測後再決定重練要不要用；推翻同日「訓練程式不改」
- 做法：卷積用 float16；積分（VecInt）、搬影像（SpatialTransformer、BorderTransformer）、放大縮小形變（ResizeTransform）在 train_arch.py 裡包一層關掉 autocast、轉 float32；影像項與平滑項在 autocast 外用 float32 算；GradScaler，狀態每輪存 `optim/NNNN.scaler`、接著練時讀回。arch.py、voxelmorph 不改；不給 --amp 時計算跟以前一樣
- 筆電驗證（RTX 4060 Laptop、--crop 96 112 96、seed 42、合併版設定）：不給 --amp 時跟改前的程式差在第 3～4 步、小數第 6 位，跟改前的程式自己跑兩次的差異同一級（grid_sample 反向傳播不固定）；給 --amp：每步 0.58 → 0.39～0.42 秒（約 1.45 倍）、顯存峰值 2.35 → 1.63 GB；300 步內 GradScaler 沒跳過任何一步；第 201～300 步影像項 fp32 兩次 -0.4726／-0.4762、amp -0.4783（差距跟 fp32 自己重跑同一級）；四種架構都跑得起來；接著練讀得回 .optim 與 .scaler
- 還沒做：AI（TITAN RTX，Turing）全尺寸實測速度、顯存，以及練幾輪後 val Dice 跟單精度比；要等 AI 顯卡空下來
- 理由：使用者：「評估一下改半精度的 TRAIN 可行性」→「先加並實測」
- 照原作的規矩：VoxelMorph 原作單精度；混合精度是我們自己定的（DWP 原作是 fp16 混合精度）
- 來源：使用者（2026-12-16）

## 2026-12-16｜四顆重練（s42_2000）改用 --amp 混合精度
- 做法：AI `D:\chengyun\night\s42_train.cmd`、`s42_check.cmd` 的共同參數加 `--amp`，其他不變；四顆 `--check-only` 通過（12-16）。排程照舊沒建、沒開跑
- 理由：使用者：「好」（回 Claude：「決定要用 --amp 的話，s42_train.cmd 要加上這個參數」）
- ⚠️ AI 全尺寸實測（速度、顯存、練幾輪後 val Dice 跟單精度比）還沒做；同日那條「AI 實測後再決定」改成：先照 --amp 準備，開跑前或剛開跑時看前幾輪
- 四顆彼此精度相同、可比；跟舊的 500 輪模型、pyramid＋C（單精度）比時多一個不同點
- 來源：使用者（2026-12-16）

## 2026-12-18｜5060ti 合併版掃完後，接著掃 pyramid（v3_freesurfer_pyramid）每一輪的 val
- 做法：排程 `chengyun_val_pyramid`（`night\val_pyramid.cmd`）12-18 21:52 已執行，每 10 分鐘看一次合併版的 `dice_0500_val.csv` 出來沒，出來後掃 pyramid 第 0～500 輪，每輪一份 `models\v3_freesurfer_pyramid\val_every\dice_NNNN_val.csv`，算法同合併版
- 理由：使用者：「這個下一個可以接著 v3_freesurfer_pyramid 去 val 每一個 epoch 嗎（之前只有 val 每五個 epoch）」
- 來源：使用者（2026-12-18）

## 2026-12-18｜四顆重練（s42_2000）延後；AI 改先練串 3 顆 v3_freesurfer_cascade3_rcn_s42：500 輪、seed 42、--amp
- 做法：同 12-09 的串 3 顆指令（`--arch cascade --n-cascades 3 --stage vxm --rcn --grad-checkpoint`，顯存上限 0.85），加 `--seed 42 --amp`；換新名字 `_s42`，因為 AI 上還留著舊的 `log\v3_freesurfer_cascade3_rcn.txt`，同名會接在舊 log 後面。AI 上已備好 `night\c3s42_train.cmd`、`c3s42_train.xml`、`c3s42_check.cmd`，`--check-only` 通過；沒建排程、沒開跑（AI 顯卡 12-18 仍被同學占用：98%、11.7 GB）
- 筆電試跑（--crop 96 112 96、4 步）：串 3 顆＋--grad-checkpoint＋--amp 跑得起來，每步 0.79 → 0.50 秒，顯存峰值 1.13 → 0.76 GB，沒跳步
- 之後要練更多輪：`--resume` 加大 `--epochs` 接著練；Adam、GradScaler 狀態和抽受試者順序都接得上（見 `methods/training.md`、train_arch.py 檔頭）
- 理由：使用者：「這個先延後，你還記得我們要做 cascade 3 顆嗎，我們改成先做這個，先跑 500 epoch……可以用 --amp」；seed 42 是 Claude 照 pyramid＋C、s42_2000 的慣例加的
- 注意：跟串 2 顆（cascade 單獨，500 輪、沒 seed、單精度）比時，除了顆數還差 seed 與精度
- 來源：使用者（2026-12-18）
