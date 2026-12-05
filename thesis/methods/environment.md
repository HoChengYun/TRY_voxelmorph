# 機器、環境與操作流程

> 🔴 repo 是公開的：這裡只寫機器的別名和能做什麼，**不寫 IP、金鑰檔名、帳號權限細節**（都在筆電的 `~/.ssh/config`；原文備份在不進 git 的 `thesis/_archive/memory_backup.md`）。
> 在 AI、5060ti 上能動什麼、不能動什麼，是硬規矩，寫在 `CLAUDE.md`〈協作規則〉。

## 機器

| 機器 | 怎麼連 | 能做什麼 | 注意 |
|---|---|---|---|
| 筆電 | 本機（Windows 11、RTX 4060 Laptop 8 GB） | 前處理、評估、分析、簡報；推論可以，**訓練跑不動**（8 GB 會溢位，每步 25 秒） | 資料在 `D:\MyHome\MRI\Cdisk_voxelmorph\`；repo 在 `C:\Users\h4524\claude_cheng` |
| AI | `ssh ai`（金鑰登入，非管理員；遠端 shell 是 cmd） | TITAN RTX 24 GB，之前的訓練都在這台；**12-03 起給朋友用** | 實驗室共用電腦；repo 在 `D:\chengyun\TRY_voxelmorph`，資料在 repo 底下 `data\` |
| 5060ti | `ssh 5060ti`（遠端 shell 是 cmd） | Core Ultra 7 265（18 執行緒）、RTX 5060 Ti 8 GB；CPU 工作（ANTs）比 AI 快很多 | 不是共用電腦，但 git pull、刪檔、覆蓋結果照舊先問；repo 在 `C:\Users\user\workspace\TRY_voxelmorph`；12-05 只有 v3 的 test 資料 |
| FreeSurfer 虛擬機 | `ssh fsvm`（裝在 5060ti 上） | 跑 FreeSurfer、SynthStrip、SynthSeg | 跑 FreeSurfer 時會搶 5060ti 的 CPU |
| Colab | Google Drive＋瀏覽器 | 訓練用 L4／A100；val、test 換 T4（省運算單元） | 受試者 MRI 可以放 Drive／Colab（12-03 你確認）；操作單 `ASD/指令_colab.md`；第 5b 格「守著」一定要跑，不然會被當成閒置收走 |

### 在 AI、5060ti 上開長時間程式

- 直接在 ssh 裡開的程式會跟著斷線被關；非管理員用 WMI／CIM（`Invoke-CimMethod`、`Register-ScheduledTask`）會被拒絕存取
- 可行的是 `schtasks`：把 .cmd 用 scp 傳過去，`schtasks /create /tn chengyun_<名稱> /tr "..." /sc once /st 00:00 /f` ＋ `schtasks /run /tn chengyun_<名稱>`；時間上限要不限時用 XML（`PT0S`）
- 啟動檔放 AI 的 `D:\chengyun\night\`、5060ti 的 `C:\Users\user\workspace\night\`；排程名稱一律 `chengyun_` 開頭，練完就刪
- 接在前一個工作後面：另建一個「等待」.cmd，每 5 分鐘（`ping -n 301 127.0.0.1 >nul`）用 findstr 看前一個的 console 檔有沒有 `exit code` 那行
- 遠端輸出是 cp950，.cmd 開頭加 `chcp 65001`；bash 的雙層引號常讓輸出整個消失，改用 .cmd 檔
- cmd 看不到別人程式的名稱與顯存（nvidia-smi 顯示 Insufficient Permissions）
- 顯存不夠時不會報錯、只是慢 10～20 倍；訓練前 `set PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.85`（細節見下面〈已知問題〉）

## 操作單（給 AI 等機器跑的指令）

- 只放 repo 的 `ASD/指令_<實驗名>.md`，commit＋push 後 AI 用 `git pull` 拿；**不再複製到 Google Drive**（2026-10-07）
  - 只有你明確說「放 google drive」時才放本機同步資料夾（放之前先 `ls` 看慣例，放完 sha256 比對）；**不要用 Google Drive connector**（會傳到另一個帳號）
  - Drive 上舊的副本可能跟 repo 不同步，以 repo 為準
- AI 的操作單一律寫 **cmd 語法**（2026-09-29 你要求）：
  - `cd /d D:\...`、`vxm_env\Scripts\activate.bat`
  - 每個指令寫成一整行，不用 `^` 接行（`^` 後面多一個空白就會斷掉、後半參數安靜地用預設值）
  - 迴圈 `for %s in (...) do ...`（存成 .bat 才寫 `%%s`）；程式碼區塊標 ```bat
  - 筆電上給你的指令照舊用 PowerShell
  - AI 上從網路拿非受試者的小檔用內建 curl，網址加雙引號；受試者資料不開公開連結
- AI 的操作單照舊寫 `data\...`（AI 的資料在它的 repo 底下）；筆電上的指令寫 D 槽完整路徑

## 資料位置

- 筆電：所有資料集在 `D:\MyHome\MRI\Cdisk_voxelmorph\`，不建 `C:\Users\h4524\claude_cheng\data\`（2026-11-18，C 槽空間不夠）
  - 文件或舊紀錄寫 `data\X` 的，在筆電上就是 `D:\MyHome\MRI\Cdisk_voxelmorph\X`
  - 分析、簡報程式的預設路徑用 `DATA_ROOT`：D 槽那個資料夾存在就用它，不存在（AI）就用 repo 底下的 `data\`
- AI、5060ti：repo 底下的 `data\`
- 其他專案：TM 線 `D:\MyHome\MRI\Transmorph_NewArchitecture\`（AI：`D:\chengyun\Transmorph_NewArchitecture`）；RCN、DWP 原作程式 `D:\MyHome\MRI\orig_repos\`（AI：`D:\chengyun\orig_repos\`）

## 抓老師紅字（只讀）

- 解 pptx，依 `ppt/presentation.xml` 的 sldId 順序讀投影片（`slideN.xml` 的編號不一定是頁序）
- 抓 run 的 `srgbClr` 偏紅者（R ≥ 0xB0、G 與 B ≤ 0x60）；只看打字的紅字，手寫 ink 不看
- 重建簡報後要複製到有紅字的檔之前：先比對（cmp、修改時間）、找 `~$` 鎖檔（用 `grep -F '~$'`；`grep "~\$"` 在 bash 雙引號裡會變成「行尾是 ~」）
- 你在 pptx 上改過字時：逐頁比對兩份的文字（`<a:t>`）、圖片數、形狀數、位置大小，把你的修改改進 build.js 再重建；PowerPoint 存檔會重算表格高度，那不是你改的

## 執行環境

- **OS**：Windows（原生，非 WSL）
- **虛擬環境**：`vxm_env\`（venv，不進 git）
- **PyTorch**：`2.10.0+cu130`（CUDA 13.0）
- **TensorFlow**：`2.21.0` — 只有 antspynet 去顱骨會用到；**Windows 原生 TF ≥ 2.11 不支援 GPU，去顱骨走 CPU，正常現象**
- **關鍵套件**：`antspyx==0.6.3`、`antspynet==0.3.2`、`neurite==0.2`、`nibabel==5.4.2`、`numpy==2.2.6`
- **GPU 檢查**：`python cuda_cheak.py`
- **另一個環境 venv_dwp**（`D:\MyHome\MRI\orig_repos\venv_dwp`，不進 git）：**只給 DWP 照原作重現用**（原作程式要 monai／mmengine／mmcv／wandb，原作指定的版本 numpy 2.0.1、torch 2.5.1+cu121 跟 vxm_env 不同，裝進來可能動到 VoxelMorph 那邊）；RCN 重現用 vxm_env、TransMorph 用該專案的 venv（手冊 §31.8）

```powershell
cd C:\Users\h4524\claude_cheng
.\vxm_env\Scripts\activate
```

⚠️ `requirements.txt` 裡**沒有 torch**（CUDA wheel 另外裝的，版本號帶 `+cu130`，PyPI 上找不到）。
2026-09-18 重新產生，改成 **UTF-8**，開頭註解寫了 torch 的安裝指令。重建環境：

```powershell
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## `log/` 與編碼

⚠️ **舊版本文說「exp3–exp6 的指令在 `log/exp*_script.txt`」不準確。** 實際：

```
exp3.txt              ← 只有 stdout，沒有 script log
exp4.txt   exp4_script.txt.txt   ← ⚠️ 副檔名重複，尚未改名
exp5.txt   exp5_script.txt
exp6.txt   exp6_script.txt
exp7.txt   exp7_script.txt       ← 2026-08-23 補上
exp8.txt   exp8_script.txt       ← 2026-08-23 補上
train_IXI.txt   train_oasis.log
```

- **exp3 沒有 script log**，參數仍不明。
- 有 script log 的是 **exp4–exp8**。
- 👉 之後每跑一個實驗，**指令一定要存成 `log/expN_script.txt`**。

🔴 **編碼陷阱**：`log/*.txt` **混用兩種編碼**——
`exp3–exp6` 的 stdout 是 **UTF-16LE**，但 `exp*_script.txt` 和 `mix_*` / `tiger_*` 的 stdout 是 **UTF-8**。
不要假設全部是 UTF-16，用下面這種偵測式讀法：

```python
raw = open(path, 'rb').read()
t = None
for enc in ('utf-16', 'utf-8', 'cp950'):
    try:
        cand = raw.decode(enc)
    except Exception:
        continue
    if '\ufffd' not in cand and 'epoch' in cand:   # ← 兩個條件都要
        t = cand
        break
```

⚠️ **只檢查 `'\ufffd' not in t` 不夠**（2026-09-23 踩到）：UTF-8 的檔案拿 UTF-16 去解，
**不會**產生 `\ufffd`，而是解出一整行看似合法的中日韓亂碼，舊寫法會當成成功、安靜地讀到垃圾。
一定要再檢查「解出來含有預期的字」（訓練 log 就找 `epoch`）。`ASD/plot_loss_curve.py` 已經是對的寫法。

## 已知問題／踩過的坑

| 問題 | 原因 | 解法 |
|------|------|------|
| `Sizes of tensors must match … Expected 192 but got 193` | atlas npz 與訓練資料版本不一致 | 確認 `--atlas` 跟 `datadir` 是同一版 |
| 訓練跑出來 loss 是正的、很小 | 忘了 `--image-loss ncc`，跑成 MSE | 明寫 `--image-loss ncc`（NCC loss 是負值） |
| NCC 訓練出來會折疊 / 形變過激 | λ 對 NCC 而言小了兩個數量級 | 見「超參數」節，λ 試 0.5–2 |
| `RuntimeError: size XXX not divisible` | 影像維度不能被 16 整除（U-Net 4 層下採樣） | **在 `make_atlas.py` 指定 `--target-shape`**（不是 preprocess_ixi.py，它已移除該旗標） |
| `CUDA out of memory`（OOM ＝顯存不夠）| 192×224×192 在 8GB GPU 上很緊 | `--batch-size 1`，或改用更小的 target shape。**加寬 U-Net 的實測顯存與對策見手冊 §23** |
| 沒報錯，但每步慢 10～20 倍（這台筆電 25 秒/步）| **OOM 的另一種樣子**：Windows 顯示卡驅動偷借系統記憶體硬撐，不會噴錯。⚠️ 看的是 PyTorch **預留**的量（預設寬度約實際用量 1.8 倍、加寬 2 倍約 2.4 倍），不是實際用量（手冊 §23.7）| 看第一個 epoch 的 `time:`；遠超過 1.5～2.5 秒/步就是塞不下。實際用量放得下、只是預留超過的話：訓練前 `set PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.85`（兩顆同時跑各用 0.42）。AI 上 10-02 實測：兩顆同時跑每步 10 幾秒 → 加了之後約 3 秒；10-05 mix_wide_vel 單獨跑加 0.85：每步 2.84 秒（mix_wide 沒加 3.75 秒）|
| `train_semisup.py`、`train_arch.py` 的 log 每步時間只有 0.7～0.9 秒（原版 `train.py` 單獨跑約 1.5～1.8 秒）| CUDA 是非同步的，計時在 `loss.item()` 之前，沒等 GPU 算完（10-11 發現；mix_exp8／9、mix_cascade 的 log 都偏低）| 10-11 已在計時前加 `torch.cuda.synchronize()`；之後的 log 才準。以前那三顆的實際時間要看 AI 上 .pt 的修改時間 |
| `AttributeError: module 'inspect' has no attribute 'getargspec'`（Colab，一建模型就停）| Python ≥ 3.11 拿掉了 `inspect.getargspec`，`voxelmorph-code/voxelmorph/{torch,tf}/modelio.py` 的 `store_config_args` 還在用；筆電、AI 是 3.10 所以沒事 | 12-03 改成 `inspect.getfullargspec(func)[:4]`（前四項相同）；筆電比對改前改後：三種模型的 config、三顆舊 .pt 讀進來的 config 與權重都相同 |
| `--check-only` 通過，開跑還是爆 | 它**只印出卡有多大，不會真的建模型試跑**；警告門檻 7.5 GB 是為預設寬度設的 | 加寬版要自己拿卡的容量對手冊 §23 的表 |
| 視覺化 / 推論卡住很久 | 沒加 `--gpu 0`，走 CPU 跑 3D U-Net | 一律加 `--gpu 0` |
| `test_oasis.py` 讀 `atlas['seg']` 報 KeyError | IXI atlas 沒有 seg | 改用 `test_ixi.py` |
| NCC loss 報 CUDA 錯誤 | `losses.py:28` 的 `sum_filt` 寫死 `.to("cuda")` | NCC 訓練必須有 GPU；評估用 `test_dice.py` 的 `ncc_loss()`（同算法、跟著輸入裝置，10-22）|
| TF Keras 版本衝突 | neurite 預設走 TF backend | 腳本最前面加 `os.environ['NEURITE_BACKEND'] = 'pytorch'` |
| 模型在 CPU 上跑 | 忘了搬到 GPU | `model.to(device)` 要放在 `model.eval()` 之前 |
| antspynet TF GPU warning（Windows）| TF ≥2.11 原生 Windows 無 GPU | 可忽略，去顱骨走 CPU 不影響結果 |
| `tf.function retracing` warning | 各張影像 shape 略有不同 | 可忽略 |
| `--skip-done` 想關掉 | 它預設就是 True | 加 `--no-skip-done` 或刪掉輸出資料夾重跑 |
| 灰白質界面略模糊 | NCC 是 patch-based，對高頻細節不敏感 | 縮小 NCC win（**尚未實驗過**）；或先修正 λ |

## 其他操作細節

- `models/exp1` 有 201 個 `.pt`、`exp4` 有 501 個，**不要遍歷讀取**，只讀 `epoch_curve.csv`
- `models/`、`IXI/`、`draw-img/`、`oasis/`、`meeting報告/`、`data/` 都在 `.gitignore` 裡（只收 `.py`、`.md` 等例外）
- ASD 腳本一律直接給資料路徑（例如 `--test-dir D:\MyHome\MRI\Cdisk_voxelmorph\mixed_preprocessed_v2\test`），沒有 `--dataset`
- Windows 原生環境：路徑用 `\`，給你的指令用 PowerShell（換行用反引號）
- 推論、視覺化一律加 `--gpu 0`；評估用 `ASD/test_dice.py`，CPU 可以跑但慢 8～24 倍
