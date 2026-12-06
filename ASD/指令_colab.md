# Colab：訓練＋評估（v3 FreeSurfer 組；現在跑 8-B `v3_freesurfer_cascade_rcn`）

> 2026-12-03 寫，原本給串 3 顆 `v3_freesurfer_cascade3_rcn`（舊檔名 `指令_colab_cascade3.md`、`colab_cascade3.py`）。
> 🔴 **12-04 使用者：串 3 顆先延期，改練 8-A `v3_freesurfer_pyramid`（比較重要），不要用省顯存的跑法。**
> 程式改成可以選實驗（`ASD/colab_train.py --exp 名字`），這份操作單在第 1 格改 `EXP` 就能換。
> 🔴 **12-06 使用者：8-A pyramid 練完（val 帶回筆電掃），8-B `v3_freesurfer_cascade_rcn` 也上 Colab 練。不省顯存，改成限制 PyTorch 最多預留 90% 顯存**（`PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.9`，程式自己設，只在訓練時；同 AI 上 mix_cascade 的做法，手冊 §23.7）。
> 使用者 12-03 確認：受試者 MRI 可以放 Google Drive／Colab；資料用 v3 FreeSurfer 組、500 輪。

**程式**：訓練、評估都直接用 repo 裡現成的 `ASD/train_arch.py`、`ASD/test_dice.py`，**沒改**。
`ASD/colab_train.py` 只負責排順序：訓練 → val 掃描 → 挑 epoch → test。斷線後重跑同一格會從停下的地方接著做。
程式直接從 git clone 下來的 repo 跑（以前要另外把 `colab_cascade3.py` 放上 Drive，現在不用；Drive 上那份可以刪）。
🔴 **訓練在 ≥ 20 GB 的卡（L4、A100），val、test 換到 T4**（12-03 使用者）：val 只要約 7.6 GB 顯存，時間又多半花在 CPU，放在大卡上很浪費。
所以在大卡上練完程式會停下來，換成 T4 再跑同一組儲存格就會接著掃 val、跑 test。

## 實驗

| `EXP`（第 1 格）| 是什麼 | 參數 | 顯存（全尺寸訓練）| 狀態 |
|---|---|---|---|---|
| **`v3_freesurfer_pyramid`** | `指令_v3_skullstrip.md` 8-A：`--arch pyramid`，**不開 `--dwp`**（跟合併版裡的 pyramid 同一個元件）| 408,127 | 實際約 9.7 GB、預留約 16.7 GB（`指令_mix_pyramid.md`）→ L4（22.5 GB）**不用省顯存** | ✅ 12-04～12-05 在 L4 練完（每步約 3.25 秒）；val 12-06 在筆電掃 |
| **`v3_freesurfer_cascade_rcn`** | `指令_v3_skullstrip.md` 8-B：串 2 顆（`--arch cascade --n-cascades 2 --stage vxm --rcn`）| 602,822 | 實際約 16.9 GB、不限制時預留約 23.5 GB（手冊 §25.2，AI 上量的）→ L4（22.5 GB）**不省顯存、限制預留 90%（約 20.2 GB）** | ▶ 12-06 要開跑 |
| `v3_freesurfer_cascade3_rcn` | 串 3 顆：跟 8-B `v3_freesurfer_cascade_rcn` 只差 `--n-cascades 3`（`--stage vxm --rcn`）| 904,233 | 約 25 GB → L4 自動省顯存（實測實際 8.96 GB、預留 17.46 GB，每步 5.9 秒）| ⏸ 12-03 12:33 在 L4 開跑，12-04 延期；Drive 上的 `.pt` 留著，之後第 1 格改回這個名字就從最新那顆接著練 |

三顆的共同設定 = mix_exp6（速度場、局部 NCC、λ 1、`--int-steps 7 --int-downsize 1`）、500 輪 × 100 步，跟 `v3_freesurfer_exp6`、合併版 `v3_freesurfer_cascade_pyramid_rcn` 相同。
pyramid 的指令跟 8-A（`run_train.py --arch pyramid` 交給 `train_arch.py` 的參數）逐項相同（12-04 筆電核對）；cascade_rcn 的指令跟 8-B（`--arch cascade --n-cascades 2 --stage vxm --rcn`）逐項相同（12-06 筆電核對）。

**筆電驗證過**：
- 12-03（串 3 顆）：小尺寸試跑、接著練、`load_model()` 讀回推論都正常；全尺寸推論顯存實際 4.44 GB、預留 7.64 GB，每位 CPU 那段約 1.3 秒；val、test 各 2 位跑完整個流程，沒訓練的模型 Dice 跟 `v3_freesurfer_exp6` 的 affine 起點逐位相同。
- 12-04（改成可選實驗後，`v3_freesurfer_pyramid`）：見最後「12-04 筆電測試」。
- 12-06（加 `v3_freesurfer_cascade_rcn`）：印出的訓練指令跟 8-B 相同；`PYTORCH_CUDA_ALLOC_CONF` 只傳給這顆的訓練與試跑，pyramid、串 3 顆、val、test 都不帶。🔴 **Colab 上的 PyTorch 認不認得 `per_process_memory_fraction` 沒查過**（手冊：2.10 認得、2.5.1 不認得、設了會報錯），第 4 格試跑就會知道。

---

## 0. 先知道的事（以 `v3_freesurfer_pyramid` 為準；cascade_rcn 的數字見表下）

| | |
|---|---|
| 顯卡 | 訓練：**L4（24 GB）** 或 A100，**不省顯存**。T4（15 GB）程式不給練<br>val、test：**T4** |
| 訓練多久 | AI（TITAN RTX）上估每步約 2.2 秒；L4 上串 3 顆的實測換算下來跟 TITAN RTX 差不多快（約 0.8～1 倍時間）→ 猜每步 **1.8～2.5 秒**、5 萬步約 **25～35 小時**。以第 4 格量到的為準 |
| val 多久 | 131 位 × 101 點 = 13,231 次推論，T4 上估約 **9～13 小時**（分兩半）；test 131 位約半小時 |
| 運算單元 | 使用者的 L4 顯示約 **2.7／小時** → 訓練約 **70～95 個**；val、test 在 T4（約 1.2／小時）約 15 個 |
| 🔴 停下來的條件 | 第 4 格算出來訓練要 **超過約 150 個運算單元**（比預估多一半以上，可能哪裡不對），先不要開跑，跟我說 |
| 🔴 練完的時候 | 大卡練完會停下來；第 5b 格預設會把執行階段關掉。沒關的話**閒著也照扣**，要手動「中斷連線並刪除執行階段」 |
| Drive 空間 | 資料 10.4 GB（12-03 已上傳）＋每輪一顆 `.pt`（約 1.6 MB × 501 ≈ 0.8 GB）＋串 3 顆已經存的 `.pt` |
| 斷線 | 每輪開頭存一顆 `.pt`，最多損失 1 輪（約 4 分鐘）。重開後重跑第 1、2、3、5、5b 格就好。🔴 只跑第 5 格會被當成閒置收走，一定要接著跑 5b；瀏覽器分頁開著、筆電不要睡著（插電時睡眠設「永不」）|

**`v3_freesurfer_cascade_rcn` 不一樣的地方**（粗估，以第 4 格量到的為準）：
- 訓練多久：AI 上 `mix_cascade_rcn` 每步 3.57 秒；pyramid 在 L4 實測比 AI 的估計慢約 1.5 倍 → 猜 L4 每步 **4.5～5.5 秒**、5 萬步約 **60～75 小時**，要接 2～3 次（一次最長約 24 小時）。
- 運算單元：L4 約 2.7／小時 → 約 **160～200 個**。🔴 第 4 格算出來 **超過約 250 個**就先不要開跑，跟我說。
- val：可以照 pyramid 的做法把 `.pt` 全部帶回筆電掃（筆電 8 GB 放得下推論；pyramid 掃 101 點約 7.5 小時），就不用換 T4。

⚠️ A100、L4 預設用 TF32 算卷積，TITAN RTX 沒有，數字不會跟 AI 逐位相同；跟換隨機起點同一個等級（rep2 重練差 0.0006），跟別顆差 0.001 左右不當真。

🔴 **串 3 顆如果還在 Colab 上跑**：先在那個筆記本「執行階段 → 中斷連線並刪除執行階段」，再照下面開 pyramid。不要兩顆同時跑（運算單元扣兩份）。

---

## 1. 筆電：打包、上傳（12-03 已經做過，不用再做）

資料已經在 `我的雲端硬碟/vxm_colab/` 了。以後要重傳才照這段做：三份資料各包成一個 tar（npz 本來就壓縮過，不再壓），放到 `D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload\`：

```powershell
New-Item -ItemType Directory -Force D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload
```

```powershell
foreach ($s in 'train','val','test') { tar -cf "D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload\v3_freesurfer_$s.tar" -C D:\MyHome\MRI\Cdisk_voxelmorph\v3_freesurfer_preprocessed $s }
```

```powershell
Copy-Item C:\Users\h4524\claude_cheng\IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload
```

核對人數，要是 **train 1061、val 131、test 131**：

```powershell
foreach ($s in 'train','val','test') { '{0}: {1}' -f $s, (tar -tf "D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload\v3_freesurfer_$s.tar" | Where-Object { $_ -like '*.npz' }).Count }
```

Drive 上擺成這樣：

```
我的雲端硬碟/vxm_colab/
  data/v3_freesurfer_train.tar   v3_freesurfer_val.tar   v3_freesurfer_test.tar
  atlas_mni152_09c_v3_seg_aparc+aseg.npz      ← 評估要用，這個沒進 git
```

`models/`、`log/` 不用自己建，程式會建（每顆實驗各自一個資料夾 `models/<EXP>/`、log 檔名開頭是 `<EXP>`）。

---

## 2. Colab：每次開 runtime 都要跑的三格

開新的筆記本（或沿用之前那本，執行階段要先刪掉重開）→「執行階段 → 變更執行階段類型」→ 訓練選 **L4 GPU**（有 A100 也可以）；練完掃 val、test 時選 **T4 GPU**。

**第 1 格：選實驗、掛 Drive、看分到哪張卡**

```python
EXP = 'v3_freesurfer_cascade_rcn'   # ← 要跑哪一顆（見上面「實驗」的表）
import os; os.environ['EXP'] = EXP  # 第 3 格（bash）會用到
from google.colab import drive
drive.mount('/content/drive')
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

**第 2 格：抓程式、裝套件**（repo 是公開的，不用登入；torch、numpy 用 Colab 自帶的；已經 clone 過的話更新到最新）

```python
![ -d /content/TRY_voxelmorph ] || git clone --depth 1 https://github.com/HoChengYun/TRY_voxelmorph.git /content/TRY_voxelmorph
!git -C /content/TRY_voxelmorph pull -q && git -C /content/TRY_voxelmorph log -1 --format='%h %s'
!pip install -q neurite==0.2 pystrum
```

**第 3 格：資料解到 Colab 本機**（訓練每一步都讀檔，不能直接讀 Drive；約 2～5 分鐘）

```bash
%%bash
D=/content/data/v3_freesurfer_preprocessed
M=/content/drive/MyDrive/vxm_colab/models/$EXP
mkdir -p $D
for s in train val test; do
  if [ $s = train ] && [ -f $M/0500.pt ]; then echo "train 已經練完，不用解"; continue; fi
  [ -d $D/$s ] || tar -xf /content/drive/MyDrive/vxm_colab/data/v3_freesurfer_$s.tar -C $D
  echo $s $(ls $D/$s | wc -l)
done
```

要印出 `train 1061`（練完之後改印「train 已經練完」）、`val 131`、`test 131`，不對就停下來跟我說。

---

## 3. 第一次（或換了卡型、換了實驗）：全尺寸試跑 20 步、算運算單元

只有**訓練之前**要跑；T4 上掃 val 時跳過這格。

**第 4 格**：先把 `RATE` 改成 Colab 顯示的每小時耗用（右上角「資源」面板，或「執行階段 → 查看資源」）。約 2～3 分鐘。指令跟第 5 格正式訓練的一樣，只多 `--max-steps 20`、模型存到本機暫存（跑完刪掉）。

```python
RATE = 2.7      # ← 改成「資源」面板上的每小時運算單元
!python /content/TRY_voxelmorph/ASD/colab_train.py --exp $EXP --smoke --rate $RATE
```

確認（`v3_freesurfer_pyramid`）：
- 第一行寫「**一般模式（不省顯存）**」。
- `架構` 那一行是「**由粗到細（兩張影像各自抽特徵、每一層都出形變）**」、「**408127** 個參數」、「**1061** 位訓練資料」、影像 **192x224x192**；**沒有**「照 DWP 原作」、沒有「省顯存模式」、沒有「串」。
- 顯存峰值的「實際用到」約 9.7 GB，小於卡的容量。
- 🔴 運算單元超過約 **150** 個就先停，跟我說。
- 印出一大段英文錯誤訊息：整段貼給我。

確認（`v3_freesurfer_cascade_rcn`）：
- 第一行寫「**一般模式（不省顯存）；PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.9**」。
- `架構` 那一行是「**串 2 顆 VoxelMorph（RCN）；照 RCN 原作：每顆輸出乘 1/2、串接的 warp 取邊界值，共 602822 個參數**」、「**1061** 位訓練資料」、影像 **192x224x192**；**沒有**「省顯存模式」。
- 顯存峰值：「實際用到」約 16.9 GB、「PyTorch 預留」**不超過約 20.2 GB**。
- 🔴 印出一大段英文錯誤訊息：整段貼給我，**不要自己改設定**。常見兩種：`out of memory`（放不下）、跟 `PYTORCH_CUDA_ALLOC_CONF` 或 `per_process_memory_fraction` 有關的錯（Colab 的 PyTorch 不認得這個設定）。
- 🔴 運算單元超過約 **250** 個就先停，跟我說。

---

## 4. 開跑（斷線後也是跑這一格）

**第 5 格**：在背景跑 `colab_train.py`，這格會馬上結束。🔴 跑完**一定要接著跑第 5b 格**，不然筆記本會被當成閒置收走。

```python
import os, subprocess
ARGS = []      # 不換 T4、要在大卡上練完直接掃 val 的話，改成 ['--eval-here']
PID = '/content/pipeline.pid'
def running():
    try:
        return open('/proc/%s/stat' % open(PID).read().strip()).read().split()[2] != 'Z'
    except FileNotFoundError:
        return False
if running():
    print('已經在跑了，不要重複開。接著跑第 5b 格。')
else:
    p = subprocess.Popen(['python', '/content/TRY_voxelmorph/ASD/colab_train.py', '--exp', EXP] + ARGS,
                         cwd='/content', start_new_session=True,
                         stdout=open('/content/pipeline_stdout.txt', 'a'), stderr=subprocess.STDOUT)
    open(PID, 'w').write(str(p.pid))
    print('開始了：%s（PID %d）。接著跑第 5b 格。' % (EXP, p.pid))
```

它會依序做（做完的會跳過）：
1. **訓練**（L4／A100）：Drive 上 `models/<EXP>/` 沒有 `.pt` 就從頭開始，有就從最新那顆接著練。指令每次都記在 `log/<EXP>_script.txt`（含卡型、有沒有省顯存）。
   練完就停，`log/<EXP>_pipeline.txt` 最後一行會寫「訓練完成，val、test 留給 T4」。
2. **換 T4**：「執行階段 → 中斷連線並刪除執行階段」→「變更執行階段類型」選 **T4 GPU** → 跑第 1、2、3、5、5b 格（第 4 格跳過；第 1 格的 `EXP` 不要改）。
3. **val 掃描**（T4）：每 5 輪一點、共 101 點（同 `v3_freesurfer_exp6`、合併版），分兩半各存一個 CSV，最後合成 `dice_curve_val.csv`。val 的起點不用跑，直接用 `v3_freesurfer_exp6` 那份。
4. **test**（T4）：val Dice 最高的那一輪跑一次 test 131 位，含 HD95、SDlogJ（`--surface`）。

**第 5b 格（每次跑完第 5 格都要接著跑）：守著＋顯示進度＋跑完自動關**

🔴 **一定要跑**：第 5 格把程式丟到背景、自己馬上就結束了。Colab FAQ 寫明 idle timeout 只在程式執行結束之後才算，所以只跑第 5 格的話，筆記本會被當成「沒東西在跑」，你一段時間沒動它，執行階段就會被收走，背景的訓練跟著沒了（12-04 碰到過）。這格會一直執行到程式停下來，期間不算閒置。

```python
import time, subprocess
from IPython.display import clear_output
from google.colab import drive, runtime
PID = '/content/pipeline.pid'
L = '/content/drive/MyDrive/vxm_colab/log/' + EXP
AUTO_OFF = True     # 程式停下來（練完或出錯）就關掉執行階段，不再扣單元；不想關改成 False
def running():
    try:
        return open('/proc/%s/stat' % open(PID).read().strip()).read().split()[2] != 'Z'
    except FileNotFoundError:
        return False
def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
if not running():
    print('第 5 格沒有在跑，先跑第 5 格。')
else:
    while running():
        clear_output(wait=True)
        print(time.strftime('%m-%d %H:%M'), EXP, '還在跑（停掉這格不影響訓練，但之後會被當成閒置）')
        print(sh('tail', '-n', '2', L + '_pipeline.txt'))
        print(sh('tail', '-n', '1', L + '.txt'))
        print(sh('nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw', '--format=csv,noheader'))
        for _ in range(10):               # 每分鐘看一次還在不在，每 10 分鐘更新一次畫面
            if not running():
                break
            time.sleep(60)
    print('程式停了：', sh('tail', '-n', '1', L + '_pipeline.txt'))
    if AUTO_OFF:
        drive.flush_and_unmount()       # 先把還沒寫進 Drive 的東西寫完
        runtime.unassign()              # 關掉這個執行階段
```

- 每 10 分鐘更新一次：`_pipeline.txt` 最後 2 行、訓練 log 最後 1 行（第幾輪第幾步、每步秒數、loss）、GPU 使用率／顯存／功耗。有這格就不用跑第 6 格。
- 按停止只停掉這格，訓練照跑；但停掉之後筆記本又會被當成閒置，記得再跑一次。
- **瀏覽器分頁要開著、筆電不要睡著**（插電時 Windows 睡眠設「永不」）。有背景執行（Colab Pro+ 才有）才可以關分頁。
- 一次最長約 24 小時的上限還在；被收走就照下面「斷線」那段重開。
- ⚠️ `runtime.unassign()`（自動關掉）**沒在 Colab 上驗證過**；程式停下來那次看一下執行階段有沒有真的關掉，沒關就手動「中斷連線並刪除執行階段」。不想自動關（例如想接著在同一張卡上做別的），把 `AUTO_OFF` 改成 `False`。
- 關掉之後，下次重開照第 2 步換 T4；如果是中途出錯停的，先看 `_pipeline.txt` 最後幾行。

**第 6 格：看進度**（5b 跑著時這格會排隊；5b 已經會顯示進度，平常不用跑）

```python
L = '/content/drive/MyDrive/vxm_colab/log/' + EXP
!tail -n 5 {L}_pipeline.txt
!tail -n 2 {L}.txt
!tail -n 3 {L}_eval.txt 2>/dev/null
!nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
```

- 正常的樣子（`v3_freesurfer_exp6` 的 log）：第 1 輪影像項約 −0.09，第 50 輪約 −0.22，之後慢慢爬。
- `v3_freesurfer_pyramid` 的 log 行尾**不會**有 `ms:`（有的話是開到 `--dwp` 了，停下來跟我說）。
- `time:` 跟第 4 格量到的差很多（例如慢兩倍以上），停下來跟我說。
- 要停掉：「執行階段 → 中斷連線並刪除執行階段」。之後重跑第 1、2、3、5、5b 格會從最後一顆接著練。

**斷線、runtime 被收走了**：重開筆記本，跑第 1、2、3、5、5b 格（第 4 格只有換卡型時要再跑）。
- 接著練時 Adam 的狀態會重設，跟專案以前每次 `--resume` 一樣。
- 最新那顆 `.pt` 存到一半斷掉的話，程式會自己退一顆。
- 沒有背景執行（Colab Pro+ 才有）的話，瀏覽器分頁要開著、電腦不要睡著。一次最長約 24 小時：pyramid 在 L4 上約 25～35 小時，要接 1～2 次；T4 上的 val 約 9～13 小時，一次應該跑得完。
- val 掃到一半斷線：已經存好的那一半不會重做，只重做沒做完的那一半。
- 🔴 **不要同時在兩個分頁或兩個 runtime 開同一顆**，兩邊會寫同一個資料夾。

---

## 5. 全部做完

`_pipeline.txt` 最後一行是「全部做完」時（在 T4 上）：
1. 🔴 確認執行階段關掉了（5b 預設會關；沒關就「執行階段 → 中斷連線並刪除執行階段」），不然閒著也一直扣運算單元。
2. 從 Drive 下載這些回筆電（`<EXP>` 換成實驗名，例如 `v3_freesurfer_pyramid`）：

```
vxm_colab/models/<EXP>/NNNN.pt              最佳 epoch 的權重 → models\<EXP>\
vxm_colab/models/<EXP>/dice_curve_val.csv   挑 epoch 的依據（另有 _A、_B 兩半）
vxm_colab/models/<EXP>/dice_NNNN.csv        test 結果
vxm_colab/models/<EXP>/surface_NNNN.csv     HD95、SDlogJ
vxm_colab/log/<EXP>*.txt                    訓練 log、指令紀錄、評估 log、進度 → log\
```

- Drive 上其他的 `.pt` 先不要刪，之後可能要拆各層看。
- `v3_freesurfer_pyramid` 帶回來之後，我在筆電這邊跟 `v3_freesurfer_exp6`（0.8128）、合併版 `v3_freesurfer_cascade_pyramid_rcn`（0.8237）比（2 × 2 的「只有 pyramid」那格）。
- `v3_freesurfer_cascade_rcn` 帶回來之後一樣跟 `v3_freesurfer_exp6`、合併版比（2 × 2 的「只有 cascade」那格）。
- 運算單元有剩的話：串 3 顆接著練（`EXPS` 已經有），先跟我說。

---

## 12-04 筆電測試（`colab_train.py`，`ASD` 底下沒有其他程式改動）

迷你版：v3 FreeSurfer 組 train、val、test 各 2 位，10 輪 × 1 步，全尺寸 192×224×192，卡的大小用假的（`gpu_info` 換掉），路徑換成筆電的。全部通過：
- **指令**：pyramid 在 22.5 GB、40 GB 都是「共同參數＋`--arch pyramid`」，沒有 `--grad-checkpoint`、`--dwp`、`--rcn`；跟 8-A 經 `run_train.py` 交給 `train_arch.py` 的參數逐項相同。串 3 顆照舊（22.5 GB 省顯存、40 GB 不省）。15 GB 的卡不給練。
- **訓練**（假 24 GB）：存了 0000～0010.pt；log 的架構行「由粗到細……408127 個參數」、沒有省顯存、行尾沒有 `ms:`；練完停下來、不掃 val。
- **接著練**：刪掉 0009、0010，再放一顆壞掉的 0009.pt → 跳過壞的、從第 8 輪接著練，`_script.txt` 有記；0010.pt 補回來。
- **val、test**（假 15 GB）：分兩半掃第 0、5、10 輪 → `dice_curve_val.csv`，挑第 0 輪跑 test → `dice_0000.csv`、`surface_0000.csv`。第 0 輪（沒訓練）val Dice 0.676048 ＝ `v3_freesurfer_exp6` 那兩位的 affine 起點平均（0.697559、0.654536）。第 10 輪的 Dice 也剛好一樣：量過位移，各軸最大只有 0.26／0.46／0.44 voxel，標籤用最近鄰搬、不到半格就不會變（影像有動，ncc_loss −0.0779 → −0.0831）；第 5 輪各軸超過 0.5，Dice 就變了。
- **重跑**：做完的都跳過（沒有再呼叫 `test_dice.py`）；大卡加 `--eval-here` 會進到 val 那步。
- **試跑模式**（`--smoke`，用 `--crop` 縮小）：印出「一般模式（不省顯存）」、架構行、顯存峰值、每步秒數與運算單元估計，試跑的模型刪掉。
- 筆電 8 GB 放不下全尺寸 pyramid 訓練（要約 9.7 GB）：測試時沒設顯存上限，讓驅動借系統記憶體，每步約 62 秒，只是測流程。
- 測試時修了一處：試跑模式讀子程式輸出改明寫 UTF-8（筆電預設 cp950 讀不了中文；Colab 本來就是 UTF-8）。
