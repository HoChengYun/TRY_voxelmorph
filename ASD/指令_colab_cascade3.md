# Colab：串 3 顆 cascade（`v3_freesurfer_cascade3_rcn`）

> 2026-12-03 寫。用 Colab 的運算單元（約 400 個）練串 3 顆；AI 合併版練完要借給朋友，5060ti 在跑 ANTs。
> 使用者 12-03 確認：受試者 MRI 可以放 Google Drive／Colab；資料用 v3 FreeSurfer 組、500 輪。

**這顆是什麼**：跟 `v3_freesurfer_cascade_rcn`（`指令_v3_skullstrip.md` 8-B）只差 `--n-cascades 3`。
其他照舊：架構版 `ASD/train_arch.py`、`--stage vxm --rcn`（每顆輸出 × 1/3、串接取邊界值）、mix_exp6 設定（速度場、局部 NCC、λ 1、`--int-steps 7 --int-downsize 1`）、500 輪 × 100 步。參數 **904,233** 個。

**程式**：訓練、評估都直接用 repo 裡現成的 `train_arch.py`、`test_dice.py`，**沒改**。
另外寫了 `ASD/colab_cascade3.py` 負責排順序：訓練 → val 掃描 → 挑 epoch → test。斷線後重跑同一格會從停下的地方接著做。
🔴 **訓練在 A100，val、test 換到 T4**（12-03 使用者）：val 只要約 7.6 GB 顯存，時間又多半花在 CPU，放在 A100 上很浪費。
所以在 A100 上練完程式會停下來，換成 T4 再跑同一格就會接著掃 val、跑 test。

**筆電驗證過（12-03）**：
- 小尺寸（96×112×96）試跑：建得起來、接著練正常、`load_model()` 讀回後推論正常；顯存峰值 3.11 GB × 8 ≈ **全尺寸約 25 GB**。
- 全尺寸推論（val 用的）：顯存實際 4.44 GB、預留 7.64 GB；每位受試者 CPU 那段（讀檔、Dice、Jacobian）約 1.3 秒。
- `colab_cascade3.py` 用 val、test 各 2 位實際跑完 val 掃描、挑 epoch、test（含 HD95）；沒訓練的模型 Dice 跟 `v3_freesurfer_exp6` 的 affine 起點逐位相同。
- 接著練會跳過讀不進來的 `.pt`；24 GB 的卡自動開省顯存模式；15 GB 的卡不給練。
- 練完後：大卡（假 40 GB）會停下來不掃 val；小卡（筆電 8 GB 當 T4）會掃 val、跑 test；大卡加 `--eval-here` 也會掃。

---

## 0. 先知道的事

| | |
|---|---|
| 顯卡 | 訓練：**A100（40 或 80 GB）**。L4（24 GB）也可以，程式會自動開省顯存模式（數字一樣、慢約 1.24 倍）。T4 練不動<br>val、test：**T4**（顯存實際 4.4 GB、預留 7.6 GB）|
| 訓練多久 | AI 上同設定的原版每步 2.04 秒，串 3 顆約 5.8 秒。A100 猜每步 2～3 秒 → 5 萬步約 **28～42 小時**。以第 4 格量到的為準 |
| val 多久 | 131 位 × 101 點 = 13,231 次推論。T4 估每次 3.5～4.5 秒 → 約 **13～17 小時**（分兩半，各約 7～8 小時）；test 131 位約半小時 |
| 運算單元 | 網路上 2026 年的實測：A100 40 GB 約 5.4／小時、80 GB 約 7.5、L4 約 1.7～1.9、T4 約 1.2（會變動，以 Colab 顯示的為準）→ 訓練約 150～230 個，val、test 在 T4 約 20 個 |
| 🔴 停下來的條件 | 第 4 格算出來訓練要 **超過約 330 個運算單元**，先不要開跑，跟我說 |
| 🔴 練完的時候 | A100 練完會停下來，但**執行階段不會自己關，閒著也照扣**（每小時約 5.4 個）。練完要盡快換 T4，或用第 5b 格讓它自己關 |
| Drive 空間 | 約 **12.5 GB**：資料 10.4 GB＋每輪一顆 `.pt`（3.6 MB × 501 ≈ 1.8 GB）|
| 斷線 | 每輪開頭存一顆 `.pt`，最多損失 1 輪（L4 上約 10 分鐘）。重開後重跑第 1、2、3、5、5b 格就好。🔴 只跑第 5 格會被當成閒置收走，一定要接著跑 5b；瀏覽器分頁開著、筆電不要睡著（插電時睡眠設「永不」）|

⚠️ A100 預設用 TF32 算卷積、TITAN RTX 沒有，數字不會跟 AI 逐位相同；跟換隨機起點同一個等級（rep2 重練差 0.0006），跟別顆差 0.001 左右不當真。

---

## 1. 筆電：打包、上傳

三份資料各包成一個 tar（npz 本來就壓縮過，不再壓）。放到 `D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload\`：

```powershell
New-Item -ItemType Directory -Force D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload
```

```powershell
foreach ($s in 'train','val','test') { tar -cf "D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload\v3_freesurfer_$s.tar" -C D:\MyHome\MRI\Cdisk_voxelmorph\v3_freesurfer_preprocessed $s }
```

```powershell
Copy-Item C:\Users\h4524\claude_cheng\IXI\atlas_mni152_09c_v3_seg_aparc+aseg.npz, C:\Users\h4524\claude_cheng\ASD\colab_cascade3.py D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload
```

核對人數，要是 **train 1061、val 131、test 131**：

```powershell
foreach ($s in 'train','val','test') { '{0}: {1}' -f $s, (tar -tf "D:\MyHome\MRI\Cdisk_voxelmorph\colab_upload\v3_freesurfer_$s.tar" | Where-Object { $_ -like '*.npz' }).Count }
```

上傳到 Google Drive（網頁或 Google Drive 電腦版都可以），擺成這樣：

```
我的雲端硬碟/vxm_colab/
  data/v3_freesurfer_train.tar   v3_freesurfer_val.tar   v3_freesurfer_test.tar
  atlas_mni152_09c_v3_seg_aparc+aseg.npz      ← 評估要用，這個沒進 git
  colab_cascade3.py
```

`models/`、`log/` 不用自己建，程式會建。

---

## 2. Colab：每次開 runtime 都要跑的三格

開新的筆記本 →「執行階段 → 變更執行階段類型」→ 訓練選 **A100 GPU**；練完掃 val、test 時選 **T4 GPU**。

**第 1 格：掛 Drive、看分到哪張卡**

```python
from google.colab import drive
drive.mount('/content/drive')
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

**第 2 格：抓程式、裝套件**（repo 是公開的，不用登入；torch、numpy 用 Colab 自帶的）

```python
![ -d /content/TRY_voxelmorph ] || git clone --depth 1 https://github.com/HoChengYun/TRY_voxelmorph.git /content/TRY_voxelmorph
!pip install -q neurite==0.2 pystrum
```

**第 3 格：資料解到 Colab 本機**（訓練每一步都讀檔，不能直接讀 Drive；約 2～5 分鐘）

```bash
%%bash
D=/content/data/v3_freesurfer_preprocessed
M=/content/drive/MyDrive/vxm_colab/models/v3_freesurfer_cascade3_rcn
mkdir -p $D
for s in train val test; do
  if [ $s = train ] && [ -f $M/0500.pt ]; then echo "train 已經練完，不用解"; continue; fi
  [ -d $D/$s ] || tar -xf /content/drive/MyDrive/vxm_colab/data/v3_freesurfer_$s.tar -C $D
  echo $s $(ls $D/$s | wc -l)
done
```

要印出 `train 1061`（練完之後改印「train 已經練完」）、`val 131`、`test 131`，不對就停下來跟我說。

---

## 3. 第一次（或換了卡型）：全尺寸試跑 20 步、算運算單元

只有**訓練之前**要跑；T4 上掃 val 時跳過這格。

**第 4 格**：先把 `RATE` 改成 Colab 顯示的每小時耗用（右上角「資源」面板，或「執行階段 → 查看資源」）。約 2～3 分鐘。

```python
import subprocess, re, statistics
RATE = 5.4      # ← 改成「資源」面板上的每小時運算單元
mib = float(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], text=True).split()[0])
GC = ' --grad-checkpoint' if mib < 30 * 1024 else ''      # L4（24 GB）自動用省顯存模式，跟第 5 格的程式一樣
cmd = ('cd /content/TRY_voxelmorph && PYTHONPATH=voxelmorph-code python ASD/train_arch.py '
       '/content/data/v3_freesurfer_preprocessed/train --atlas IXI/atlas_mni152_09c_v3.npz --model-dir /content/smoke '
       '--epochs 500 --gpu 0 --image-loss ncc --lambda 1.0 --int-steps 7 --int-downsize 1 '
       '--arch cascade --n-cascades 3 --stage vxm --rcn --max-steps 20' + GC)
out = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
times = [float(x) for x in re.findall(r'time: ([\d.]+) sec', out)][4:]
if len(times) < 10:
    print(out[-3000:])                                    # 出錯了：把這段貼給我
else:
    print('\n'.join(l for l in out.splitlines() if '架構' in l or '顯存' in l))
    sec = statistics.mean(times)
    h = sec * 50000 / 3600
    print('%s每步 %.2f 秒 → 5 萬步約 %.0f 小時、約 %.0f 個運算單元（%.1f／小時）'
          % ('省顯存模式；' if GC else '', sec, h, h * RATE, RATE))
```

確認：
- `架構` 那一行有「**串 3 顆 VoxelMorph**」「**每顆輸出乘 1/3**」、「**904233** 個參數」、「**1061** 位訓練資料」、影像 **192x224x192**。
- 顯存峰值的「實際用到」小於卡的容量（A100 40 GB 預期約 25 GB）。
- 🔴 運算單元超過約 **330** 個就先停，跟我說。
- 印出一大段英文錯誤訊息：整段貼給我。
- 錯誤最後一行是 `module 'inspect' has no attribute 'getargspec'`：這個執行階段裡 clone 的是 12-03 修好之前的程式（Colab 的 Python ≥ 3.11 拿掉了這個函式，repo 已改用 `getfullargspec`）。跑 `!git -C /content/TRY_voxelmorph pull` 再重跑第 4 格；新開的執行階段 clone 下來就是新的，不會碰到。

---

## 4. 開跑（斷線後也是跑這一格）

**第 5 格**：在背景跑 `colab_cascade3.py`，這格會馬上結束；之後關掉這格、重整頁面都不影響。🔴 跑完**一定要接著跑第 5b 格**，不然筆記本會被當成閒置收走。

```python
import os, subprocess
ARGS = []      # 不換 T4、要在 A100 上練完直接掃 val 的話，改成 ['--eval-here']
PID = '/content/pipeline.pid'
def running():
    try:
        return open('/proc/%s/stat' % open(PID).read().strip()).read().split()[2] != 'Z'
    except FileNotFoundError:
        return False
if running():
    print('已經在跑了，不要重複開。接著跑第 5b 格。')
else:
    subprocess.run(['cp', '/content/drive/MyDrive/vxm_colab/colab_cascade3.py', '/content/'], check=True)
    p = subprocess.Popen(['python', '/content/colab_cascade3.py'] + ARGS, cwd='/content', start_new_session=True,
                         stdout=open('/content/pipeline_stdout.txt', 'a'), stderr=subprocess.STDOUT)
    open(PID, 'w').write(str(p.pid))
    print('開始了（PID %d）。接著跑第 5b 格。' % p.pid)
```

它會依序做（做完的會跳過）：
1. **訓練**（A100）：Drive 上沒有 `.pt` 就從頭開始，有就從最新那顆接著練。指令每次都記在 `log/v3_freesurfer_cascade3_rcn_script.txt`（含卡型）。
   練完就停，`_pipeline.txt` 最後一行會寫「訓練完成，val、test 留給 T4」。
2. **換 T4**：「執行階段 → 中斷連線並刪除執行階段」→「變更執行階段類型」選 **T4 GPU** → 跑第 1、2、3、5、5b 格（第 4 格跳過）。
3. **val 掃描**（T4）：每 5 輪一點、共 101 點（同 `v3_freesurfer_exp6`、合併版），分兩半各存一個 CSV，最後合成 `dice_curve_val.csv`。val 的起點不用跑，直接用 `v3_freesurfer_exp6` 那份。
4. **test**（T4）：val Dice 最高的那一輪跑一次 test 131 位，含 HD95、SDlogJ（`--surface`）。

**第 5b 格（每次跑完第 5 格都要接著跑）：守著＋顯示進度＋跑完自動關**

🔴 **一定要跑**：第 5 格把程式丟到背景、自己馬上就結束了。Colab FAQ 寫明 idle timeout 只在程式執行結束之後才算，所以只跑第 5 格的話，筆記本會被當成「沒東西在跑」，你一段時間沒動它，執行階段就會被收走，背景的訓練跟著沒了（12-04 碰到過）。這格會一直執行到程式停下來，期間不算閒置。

```python
import time, subprocess
from IPython.display import clear_output
from google.colab import drive, runtime
PID = '/content/pipeline.pid'
L = '/content/drive/MyDrive/vxm_colab/log/v3_freesurfer_cascade3_rcn'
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
        print(time.strftime('%m-%d %H:%M'), '還在跑（停掉這格不影響訓練，但之後會被當成閒置）')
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
L = '/content/drive/MyDrive/vxm_colab/log/v3_freesurfer_cascade3_rcn'
!tail -n 5 {L}_pipeline.txt
!tail -n 2 {L}.txt
!tail -n 3 {L}_eval.txt 2>/dev/null
!nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
```

- 正常的樣子（`v3_freesurfer_exp6` 的 log）：第 1 輪影像項約 −0.09，第 50 輪約 −0.22，之後慢慢爬。串 3 顆應該差不多或更低（更負）。
- `time:` 跟第 4 格量到的差很多（例如慢兩倍以上），停下來跟我說。
- 要停掉：「執行階段 → 中斷連線並刪除執行階段」。之後重跑第 1、2、3、5、5b 格會從最後一顆接著練。

**斷線、runtime 被收走了**：重開筆記本，跑第 1、2、3、5、5b 格（第 4 格只有換卡型時要再跑）。
- 接著練時 Adam 的狀態會重設，跟專案以前每次 `--resume` 一樣。
- 最新那顆 `.pt` 存到一半斷掉的話，程式會自己退一顆。
- 沒有背景執行（Colab Pro+ 才有）的話，瀏覽器分頁要開著、電腦不要睡著。一次最長約 24 小時：訓練在 L4 上約 82 小時，要接 3～4 次；T4 上的 val 約 13～17 小時，一次應該跑得完。
- val 掃到一半斷線：已經存好的那一半不會重做，只重做沒做完的那一半。
- 🔴 **不要同時在兩個分頁或兩個 runtime 開第 5 格**，兩邊會寫同一個資料夾。

---

## 5. 全部做完

`_pipeline.txt` 最後一行是「全部做完」時（在 T4 上）：
1. 🔴 **「執行階段 → 中斷連線並刪除執行階段」**，不然閒著也一直扣運算單元。
2. 從 Drive 下載這些回筆電：

```
vxm_colab/models/v3_freesurfer_cascade3_rcn/NNNN.pt              最佳 epoch 的權重 → models\v3_freesurfer_cascade3_rcn\
vxm_colab/models/v3_freesurfer_cascade3_rcn/dice_curve_val.csv   挑 epoch 的依據（另有 _A、_B 兩半）
vxm_colab/models/v3_freesurfer_cascade3_rcn/dice_NNNN.csv        test 結果
vxm_colab/models/v3_freesurfer_cascade3_rcn/surface_NNNN.csv     HD95、SDlogJ
vxm_colab/log/v3_freesurfer_cascade3_rcn*.txt                    訓練 log、指令紀錄、評估 log、進度 → log\
```

- Drive 上其他的 `.pt` 先不要刪，之後可能要拆三級看。
- 帶回來之後，我在筆電這邊跟 `v3_freesurfer_exp6`（0.8128）、合併版比；串 2 顆的 `v3_freesurfer_cascade_rcn` 練好之後再比顆數。
- 運算單元有剩的話，串 2 顆那顆也可以照這份在 Colab 練（約這顆的 2/3）：要改 `colab_cascade3.py` 的實驗名和 `--n-cascades`，先跟我說。
