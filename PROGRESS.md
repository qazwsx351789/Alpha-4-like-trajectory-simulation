# PROGRESS / HANDOFF：AlphaFold 式 Pairformer 預測開放量子系統動力學（HEOM 代理模型）

更新日期：2026-12-10（以 2026-12-09 的 HANDOFF.md 為底稿，改成對應這個 repo 的路徑）
給接手的 Claude：先讀這份，再讀 `heom_surrogate/ml/RESULTS.md`（每輪完整數字）和 `heom_surrogate/README.md`（資料格式）。
標「請確認」的地方是之前無法確定、需要問 Liang 的。

## 0. 接手時第一步
1. 用繁體中文和 Liang 溝通。
2. 先問 Liang 兩件事：(a) CRC 上 N=5 有驅動穩態（`data_crc_ss5`）與 N=7 試跑（`data_crc_N7`）的狀態；(b) 跑 N=7–10 要用哪一套 HEOM 程式、輸出格式。
3. 向 Liang 拿資料檔（不在 git 裡，見第 5 節），放到 `heom_surrogate/data_big2/` 之類的位置再訓練。
4. 注意：`ml/train.py` 的 `--data`、`--out` 預設值是舊環境的 `/mnt/project-files/...`，在新環境要明確指定，例如
   `python heom_surrogate/ml/train.py pairformer --data heom_surrogate/data_big2 --out heom_surrogate/ml/runs --train-N 2,3,4 --test-N 5,6 --steady-weight 1.0`（steady-weight 的實際值見 RESULTS.md 第四輪）。

## 1. 背景與目標

- **起點**：Liang 想借用 AlphaFold（AF2 Evoformer／AF3 Pairformer、triangle update）的成對表示架構，來預測量子系統的時間演化。
- **核心想法**：直接從哈密頓量推動力學或穩態太難，所以先用 HEOM 算出很多組參數下的軌跡與穩態，再訓練機器學習模型學「參數 → ρ(t)／穩態期望值」的關係。之後只要改參數，模型就能直接給出任意時間的狀態或穩態。
- **最終目的**：算 HEOM 算不動的大小（更大的 N），也就是跨尺寸外推（希望推到 N > 10）。
- **語言**：Liang 用繁體中文，回覆一律用繁體中文。

## 2. 目前進度

### 已完成
1. **AlphaFold 架構說明**（主對話，2026-11-27）：AF2／AF3 細節及和量子問題的對應。
2. **文獻調查**（2026-11-27）：約 30 篇，結論見第 3 節。產出是一份 Claude 文件／artifact：
   - 主對話附的連結：https://claude.ai/code/artifact/95ff1e2e-704a-4f7e-95c2-902d119f5818
   - 記憶裡記的連結：https://claude.ai/artifact/KXHjDZDGrjpdWQ4Fudr9od
   - 兩個連結是否為同一份文件：請確認。換帳號後這些連結可能打不開，請先匯出。
3. **HEOM 資料產生器**（heom_datagen.py，QuTiP 5.3）：在 N=2、3 驗證過（λ→0 與 Lindblad 差 < 3e-6、跡、Hermitian、正定、partial trace 一致）。
4. **小資料集**（data/，雲端）：N=2 1500、N=3 300、N=4 100 條。
5. **第一輪訓練**（N=2、3 訓練 → 測 N=4）：可以跨尺寸，但 Pairformer 沒贏基準（資料中 site 間關聯太弱）。
6. **第二輪**（data_strong/，強集體區域）：Pairformer 在 cavity–emitter 關聯上贏基準約 30%。交互作用表象、初態精確兩個改動沒幫助，不採用。學習曲線顯示瓶頸是資料量。
7. **CRC 大量產生資料**：Liang 在 Notre Dame CRC 跑了 N=3 4000、N=4 1000、N=5 共 58、N=6 共 39 條，以及有驅動穩態 N=3 1500、N=4 300 條。
8. **第三輪**（data_big/）：Pairformer 每一項都贏基準；N=2–4 訓練 → N=5（58 條）2-site TD 0.058，和 N=4 驗證 0.057 一樣。
9. **穩態輸出頭**：多學一個 t→∞ 時間標記。
10. **第四輪**（data_big2/）：N=6 外推 2-site TD 0.052（沒有變差）；有驅動穩態 0.071 → 0.053，和「HEOM 跑到 t=100」一樣準。建議使用的模型：`heom_surrogate/ml/runs/pairformer_ss2_train234.pt`（已在 repo 裡）。
11. **觀念釐清**（主對話，2026-11-30）：說明這個方法新在哪、穩態為什麼不是「只有模型做得到」、Pairformer 和 triangle update 的作用（見第 3 節）。

### 做到一半（結果未知）
2026-11-30 給了 Liang 兩組 CRC 指令。之後專案裡沒有收到任何結果檔，對話也停在 2026-12-01 Liang 問「怎麼查看完成多少」：
- **N=5 有驅動穩態**：`qsub -t 1-50 -N ss_N5`，每 task 2 條，共 100 條，`SEED0=7000`、`STEADY=1.0`、`HEOM_DRIVEN_SS=1`，輸出到 `data_crc_ss5`。有沒有跑、跑完幾條：**請確認**。
- **N=7 試跑**：1 條，`-pe smp 48`（約 500 GB），`HEOM_TMIN=0.4`、`SEED0=9000`，輸出到 `data_crc_N7`。是否跑完或記憶體不足（OOM）：**請確認**。如果 OOM，代表用 QuTiP 跑 N=7 不實際，N=7–10 的測試集要改用 Liang 自己的 HEOM 程式。
- 查進度的指令（在 CRC 執行）：
  ```bash
  cd /users/syang24/research/heom_surrogate
  qstat -u syang24
  ls data_crc_ss5/N5/task_*/chunks_N5/*.pkl 2>/dev/null | wc -l   # 目標 100
  ls data_crc_N7/N7/task_*/chunks_N7/*.pkl 2>/dev/null | wc -l    # 完成會是 1
  tail -n 5 crc/logs/heom_N7.o*
  ```
- 跑完後合併：`$P merge_datasets.py ../data_crc_ss5 ../data_crc_ss5_merged --slim`，再上傳 `heom_N5.npz`。

### 還沒開始
- **N=7–10 測試集**（研究最重要的驗證）：需要 Liang 告訴我們他自己的 HEOM 程式是哪一套、輸出格式是什麼，再把參數匯出成 JSON 清單讓他跑。程式名稱與格式：**請確認**（記憶記載「Liang 說自己能跑到 N≈10」，但沒有記錄用哪個程式）。
- **Ablation**：拿掉 triangle update 比較，確認 Pairformer 贏的 30% 有多少是 triangle 的功勞。寫論文必需，提過但沒跑。
- **硬性正定約束與強基準**：文獻調查建議要和 TTM、MLQD（KRR／OSTL）、FNO-NQP 等強基準比較，尚未做。
- **J(ω) 以資料輸入**（AAA 擬合）：產生器支援 `bath={"type": "data", ...}`，但目前所有資料都是 Drude-Lorentz。
- **MPO 完整 ρ 輸出頭**：決定延後。
- **N > 10 的驗證參考**：計畫用 PIQS（置換對稱情形）或 cumulant／MPS 方法，尚未做。
- **換成真正的 J_ij、Γ_ij 公式**：目前用 scalar-dipole 的 sin(kr)/kr、cos(kr)/kr 代替，程式註解寫「之後換成 Liang 的完整 dyadic Green's function 公式」。Liang 是否要提供公式：**請確認**。
- **在 CRC GPU 佇列上訓練**：notebook 提過可以，但沒做。

## 3. 已確定的決定、參數和結論

### 物理系統（Liang 2026-11-27 決定）
- N 個二能階 emitter，**完整 2^N 希爾伯特空間**（Liang 明確拒絕單激發近似）。
- 一個共用 cavity mode（Tavis-Cummings、RWA）。
- 每個 emitter 一個局部 phonon 浴，耦合算符 Q_i = cz·σᶻ_i + cx·σˣ_i（兩個參數）。
- J_ij（場媒介耦合）和 Γ_ij（集體衰減）以**解析式當成 pair 輸入**，不讓模型學幾何。
- 可調：Lindblad 速率、耦合、溫度、初態、可選驅動；譜密度 J(ω) 以資料形式給。
- 光子與 Lindblad 通道假設 T≈0。

### 輸出設計
- **查詢式輸出**：給 site 對 (i,j) → 由 z_ij、s_i、s_j 輸出 4×4 的 2-site RDM；trunk 對每組（參數, t）只跑一次。
- 另有 cavity token 輸出 ⟨n⟩、⟨a†σ⁻_i⟩。
- 輸出以 AAᵀ/Tr 參數化，保證正定、跡為 1（但跨 RDM 一致性只是軟約束）。
- 穩態用同一個 trunk、加一個 t→∞ 時間標記。
- MPO 完整 ρ 延後。

### HEOM 數值設定
- Drude-Lorentz 浴用 Padé + terminator；Nk 依溫度：T ≥ 0.4 用 1、0.25–0.4 用 2、< 0.25 用 3。AAA 測試要 10–14 個指數項，所以 Drude 保留 Padé，AAA 留給 J(ω) 資料輸入。
- HEOM depth 3，t = 0..100 共 201 點（完整 ρ 每 4 點存一次）。
- 穩態用長時間傳播到收斂（QuTiP `steady_state()` 的 LU 在 N ≥ 4 記憶體爆掉）。
- N ≥ 6 用 `HEOM_TMIN=0.4` 以省記憶體；N=6 每條約 128 GB（12 核）、約 2.6 小時。
- 限制：`frame="rwa"` 不能和 σˣ phonon 耦合同時用；實驗室座標下有驅動時不算穩態（含時）。

### 參數取樣（make_dataset.py）
- **base 區域**（data/）：w_i ~ U(0.9,1.1)；位置在邊長 0.5 波長的立方體；γ₀ ~ logU(0.005,0.05)；γ_φ ~ U(0,0.02)；n_cav=2、w_c ~ U(0.9,1.1)、g_i ~ U(0,0.1)、κ ~ logU(0.01,0.2)；λ ~ logU(0.005,0.1)、γ ~ U(0.2,1)、T ~ U(0.15,1)、cz ~ U(0,1)、cx ~ U(0,0.5)；30% 有驅動 Ω ~ U(0,0.05)；初態為隨機乘積態、cavity 真空。
- **strong 區域**（data_strong/ 之後都用這個）：立方體邊長 0.12 波長、最小間距 0.02；γ₀ ~ logU(0.02,0.1)；g_i ~ U(0.05,0.25)；n_cav=3（最多 2 個光子）；κ ~ logU(0.02,0.2)；λ ~ logU(0.005,0.05)；一半旋轉座標（cx=0）、一半實驗室座標；40% 有驅動 Ω ~ U(0,0.1)。`HEOM_DRIVEN_SS=1` 會強制旋轉座標加驅動。

### 模型
- 兩種：逐對 MLP 基準（約 0.25M 參數）和 Pairformer（約 0.5M 參數，cs=64、cz=32、4 層；有 TriangleMult、AttnPairBias）。
- 訓練預設：site 置換資料增強、train/val 9:1，指令範例 `ml/train.py pairformer --data <資料夾> --train-N 2,3,4 --test-N 5 --steady-weight ...`。

### 主要結論
- 跨尺寸可行：N=2–4 訓練，N=5 2-site TD 0.054–0.058、N=6 0.052，沒有隨 N 變差。
- 資料量增加後 Pairformer 每項都贏基準，cavity 相關量好 25–30%。
- 有驅動穩態 0.053，等同 HEOM 跑到 t=100；沒驅動穩態 0.006。只用 N=2、3 訓練，N=4 有驅動穩態 0.060。
- 旋轉座標樣本比實驗室座標準（0.052 vs 0.063）。
- 模型推論約 0.02 秒，HEOM N=6 一條約 2.6 小時。

### 和文獻的關係（2026-11-27 調查）
- 主要團隊：Dral（KRR、AIQD、OSTL、MLQD、PINN）、Kananenka（CNN、transformer）、Lipeng Chen（FNO 神經量子傳播子）。都是固定系統大小、在訓練範圍內插。
- 本專案的空缺：跨 N 共用權重、ρ 硬性正定、從參數一次給出非馬可夫穩態；沒有人把 AlphaFold 式 pair 表示用在 ρ_ij。
- Zeng/Kou/Sun（JCTC 2024）：線性模型常常和神經網路一樣準，論文必須附強基準比較。
- **已修正的說法**：「一次給出穩態」本身不特別（HEOM 可以解 𝓛ρ = 0）。正確的賣點是**成本**和**跨尺寸**：大 N 時 Liouvillian 太大解不動，模型能快速掃參數並在大 N 給近似答案。
- triangle update 的作用：讓 (i,j) 經過第三點 k 傳遞間接關聯（類似 cavity 媒介的二階路徑），且參數量和 N 無關。尚未用 ablation 證明。

### CRC 使用注意事項
- Notre Dame CRC，Grid Engine（UGE）：`qsub`、`#$ -pe smp N`、`-q long`（14 天）、記憶體依核心數約 10.7 GB/核、陣列用 `$SGE_TASK_ID`。
- **只能在 front-end（crcfe01／crcfe02）送 qsub**。Liang 有時候在計算節點的 Jupyter 裡，會出現「is no submit host」。
- 專案路徑 `/users/syang24/research/heom_surrogate`；conda 環境 `/users/syang24/envs/quantum`（記憶也寫 `~/envs/quantum`；notebook 裡的設定步驟寫環境名 `heom`，實際用哪個：請確認）。
- job script 裡不要用變數名 `ENV`（CRC 保留字，曾讓第一版壞掉）；直接呼叫環境的 python，不在 job 裡 `conda activate`。
- 每條樣本存成一個 `.pkl` 檢查點，重送同一個 task id 會接續。
- 雲端背景工作要用 run_in_background（nohup 在容器閒置時會死）。

## 4. 還沒解決的問題

1. N=5 有驅動穩態（100 條）與 N=7 試跑的結果（見第 2 節）：**請確認**。
2. Liang 用來跑 N=7–10 的 HEOM 程式是哪一套、輸出格式：**請確認**。
3. 有驅動穩態裡的困難樣本：95% 分位 TD 約 0.15，cavity ⟨n⟩ 穩態相對誤差約 14%。
4. ⟨a†σ⁻_i⟩ 相對誤差仍高（N=6 約 45%）。
5. ρ 正定性只對單一 RDM 保證，跨 RDM 一致性和全域正定仍是軟約束。
6. 低溫外推：N=6 限制 T ≥ 0.4，低溫下的 N=6 尚未測。N=5 低溫不用另跑（原本 58 條已涵蓋 T 0.15–1）。
7. Ablation（拿掉 triangle update）與強基準（TTM、MLQD、FNO）比較尚未做。
8. J_ij、Γ_ij 目前用 scalar-dipole 代替式，是否換成 Liang 的完整公式：**請確認**。
9. N > 10 的驗證參考方法（PIQS／cumulant／MPS）尚未選定。

## 5. 檔案位置

### 在這個 repo 裡（git）
| 路徑 | 用途 |
|---|---|
| `heom_surrogate/README.md` | 資料產生器說明、驗證、計時、**npz 欄位定義**。 |
| `heom_surrogate/heom_datagen.py` | HEOM 單一樣本產生器（SystemParams、run、save）。 |
| `heom_surrogate/make_dataset.py` | 批次產生資料、參數取樣（`--regime base/strong`）、環境變數 `HEOM_DRIVEN_SS`、`HEOM_TMIN`。 |
| `heom_surrogate/crc/crc_heom_dataset.ipynb` | 在 CRC JupyterLab 管理：設定環境、小測試、產生 submit_all.sh、看進度、重送、合併。 |
| `heom_surrogate/crc/heom_array.job` | UGE 陣列 job（seed = SEED0 + task id，可用 `qsub -v` 覆寫 N、NPER、SEED0、STEADY、OUT 等）。 |
| `heom_surrogate/crc/merge_datasets.py` | 合併各 task 的輸出成 `heom_N{N}.npz`（`--slim` 去掉完整 ρ、`--include` 併入其他資料夾）。 |
| `heom_surrogate/ml/model.py`、`data.py`、`train.py` | 模型（TriangleMult、AttnPairBias、pairformer／pairmlp）、資料讀取、訓練與評估。 |
| `heom_surrogate/ml/RESULTS.md` | 第一到第四輪完整結果表與解讀。 |
| `heom_surrogate/ml/runs_*.log` | 各次訓練 log。 |
| `heom_surrogate/ml/runs/*.pt` | 所有模型權重（每個 1–2 MB，全部都放進來了）。**建議用 `pairformer_ss2_train234.pt`**。 |
| `heom_surrogate/ml/runs/*_results.json`、`eval_N5_58.json` | 各次完整評估數字。 |
| `heom_surrogate/data*/summary_*.json`、`merge_summary.json` | 各資料集的統計摘要（資料本身不在 git）。 |

### 不在 git 裡的大檔案（`.gitignore` 排除 `*.npz`、`*.pkl`、`chunks_*/`、`*.zip`）
這些放在舊 Claude 專案的共用資料夾 `/mnt/project-files/`，以及 Liang 的 CRC 帳號 `/users/syang24/research/heom_surrogate/`。換帳號後需要 Liang 手動上傳。
| 資料 | 大小 | 內容 |
|---|---|---|
| `heom_surrogate/data_big2/heom_N{2..6}.npz` | 約 800 MB | **第四輪、最新、最優先帶走**：N=2 1000、N=3 5900、N=4 1355、N=5 58、N=6 39，含有驅動穩態。 |
| `heom_surrogate/data_big/heom_N{2..5}.npz` | 約 590 MB | 第三輪合併（被 data_big2 取代）。 |
| `heom_surrogate/data_strong/`、`data/` | – | 第一、二輪雲端小資料與 chunks 檢查點（舊）。 |
| 專案根目錄 `heom_N3.npz`、`heom_N4.npz` | 324／150 MB | CRC 的 N=3 4000、N=4 1000（已併入 data_big／data_big2）。 |
| 專案根目錄 `heom_N3 2.npz`、`heom_N4 2.npz` | 132／50 MB | 應為有驅動穩態 N=3 1500、N=4 300（已併入 data_big2）：請確認。 |

### 重新產生資料
- 雲端／本機小量：`python heom_surrogate/make_dataset.py N n_samples out_dir --regime strong --seed S --steady-frac F --workers W`（N ≥ 6 加 `HEOM_TMIN=0.4`；有驅動穩態加 `HEOM_DRIVEN_SS=1`）。
- CRC 大量：在 `crc/` 內 `qsub -t 1-100 -v N=3,NPER=40,CORES=4,SEED0=1000,PY=/users/syang24/envs/quantum/bin/python heom_array.job`，跑完 `python merge_datasets.py ../data_crc ../data_crc_merged --slim`。
- 已用過的 seed：雲端 2；CRC N3/N4 從 1000 起；N=5 有驅動穩態 7000；N=7 試跑 9000。新資料請用沒用過的 SEED0，避免重複樣本。
- 計時參考：N=5 一條約 250 s（4 核）；N=6 一條約 2.6 小時、約 128 GB（12 核）。

### 不在 repo 裡的其他東西
- 文獻調查文件（Claude 文件，綁在舊帳號）：https://claude.ai/artifact/KXHjDZDGrjpdWQ4Fudr9od （另一個連結 https://claude.ai/code/artifact/95ff1e2e-704a-4f7e-95c2-902d119f5818 ）。換帳號前請先匯出。重點已寫在第 3 節「和文獻的關係」。
- Liang 上傳的 CRC 截圖（舊專案 uploads），不需要。

## 6. 接下來建議的順序
1. 收回 N=5 有驅動穩態 100 條、N=7 試跑結果；合併後重新評估 `pairformer_ss2_train234.pt` 在 N=5 穩態上的表現。
2. 決定 N=7–10 測試集的來源（QuTiP 若 N=7 OOM，改用 Liang 自己的 HEOM 程式；把參數匯出成 JSON 讓他跑）。
3. Ablation（拿掉 triangle update）＋ 強基準（TTM、MLQD KRR/OSTL、FNO-NQP），論文必需。
4. 換成 Liang 的 J_ij、Γ_ij 完整 dyadic Green's function 公式（若他提供）。
5. J(ω) 以資料輸入（AAA 擬合）的資料集、跨 RDM 一致性／全域正定約束、N > 10 驗證（PIQS／cumulant／MPS）。
