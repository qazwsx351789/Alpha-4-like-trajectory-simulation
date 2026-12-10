# HEOM 資料產生器原型（heom_datagen.py）

模型：N 個二能階 emitter（完整 2^N）＋ 一個共用 cavity mode ＋ 每個 emitter 一個局部 phonon 浴（耦合算符 Q_i = cz·σᶻ_i + cx·σˣ_i）＋ 解析給定的 J_ij、Γ_ij ＋ 可選驅動。

## 用法
```python
from heom_datagen import SystemParams, run, save
import numpy as np
p = SystemParams(N=3, J=..., Gamma=..., cz=1.0, cx=0.2, T=0.5,
                 bath={"type": "drude", "lam": 0.05, "gamma": 0.5, "Nk": 1})
# 任意譜密度: bath={"type": "data", "w": w_grid, "J": J_samples, "Nk": 1, "Nmax": 4}
out = run(p, np.linspace(0, 50, 101), max_depth=3, steady=True)
save(out, p, "sample.npz")   # rho(t), 1-/2-site RDM, cavity <n>, <a† σ⁻_i>, 穩態
```

## 已驗證（N=2、3）
- λ→0 時 HEOM 與純 Lindblad 結果差 < 3e-6
- 跡 = 1、Hermitian、最小特徵值 > 0
- 2-site RDM 取 partial trace 等於 1-site RDM

## 計時（4 核雲端 CPU，Drude Nk=1，depth 3，n_cav=2，t=0..50，101 點）
| N | 系統維度 | ADO 數 | 一條軌跡 |
|---|---|---|---|
| 2 | 8 | 35 | 0.15 s |
| 3 | 16 | 84 | 1.6 s |
| 4 | 32 | 165 | 27 s |
| 5 | 64 | 286 | 250 s |
| 6 | 128 | 455 | 記憶體不足（16 GB） |

穩態：用長時間傳播到收斂（N=3 約 26 秒）。QuTiP 內建 steady_state() 在沒有 MKL 時做無排序 LU，N=3 就要 80 秒、N≥4 記憶體爆掉。

## 已知限制
- frame="rwa" 不能與 σˣ phonon 耦合同時使用（σˣ 在旋轉座標不是不變量）。
- 實驗室座標的驅動是含時的，此時不計算穩態。
- 光子與 Lindblad 通道假設 T≈0（光學頻率）。

## 小資料集（data/，2026-11-28）
| 檔案 | 樣本數 | 有穩態 | 有驅動 | 大小 |
|---|---|---|---|---|
| heom_N2.npz | 1500 | 1041 | 459 | 83 MB |
| heom_N3.npz | 300 | 64 | 79 | 49 MB |
| heom_N4.npz | 100 | 0 | 36 | 45 MB |

參數取樣範圍見 make_dataset.py 開頭。品質：全部樣本跡誤差 < 3e-12，最小特徵值 ≥ -1.8e-4，2-site RDM 取 partial trace 與 1-site RDM 差 < 1e-7，穩態全部收斂。

npz 欄位：
- `tlist` (201,)；`rdm1` (S, 201, N, 2, 2)；`rdm2` (S, 201, N, N, 4, 4)；`ncav` (S, 201)；`corr` (S, 201, N) = ⟨a† σ⁻_i⟩
- `tlist_rho` (51,)；`rho` (S, 51, d, d) 完整密度矩陣（emitters ⊗ cavity，d = 2^N·2），每 4 個時間點存一次
- `has_ss`、`t_conv`；`rho_ss`、`rdm1_ss`、`rdm2_ss`、`ncav_ss`、`corr_ss`（沒有穩態的樣本填 NaN）
- `params`：每個樣本的 SystemParams（JSON 字串）；`pos`：emitter 位置（用來算 J_ij、Γ_ij）
- `min_eig`、`ok_phys`：物理性檢查

`data/chunks_N*/` 是逐條樣本的檢查點（重跑時會跳過已完成的），訓練用不到。
