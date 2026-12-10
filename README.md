# Alpha-4-like-trajectory-simulation

AlphaFold 式 Pairformer 代理模型，用 HEOM 產生的軌跡與穩態來訓練，預測開放量子系統（N 個二能階 emitter ＋ 共用 cavity ＋ 局部 phonon 浴）在新參數、甚至更大 N 下的動力學。

An AlphaFold-style Pairformer surrogate trained on HEOM trajectories / steady states to predict open-quantum-system dynamics (N two-level emitters + shared cavity mode + local phonon baths) for new parameters and larger N.

- **目前進度與交接：[PROGRESS.md](PROGRESS.md)**（新接手的人先讀這份）
- 資料產生器說明：[heom_surrogate/README.md](heom_surrogate/README.md)
- 訓練結果：[heom_surrogate/ml/RESULTS.md](heom_surrogate/ml/RESULTS.md)

```
heom_surrogate/
  heom_datagen.py      單一樣本 HEOM 產生器（QuTiP 5.3）
  make_dataset.py      批次產生資料、參數取樣
  crc/                 Notre Dame CRC（UGE）的 job、notebook、合併腳本
  ml/                  模型、訓練、結果、權重（runs/*.pt）
  data*/               只放 summary json；npz 資料不在 git 裡（見 PROGRESS.md）
```
