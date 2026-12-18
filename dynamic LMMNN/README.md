# Dynamic LMMNN

以 LMMNN（Simchoni & Rosset）的 random slopes 資料生成過程為基礎，訓練一個「固定效應神經網路 + 隨機效應邊際高斯概似」的混合模型，並在測試時以**逐步更新的 BLUP** 進行動態預測：每個觀測值都先預測、再揭露其真實值，之後才納入該病人的歷史資料。

## 檔案結構

```
dynamic LMMNN/
├── simulate_dynamic_comparison.py   # 主實驗：在「未見過的病人」上比較各方法
├── simulate_dynamic_future.py       # 延伸實驗：同一病人內依時間切分，預測未來觀測
├── dynamic_lmmnn.py                 # 模型 (MixedNN)、訓練 (fit_model)、逐步 BLUP (update_blup / evaluate_sequential)
├── lmmnn/
│   ├── __init__.py
│   └── utils.py                     # 原 LMMNN 的資料生成 generate_data()、get_cov_mat()
├── conf_files/
│   ├── conf_dynamic_comparison.yaml
│   └── conf_dynamic_future.yaml
├── requirements.txt
└── README.md
```

`lmmnn/utils.py` 取自原始 repo，並加入 `X_time_invariant` 選項（每位病人的固定效應共變數 X 不隨時間改變）。

## 安裝

```bash
conda create -n dynamic_lmmnn python=3.10
conda activate dynamic_lmmnn
pip install -r requirements.txt
```

## 執行

所有指令都需在本資料夾根目錄執行（`lmmnn` 套件以相對路徑 import）。

**主實驗（未見過的病人）**

```bash
python simulate_dynamic_comparison.py \
  --conf conf_files/conf_dynamic_comparison.yaml \
  --out-dir dynamic_comparison_results
```

**延伸實驗（同病人、預測未來）**

```bash
python simulate_dynamic_future.py \
  --conf conf_files/conf_dynamic_future.yaml \
  --out-dir dynamic_future_results
```

**BLUP 單元自測**

```bash
python dynamic_lmmnn.py --self-test
```

加上 `--full` 會改用 YAML 中原始的 `N_list` / `q_list` / `n_iter` / `epochs`，不套用 `comparison.override_*`（原始設定 N=100000、q=10000，非常耗時）。

## 方法

| 方法 | 說明 |
|---|---|
| `lmmnn` | 以邊際 NLL 訓練的固定效應網路，只用 population 預測 f̂(X)（不加隨機效應） |
| `dynamic_lmmnn` | 同一個訓練好的模型，預測時加上依已觀測歷史逐步更新的 BLUP：f̂(X) + z(t)ᵀ b̂ |
| `ignore` | 以 MSE 訓練的一般 MLP，完全忽略病人結構 |

YAML 的 `exp_types` 若包含其他方法（如 `ohe`、`embeddings`、`rnn`），在 `simulate_dynamic_comparison.py` 中會印出 WARNING 並跳過，不會被評估；`strict_methods: true` 時則直接報錯。

### 模型細節（`dynamic_lmmnn.py`）

- 隨機效應 b_i ~ N(0, D)，設計向量 z(t) = [1, t, t², …]，係數個數 = `sig2b_list` 長度。
- D 以下三角 Cholesky 因子參數化（對角線經 softplus），保證正定；σ²ₑ 同樣以 softplus 參數化。
- 每個 mini-batch 由完整的病人組成（`batch_patients`），補齊長度的位置以 mask 排除，不影響 NLL。
- 可選 L2 正則化：`comparison.l2_lambda`，套用在所有 Dense 層的權重。
- 以 validation NLL 做 early stopping，並回復到最佳權重。

## 輸出

| 檔案 | 內容 |
|---|---|
| `metrics.csv` | 每個 scenario × iteration × method × window 的 RMSE / MAE |
| `summary.csv` | 跨 iteration 的平均與標準差 |
| `predictions.csv` | 逐筆觀測的 population / dynamic 預測 |
| `run_info.json` | 真實與估計的 D、σ²ₑ、epoch 數、best validation NLL |
| `fixed_effect_metrics.csv` | （僅 comparison）估計 f̂(X) 與真實固定效應的 RMSE，以及使用的 `l2_lambda` |

評估 window：`all`、`cold_start`（step 0，尚無歷史）、`after_first`、`after_second`。注意 comparison 中 `after_first` / `after_second` 是 `step == 1` / `step == 2`，future 實驗中則是 `step >= 1` / `step >= 2`。

## 注意事項

- `simulate_dynamic_comparison.py` 實際上是**以病人為單位**切分 train / valid / test（測試病人完全沒出現在訓練中），會忽略 YAML 中的 `split_type`、`prediction_mode`、`update_blup_during_test`。這些欄位只有 `simulate_dynamic_future.py` 會檢查。
- 預測時假設未來時間點的共變數 X 已知。
- `lmmnn/utils.py` 第 5 行 `from scipy.spatial.kdtree import distance_matrix` 未被使用，但在較新的 SciPy 中可能無法 import；若升級 SciPy 後出錯，刪除該行即可。
- `true_fixed_effect()` 依賴 `utils.py` 中 `betas = np.ones(p)` 的設定，若修改資料生成過程需同步修改。
