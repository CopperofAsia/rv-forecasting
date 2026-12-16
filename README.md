# rv-forecasting

Data-efficient realized-volatility forecasting via cross-stock transfer learning
(DDA4220 project). The question: does pretraining a small MLP on *source* stocks
let a held-out *target* stock reach a good 30-minute realized-volatility forecast
with less of its own history than training from scratch?

See `docs/DDA4220_Project_Proposal.pdf` for the full design and
`docs/DATA.md` for how to obtain the dataset.

## Status

Implemented: **Phases 0–6**. The data layer (loading, liquidity audit,
window/label construction, chronological splits with a disjoint source/target
partition and shared leakage cutoff, feature scaling, nested fractions), the
baselines (persistence, linear, HAR), the target-only MLP, source pretraining +
fine-tuning (full and output-layer-only), the RMSPE / data-efficiency metrics,
and the experiment orchestrator with RMSPE-vs-fraction plots. The main experiment is completed. Remaining work includes optional 10-minute horizon analysis, robustness checks, and final paper integration.

## Layout

```
rvf/
  config.py            prespecified constants (fractions, 1.05x criterion, splits)
  data/
    calendar.py        session + early-close exclusions
    loader.py          load 1-min bars; per-stock liquidity audit + screening
    windows.py         feature windows + RV30 -> sigma30 labels (no look-ahead)
    splits.py          source/target partition, shared cutoff, scaler, fractions
    datamodule.py      assemble (X,y) arrays per stage; scaler fit on permitted rows
  models/
    baselines.py       persistence, linear regression, HAR-style
    mlp.py             small MLP, softplus nonnegative output
  training/
    trainer.py         Adam + prespecified LR/epoch grid, early stop, multi-seed
    transfer.py        source pretrain, fine-tune (full/head), zero-shot 0% point
  eval/
    metrics.py         RMSPE (+zero-label handling), D_m(f), efficiency threshold
    experiment.py      methods x fractions x targets x seeds comparison
    plots.py           RMSPE-vs-fraction curves
  utils/seeding.py     reproducible seeding
configs/example.yaml   per-run overrides (set the data snapshot here)
scripts/
  download_data.py        batch-download bars from the HF Data Library API
  make_synthetic_data.py  synthetic fixture to test without the real download
  build_dataset.py        Phase-1 driver: raw bars -> processed windows + reports
  run_experiments.py      Phase 2-6 driver: comparison -> results + plots
tests/
  test_data_layer.py      leakage / label / fraction checks
  test_models_eval.py     metrics / baselines / training smoke test
```

## Quick start (synthetic, no download needed)

```bash
pip install -r requirements.txt            # or: numpy pandas pyyaml pyarrow
python -I scripts/make_synthetic_data.py --out data/raw --n-tickers 8 --days 90 --format csv
python -I tests/test_data_layer.py         # all checks should pass
python -I scripts/build_dataset.py --config configs/example.yaml --out-format csv
```

With the real IEX data, download per `docs/DATA.md`, set
`data.snapshot.download_date` in the config, use `file_glob: "*.parquet"`, and
drop `--out-format csv`.

## Full run (real data)

```bash
# 1. download (see docs/DATA.md) -> data/raw/*.parquet
# 2. build the dataset (~2-3 min for ~200 tickers)
python -I scripts/build_dataset.py --config configs/final_v2.yaml
# 3. inspect results/liquidity_audit.csv and results/discard_report.csv,
#    then FIX the liquidity thresholds in configs/final_v2.yaml and rebuild.
# 4. quick plumbing check, then the full sweep:
python -I scripts/run_experiments.py --config configs/final_v2.yaml --quick
python -I scripts/run_experiments.py --config configs/final_v2.yaml
```

Outputs: `results/experiment_results.csv`, `results/efficiency_summary.csv`,
and `results/rmspe_curve_<TICKER>.png`.

### Report artifacts & secondary analyses

```bash
# aggregate tables + plots for the write-up (fast); add --source-count for the
# source-stock-count study (slower):
python -I scripts/run_analysis.py --config configs/final_v2.yaml --source-count
```

### Raw-vs-Clean robustness (optional)

Download the SAME tickers with `--version raw` into `data/raw_version/`, then
build reusing the Clean partition so the comparison is apples-to-apples:

```bash
python -I scripts/download_data.py --top 200 --version raw --out data/raw_version
python -I scripts/build_dataset.py  --config configs/raw_version.yaml \
    --reuse-partition results/partition.json
python -I scripts/run_experiments.py --config configs/raw_version.yaml
python -I scripts/compare_versions.py     # writes results/report/clean_vs_raw.*
```

## Leakage controls (why the data layer is built this way)

- Features at decision time *t* use only bars at/before *t*; the label uses only
  the future *(t, t+30min]* window. The two never share a bar.
- Decision points step by the horizon, so feature windows never contain another
  window's future label.
- Source and target stock sets are disjoint. Source pretraining uses only bars
  strictly before the shared `val_start` cutoff, so nothing from the target
  evaluation period leaks in through another stock.
- Nested fractions take the earliest chronological rows, so each smaller budget
  is a prefix of the larger one; the same rows feed scratch and fine-tuning.
- The feature standardizer is fit only on rows permitted to the training stage.


## Update (Models & Experiments) — 2026-12

针对中期报告中“神经网络未能击败线性基线”的问题，我们进行了深入诊断和代码修复。

### 1. 诊断发现 (Diagnosis)
The original output parameterization was poorly matched to the scale of
the volatility target. The initial softplus output was approximately 0.693,
while the target sigma values were around 0.001–0.003. We changed the model
to predict log sigma and used target-scale bias initialization. This
modification substantially improved optimization and predictive performance.

The experiment supports the effectiveness of the revised parameterization.
However, the exact contribution of each change (output space, loss,
initialization, and training settings) has not been isolated through
ablation experiments, so we do not claim that output parameterization
alone explains the entire improvement.

### 2. 代码修改 (Fix)
- `rvf/models/mlp.py`：增加 `output` 和 `target_space` 参数。最终配置为 `output="linear"` 且 `target_space="log"`，即直接预测 \(\log \sigma_{30}\)。
- `rvf/training/trainer.py`：损失函数改为对数空间的 MSE，并在模型初始化时用训练集标签的中位数初始化 Head bias。同时，在推理阶段加上物理边界截断 \([-9.5, -4.0]\)，防止指数爆炸。
- `rvf/data/splits.py`：修复了标准化器对近恒定列的溢出警告。

### 3. 最终配置与结果 (Final Config & Results)
- 最终配置文件：`configs/final_v2.yaml`。
- 主对比结果：修复后 `scratch@100%` 的 RMSPE 从中期报告的约 0.77 大幅下降至 0.3049，**成功击败了线性基线（0.3532）**。Full fine-tuning 在 1% 数据下达到 0.4140；Head-only fine-tuning 达到 0.3172，Zero-shot Transfer 为 0.3163，证明了跨股迁移学习的数据效率优势。
- 运行方式：`python -I scripts/run_experiments.py --config configs/final_v2.yaml`

## Final Evaluation Note — 2026-12

The final aggregate evaluation uses 29 valid target stocks.

CMA was assigned as a target stock, but it has no samples in the shared
test period (starting at 2026-02-17 14:01:00). Therefore, its test RMSPE
is undefined, and CMA is excluded from the final aggregate metrics.
The chronological split and evaluation protocol are unchanged.

- Original results: `results/experiment_results.csv` (1,200 rows)
- Valid-target results: `results/experiment_results_valid_targets.csv`
  (1,160 rows, 29 targets, 0 missing RMSPE values)

The main findings remain: head-only fine-tuning performs well with limited
target data (RMSPE 0.3172 at 1%), compared with scratch training (0.5066).
At 100% target data, head-only fine-tuning (0.3045) and scratch (0.3049)
are nearly identical.
