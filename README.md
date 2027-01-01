# Cross-Stock Transfer Learning: Forecasting Intraday Volatility with Less Historical Data

This DDA4220 Deep Learning course project asks **whether pretraining a small neural network on other stocks can reduce the amount of historical data needed from a target stock to forecast its realized volatility over the next 30 minutes.**

For each of the 29 eligible target stocks, we set an error threshold of 1.05 times the error of a model trained from scratch on the full training set. **The median fraction of training data needed to first meet this threshold fell from 25% when training from scratch to 5% when fine-tuning only the output layer.** With a 1% training budget, fine-tuning only the output layer reduced mean error by 37.4% compared with training from scratch, but it outperformed the pretrained model used directly on only 7 stocks. Pretraining accounted for most of the gains at low budgets. [Final report](docs/reports/DDA4220_Final_Report_2.pdf)

## Research process

1. **Stock selection.** We used one-minute IEX market data for U.S. stocks from the HF Data Library. The main experiment used the Clean snapshot downloaded on November 16, 2026. Each stock needed at least 250 trading days on which it met all three daily criteria. The gap rate had to be at most 30%, with at least 200 observed one-minute bars and at least $1 million in trading value. Of the 200 stocks downloaded, 148 passed screening. We split them into 118 source stocks and 30 target stocks. CMA had no valid windows during the shared test period, leaving 29 target stocks for evaluation.
2. **Features and labels.** We set forecast times every 30 minutes. The eight features captured volatility, return statistics, trading volume, price range and observation coverage over the preceding half hour, along with the time of day. The label was the square root of the sum of squared valid one-minute log returns over the next 30 minutes. We used the closing price at the forecast time to calculate the first future return. Each window stayed within a single trading day. We left missing minutes blank and required at least 20 valid returns in the forecast window.
3. **Time splits and training budgets.** The source and target stocks were disjoint. We pooled forecast times to define common cutoffs for approximately 60% training, 20% validation and 20% testing. For source pretraining, we used windows with forecast times before the shared validation period and reserved the last 10% of the pooled source windows for internal validation. For each target stock, we took the earliest 1%, 5%, 10%, 25%, 50% or 100% of its training windows in chronological order. At each budget, all methods fitted on target data used the same training samples. The validation and test periods stayed fixed.
4. **Training methods.** We used the same MLP with two hidden layers of 64 and 32 units to compare training from scratch, full fine-tuning, output-layer-only fine-tuning and zero-shot transfer. Zero-shot transfer used the source model directly, consuming 0% of the target training budget. Fine-tuning only the output layer updated 33 parameters and retained the source feature standardization parameters. Full fine-tuning re-estimated the standardization parameters on the current target training subset. Statistical baselines included carrying forward the previous window’s volatility, linear regression and HAR-style regression. Both regressions used the full target training set.
5. **Model revisions after the midterm evaluation.** The midterm model’s initial `softplus` output was about 0.693, while observed volatility typically ranged from 0.001 to 0.003. The final model predicted log volatility and minimized mean squared error in log space. We initialized the output bias of each new model to the median of the log-transformed training labels. With the full training set, RMSPE for training from scratch fell from about 0.77 at midterm to 0.3049 in the final experiment. We changed several training settings together and have yet to quantify their individual contributions through ablation studies. [Midterm report](docs/reports/DDA4220_Midterm_Report.pdf) · [Final configuration](configs/final_v2.yaml)

## Results

The primary metric is **root mean squared percentage error (RMSPE)**. Lower values are better. We evaluated only test windows with positive observed volatility. For neural networks, we first averaged results across three random seeds per stock and then gave each of the 29 target stocks equal weight. The percentages in the table indicate the fraction of target training windows used for fitting. [Per-stock results (CSV)](results/experiment_results_valid_targets.csv)

| Method | 0% | 1% | 5% | 10% | 25% | 50% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training from scratch | — | 0.5066 | 0.4022 | 0.4009 | 0.3486 | 0.3262 | 0.3049 |
| Full fine-tuning | — | 0.4140 | 0.3524 | 0.3521 | 0.3306 | 0.3161 | 0.3058 |
| Output-layer-only fine-tuning | — | **0.3172** | **0.3131** | **0.3178** | **0.3168** | **0.3092** | **0.3045** |
| Zero-shot transfer | 0.3163 | — | — | — | — | — | — |

Mean RMSPE for the fixed baselines was **0.4509** for carrying forward the previous window’s volatility, **0.3532** for linear regression and **0.4132** for HAR-style regression.

- **Pretraining substantially reduced error at the same low budget.** At the 1% budget, fine-tuning only the output layer outperformed training from scratch on 27 of 29 stocks. Zero-shot transfer achieved a slightly lower mean error of 0.3163 compared with 0.3172 for output-layer-only fine-tuning. Fine-tuning reduced error relative to zero-shot transfer on just 7 of 29 stocks.
- **The amount of data needed to meet the threshold varied by stock.** For each stock, we set the threshold at 1.05 times its RMSPE when trained from scratch on the full training set. We recorded the smallest tested budget that met the threshold. With output-layer-only fine-tuning, 12 of 29 stocks met the threshold at 1%. The median minimum budget was 5% for output-layer-only fine-tuning and 25% for both full fine-tuning and training from scratch.
- **The advantage of transfer learning narrowed as more target history became available.** With 100% of the target training windows, all three fitted methods achieved a mean RMSPE near 0.305, below the linear regression baseline of 0.3532.

The main experiment covered one IEX Clean snapshot, one split of stocks and dates, and a single 30-minute forecast horizon. All experiments with positive budgets used the full target validation period for model selection, so the budget measures only the data used for fitting. The two fine-tuning methods differed in both which layers were frozen and how features were standardized. The experiment cannot isolate the effects of these two choices. The repository includes scripts for comparing Raw and Clean data. The final results use the Clean snapshot. [Final report](docs/reports/DDA4220_Final_Report_2.pdf)

## Reproducing the experiments

Follow the [data acquisition instructions](docs/DATA.md) to download the one-minute Clean Parquet files for the same stocks and place them in `data/raw/`. You need to obtain the market data yourself. If you use a different snapshot, record the actual download date in `data.snapshot.download_date` in the configuration. Results may vary across snapshots.

```bash
python -m pip install -r requirements.txt
python -I scripts/build_dataset.py --config configs/final_v2.yaml
python -I scripts/run_experiments.py --config configs/final_v2.yaml
python -I scripts/run_analysis.py --config configs/final_v2.yaml
```

The dataset builder produces window files, a liquidity audit table, counts of discarded windows and stock splits. The experiments generate per-stock scores in `results/experiment_results.csv`, threshold attainment statistics in `results/efficiency_summary.csv` and per-stock curves. The analysis script writes summary outputs to `results/report/`. By default, runs reuse existing scores and cached pretrained models. When rerunning the main experiment, use a separate output directory to avoid mixing results from quick checks or other configurations.

You can run the data layer and model tests without downloading market data.

```bash
python -I tests/test_data_layer.py
python -I tests/test_models_eval.py
```

## Repository structure

| Path | Contents |
| --- | --- |
| [`configs/`](configs/) | Configurations for the main experiment and the Raw data comparison |
| [`rvf/data/`](rvf/data/) | Market data loading, window construction, time splits and standardization |
| [`rvf/models/`](rvf/models/) and [`rvf/training/`](rvf/training/) | Statistical baselines, MLP, source pretraining and target fine-tuning |
| [`rvf/eval/`](rvf/eval/) | Error metrics, training budget comparisons and aggregation |
| [`scripts/`](scripts/) | Entry points for downloading data, building the dataset, running experiments and analyzing results |
| [`docs/`](docs/) and [`results/`](results/) | Research reports and archived experiment results |
