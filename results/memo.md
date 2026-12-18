# 一页要点备忘：神经网络波动率预测

### 1. 诊断发现（Diagnosis）
神经网络未能击败线性基线的核心原因**不是模型容量或特征缺失**，而是**输出参数化病态**。原模型使用 `softplus` + 原始 MSE，导致初始预测值（约 0.693）与真实 \(\sigma\)（约 0.001-0.003）相差数百倍，梯度在训练初期直接饱和。同时，未初始化的 head bias 加剧了这一问题。通过将输出改为线性并在对数空间计算 MSE，神经网络重新获得了学习能力。

### 2. 最终模型设置（Final Settings）
*   **架构**：两层 MLP (64, 32)，无 Dropout。
*   **输出空间**：线性输出（Linear），预测目标为 \(\log \sigma_{30}\)。
*   **损失函数**：对数空间的 MSE。
*   **初始化**：Head bias 初始化为训练集标签 \(\log \sigma_{30}\) 的中位数。
*   **推理限制**：\(\exp(\text{output})\) 且输出截断在 \([-9.5, -4.0]\) 之间。
*   **微调策略**：全参数微调（Full fine-tune）与仅限输出层微调（Head-only）对照。

### 3. 超参网格（Hyperparameter Grid）
* **学习率**：Scratch 和 Fine-tuning 均尝试 (1e-2, 1e-3)，根据验证集 RMSPE 选择最终模型。
*   **训练轮数**：最大 200，Patience=20 (基于验证集 log-MSE 早停)
*   **Batch Size**：256
*   **权重衰减**：1e-5
*   **Target 数据比例**：0%, 1%, 5%, 10%, 25%, 50%, 100%
*   **Seeds**：0, 1, 2 (取均值)

### 4. 最终实证结果（Empirical Results）
（以下为在真实 IEX 数据上的均方根百分比误差 RMSPE，越低越好）

*   **基线对照**：线性回归 @ 100% 数据 = 0.3532
*   **修复后的 Scratch MLP** @ 100% 数据 = 0.3049，在 1% 数据下 = 0.5066。
*   **迁移学习表现**：微调模型（finetune_full）在 1% 数据预算下 RMSPE 达到 0.4140，在 100% 数据下达到 0.3058。
*   *(注：原中期报告 scratch@100% 约为 0.77)*

**结论**：修复输出参数化后，神经网络模型的预测精度大幅跃升，**在 100% 数据下（0.3049）甚至超越了线性基线（0.3532）**。同时，微调模型在极少数据预算下（1%）展现出显著优于从头训练的数据效率，成功验证了跨股迁移学习的价值。
### 5. 补充结果与最终特征（Additional Results）

* **Zero-shot Transfer**：平均 RMSPE = 0.3163。
* **Head-only Fine-tuning**：1% target data = 0.3172；5% = 0.3131；100% = 0.3045。
* Head-only fine-tuning 在 1% 数据下略逊于 zero-shot transfer，说明极少量目标数据微调不一定带来额外收益。
* **最终输入特征（8）**：`rv_lookback`, `ret_mean`, `ret_std`, `ret_last`, `log_volume`, `hl_range`, `observed_frac`, `minute_of_day`.
* **Window settings**：30-minute feature lookback；30-minute prediction horizon。
* **Optional experiment**：10-minute horizon 尚未运行。

### 6. 诊断结论的限制（Diagnostic Caveat）

The revised log-space output and target-scale bias initialization substantially
improved performance. However, the current experiments do not isolate the
individual effects of output parameterization, loss function, initialization,
and other training changes. Therefore, we describe this as an effective
combined modification rather than claiming a single proven cause.

## Final Evaluation Data Correction

- Total assigned target stocks: 30
- Valid target stocks in final aggregate: 29
- Excluded stock: CMA
- Exclusion reason: no samples in the shared test period; test RMSPE is undefined.
- Test period starts: 2026-02-17 14:01:00
- Original result file preserved: `results/experiment_results.csv`
- Final valid-target result file: `results/experiment_results_valid_targets.csv`
- Valid result rows: 1,160
- Missing RMSPE after filtering: 0

### Aggregate RMSPE (29 valid targets)

| Method | 1% | 5% | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 0.5066 | 0.4022 | 0.4009 | 0.3486 | 0.3262 | 0.3049 |
| Full fine-tuning | 0.4140 | 0.3524 | 0.3521 | 0.3306 | 0.3161 | 0.3058 |
| Head-only fine-tuning | 0.3172 | 0.3131 | 0.3178 | 0.3168 | 0.3092 | 0.3045 |

Head-only fine-tuning shows its largest advantage in the low-data regime.
At 100% target data, it is approximately equal to scratch training.
