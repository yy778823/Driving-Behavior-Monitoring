# 基于模拟车辆遥测数据的驾驶行为监测与分级告警系统 · 实验报告

> 本报告由 `scripts/make_report.py` 读取 `artifacts/` 中的实际产物自动生成。
> 未运行的实验会明确标注为“未运行”，不会填充任何虚构数字。
> 无线传感网络部分是**基于表格数据的 Python 逻辑仿真**，不是真实无线硬件或协议测试；
> 风险评分 `R = P(Aggressive) + P(Distracted)` 仅是模型预测倾向，**不是事故概率**。

## 1. 数据与运行配置

- 数据集：`E:\project\data\Driver_Behavior.csv`
- 样本数：30000
- 数据划分：{'train': 21000, 'validation': 4500, 'test': 4500}
- 划分随机种子：42
- 模型版本：1，训练时间：2026-11-11T02:47:03+00:00
- LightGBM 参数：`{"objective": "multiclass", "num_class": 3, "random_state": 42, "n_jobs": -1, "verbosity": -1, "force_col_wise": true, "n_estimators": 600, "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1, "min_child_samples": 20, "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.9, "reg_alpha": 0.0, "reg_lambda": 0.0, "min_split_gain": 0.0}`
- 项目配置：`config/config.yaml`，项目随机种子 42。
- 告警阈值来源：validation_calibration，校准时间 2026-11-11T02:47:03+00:00。

| 等级 | 风险阈值 | 目标精确率 | 验证集精确率 | 验证集召回率 | 验证集告警率 |
| --- | --- | --- | --- | --- | --- |
| 一级提醒 | 0.4000 | 0.8500 | 1.0000 | 1.0000 | 0.6667 |
| 二级预警 | 0.6000 | 0.9500 | 1.0000 | 1.0000 | 0.6667 |
| 三级告警 | 0.8000 | 0.9900 | 1.0000 | 1.0000 | 0.6667 |

> 风险阈值 R = P(Aggressive) + P(Distracted)，在验证集上校准，测试集不参与阈值选择。若校准阈值低于配置的可解释下限，则采用后备下限（只会提高精确率）。本数据上模型概率高度饱和，三个等级会落在同一操作点，因此一级/二级告警很少触发，这是实际输出分布，不是预设等级。

## 2. 实验一：模型分类效果

### validation 集

| 类别 | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Safe | 1.0000 | 1.0000 | 1.0000 | 1500 |
| Aggressive | 1.0000 | 1.0000 | 1.0000 | 1500 |
| Distracted | 1.0000 | 1.0000 | 1.0000 | 1500 |
| Macro 平均 | 1.0000 | 1.0000 | 1.0000 | 4500 |
| Accuracy |  |  | 1.0000 | 4500 |

混淆矩阵：

| 真实 \ 预测 | 预测 Safe | 预测 Aggressive | 预测 Distracted |
| --- | --- | --- | --- |
| 真实 Safe | 1500 | 0 | 0 |
| 真实 Aggressive | 0 | 1500 | 0 |
| 真实 Distracted | 0 | 0 | 1500 |

### test 集

| 类别 | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Safe | 1.0000 | 1.0000 | 1.0000 | 1500 |
| Aggressive | 1.0000 | 1.0000 | 1.0000 | 1500 |
| Distracted | 1.0000 | 1.0000 | 1.0000 | 1500 |
| Macro 平均 | 1.0000 | 1.0000 | 1.0000 | 4500 |
| Accuracy |  |  | 1.0000 | 4500 |

混淆矩阵：

| 真实 \ 预测 | 预测 Safe | 预测 Aggressive | 预测 Distracted |
| --- | --- | --- | --- |
| 真实 Safe | 1500 | 0 | 0 |
| 真实 Aggressive | 0 | 1500 | 0 |
| 真实 Distracted | 0 | 0 | 1500 |

图表：`artifacts/figures/exp1_confusion_matrix_test.png`、`artifacts/figures/exp1_feature_importance.png`。

## 3. 实验二：丢包鲁棒性

| loss_rate | n_runs | pdr_mean | avg_delay_ms_mean | complete_sample_rate_mean | macro_f1_mean | recall_Safe_mean | recall_Aggressive_mean | recall_Distracted_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | 3.0000 | 1.0000 | 29.9639 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 0.0500 | 3.0000 | 0.9512 | 30.0052 | 0.8213 | 0.9656 | 1.0000 | 0.9489 | 0.9478 |
| 0.1000 | 3.0000 | 0.9013 | 30.0015 | 0.6609 | 0.9349 | 1.0000 | 0.9029 | 0.9018 |
| 0.2000 | 3.0000 | 0.8003 | 30.0074 | 0.4108 | 0.8639 | 1.0000 | 0.7967 | 0.7964 |

图表：`artifacts/figures/exp2_packet_loss_robustness.png`。
说明：丢包后特征保留为缺失值（NaN），由 LightGBM 原生缺失处理直接预测，未使用原始数据回填。

## 4. 实验三：缺失值与告警测试

| scenario | loss_rate | forced_drop_nodes | seed | n_samples | pdr | avg_delay_ms | complete_sample_rate | mean_missing_features | incomplete_samples | predictions_made | prediction_success_rate | accuracy | macro_f1 | level0 | level1 | level2 | level3 | alerts_total | rule_triggered_samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 无丢包 | 0.0000 | 无 | 42 | 600 | 1.0000 | 29.7408 | 1.0000 | 0.0000 | 0 | 600 | 1.0000 | 1.0000 | 1.0000 | 208 | 0 | 0 | 392 | 392 | 312 |
| 20% 随机丢包 | 0.2000 | 无 | 42 | 600 | 0.7812 | 30.0420 | 0.3667 | 2.1867 | 380 | 600 | 1.0000 | 0.8283 | 0.8252 | 261 | 0 | 13 | 326 | 339 | 245 |
| 20% 丢包 + N4 驾驶状态节点故障 | 0.2000 | N4 | 43 | 600 | 0.5913 | 29.9537 | 0.0000 | 3.6900 | 600 | 600 | 1.0000 | 0.5950 | 0.4739 | 295 | 0 | 14 | 291 | 305 | 107 |

告警日志导出共 1800 条，文件 `artifacts/experiments/exp3_alert_log_export.csv`。

| 告警等级 | 数量 |
| --- | --- |
| 三级告警 | 1009 |
| 正常 | 764 |
| 二级预警 | 27 |

## 5. 复现方式

```bash
pip install -r requirements.txt
python scripts/train_model.py
python scripts/run_experiments.py --only all
python scripts/make_report.py
streamlit run app.py
```

实验清单：`artifacts/experiments/experiment_manifest.json`，生成时间 2026-11-11T02:47:14+00:00，种子 42。
