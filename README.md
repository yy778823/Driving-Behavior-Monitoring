# 基于模拟车辆遥测数据的无线传感网络驾驶行为监测与分级告警系统

本项目使用车辆遥测数据训练 LightGBM 三分类模型，识别 **Safe / Aggressive / Distracted** 驾驶行为；
在此基础上用 Python 模拟四节点单跳星型无线传感网络的发包、丢包与时延，并将模型概率与可配置阈值规则
结合，输出**风险评分与三级告警**。Streamlit 提供数据分析、模型评估、网络仿真、实时监测与实验评估界面。

> **重要边界说明**
> - 数据集本身是**模拟车辆遥测数据**，不是真实道路采集数据。
> - 无线传感网络部分是**基于表格数据的 Python 逻辑仿真**，只模拟数据包封装、随机丢包、随机时延与网关汇聚；
>   **不是真实无线硬件、射频链路或通信协议测试**，不能用于评价任何真实 WSN 协议性能。
> - 风险评分 `R = P(Aggressive) + P(Distracted)` 仅表示模型对风险行为类别的**预测倾向**，
>   **不代表事故发生概率**，也不构成道路安全结论。
> - 告警规则中的超速、急刹、跟车距离等阈值均为**项目仿真配置**，不是正式道路安全标准。

---

## 1. 数据集

指定数据集（未替换）：

<https://www.kaggle.com/datasets/sonalshinde123/vehicle-telemetry-for-driver-behavior-analysis>

下载后为 `data/Driver_Behavior.csv`。本项目实际核验到的结构为 **30,000 行 × 11 列**：

| 字段 | 含义 | 实际范围（核验值） |
| --- | --- | --- |
| `speed_kmph` | 车速 km/h | 20 – 118.44 |
| `accel_x` | 纵向加速度 | -0.95 – 5.31 |
| `accel_y` | 横向加速度 | -0.48 – 1.66 |
| `brake_pressure` | 制动压力（0–100） | 0 – 100 |
| `steering_angle` | 方向盘转角（度） | -59.99 – 53.43 |
| `throttle` | 油门开度（%） | 20 – 100 |
| `lane_deviation` | 车道偏移（m） | 0 – 2.43 |
| `phone_usage` | 手机使用（0/1） | 0 / 1 |
| `headway_distance` | 跟车距离（m） | 5 – 50 |
| `reaction_time` | 反应时间（s） | 0.4 – 2.0 |
| `behavior_label` | 标签 | Safe / Aggressive / Distracted |

标签完全平衡（每类 10,000 条），无缺失值、无重复行。`phone_usage` 与 Distracted 高度相关
（Distracted 样本全部为 1，Safe 全部为 0），因此模型指标会很高；本项目**如实报告实际指标**，
不人为调低或隐藏这一数据特性。

### 数据准备

```bash
python scripts/download_data.py          # 已存在则跳过
python scripts/download_data.py --force  # 强制重新下载
```

脚本通过 Kaggle 公开下载接口获取 zip 并解压出 CSV，随后打印实际 shape、字段与标签分布。
若网络不可用，请手动下载 CSV 并放到 `data/Driver_Behavior.csv`；程序会清晰报错，**不会伪造数据**。
界面侧栏也支持上传 CSV，上传后会用同一套校验逻辑检查字段、类型和标签。

---

## 2. 环境安装

要求 Python 3.10+（本项目在 Python 3.12.14 上实际运行）。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` 固定了本项目实际使用的版本：

```
numpy==2.1.3
pandas==2.2.3
lightgbm==4.5.0
scikit-learn==1.6.1
streamlit==1.42.2
matplotlib==3.10.0
seaborn==0.13.2
joblib==1.4.2
pytest==8.3.4
PyYAML==6.0.2
```

如默认 PyPI 下载不稳定，可使用镜像：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 3. 启动系统

```bash
streamlit run app.py
```

默认打开 <http://localhost:8501>。左侧栏会显示当前数据文件、模型状态和免责声明；
首次使用进入「数据与模型」页确认数据并训练模型，随后回到「实时控制台」即可。

### 页面说明

| 页面 | 内容 |
| --- | --- |
| 实时控制台 | 三态踏板（加速/滑行/刹车）驱动车辆状态，每 250 ms 一帧；每帧对 10 个特征做四节点丢包仿真（缺失保留 NaN），调用真实 LightGBM 输出三类概率、风险评分与三级告警；右侧显示 PDR/时延/完整率与缺失特征，底部记录事件并支持写入/下载告警日志 |
| 数据与模型 | 上传/切换 CSV、数据预览与质量检查、描述统计、特征分布；LightGBM 训练（二次确认）、测试集指标、各类别指标、混淆矩阵、特征重要性、验证集校准阈值 |
| 实验测试 | 实际运行三个实验、直接查看全部指标表/图、下载 CSV/JSON、查看实验清单 |

所有页面共用 `src/services.py` 的服务层与 `src/` 中的数据处理、模型、仿真、告警逻辑，不存在静态假数字或空按钮。控制台的实时闭环由 `src/realtime.py` 编排。

仓库内的 `.streamlit/config.toml` 已关闭 Streamlit 开发模式（`developmentMode = false`）。
如果依赖被安装到非 `site-packages` 目录（例如 `pip install --target`），Streamlit 可能自动判定
为开发模式并报 `server.port does not work when global.developmentMode is true`，此时可显式指定
`--global.developmentMode false`。

---

## 4. 系统架构与 UML 映射

实现按“页面 → 服务层 → 领域/纯函数”分层，对应 `系统 UML 类图`：

| UML 类 | 实现 | 职责 |
| --- | --- | --- |
| `DataService` | `src/services.py` | 读取、校验、划分数据，生成质量报告 |
| `ModelService` | `src/services.py` | 训练、概率预测、评估、特征重要性、模型保存/加载 |
| `WSSimulator` | `src/services.py` | 构建四节点、执行丢包/时延/节点故障仿真、汇总统计 |
| `AlertService` | `src/services.py` | 验证集阈值校准、单样本/批量告警评估、日志读写 |
| `MonitorPage` | `src/services.py` | 单次监测编排（供历史页面/脚本复用） |
| `RealtimeEngine` | `src/realtime.py` | 车辆动力学闭环 + 逐帧 WSN 仿真 + 模型推理 + 告警滞回 |
| `DataSplitResult` | `src/data.py` | 训练/验证/测试划分与种子 |
| `TrainedModel` | `src/model.py` | 模型、特征顺序、类别、参数与训练摘要 |
| `SensorNode` | `src/wsn.py` | 节点编号、名称、负责特征 |
| `SimulationResult` | `src/wsn.py` | 汇聚数据、数据包日志、统计与仿真配置 |
| `AlertRule` | `src/alerts.py` | 规则字段、比较符、阈值、等级与说明 |
| `AssessmentResult` | `src/alerts.py` | 风险评分、模型等级、规则等级、原因与完整性 |
| `AlertLog` | `src/alerts.py` | 告警日志追加、读取、筛选、导出 |

控制台的调用顺序与 `系统使用流程图` / `时序图` 一致：

1. 三态踏板、方向盘、跟车距离、手机开关推进车辆状态（`src/realtime.py::step_dynamics`）；
2. 每帧把 10 个特征封装成一条样本，交给 `WSSimulator` 做四节点单跳丢包/时延仿真，缺失特征保留 `NaN`；
3. `ModelService` 输出 `p_Safe / p_Aggressive / p_Distracted`；
4. `AlertService` 计算 `R = P(Aggressive) + P(Distracted)`，与规则等级取最大值得到 L1/L2/L3；控制台再对 R 做 EMA 平滑与等级滞回；
5. 页面展示车速、四组特征、趋势、概率、风险、等级、触发原因与链路完整性；
6. 可把当前告警写入 `AlertLog`，并在「历史告警」中查看/下载。

数据与模型、实验测试两页分别负责“准备数据 + 训练评估”和“批量实验 + 报告导出”，不再直接调用底层训练/仿真函数。

---

## 5. 命令行运行

```bash
# 训练模型 + 测试集评估 + 验证集阈值校准
python scripts/train_model.py

# 三个实验（可只跑其中一个）
python scripts/run_experiments.py --only all
python scripts/run_experiments.py --only 1
python scripts/run_experiments.py --only 2 --loss-rates 0 0.05 0.1 0.2
python scripts/run_experiments.py --only 3

# 根据实际产物生成 Markdown 报告
python scripts/make_report.py

# 自动化测试
pytest -q
```

---

## 6. 核心逻辑与防泄漏设计

### 数据划分

- 分层划分；先划出 15% 测试集，再从剩余数据划出 15% 验证集，最终约为 70% / 15% / 15%。
- 固定随机种子 `42`，划分结果写入模型元数据与实验清单。
- 预处理器与模型只在训练集拟合；验证集用于 LightGBM 早停和告警阈值校准；
  **测试集不参与训练、调参或阈值选择，只在最终评估与丢包鲁棒性实验中用于报告指标**。

### LightGBM

- 三分类 `multiclass`，输出预测类别与 `p_Safe / p_Aggressive / p_Distracted`。
- 原生支持缺失值：网络仿真丢包后特征保持 `NaN`，**不从原始数据回填**，模型直接对缺失特征推理。
- 保存为 `artifacts/models/lgbm_driver_behavior.joblib`，并附带 `model_meta.json`（特征顺序、参数、训练时间、测试指标）。
- 指标：Accuracy、Macro Precision/Recall/F1、各类别 Recall、混淆矩阵、特征重要性。

### 风险评分与三级告警

```text
R = P(Aggressive) + P(Distracted)
```

- 阈值 `τ1 ≤ τ2 ≤ τ3` 由**验证集**按目标精确率（一级 0.85、二级 0.95、三级 0.99）校准，
  并要求每个等级至少有 10 个验证集告警样本；测试集不参与。
- 由于本数据上模型概率高度饱和（接近 0/1），校准得到的原始阈值极小；为保证阈值可读、
  可配置，代码把 `alerts.fallback_thresholds`（0.40 / 0.60 / 0.80）作为**最小可解释下限**。
  抬高阈值只会提高精确率、降低召回，不会破坏“验证集精确率 ≥ 目标”的约束。
- 概率饱和也意味着风险样本的 `R` 通常接近 1，三级阈值会落在同一操作点上：本数据上
  一级/二级告警很少触发，绝大多数风险样本直接进入三级告警。这是模型输出分布导致的实际结果，
  不是界面写死的等级；更换数据或重新校准后等级分布会变化。
- 校准结果写入 `artifacts/models/alert_thresholds.json`；若文件不存在，界面使用配置中的
  fallback 阈值并明确标注“未校准”。
- 规则引擎示例：超速、急刹车、跟车距离过近、车道偏移过大、使用手机、反应时间过长。
  这些阈值都是仿真配置，仅用于演示分级告警逻辑。
- 告警记录包含样本 ID、真实/预测类别、三类概率、风险评分、模型等级、规则等级、最终等级、
  触发原因、缺失特征、完整性、数据来源、丢包率、随机种子与时间戳。
- 告警日志 CSV 支持追加、按等级/预测类别/完整性筛选和导出。

### 无线传感网络仿真

四个虚拟节点按特征分组（实际字段见 `config/config.yaml`）：

| 节点 | 分组 | 特征 |
| --- | --- | --- |
| N1 | 车辆运动 | `speed_kmph`, `accel_x`, `accel_y` |
| N2 | 驾驶操作 | `brake_pressure`, `throttle`, `steering_angle` |
| N3 | 道路关系 | `lane_deviation`, `headway_distance` |
| N4 | 驾驶状态 | `phone_usage`, `reaction_time` |

每个样本每个节点发送一个 JSON 数据包；按配置丢包率独立丢弃，接收包按节点顺序汇聚；
丢失包对应的特征保持缺失。统计 PDR、实际丢包率、平均/最小/最大时延、完整样本率、
平均特征完整度和各节点 PDR。支持节点故障（如 N4 全丢）与固定随机种子复现。

---

## 7. 实验与产物

### 实验一：模型分类效果

测试集 Accuracy、Macro-F1、各类别 Recall、混淆矩阵。

- `artifacts/experiments/exp1_classification_metrics.csv`
- `artifacts/experiments/exp1_test_per_class_metrics.csv`
- `artifacts/experiments/exp1_classification.json`
- `artifacts/figures/exp1_confusion_matrix_test.png`
- `artifacts/figures/exp1_feature_importance.png`

### 实验二：丢包鲁棒性

在 0% / 5% / 10% / 20% 丢包率下，每个丢包率使用配置中的多个网络随机种子运行仿真，
在同一测试集上评估，比较 PDR、平均时延、完整样本率、Macro-F1 和各类别 Recall。

- `artifacts/experiments/exp2_packet_loss_raw.csv`（逐次结果）
- `artifacts/experiments/exp2_packet_loss_summary.csv`（均值/标准差）
- `artifacts/experiments/exp2_packet_loss.json`
- `artifacts/experiments/exp2_alert_thresholds.csv`
- `artifacts/experiments/exp2_sample_alerts_highest_loss.csv`
- `artifacts/figures/exp2_packet_loss_robustness.png`

### 实验三：缺失值与告警测试

三个场景：无丢包、20% 丢包、20% 丢包 + N4 节点故障。验证缺失特征保留、模型仍可预测、
三级告警生成、告警日志写入与 CSV 导出。

- `artifacts/experiments/exp3_missing_and_alerts.csv`
- `artifacts/experiments/exp3_missing_and_alerts.json`
- `artifacts/experiments/exp3_alert_log.csv`
- `artifacts/experiments/exp3_alerts_{序号}_{场景名}.csv`（各场景告警明细）
- `artifacts/experiments/exp3_alert_log_export.csv`

### 本机实际运行结果（随机种子 42）

以下数字来自本仓库 `artifacts/` 中的实际运行产物，不是预设值。

**实验一（测试集，4,500 条）：** Accuracy = 1.0000，Macro Precision / Recall / F1 = 1.0000，
Safe / Aggressive / Distracted 的 Recall 均为 1.0000，混淆矩阵为对角阵
（每类 1,500 条全部正确）。该满分结果来自模拟数据本身的高可分性，尤其 `phone_usage`
完全区分 Distracted，不能解释为真实道路泛化能力。

**实验二（3 个网络随机种子均值）：**

| 配置丢包率 | PDR | 完整样本率 | Macro-F1 | Recall Safe | Recall Aggressive | Recall Distracted | 平均时延 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0% | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 29.96 |
| 5% | 0.9512 | 0.8213 | 0.9656 | 1.0000 | 0.9489 | 0.9478 | 30.01 |
| 10% | 0.9013 | 0.6609 | 0.9349 | 1.0000 | 0.9029 | 0.9018 | 30.00 |
| 20% | 0.8003 | 0.4108 | 0.8639 | 1.0000 | 0.7967 | 0.7964 | 30.01 |

**实验三（每场景 600 条）：**

| 场景 | Accuracy | Macro-F1 | 完整样本率 | 告警总数 | 一级 / 二级 / 三级 |
| --- | --- | --- | --- | --- | --- |
| 无丢包 | 1.0000 | 1.0000 | 1.0000 | 392 | 0 / 0 / 392 |
| 20% 随机丢包 | 0.8283 | 0.8252 | 0.3667 | 339 | 0 / 13 / 326 |
| 20% 丢包 + N4 故障 | 0.5950 | 0.4739 | 0.0000 | 305 | 0 / 14 / 291 |

实验三共写入 1,800 条告警日志。N4（驾驶状态节点）故障时 `phone_usage` 与 `reaction_time`
全部缺失，Distracted 识别率明显下降，说明模型虽然能处理缺失值，但关键节点丢失仍会造成实质性能退化。

### 其他产物

- `artifacts/metrics/model_metrics.json`：训练/验证/测试指标与最佳迭代。
- `artifacts/models/`：模型、元数据、告警阈值。
- `artifacts/figures/`：混淆矩阵、特征重要性、类别分布、特征分布、丢包鲁棒性图、拓扑图。
- `artifacts/logs/`：网络仿真通信日志、应用日志。
- `artifacts/experiments/experiment_manifest.json`：实验配置快照、数据划分、产物路径与时间。
- `artifacts/reports/experiment_report.md`：由 `scripts/make_report.py` 读取实际产物生成。

> 仓库中提交的实验结果均来自实际运行。若重新训练或更换数据，请重新运行实验，不要沿用旧数字。

---

## 8. 自动化测试

```bash
pytest -q
```

本机实际运行结果（2026-11-13，Python 3.12.14）：

```text
34 passed in 0.93s
```

测试覆盖：

- 配置字段分组、标签顺序；
- 数据校验（缺字段、未知标签、非数值）、划分互斥与分层；
- LightGBM 训练/预测/概率归一、缺失特征推理、保存加载一致性；
- 四节点拓扑、零丢包、丢包后 NaN 保留且不回填、随机种子复现、节点故障；
- 验证集阈值校准与单调性、规则触发、缺失规则不可用、告警日志追加/筛选/导出；
- 服务层 `DataService / WSSimulator / AlertService / MonitorPage` 的端到端编排与 100% 丢包下的缺失值推理；
- 实时控制台引擎 `src/realtime.py`：踏板动力学、手机对反应时间的影响、风险分级边界，以及逐帧“仿真 → 推理 → 告警滞回”编排和 100% 丢包保留 NaN。

测试使用小规模合成数据验证代码路径，**不会替代真实数据集上的实验结果**。

---

## 9. 项目结构

```
.
├── app.py                     # Streamlit 入口（st.navigation 三页）
├── config/config.yaml         # 数据、划分、模型、WSN、告警、路径配置
├── data/Driver_Behavior.csv   # 指定 Kaggle 数据集（本地下载）
├── requirements.txt
├── pytest.ini
├── README.md
├── docs/report_template.md    # 实验报告模板
├── src/
│   ├── config.py              # 配置加载、路径解析、特征分组
│   ├── data.py                # CSV 读取、校验、质量报告、划分
│   ├── model.py               # LightGBM 训练、预测、指标、持久化
│   ├── wsn.py                 # 四节点单跳星型网络逻辑仿真
│   ├── alerts.py              # 风险评分、阈值校准、规则、告警日志
│   ├── services.py            # 服务层：Data/Model/WSSimulator/Alert/MonitorPage
│   ├── realtime.py            # 实时控制台：车辆动力学 + 逐帧推理 + 告警滞回
│   ├── experiments.py         # 三个实验与清单
│   └── plotting.py            # Matplotlib/Seaborn 图表
├── ui/                        # 三个 Streamlit 页面与共享组件
├── scripts/                   # 下载、训练、实验、报告命令
├── tests/                     # pytest 自动化测试
└── artifacts/                 # 运行后生成的模型、指标、图表、日志、实验、报告
```

---

## 10. 配置说明

`config/config.yaml` 主要项：

- `project.seed`：全局随机种子（默认 42）。
- `data.csv_path`、`data.target`、`data.features`：数据路径、标签列与特征顺序。
- `split.test_size` / `split.val_size` / `split.stratify`：划分比例与分层。
- `model.*`：LightGBM 参数（`n_estimators`、`learning_rate`、`num_leaves`、早停轮数等）。
- `wsn.loss_rates`、`wsn.delay_min_ms`、`wsn.delay_max_ms`、`wsn.seeds`、`wsn.feature_groups`。
- `alerts.fallback_thresholds`、`alerts.target_precision`、`alerts.rules`。
- `paths.*`：模型、指标、图表、日志、实验、报告、告警日志目录。

修改配置后重新训练即可生效；实验清单会保存配置快照，便于复现。

---

## 11. 已知限制

1. **数据是模拟数据**，类别与特征关系较强，尤其 `phone_usage` 几乎完全区分 Distracted，
   因此准确率会很高；这反映数据生成机制，不代表真实道路场景的泛化能力。
2. **网络仿真是逻辑仿真**：没有真实射频、信道冲突、MAC 协议、路由、能耗或硬件时钟；
   PDR 与实验时延只反映配置的丢包率和均匀随机时延。
3. **风险评分不是事故概率**，不能用于保险定价、责任认定或真实安全决策。
4. **告警阈值是仿真配置**，不是交通法规或道路安全标准。
5. 本项目未接入真实车载 CAN/OBD 设备，也未做在线流式推理；监测页使用离线样本或手工输入模拟。
6. 特征重要性来自 LightGBM 的 gain，不使用伪造的解释结果。
