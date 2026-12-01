"""服务层：把数据、模型、网络仿真、告警和监测页面串成一条可复用链路。

对应系统 UML 类图中的服务层：

- ``DataService``   读取 / 校验 / 划分数据，生成数据报告
- ``ModelService``  训练 / 预测概率 / 评估 / 保存加载模型
- ``WSSimulator``   构建节点 / 仿真数据包 / 统计结果
- ``AlertService``  校准阈值 / 评估样本 / 批量评估 / 告警日志
- ``MonitorPage``   监测页面的应用控制器：样本 -> 可选网络仿真 -> 模型 -> 告警

页面只调用这些服务，不直接拼接模型参数或告警阈值；底层纯函数仍保留在
``src.data`` / ``src.model`` / ``src.wsn`` / ``src.alerts``，便于测试与脚本复用。

本模块中的 WSN 是表格数据的 Python 逻辑仿真，不是真实无线硬件或协议测试。
风险评分 R = P(Aggressive) + P(Distracted)，不是事故概率。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .alerts import (
    AlertLog,
    AlertRule,
    AssessmentResult,
    assess_dataframe,
    assess_record,
    calibrate_and_save,
    load_rules,
    load_thresholds,
    thresholds_table,
)
from .config import all_features, get_paths, label_order, load_config
from .data import (
    DataSplitResult,
    dataset_report,
    load_dataset,
    read_csv,
    split_dataset,
    validate_dataset,
)
from .model import (
    MODEL_FILENAME,
    TrainedModel,
    evaluate_model,
    feature_importance_frame,
    load_model_from_config,
    model_status,
    predict_proba_frame,
    train_from_config,
)
from .wsn import (
    SensorNode,
    SimulationResult,
    build_nodes,
    simulate_dataframe,
    stats_table,
)


@dataclass
class DatasetBundle:
    """数据服务的一次性结果，供页面展示与训练复用。"""

    frame: pd.DataFrame
    split: DataSplitResult
    report: dict[str, Any]
    source: str = ""

    @property
    def sizes(self) -> dict[str, int]:
        return self.split.sizes()


class DataService:
    """数据服务：读取、校验、划分与质量报告。"""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_config()

    def read(self, path: str | Path | None = None) -> pd.DataFrame:
        if path is None:
            from .config import resolve_path

            path = resolve_path(self.cfg, "data.csv_path")
        return read_csv(path)

    def validate(self, frame: pd.DataFrame) -> pd.DataFrame:
        return validate_dataset(frame, self.cfg)

    def load(self, path: str | Path | None = None) -> pd.DataFrame:
        """读取并校验；页面上传的 CSV 也走同一条路径。"""

        return self.validate(self.read(path))

    def split(self, frame: pd.DataFrame | None = None) -> DataSplitResult:
        prepared = self.validate(frame) if frame is not None else self.load()
        return split_dataset(prepared, self.cfg)

    def report(self, frame: pd.DataFrame, source: str = "") -> dict[str, Any]:
        return dataset_report(frame, self.cfg, source=source)

    def bundle(self, path: str | Path | None = None) -> DatasetBundle:
        frame = self.load(path)
        split = split_dataset(frame, self.cfg)
        source = str(path) if path is not None else str(self.cfg["data"]["csv_path"])
        return DatasetBundle(frame=frame, split=split, report=self.report(frame, source), source=source)


class ModelService:
    """模型服务：训练、概率预测、评估、保存与加载。"""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        paths: dict[str, Path] | None = None,
    ):
        self.cfg = cfg or load_config()
        self.paths = paths or get_paths(self.cfg)
        self._trained: TrainedModel | None = None

    def train(
        self,
        split: DataSplitResult | None = None,
        save: bool = True,
    ) -> tuple[TrainedModel, dict[str, Any], DataSplitResult]:
        trained, metrics, used_split = train_from_config(
            self.cfg, self.paths, save=save, split=split
        )
        self._trained = trained
        return trained, metrics, used_split

    def load(self, force: bool = False) -> TrainedModel:
        if self._trained is None or force:
            self._trained = load_model_from_config(self.cfg)
        return self._trained

    def predict(
        self,
        frame: pd.DataFrame,
        trained: TrainedModel | None = None,
    ) -> pd.DataFrame:
        model = trained or self.load()
        return predict_proba_frame(model, frame)

    def evaluate(
        self,
        frame: pd.DataFrame,
        trained: TrainedModel | None = None,
    ) -> dict[str, Any]:
        model = trained or self.load()
        return evaluate_model(model, frame, self.cfg)

    def importance(self, trained: TrainedModel | None = None) -> pd.DataFrame:
        model = trained or self.load()
        return feature_importance_frame(model.model, model.features)

    def metrics_table(self, metrics: dict[str, Any]) -> pd.DataFrame:
        from .model import metrics_table

        return metrics_table(metrics)

    def status(self) -> dict[str, Any]:
        return model_status(self.cfg)

    @property
    def model_path(self) -> Path:
        return Path(self.paths["model_dir"]) / MODEL_FILENAME


class WSSimulator:
    """网络仿真器：四个虚拟传感节点 -> 一个网关的单跳星型逻辑仿真。"""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_config()

    def nodes(self) -> list[SensorNode]:
        return build_nodes(self.cfg)

    def simulate(
        self,
        frame: pd.DataFrame,
        loss_rate: float,
        seed: int | None = None,
        delay_min_ms: float | None = None,
        delay_max_ms: float | None = None,
        force_drop_nodes: Iterable[str] | None = None,
    ) -> SimulationResult:
        return simulate_dataframe(
            frame,
            self.cfg,
            loss_rate=loss_rate,
            seed=seed,
            delay_min_ms=delay_min_ms,
            delay_max_ms=delay_max_ms,
            force_drop_nodes=force_drop_nodes,
        )

    def statistics(self, result: SimulationResult) -> dict[str, Any]:
        return dict(result.stats)

    def statistics_table(self, result: SimulationResult) -> pd.DataFrame:
        return stats_table(result.stats)


class AlertService:
    """告警服务：验证集阈值校准、单样本评估、批量评估与日志。"""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        paths: dict[str, Path] | None = None,
    ):
        self.cfg = cfg or load_config()
        self.paths = paths or get_paths(self.cfg)
        self._thresholds: dict[str, Any] | None = None

    @property
    def log_path(self) -> Path:
        return Path(self.paths["alerts_dir"]) / "alert_log.csv"

    @property
    def log(self) -> AlertLog:
        return AlertLog(self.log_path)

    def rules(self) -> list[AlertRule]:
        return load_rules(self.cfg)

    def thresholds(self, reload: bool = False) -> dict[str, Any]:
        if self._thresholds is None or reload:
            self._thresholds = load_thresholds(self.cfg, self.paths)
        return self._thresholds

    def thresholds_frame(self) -> pd.DataFrame:
        return thresholds_table(self.thresholds())

    def calibrate(
        self,
        trained: TrainedModel,
        validation: pd.DataFrame,
    ) -> dict[str, Any]:
        self._thresholds = calibrate_and_save(
            trained, validation, self.cfg, self.paths
        )
        return self._thresholds

    def assess(
        self,
        row: pd.Series,
        probabilities: dict[str, float],
        rules: list[AlertRule] | None = None,
    ) -> AssessmentResult:
        return assess_record(
            row,
            probabilities,
            self.thresholds(),
            self.cfg,
            rules=rules if rules is not None else self.rules(),
        )

    def assess_batch(
        self,
        frame: pd.DataFrame,
        prediction: pd.DataFrame,
        source: str = "dataset",
        loss_rate: float | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        return assess_dataframe(
            frame,
            prediction,
            self.thresholds(),
            self.cfg,
            source=source,
            loss_rate=loss_rate,
            seed=seed,
        )

    def append(self, alerts: pd.DataFrame) -> Path:
        return self.log.append(alerts)

    def load_log(self) -> pd.DataFrame:
        return self.log.load()

    def filter_log(
        self,
        min_level: int = 0,
        predicted_labels: Iterable[str] | None = None,
        only_incomplete: bool = False,
    ) -> pd.DataFrame:
        return self.log.filter(
            min_level=min_level,
            predicted_labels=predicted_labels,
            only_incomplete=only_incomplete,
        )

    def export_log(self, path: str | Path) -> Path:
        return self.log.export(path)


@dataclass
class MonitorResult:
    """监测页面一次评估的完整上下文。"""

    input_frame: pd.DataFrame
    transmitted: pd.DataFrame
    prediction: pd.DataFrame
    assessment: AssessmentResult
    alert_record: pd.DataFrame
    simulation: SimulationResult | None = None
    true_label: str = ""
    simulation_enabled: bool = True
    loss_rate: float = 0.0
    seed: int = 42
    forced_nodes: list[str] = field(default_factory=list)


class MonitorPage:
    """监测页控制器，按 UML 时序图编排一次监测请求。

    顺序：选择样本 ->（可选）WSSimulator 丢包/故障 -> LightGBM 概率 ->
    AlertService 风险与三级告警 -> 页面展示 ->（可选）写入 AlertLog。
    """

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        model_service: ModelService | None = None,
        alert_service: AlertService | None = None,
        simulator: WSSimulator | None = None,
    ):
        self.cfg = cfg or load_config()
        self.model_service = model_service or ModelService(self.cfg)
        self.alert_service = alert_service or AlertService(self.cfg)
        self.simulator = simulator or WSSimulator(self.cfg)

    def evaluate(
        self,
        record: dict[str, float | int],
        sample_id: int = 999999,
        true_label: str = "",
        simulate_transfer: bool = True,
        loss_rate: float = 0.0,
        seed: int = 42,
        force_drop_nodes: Iterable[str] | None = None,
        trained: TrainedModel | None = None,
    ) -> MonitorResult:
        features = all_features(self.cfg)
        input_frame = pd.DataFrame([{"sample_id": int(sample_id), **record}])
        missing = [feature for feature in features if feature not in input_frame.columns]
        if missing:
            raise ValueError(f"手工输入缺少特征：{missing}")
        if true_label:
            input_frame[self.cfg["data"]["target"]] = true_label

        forced = sorted(set(force_drop_nodes or []))
        simulation: SimulationResult | None = None
        if simulate_transfer:
            simulation = self.simulator.simulate(
                input_frame,
                loss_rate=loss_rate,
                seed=seed,
                force_drop_nodes=forced,
            )
            transmitted = simulation.merged
        else:
            # 显式“不启用网络仿真”时直接使用完整输入，不生成虚假的丢包日志。
            transmitted = input_frame[["sample_id", *features]].copy()

        prediction = self.model_service.predict(transmitted, trained=trained)
        probabilities = {
            label: float(prediction.iloc[0].get(f"p_{label}", 0.0))
            for label in label_order(self.cfg)
        }
        assessment = self.alert_service.assess(transmitted.iloc[0], probabilities)
        alert_record = self.alert_service.assess_batch(
            transmitted,
            prediction,
            source="monitor",
            loss_rate=loss_rate if simulate_transfer else None,
            seed=seed if simulate_transfer else None,
        )
        return MonitorResult(
            input_frame=input_frame,
            transmitted=transmitted,
            prediction=prediction,
            assessment=assessment,
            alert_record=alert_record,
            simulation=simulation,
            true_label=true_label,
            simulation_enabled=simulate_transfer,
            loss_rate=float(loss_rate),
            seed=int(seed),
            forced_nodes=forced,
        )


__all__ = [
    "AlertService",
    "DataService",
    "DatasetBundle",
    "ModelService",
    "MonitorPage",
    "MonitorResult",
    "WSSimulator",
]
