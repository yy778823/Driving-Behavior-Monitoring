"""实时驾驶控制台的闭环仿真与逐帧推理引擎。

这个模块做两件事：

1. **车辆动力学仿真**：把踏板的三态输入（加速 / 滑行 / 刹车）、方向盘、
   目标跟车距离和手机使用状态，积分成 10 个遥测特征（车速、加速度、制动
   压力、油门、方向盘、车道偏移、跟车距离、反应时间等）。数值范围对齐
   数据集 ``data/Driver_Behavior.csv`` 的实际分布，避免把明显落在训练分布
   之外的样本送进模型。

2. **逐帧推理编排**：每一帧先把特征封装成一条样本，交给现有的
   ``WSSimulator`` 做四节点单跳丢包/时延仿真（丢包特征保留 NaN，不回填），
   再交给 ``ModelService`` 的 LightGBM 输出三类概率，最后交给
   ``AlertService`` 计算风险评分与三级告警。

重要说明（与项目整体口径一致）：

- 这是 **Python 表格数据的逻辑仿真**，不是真实车辆动力学，也不是真实
  无线传感网络硬件或协议测试；
- 风险评分 ``R = P(Aggressive) + P(Distracted)`` 只表示模型对风险行为
  类别的预测倾向，**不代表事故概率**；
- 告警阈值来自验证集校准（或配置中的后备阈值），属于仿真配置，不是
  正式道路安全标准。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .alerts import LEVEL_LABELS
from .services import AlertService, ModelService, WSSimulator

# 数据集中的 10 个特征，顺序与 config.yaml 的 features 一致。
FEATURES: tuple[str, ...] = (
    "speed_kmph",
    "accel_x",
    "accel_y",
    "brake_pressure",
    "steering_angle",
    "throttle",
    "lane_deviation",
    "phone_usage",
    "headway_distance",
    "reaction_time",
)

PEDALS: tuple[str, ...] = ("accelerate", "coast", "brake")
PEDAL_LABELS: dict[str, str] = {
    "accelerate": "加速",
    "coast": "滑行",
    "brake": "刹车",
}

# 特征的可解释范围（来自数据集实际 min/max，略微放宽以容纳仿真噪声）。
FEATURE_LIMITS: dict[str, tuple[float, float]] = {
    "speed_kmph": (0.0, 140.0),
    "accel_x": (-0.95, 5.31),
    "accel_y": (-0.48, 1.66),
    "brake_pressure": (0.0, 100.0),
    "steering_angle": (-59.99, 53.43),
    "throttle": (20.0, 100.0),
    "lane_deviation": (0.0, 2.43),
    "phone_usage": (0.0, 1.0),
    "headway_distance": (5.0, 50.0),
    "reaction_time": (0.4, 2.0),
}


def clamp(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def _approach(current: float, target: float, max_delta: float) -> float:
    """让 current 以 max_delta 的步长逼近 target。"""

    if target > current:
        return min(target, current + max_delta)
    return max(target, current - max_delta)


@dataclass
class VehicleState:
    """一帧车辆遥测状态（10 个特征）。"""

    speed_kmph: float = 60.0
    accel_x: float = 0.0
    accel_y: float = 0.0
    brake_pressure: float = 0.0
    steering_angle: float = 0.0
    throttle: float = 20.0
    lane_deviation: float = 0.45
    phone_usage: int = 0
    headway_distance: float = 26.0
    reaction_time: float = 0.9

    def to_frame(self, sample_id: int = 100000) -> pd.DataFrame:
        row = {"sample_id": int(sample_id)}
        for name in FEATURES:
            row[name] = float(getattr(self, name))
        return pd.DataFrame([row], columns=["sample_id", *FEATURES])

    def snapshot(self) -> "VehicleState":
        return replace(self)


def step_dynamics(
    state: VehicleState,
    pedal: str = "coast",
    steering: float = 0.0,
    headway_target: float = 26.0,
    phone: bool = False,
    rng: np.random.Generator | None = None,
    dt: float = 0.2,
) -> VehicleState:
    """按一帧输入推进车辆状态，返回同一个被修改的 state。

    动力学刻意做得简单、可解释：
    - 油门/制动压力以一阶惯性逼近目标值；
    - 纵向加速度 = 油门驱动力 - 制动力 - 滚阻 - 风阻；
    - 车速按 ``Δv = a·dt`` 积分（km/h 与 m/s² 的 3.6 换算）；
    - 车道偏移跟方向盘走，跟车距离朝目标值靠拢；
    - 使用手机时反应时间从约 0.9 s 抬到约 1.6 s。
    """

    rng = rng if rng is not None else np.random.default_rng(42)
    pedal = pedal if pedal in PEDALS else "coast"

    throttle_target = 100.0 if pedal == "accelerate" else 20.0
    brake_target = 80.0 if pedal == "brake" else 0.0

    state.throttle = _approach(state.throttle, throttle_target, 55.0 * dt)
    state.brake_pressure = _approach(state.brake_pressure, brake_target, 60.0 * dt)
    state.steering_angle = _approach(
        state.steering_angle,
        clamp(steering, *FEATURE_LIMITS["steering_angle"]),
        90.0 * dt,
    )

    drive = max(0.0, state.throttle - 20.0) / 80.0 * 3.4
    braking = state.brake_pressure / 100.0 * 4.4
    rolling = 0.55
    drag = max(0.0, state.speed_kmph - 60.0) * 0.010
    if pedal == "coast":
        # 滑行 = 保持当前车速：不加速、不刹车，也不做滑行减速。
        accel = 0.0
    else:
        accel = drive - braking - rolling - drag

    state.speed_kmph = clamp(
        state.speed_kmph + accel * dt * 3.6, *FEATURE_LIMITS["speed_kmph"]
    )
    state.accel_x = clamp(
        accel + float(rng.normal(0.0, 0.04)), *FEATURE_LIMITS["accel_x"]
    )
    state.accel_y = clamp(
        0.035 * (state.steering_angle / 50.0) * (state.speed_kmph / 100.0)
        + float(rng.normal(0.0, 0.02)),
        *FEATURE_LIMITS["accel_y"],
    )

    lane_target = clamp(
        0.18 + abs(state.steering_angle) / 50.0 * 2.0,
        *FEATURE_LIMITS["lane_deviation"],
    )
    state.lane_deviation = _approach(state.lane_deviation, lane_target, 0.55 * dt)
    state.headway_distance = _approach(
        state.headway_distance,
        clamp(headway_target, *FEATURE_LIMITS["headway_distance"]),
        6.0 * dt,
    )

    state.phone_usage = 1 if phone else 0
    reaction_base = 1.6 if phone else 0.9
    state.reaction_time = clamp(
        reaction_base + float(rng.normal(0.0, 0.03)),
        *FEATURE_LIMITS["reaction_time"],
    )
    return state


def level_from_risk(risk: float, thresholds: dict[str, Any]) -> int:
    """按验证集校准阈值把风险评分映射到 0-3 级。"""

    if risk >= float(thresholds["level3"]):
        return 3
    if risk >= float(thresholds["level2"]):
        return 2
    if risk >= float(thresholds["level1"]):
        return 1
    return 0


@dataclass
class ConsoleFrame:
    """一帧实时推理的完整结果（供 UI 渲染）。"""

    tick: int
    state: VehicleState
    predicted_label: str
    p_safe: float
    p_aggressive: float
    p_distracted: float
    risk_raw: float
    risk_score: float
    level: int
    level_label: str
    reasons: list[str]
    triggered_rules: list[str]
    missing_features: list[str]
    completeness: float
    pdr: float
    delay_ms: float
    complete_rate: float
    packets_sent: int
    packets_received: int
    packets_lost: int
    paused: bool = False


class RealtimeEngine:
    """把车辆仿真、LightGBM、WSN 丢包和告警串成一条实时链路。"""

    def __init__(self, cfg: dict[str, Any], paths: dict[str, Any] | None = None):
        self.cfg = cfg
        self.paths = paths
        self.model_service = ModelService(cfg, paths)
        self.simulator = WSSimulator(cfg)
        self.alert_service = AlertService(cfg, paths)

        self.model_mtime: float = 0.0
        self.paused: bool = False
        self.dt: float = 0.2
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.state = VehicleState()
        self.tick = 0
        self.risk_smooth = 0.0
        self.level = 0
        self._last_level = 0
        self._up_streak = 0
        self._down_streak = 0
        self.history: deque[dict[str, float]] = deque(maxlen=50)
        self.events: list[dict[str, Any]] = []
        self.sent = 0
        self.received = 0
        self.lost = 0
        self.delay_total = 0.0
        self.complete_frames = 0
        self.frames = 0
        self.trained = None
        self.thresholds = self.alert_service.thresholds()
        self.rules = self.alert_service.rules()
        self.last_frame: ConsoleFrame | None = None
        self.last_alert_record: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    def load_model(self) -> None:
        if self.trained is None:
            self.trained = self.model_service.load()

    def step(
        self,
        pedal: str = "coast",
        steering: float = 0.0,
        headway_target: float = 26.0,
        phone: bool = False,
        loss_rate: float = 0.0,
        seed: int = 42,
        force_drop_nodes: Iterable[str] | None = None,
    ) -> ConsoleFrame:
        """推进一帧：动力学 -> 打包/丢包 -> 概率 -> 风险/告警。"""

        self.load_model()
        self.thresholds = self.alert_service.thresholds()
        self.tick += 1

        rng = np.random.default_rng(int(seed) + self.tick)
        step_dynamics(
            self.state,
            pedal=pedal,
            steering=float(steering),
            headway_target=float(headway_target),
            phone=bool(phone),
            rng=rng,
            dt=self.dt,
        )

        frame = self.state.to_frame(sample_id=100000 + self.tick)
        simulation = self.simulator.simulate(
            frame,
            loss_rate=float(loss_rate),
            seed=int(seed) + self.tick,
            force_drop_nodes=list(force_drop_nodes or []),
        )
        merged = simulation.merged
        prediction = self.model_service.predict(merged, trained=self.trained)

        row = merged.iloc[0]
        pred = prediction.iloc[0]
        # AlertService 约定使用不带 p_ 前缀的类别名计算 R。
        probabilities = {
            "Safe": float(pred["p_Safe"]),
            "Aggressive": float(pred["p_Aggressive"]),
            "Distracted": float(pred["p_Distracted"]),
        }
        assessment = self.alert_service.assess(
            row, probabilities, rules=self.rules
        )
        self.last_alert_record = self.alert_service.assess_batch(
            merged,
            prediction,
            source="console",
            loss_rate=float(loss_rate),
            seed=int(seed) + self.tick,
        )

        risk_raw = float(assessment.risk_score)
        alpha = 0.3
        if self.tick == 1:
            self.risk_smooth = risk_raw
        else:
            self.risk_smooth = (1.0 - alpha) * self.risk_smooth + alpha * risk_raw

        model_level = level_from_risk(self.risk_smooth, self.thresholds)
        candidate = max(model_level, int(assessment.rule_level))

        # 等级滞回：升档连续 2 帧、降档连续 4 帧才切换，避免边界抖动。
        if candidate > self.level:
            self._up_streak += 1
            self._down_streak = 0
            if self._up_streak >= 2:
                self.level = candidate
                self._up_streak = 0
        elif candidate < self.level:
            self._down_streak += 1
            self._up_streak = 0
            if self._down_streak >= 4:
                self.level = candidate
                self._down_streak = 0
        else:
            self._up_streak = 0
            self._down_streak = 0

        stats = simulation.stats
        sent = int(stats.get("packets_sent", 0))
        received = int(stats.get("packets_received", 0))
        lost = int(stats.get("packets_lost", 0))
        avg_delay = float(stats.get("avg_delay_ms", 0.0))
        self.sent += sent
        self.received += received
        self.lost += lost
        self.delay_total += avg_delay * received
        self.frames += 1
        if stats.get("complete_samples", 0):
            self.complete_frames += 1

        completeness = float(row.get("feature_completeness", 1.0))
        missing = list(assessment.missing_features)

        self.history.append(
            {
                "tick": float(self.tick),
                "speed": float(self.state.speed_kmph),
                "risk": float(self.risk_smooth),
            }
        )

        if self.level != self._last_level:
            self.events.append(
                {
                    "tick": self.tick,
                    "time": pd.Timestamp.now().strftime("%H:%M:%S"),
                    "level": self.level,
                    "level_label": LEVEL_LABELS[self.level],
                    "risk": round(self.risk_smooth, 3),
                    "predicted": str(pred["predicted_label"]),
                    "reasons": "；".join(assessment.reasons) or "—",
                    "completeness": f"{completeness * 100:.0f}%",
                }
            )
            self.events = self.events[-40:]
            self._last_level = self.level

        frame_result = ConsoleFrame(
            tick=self.tick,
            state=self.state.snapshot(),
            predicted_label=str(pred["predicted_label"]),
            p_safe=probabilities["Safe"],
            p_aggressive=probabilities["Aggressive"],
            p_distracted=probabilities["Distracted"],
            risk_raw=risk_raw,
            risk_score=self.risk_smooth,
            level=self.level,
            level_label=LEVEL_LABELS[self.level],
            reasons=list(assessment.reasons),
            triggered_rules=list(assessment.triggered_rules),
            missing_features=missing,
            completeness=completeness,
            pdr=self.received / max(self.sent, 1),
            delay_ms=self.delay_total / max(self.received, 1),
            complete_rate=self.complete_frames / max(self.frames, 1),
            packets_sent=self.sent,
            packets_received=self.received,
            packets_lost=self.lost,
            paused=self.paused,
        )
        self.last_frame = frame_result
        return frame_result

    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "sent": self.sent,
            "received": self.received,
            "lost": self.lost,
            "pdr": self.received / max(self.sent, 1),
            "delay_ms": self.delay_total / max(self.received, 1),
            "complete_rate": self.complete_frames / max(self.frames, 1),
            "level": self.level,
            "risk": self.risk_smooth,
        }
