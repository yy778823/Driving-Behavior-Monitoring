"""单跳星型无线传感网络（WSN）逻辑仿真。

说明：这是针对表格特征的 Python 逻辑仿真，模拟 4 个虚拟节点向 1 个网关发送
数据包、随机丢包与随机时延；它不是真实无线硬件、真实射频链路或真实网络协议
（如 IEEE 802.11/802.15.4）的测试结果。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import all_features, feature_groups


@dataclass(frozen=True)
class SensorNode:
    node_id: str
    name: str
    features: tuple[str, ...]


@dataclass
class SimulationResult:
    """一次网络仿真的领域结果：合并数据、逐包日志、统计与本次配置。"""

    merged: pd.DataFrame
    packet_log: pd.DataFrame
    stats: dict[str, Any]
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def completeness(self) -> pd.Series:
        return self.merged["feature_completeness"]

    def missing_example(self) -> pd.Series | None:
        incomplete = self.merged[~self.merged["is_complete"]]
        if incomplete.empty:
            return None
        return incomplete.iloc[0]


# 兼容旧调用方；类图与领域层统一使用 SimulationResult。
WSNResult = SimulationResult


def build_nodes(cfg: dict[str, Any]) -> list[SensorNode]:
    nodes = []
    for group in feature_groups(cfg).values():
        nodes.append(
            SensorNode(
                node_id=str(group["node_id"]),
                name=str(group["name"]),
                features=tuple(group["features"]),
            )
        )
    return nodes


def _payload(node: SensorNode, values: dict[str, Any]) -> bytes:
    return json.dumps(
        {"node_id": node.node_id, "features": values},
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def simulate_dataframe(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    loss_rate: float,
    seed: int | None = None,
    delay_min_ms: float | None = None,
    delay_max_ms: float | None = None,
    force_drop_nodes: Iterable[str] | None = None,
    sample_interval_ms: float = 100.0,
) -> SimulationResult:
    """对每一行样本模拟 4 个节点各发一个数据包。

    丢包后对应特征保持 NaN，绝不从原数据回填；因此下游模型必须使用
    LightGBM 的原生缺失值处理。标签不进入网络，只用于事后评估。
    """

    if not 0.0 <= float(loss_rate) <= 1.0:
        raise ValueError("loss_rate 必须位于 [0, 1]")
    if df.empty:
        raise ValueError("输入数据为空，无法进行网络仿真")

    features = all_features(cfg)
    nodes = build_nodes(cfg)
    node_ids = {node.node_id for node in nodes}
    forced = set(force_drop_nodes or [])
    unknown = forced - node_ids
    if unknown:
        raise ValueError(f"未知的节点 ID：{sorted(unknown)}；可选 {sorted(node_ids)}")

    rng = np.random.default_rng(int(seed) if seed is not None else int(cfg["project"]["seed"]))
    delay_min = float(cfg["wsn"]["delay_min_ms"] if delay_min_ms is None else delay_min_ms)
    delay_max = float(cfg["wsn"]["delay_max_ms"] if delay_max_ms is None else delay_max_ms)
    if delay_min < 0 or delay_max < delay_min:
        raise ValueError("时延参数必须满足 0 <= delay_min_ms <= delay_max_ms")

    data = df.reset_index(drop=True)
    sample_ids = (
        data["sample_id"].astype(int).tolist()
        if "sample_id" in data.columns
        else list(range(len(data)))
    )

    received: list[dict[str, float]] = [dict() for _ in range(len(data))]
    logs: list[dict[str, Any]] = []
    per_node = {
        node.node_id: {"node_id": node.node_id, "name": node.name, "sent": 0, "received": 0, "lost": 0}
        for node in nodes
    }
    packet_id = 0

    for row_index, (_, row) in enumerate(data.iterrows()):
        send_base = row_index * sample_interval_ms
        for node_index, node in enumerate(nodes):
            packet_id += 1
            values = {
                feature: (None if pd.isna(row[feature]) else float(row[feature]))
                for feature in node.features
            }
            payload = _payload(node, values)
            send_time = send_base + node_index * 1.0
            per_node[node.node_id]["sent"] += 1

            dropped = node.node_id in forced or bool(rng.random() < float(loss_rate))
            if dropped:
                per_node[node.node_id]["lost"] += 1
                logs.append(
                    {
                        "packet_id": packet_id,
                        "sample_id": sample_ids[row_index],
                        "node_id": node.node_id,
                        "node_name": node.name,
                        "send_time_ms": round(send_time, 3),
                        "receive_time_ms": np.nan,
                        "delay_ms": np.nan,
                        "status": "dropped",
                        "payload_bytes": len(payload),
                        "n_features": len(node.features),
                        "features": ", ".join(node.features),
                    }
                )
                continue

            delay = float(rng.uniform(delay_min, delay_max))
            receive_time = send_time + delay
            per_node[node.node_id]["received"] += 1
            for feature, value in values.items():
                if value is not None:
                    received[row_index][feature] = value
            logs.append(
                {
                    "packet_id": packet_id,
                    "sample_id": sample_ids[row_index],
                    "node_id": node.node_id,
                    "node_name": node.name,
                    "send_time_ms": round(send_time, 3),
                    "receive_time_ms": round(receive_time, 3),
                    "delay_ms": round(delay, 3),
                    "status": "received",
                    "payload_bytes": len(payload),
                    "n_features": len(node.features),
                    "features": ", ".join(node.features),
                }
            )

    merged = pd.DataFrame(
        [{feature: sample.get(feature, np.nan) for feature in features} for sample in received],
        columns=features,
    )
    merged.insert(0, "sample_id", sample_ids)
    merged["missing_count"] = merged[features].isna().sum(axis=1).astype(int)
    merged["feature_completeness"] = 1.0 - merged["missing_count"] / len(features)
    merged["is_complete"] = merged["missing_count"] == 0
    for node in nodes:
        merged[f"node_{node.node_id}_received"] = [
            1 if all(pd.notna(sample.get(f, np.nan)) for f in node.features) else 0
            for sample in received
        ]

    log_frame = pd.DataFrame(logs)
    sent = len(log_frame)
    received_count = int((log_frame["status"] == "received").sum())
    lost = sent - received_count
    delays = log_frame.loc[log_frame["status"] == "received", "delay_ms"].astype(float)
    complete_samples = int(merged["is_complete"].sum())

    stats: dict[str, Any] = {
        "n_samples": int(len(merged)),
        "n_nodes": len(nodes),
        "packets_sent": int(sent),
        "packets_received": received_count,
        "packets_lost": int(lost),
        "pdr": float(received_count / sent) if sent else 0.0,
        "actual_loss_rate": float(lost / sent) if sent else 0.0,
        "configured_loss_rate": float(loss_rate),
        "avg_delay_ms": float(delays.mean()) if len(delays) else 0.0,
        "min_delay_ms": float(delays.min()) if len(delays) else 0.0,
        "max_delay_ms": float(delays.max()) if len(delays) else 0.0,
        "configured_delay_range_ms": [delay_min, delay_max],
        "complete_samples": complete_samples,
        "complete_sample_rate": float(complete_samples / len(merged)) if len(merged) else 0.0,
        "mean_feature_completeness": float(merged["feature_completeness"].mean()),
        "avg_missing_features": float(merged["missing_count"].mean()),
        "seed": int(seed) if seed is not None else int(cfg["project"]["seed"]),
        "per_node": per_node,
    }
    for node in nodes:
        counts = per_node[node.node_id]
        counts["pdr"] = counts["received"] / counts["sent"] if counts["sent"] else 0.0
        counts["node_complete_rate"] = float(merged[f"node_{node.node_id}_received"].mean())

    return SimulationResult(
        merged=merged,
        packet_log=log_frame,
        stats=stats,
        config={
            "loss_rate": float(loss_rate),
            "delay_min_ms": delay_min,
            "delay_max_ms": delay_max,
            "seed": int(seed) if seed is not None else int(cfg["project"]["seed"]),
            "nodes": [
                {"node_id": node.node_id, "name": node.name, "features": list(node.features)}
                for node in nodes
            ],
            "force_drop_nodes": sorted(forced),
        },
    )


def stats_table(stats: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("数据包发送数", stats["packets_sent"]),
            ("数据包接收数", stats["packets_received"]),
            ("数据包丢失数", stats["packets_lost"]),
            ("数据包投递率 PDR", f"{stats['pdr'] * 100:.2f}%"),
            ("实际丢包率", f"{stats['actual_loss_rate'] * 100:.2f}%"),
            ("平均传输时延", f"{stats['avg_delay_ms']:.2f} ms"),
            ("完整样本数", stats["complete_samples"]),
            ("完整样本率", f"{stats['complete_sample_rate'] * 100:.2f}%"),
            ("平均特征完整度", f"{stats['mean_feature_completeness'] * 100:.2f}%"),
        ],
        columns=["指标", "数值"],
    )
