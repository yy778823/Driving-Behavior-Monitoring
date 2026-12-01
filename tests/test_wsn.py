"""无线传感网络逻辑仿真测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import all_features
from src.wsn import build_nodes, simulate_dataframe, stats_table


def test_four_nodes_cover_all_features(cfg):
    nodes = build_nodes(cfg)
    assert len(nodes) == 4
    covered = [feature for node in nodes for feature in node.features]
    assert sorted(covered) == sorted(all_features(cfg))


def test_zero_loss_receives_everything(synthetic_df, cfg):
    result = simulate_dataframe(synthetic_df, cfg, loss_rate=0.0, seed=42)
    stats = result.stats
    assert stats["packets_sent"] == len(synthetic_df) * 4
    assert stats["packets_received"] == stats["packets_sent"]
    assert stats["packets_lost"] == 0
    assert stats["pdr"] == 1.0
    assert stats["complete_sample_rate"] == 1.0
    assert result.merged["missing_count"].sum() == 0
    assert not result.merged["is_complete"].eq(False).any()
    assert len(result.packet_log) == stats["packets_sent"]


def test_loss_keeps_missing_values_without_recovery(synthetic_df, cfg):
    result = simulate_dataframe(synthetic_df, cfg, loss_rate=0.4, seed=7)
    stats = result.stats
    assert stats["packets_lost"] > 0
    assert stats["pdr"] < 1.0
    assert stats["complete_sample_rate"] < 1.0
    assert result.merged["missing_count"].max() > 0
    # 缺失只能是 NaN，不能出现被原始数据回填的值
    missing_positions = result.merged["missing_count"] > 0
    assert result.merged.loc[missing_positions, "is_complete"].eq(False).all()

    # 收到的特征值必须与原始数据一致，未收到则为 NaN
    original = synthetic_df.set_index("sample_id")
    merged = result.merged.set_index("sample_id")
    for node in build_nodes(cfg):
        received_mask = merged[f"node_{node.node_id}_received"].eq(1)
        for feature in node.features:
            values = merged.loc[received_mask, feature]
            expected = original.loc[values.index, feature]
            np.testing.assert_allclose(values.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_simulation_reproducible_with_same_seed(synthetic_df, cfg):
    first = simulate_dataframe(synthetic_df, cfg, loss_rate=0.2, seed=123)
    second = simulate_dataframe(synthetic_df, cfg, loss_rate=0.2, seed=123)
    assert first.stats["packets_lost"] == second.stats["packets_lost"]
    assert first.merged["missing_count"].tolist() == second.merged["missing_count"].tolist()
    assert first.packet_log["status"].tolist() == second.packet_log["status"].tolist()


def test_different_seed_changes_drop_pattern(synthetic_df, cfg):
    first = simulate_dataframe(synthetic_df, cfg, loss_rate=0.3, seed=1)
    second = simulate_dataframe(synthetic_df, cfg, loss_rate=0.3, seed=2)
    assert first.packet_log["status"].tolist() != second.packet_log["status"].tolist()


def test_forced_node_failure(synthetic_df, cfg):
    result = simulate_dataframe(
        synthetic_df, cfg, loss_rate=0.0, seed=5, force_drop_nodes=["N4"]
    )
    assert result.stats["per_node"]["N4"]["received"] == 0
    assert result.stats["per_node"]["N4"]["pdr"] == 0.0
    assert result.merged["node_N4_received"].eq(0).all()
    for feature in ("phone_usage", "reaction_time"):
        assert result.merged[feature].isna().all()


def test_invalid_loss_rate(synthetic_df, cfg):
    with pytest.raises(ValueError, match="loss_rate"):
        simulate_dataframe(synthetic_df, cfg, loss_rate=1.5, seed=1)


def test_stats_table_has_expected_rows(synthetic_df, cfg):
    stats = simulate_dataframe(synthetic_df, cfg, loss_rate=0.1, seed=3).stats
    table = stats_table(stats)
    assert {"指标", "数值"}.issubset(table.columns)
    assert len(table) >= 8
