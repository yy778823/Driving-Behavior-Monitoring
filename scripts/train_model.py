"""命令行训练入口：读取数据、训练 LightGBM、校准告警阈值并保存产物。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alerts import thresholds_table  # noqa: E402
from src.config import get_paths, load_config  # noqa: E402
from src.model import metrics_table, train_from_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None, help="覆盖 config 中的 CSV 路径")
    parser.add_argument("--no-save", action="store_true", help="只训练，不写模型与指标文件")
    args = parser.parse_args()

    cfg = load_config()
    if args.data:
        cfg["data"]["csv_path"] = args.data
    paths = get_paths(cfg)
    trained, metrics, split = train_from_config(cfg, paths, save=not args.no_save)

    print(f"数据文件：{cfg['data']['csv_path']}")
    print(f"划分：train={len(split.train)} validation={len(split.validation)} test={len(split.test)}")
    print(f"最佳迭代：{trained.model.best_iteration_} / {trained.model.n_estimators}")
    print("\n指标：")
    print(metrics_table(metrics["test"]).to_string(index=False))
    print("\n各类别测试集指标：")
    print(json.dumps(metrics["test"]["per_class"], ensure_ascii=False, indent=2))

    threshold_path = paths["model_dir"] / "alert_thresholds.json"
    if threshold_path.exists():
        print("\n验证集校准得到的告警阈值：")
        payload = json.loads(threshold_path.read_text(encoding="utf-8"))
        print(thresholds_table(payload).to_string(index=False))
    print("\n产物目录：", paths["artifacts"])


if __name__ == "__main__":
    main()
