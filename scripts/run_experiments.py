"""命令行实验入口：实验一（分类）、实验二（丢包鲁棒性）、实验三（缺失与告警）。

示例：
    python scripts/run_experiments.py --only 1 2 3
    python scripts/run_experiments.py --only 2 --loss-rates 0 0.1 0.3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_paths, load_config  # noqa: E402
from src.data import load_dataset, split_dataset  # noqa: E402
from src.experiments import (  # noqa: E402
    run_all_experiments,
    run_experiment_1,
    run_experiment_2,
    run_experiment_3,
    write_experiment_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=["1", "2", "3", "all"], default=["all"])
    parser.add_argument("--loss-rates", nargs="+", type=float, default=None,
                        help="覆盖 config 中的丢包率，例如 0 0.05 0.1 0.2")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="覆盖网络随机种子")
    parser.add_argument("--data", type=str, default=None, help="覆盖 config 中的 CSV 路径")
    args = parser.parse_args()

    cfg = load_config()
    if args.data:
        cfg["data"]["csv_path"] = args.data
    if args.loss_rates:
        cfg["wsn"]["loss_rates"] = args.loss_rates
    if args.seeds:
        cfg["wsn"]["seeds"] = args.seeds
    paths = get_paths(cfg)

    selected = {"1", "2", "3"} if "all" in args.only else set(args.only)
    if selected == {"1", "2", "3"}:
        combined = run_all_experiments(cfg, paths)
        results = {
            "experiment_1": combined["exp1"],
            "experiment_2": combined["exp2"],
            "experiment_3": combined["exp3"],
            "manifest_path": str(combined["manifest_path"]),
        }
    else:
        results = {}
        if "1" in selected:
            results["experiment_1"] = run_experiment_1(cfg, paths)
        if "2" in selected:
            results["experiment_2"] = run_experiment_2(cfg, paths)
        if "3" in selected:
            results["experiment_3"] = run_experiment_3(cfg, paths)

        metrics_path = Path(paths["metrics_dir"]) / "model_metrics.json"
        model_metrics = None
        if metrics_path.exists():
            model_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        split = split_dataset(load_dataset(cfg), cfg)
        manifest_path = write_experiment_manifest(
            cfg, paths, split, model_metrics, sorted(selected)
        )
        results["manifest_path"] = str(manifest_path)

    print(json.dumps(
        {
            key: ({k: str(v) for k, v in value.items()} if isinstance(value, dict) else value)
            for key, value in results.items()
        },
        ensure_ascii=False,
        indent=2,
    ))
    print("\n实验产物目录：", paths["experiments_dir"])


if __name__ == "__main__":
    main()
