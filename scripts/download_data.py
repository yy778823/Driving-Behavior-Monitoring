"""下载指定 Kaggle 车辆遥测数据集，并核验实际字段。

使用 Kaggle 公开数据集下载接口（无需登录即可访问该数据集）。
如果网络不可用，请手动下载 CSV 放到 data/Driver_Behavior.csv。
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

DATASET = "sonalshinde123/vehicle-telemetry-for-driver-behavior-analysis"
URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"


def download(force: bool = False) -> Path:
    cfg = load_config()
    target = ROOT / cfg["data"]["csv_path"]
    if target.exists() and not force:
        print(f"数据已存在：{target}（使用 --force 重新下载）")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)

    print(f"下载 {URL} …")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read()
    print(f"下载完成：{len(payload):,} 字节")

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError(f"压缩包内没有 CSV：{archive.namelist()}")
        member = max(csv_members, key=lambda name: archive.getinfo(name).file_size)
        target.write_bytes(archive.read(member))
        print(f"已解压 {member} -> {target}")

    frame = pd.read_csv(target)
    print(f"实际结构：{frame.shape[0]:,} 行 × {frame.shape[1]} 列")
    print(f"字段：{list(frame.columns)}")
    if "behavior_label" in frame.columns:
        print("标签分布：")
        print(frame["behavior_label"].value_counts().to_string())
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="即使文件存在也重新下载")
    args = parser.parse_args()
    download(force=args.force)


if __name__ == "__main__":
    main()
