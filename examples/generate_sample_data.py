"""生成三座泵站的巡检样例数据（仅用于演示）。

特征 x（4 维）：轴承振动有效值、振动峰值、转速、轴承温度；
目标 y：下一巡检周期振动预测值（线性关系 + 噪声）。
各站数据独立生成、默认留在站端目录，不上传平台。

用法：
    python examples/generate_sample_data.py --out examples/data
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

FEATURES = ["vibration_rms", "vibration_peak", "rpm", "bearing_temp"]

# 公共的“真实”模型骨架，各站在此基础上叠加本地偏移，
# 使联邦加权平均优于任何单站模型
TRUE_W = np.array([0.42, 0.18, 0.0012, 0.035])
TRUE_B = 0.55

STATIONS = {
    "PS-01": {"n": 120, "bias": np.array([0.03, -0.01, 0.0, 0.005]), "noise": 0.25},
    "PS-02": {"n": 160, "bias": np.array([-0.02, 0.02, 0.0004, -0.004]), "noise": 0.30},
    "PS-03": {"n": 90, "bias": np.array([0.01, 0.0, -0.0003, 0.008]), "noise": 0.35},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    for sid, cfg in STATIONS.items():
        n = cfg["n"]
        X = np.column_stack([
            rng.normal(2.8, 0.7, n),     # 振动有效值
            rng.normal(6.5, 1.4, n),     # 振动峰值
            rng.normal(1480, 40, n),     # 转速
            rng.normal(62.0, 6.0, n),    # 轴承温度
        ])
        y = X @ (TRUE_W + cfg["bias"]) + TRUE_B + rng.normal(0, cfg["noise"], n)
        path = out / f"{sid}_inspection.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(FEATURES + ["y_next"])
            for row_x, yv in zip(X, y):
                writer.writerow([f"{v:.6f}" for v in row_x] + [f"{yv:.6f}"])
        print(f"{sid}: 写入 {n} 条巡检样本 -> {path}")
    return 0


if __name__ == "__main__" and __package__ is None:
    sys.exit(main())
