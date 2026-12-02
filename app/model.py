"""振动预测模型定义与权重处理。

模型：对 4 个振动特征做线性回归
    y = W · x + b
权重载体为 NumPy ``.npz``，结构键固定为：
    structure: STRUCTURE_KEY   —— 结构标识，防止异结构权重混入
    W:         float64 (4,)
    b:         float64 ()
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

STRUCTURE_KEY = "vib-linreg-v1"
N_FEATURES = 4


class WeightFormatError(ValueError):
    """权重文件格式或结构不符合约定。"""


@dataclass(frozen=True)
class ModelWeights:
    """同结构模型权重。"""

    W: np.ndarray
    b: float

    def to_npz_bytes(self) -> bytes:
        """序列化为 .npz 字节。"""
        buf = io.BytesIO()
        np.savez(buf, structure=np.array(STRUCTURE_KEY), W=self.W.astype(np.float64),
                 b=np.array(float(self.b), dtype=np.float64))
        return buf.getvalue()

    def as_dict(self) -> dict:
        return {"W": [round(float(v), 6) for v in self.W], "b": round(float(self.b), 6)}


def initial_weights(seed: int = 20261202) -> ModelWeights:
    """平台初始下发权重（确定性小随机值，避免全零梯度问题）。"""
    rng = np.random.default_rng(seed)
    return ModelWeights(W=rng.normal(0.0, 0.1, size=N_FEATURES), b=0.0)


def parse_weights(data: bytes) -> ModelWeights:
    """解析并严格校验站点上报的权重文件。"""
    if not data:
        raise WeightFormatError("权重文件为空")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            required = {"structure", "W", "b"}
            missing = required.difference(npz.files)
            if missing:
                raise WeightFormatError(f"权重缺少字段: {sorted(missing)}")
            structure = np.asarray(npz["structure"]).tolist()
            if isinstance(structure, bytes):
                structure = structure.decode("utf-8")
            if structure != STRUCTURE_KEY:
                raise WeightFormatError(
                    f"模型结构不匹配: 得到 {structure!r}，要求 {STRUCTURE_KEY!r}")
            W = np.asarray(npz["W"], dtype=np.float64)
            b = np.asarray(npz["b"], dtype=np.float64)
    except WeightFormatError:
        raise
    except Exception as exc:  # np.load 对损坏文件会抛各种异常
        raise WeightFormatError(f"权重文件无法解析: {exc}") from exc

    if W.shape != (N_FEATURES,):
        raise WeightFormatError(f"W 形状应为 ({N_FEATURES},)，实际为 {W.shape}")
    if b.shape != ():
        raise WeightFormatError(f"b 应为标量，实际形状为 {b.shape}")
    if not np.isfinite(W).all() or not np.isfinite(b).all():
        raise WeightFormatError("权重包含 NaN 或无穷大")
    return ModelWeights(W=W, b=float(b.item()))


def weighted_average(items: list[tuple[ModelWeights, int]]) -> ModelWeights:
    """按样本数加权平均。

    :param items: ``(权重, 样本数)`` 列表，至少一项，样本数为正整数。
    """
    if not items:
        raise ValueError("没有可合并的权重")
    total_n = sum(n for _, n in items)
    if total_n <= 0:
        raise ValueError("样本数之和必须为正")
    W_acc = np.zeros(N_FEATURES, dtype=np.float64)
    b_acc = 0.0
    for w, n in items:
        ratio = n / total_n
        W_acc += w.W * ratio
        b_acc += w.b * ratio
    return ModelWeights(W=W_acc, b=b_acc)


def fit_local(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> ModelWeights:
    """基于本地巡检样本训练同结构线性模型（岭回归闭式解）。

    样本不出站，仅把返回的权重上报平台。
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"X 形状应为 (n, {N_FEATURES})")
    if y.shape != (X.shape[0],):
        raise ValueError("y 长度与样本数不一致")
    # 增广列把偏置并入最小二乘
    A = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    reg = ridge * np.eye(N_FEATURES + 1)
    reg[-1, -1] = 0.0  # 偏置不正则化
    theta = np.linalg.solve(A.T @ A + reg, A.T @ y)
    return ModelWeights(W=theta[:N_FEATURES], b=float(theta[N_FEATURES]))
