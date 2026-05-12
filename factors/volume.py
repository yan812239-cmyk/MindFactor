"""量价因子 —— 量比、换手率，得分归一化到 0-1"""

import numpy as np


def volume_ratio_score(volume_ratio: float) -> float:
    """量比因子得分：量比越大得分越高

    量比 = 3 → 得分 ≈ 0.75
    量比 = 5 → 得分 ≈ 0.88
    量比 = 1 → 得分 ≈ 0.5
    """
    # sigmoid 映射：(0, 10) → (0, 1)
    score = 1.0 / (1.0 + np.exp(-0.5 * (volume_ratio - 2.0)))
    return round(float(score), 4)


def turnover_score(turnover_rate: float) -> float:
    """换手率因子得分：换手率越高得分越高

    换手率 5% → 得分 ≈ 0.62
    换手率 10% → 得分 ≈ 0.88
    换手率 2% → 得分 ≈ 0.27
    """
    # sigmoid 映射：(0, 0.15) → (0, 1)
    score = 1.0 / (1.0 + np.exp(-30 * (turnover_rate - 0.05)))
    return round(float(score), 4)
