"""日内因子 —— 分时反包、低开高走，得分归一化到 0-1"""

import numpy as np


def intraday_reversal_score(
    open_pct: float, current_pct: float, day_low_pct: float
) -> float:
    """分时反包因子：从日内低点反弹的强度

    open_pct: 开盘涨跌幅
    current_pct: 当前涨跌幅
    day_low_pct: 日内最低点涨跌幅
    """
    # 反弹幅度 = 当前涨幅 - 日内最低涨幅
    rebound = current_pct - day_low_pct
    # 使用 sigmoid 映射，反弹幅度越大得分越高
    score = 1.0 / (1.0 + np.exp(-50 * (rebound - 0.03)))
    return round(float(score), 4)


def low_open_high_walk_score(open_pct: float, current_pct: float) -> float:
    """低开高走因子：从低开到走高的强度

    open_pct: 开盘涨跌幅（负值表示低开）
    current_pct: 当前涨跌幅
    """
    # 从开盘到当前的涨幅
    walk = current_pct - open_pct
    # sigmoid 映射，走强幅度越大得分越高
    score = 1.0 / (1.0 + np.exp(-40 * (walk - 0.01)))
    return round(float(score), 4)
