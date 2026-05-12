"""技术因子 —— RSI，得分归一化到 0-1"""

import pandas as pd
import numpy as np


def calc_rsi(prices: pd.Series, period: int = 14) -> float:
    """计算RSI（相对强弱指标），使用Wilder指数平滑"""
    if len(prices) < period + 1:
        return np.nan
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    # Wilder平滑：初始值用SMA，之后指数平滑
    avg_gain = gain.iloc[1:period + 1].mean()
    avg_loss = loss.iloc[1:period + 1].mean()
    for i in range(period + 1, len(gain)):
        avg_gain = (avg_gain * (period - 1) + gain.iloc[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss.iloc[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100 - 100 / (1 + rs))


def rsi_factor_score(rsi_value: float) -> float:
    """RSI因子得分：RSI越低（超卖）得分越高，归一到0-1

    RSI = 20 → 得分 ≈ 0.75
    RSI = 50 → 得分 ≈ 0.5
    RSI = 80 → 得分 ≈ 0.25
    """
    if pd.isna(rsi_value):
        return 0.5
    # RSI < 35 超卖倾向高分，RSI > 65 超买倾向低分
    score = 1.0 - (rsi_value / 100.0)
    return max(0.0, min(1.0, score))
