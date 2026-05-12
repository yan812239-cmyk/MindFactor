"""动量因子 —— 20日/60日涨幅排名，得分归一化到 0-1"""

import pandas as pd
import numpy as np


def normalize_rank(returns: pd.Series) -> pd.Series:
    """将收益率序列按排名归一化到 0-1 之间"""
    if len(returns) == 0:
        return returns
    ranked = returns.rank()
    n = len(returns)
    if n == 1:
        return pd.Series([0.5], index=returns.index)
    return (ranked - 1) / (n - 1)


def _momentum_score(prices: pd.Series, window: int) -> float:
    """计算单只股票的动量得分（基于窗口期收益率，归一化到 0-1）"""
    if len(prices) < window + 1:
        return 0.0
    ret = prices.iloc[-1] / prices.iloc[-(window + 1)] - 1
    # 将收益率映射到 [0, 1]：return 在 [-0.5, 0.5] 区间线性映射
    return max(0.0, min(1.0, ret + 0.5))


def momentum_20d(prices: pd.Series) -> float:
    """20日动量因子得分"""
    return _momentum_score(prices, 20)


def momentum_60d(prices: pd.Series) -> float:
    """60日动量因子得分"""
    return _momentum_score(prices, 60)
