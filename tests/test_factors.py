"""测试 factors/ —— 动量、量价、技术、日内因子"""

import pandas as pd
import numpy as np
import pytest
from factors.momentum import momentum_20d, momentum_60d, normalize_rank
from factors.volume import volume_ratio_score, turnover_score
from factors.technical import calc_rsi, rsi_factor_score
from factors.intraday import intraday_reversal_score, low_open_high_walk_score
from factors.composite import composite_score, meets_threshold


def _price_series(length=70):
    """构造模拟收盘价序列"""
    np.random.seed(42)
    base = 10.0 + np.cumsum(np.random.randn(length) * 0.2)
    return pd.Series(base)


class Test动量因子:
    """20日/60日动量因子，得分归一化到 0-1"""

    def test_20日动量计算(self):
        prices = _price_series(30)
        score = momentum_20d(prices)
        # 得分应在 0-1 之间
        assert 0 <= score <= 1

    def test_60日动量计算(self):
        prices = _price_series(70)
        score = momentum_60d(prices)
        assert 0 <= score <= 1

    def test_价格持续上涨得分高(self):
        """持续上涨的动量应接近1"""
        prices = pd.Series(np.linspace(10, 20, 25))
        score = momentum_20d(prices)
        assert score > 0.8

    def test_价格持续下跌得分低(self):
        """持续下跌的动量应接近0"""
        prices = pd.Series(np.linspace(20, 10, 25))
        score = momentum_20d(prices)
        assert score < 0.2

    def test_数据不足返回0(self):
        prices = _price_series(10)
        score = momentum_20d(prices)
        assert score == 0.0


class Test归一化排名:
    """normalize_rank: 将收益率排名映射到 0-1"""

    def test_最高收益得1分(self):
        returns = pd.Series([0.05, 0.10, 0.03, -0.02, 0.07])
        scores = normalize_rank(returns)
        # 0.10 最大 → 排名第一 → 得分接近1
        assert abs(scores.iloc[1] - 1.0) < 0.01

    def test_最低收益得0分(self):
        returns = pd.Series([0.05, 0.10, 0.03, -0.02, 0.07])
        scores = normalize_rank(returns)
        # -0.02 最小 → 排名最后 → 得分接近0
        assert abs(scores.iloc[3] - 0.0) < 0.01

    def test_全部相同得分均等(self):
        returns = pd.Series([0.05, 0.05, 0.05])
        scores = normalize_rank(returns)
        assert all(abs(s - 0.5) < 0.01 for s in scores)

    def test_空Series返回空(self):
        scores = normalize_rank(pd.Series([], dtype=float))
        assert len(scores) == 0


class Test量价因子:
    """量比因子、换手率因子，得分归一化到 0-1"""

    def test_量比得分范围(self):
        """量比因子得分应在 0-1 之间"""
        score = volume_ratio_score(volume_ratio=3.0)
        assert 0 <= score <= 1

    def test_量比越高得分越高(self):
        """量比 5 > 量比 1"""
        assert volume_ratio_score(5.0) > volume_ratio_score(1.0)

    def test_量比低于阈值得分低(self):
        """量比低于1得分应偏低"""
        assert volume_ratio_score(0.5) < 0.5

    def test_换手率得分范围(self):
        score = turnover_score(turnover_rate=0.05)
        assert 0 <= score <= 1

    def test_换手率越高得分越高(self):
        assert turnover_score(0.10) > turnover_score(0.02)


class Test技术因子:
    """RSI 技术指标计算"""

    def test_RSI计算正确_超卖(self):
        """连续下跌应产生低RSI"""
        # 14日中有12日下跌 → RSI 应偏低
        np.random.seed(1)
        prices = pd.Series(np.linspace(20, 10, 20))  # 持续下跌
        rsi = calc_rsi(prices, period=14)
        assert rsi < 30  # 超卖

    def test_RSI计算正确_超买(self):
        """连续上涨应产生高RSI"""
        prices = pd.Series(np.linspace(10, 20, 20))  # 持续上涨
        rsi = calc_rsi(prices, period=14)
        assert rsi > 70  # 超买

    def test_RSI数据不足返回NaN(self):
        prices = pd.Series([10, 11, 12])
        rsi = calc_rsi(prices, period=14)
        assert pd.isna(rsi)

    def test_RSI因子得分范围(self):
        """RSI因子得分应在 0-1 之间"""
        score = rsi_factor_score(35)
        assert 0 <= score <= 1

    def test_低RSI得分高(self):
        """RSI < 35 超卖，得分应较高"""
        assert rsi_factor_score(25) > rsi_factor_score(65)


class Test日内因子:
    """分时反包、低开高走因子"""

    def test_分时反包得分范围(self):
        """开盘跌5%后涨到+2% → 强反包 → 高分"""
        score = intraday_reversal_score(
            open_pct=-0.05, current_pct=0.02, day_low_pct=-0.06
        )
        assert 0 <= score <= 1

    def test_强势反包得分高(self):
        """开盘跌 → 现在涨 → 反包成功"""
        score = intraday_reversal_score(
            open_pct=-0.03, current_pct=0.03, day_low_pct=-0.04
        )
        assert score > 0.7

    def test_无反包得分低(self):
        """开盘跌 → 现在继续跌 → 没有反包"""
        score = intraday_reversal_score(
            open_pct=-0.02, current_pct=-0.04, day_low_pct=-0.05
        )
        assert score < 0.5

    def test_低开高走得分范围(self):
        score = low_open_high_walk_score(open_pct=-0.03, current_pct=0.02)
        assert 0 <= score <= 1

    def test_低开高走得分高(self):
        """低开-3%，现涨+3% → 强低开高走"""
        score = low_open_high_walk_score(open_pct=-0.03, current_pct=0.03)
        assert score > 0.7

    def test_高开低走得分低(self):
        """高开+2%，现跌-2%"""
        score = low_open_high_walk_score(open_pct=0.02, current_pct=-0.02)
        assert score < 0.5


class Test因子合成:
    """IC加权多因子合成，最终得分 0-1，阈值 0.75"""

    def test_合成得分范围(self):
        scores = {
            "动量_20日": 0.8,
            "动量_60日": 0.7,
            "量比": 0.85,
            "换手率": 0.6,
            "RSI": 0.9,
            "分时反包": 0.75,
            "低开高走": 0.8,
        }
        result = composite_score(scores)
        assert 0 <= result <= 1

    def test_全部高分合成应超阈值(self):
        scores = {
            "动量_20日": 0.9,
            "动量_60日": 0.85,
            "量比": 0.9,
            "换手率": 0.8,
            "RSI": 0.95,
            "分时反包": 0.88,
            "低开高走": 0.9,
        }
        result = composite_score(scores)
        assert meets_threshold(result) is True

    def test_全部低分合成应低于阈值(self):
        scores = {
            "动量_20日": 0.2,
            "动量_60日": 0.3,
            "量比": 0.1,
            "换手率": 0.2,
            "RSI": 0.3,
            "分时反包": 0.1,
            "低开高走": 0.2,
        }
        result = composite_score(scores)
        assert meets_threshold(result) is False

    def test_默认等权合成(self):
        """无权重时默认等权"""
        scores = {"A": 1.0, "B": 0.0, "C": 0.5}
        result = composite_score(scores)
        # 等权均值 = (1+0+0.5)/3 = 0.5
        assert abs(result - 0.5) < 0.01

    def test_自定义权重合成(self):
        """权重应与得分对应"""
        scores = {"A": 1.0, "B": 0.0}
        weights = {"A": 0.8, "B": 0.2}
        result = composite_score(scores, weights)
        # 0.8*1.0 + 0.2*0.0 = 0.8
        assert abs(result - 0.8) < 0.01
