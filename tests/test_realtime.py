"""测试 data/realtime.py —— 实时行情快照、分时数据、量比计算"""

import pandas as pd
import numpy as np
import pytest
from data.realtime import (
    calc_volume_ratio,
    calc_daily_volume_ratio,
    daily_volume_to_per_minute,
    calc_trading_minutes_elapsed,
    TRADING_MINUTES_PER_DAY,
)


class Test量比计算:
    """量比 = 当前总成交量 / (过去N日平均每分钟成交量 × 已交易分钟数)"""

    def test_基本计算(self):
        """量比 = 50000 / (1000 * 50) = 1.0"""
        result = calc_volume_ratio(
            total_volume=50000,
            avg_volume_per_minute=1000,
            minutes_elapsed=50,
        )
        assert abs(result - 1.0) < 0.01

    def test_放量情况(self):
        """现成交远大于均值，量比 > 1"""
        result = calc_volume_ratio(
            total_volume=150000,
            avg_volume_per_minute=1000,
            minutes_elapsed=50,
        )
        assert result > 1.0
        assert abs(result - 3.0) < 0.01  # 150000/(1000*50) = 3

    def test_缩量情况(self):
        """现成交小于均值，量比 < 1"""
        result = calc_volume_ratio(
            total_volume=20000,
            avg_volume_per_minute=1000,
            minutes_elapsed=50,
        )
        assert result < 1.0
        assert abs(result - 0.4) < 0.01

    def test_零分钟不除零(self):
        """minutes_elapsed 为 0 时不抛异常，合理返回"""
        result = calc_volume_ratio(
            total_volume=0,
            avg_volume_per_minute=1000,
            minutes_elapsed=0,
        )
        assert result == 0.0

    def test_零均值不抛异常(self):
        """avg_volume_per_minute 为 0 时不抛异常"""
        result = calc_volume_ratio(
            total_volume=50000,
            avg_volume_per_minute=0,
            minutes_elapsed=50,
        )
        assert result == 0.0


class Test全天量比:
    """全天量比 = 今日总成交量 / 过去5日日均成交量（非交易时段用）"""

    def test_基本全天量比(self):
        """10,000,000 / 5,000,000 = 2.0"""
        result = calc_daily_volume_ratio(
            today_volume=10_000_000,
            avg_5day_daily_volume=5_000_000,
        )
        assert abs(result - 2.0) < 0.01

    def test_放量全天量比(self):
        result = calc_daily_volume_ratio(15_000_000, 5_000_000)
        assert abs(result - 3.0) < 0.01

    def test_缩量全天量比(self):
        result = calc_daily_volume_ratio(2_000_000, 5_000_000)
        assert abs(result - 0.4) < 0.01

    def test_零分母不抛异常(self):
        result = calc_daily_volume_ratio(5_000_000, 0)
        assert result == 0.0


class Test日均转每分钟:
    """daily_volume_to_per_minute 转换"""

    def test_240万分转为每分钟1万(self):
        result = daily_volume_to_per_minute(2_400_000)
        assert abs(result - 10_000) < 0.01

    def test_正常值(self):
        result = daily_volume_to_per_minute(TRADING_MINUTES_PER_DAY * 500)
        assert abs(result - 500) < 0.01


class Test交易时间计算:
    """计算当日开盘以来已过交易分钟数"""

    def test_0930开盘后30分钟(self):
        minutes = calc_trading_minutes_elapsed("09:30", "10:00")
        assert minutes == 30

    def test_上午11点(self):
        minutes = calc_trading_minutes_elapsed("09:30", "11:00")
        assert minutes == 90

    def test_午休后1330(self):
        """13:00开市，13:30 已过 120 + 30 = 150 分钟"""
        minutes = calc_trading_minutes_elapsed("09:30", "13:30")
        assert minutes == 150  # 上午120 + 下午30

    def test_收盘前1455(self):
        minutes = calc_trading_minutes_elapsed("09:30", "14:55")
        assert minutes == 235  # 上午120 + 下午115（13:00-14:55 = 115）

    def test_开盘前返回0(self):
        minutes = calc_trading_minutes_elapsed("09:30", "09:00")
        assert minutes == 0

    def test_传入Timestamp类型(self):
        minutes = calc_trading_minutes_elapsed(
            pd.Timestamp("2026-05-07 09:30:00"),
            pd.Timestamp("2026-05-07 10:30:00"),
        )
        assert minutes == 60


class Test快照数据结构:
    """验证快照返回数据结构"""

    def test_快照包含必要字段(self):
        """模拟快照应包含代码、名称、现价、涨跌幅、成交量、量比"""
        from data.realtime import build_snapshot

        snap = build_snapshot(
            code="000001",
            name="平安银行",
            price=12.50,
            prev_close=12.00,
            volume=5000000,
            volume_ratio=3.5,  # 直接使用 ak.stock_zh_a_spot() 返回的"量比"字段
        )
        assert snap["代码"] == "000001"
        assert snap["名称"] == "平安银行"
        assert snap["现价"] == 12.50
        assert snap["量比"] == 3.5
        assert "涨跌幅" in snap
        assert "成交量" in snap
        # 涨跌幅 = (12.50 - 12.00) / 12.00 = 0.04167
        assert abs(snap["涨跌幅"] - 0.04167) < 0.001
