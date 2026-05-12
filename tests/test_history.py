"""测试 data/history.py —— 历史K线数据"""

import pandas as pd
import numpy as np
import pytest
from data.history import calc_ma, calc_returns, calc_volume_ma


def _sample_kline():
    """构造6日模拟K线"""
    return pd.DataFrame({
        "日期": pd.date_range("2026-04-27", periods=6, freq="B"),
        "开盘": [9.8, 10.0, 10.2, 10.5, 10.3, 10.8],
        "收盘": [10.0, 10.2, 10.5, 10.3, 10.8, 11.0],
        "最高": [10.1, 10.3, 10.6, 10.6, 10.9, 11.1],
        "最低": [9.7, 9.9, 10.1, 10.2, 10.2, 10.7],
        "成交量": [8000, 10000, 12000, 9000, 15000, 20000],
    })


class Test移动平均:
    """均线计算"""

    def test_MA5计算正确(self):
        df = _sample_kline()
        ma = calc_ma(df["收盘"], 5)
        # (10.2 + 10.5 + 10.3 + 10.8 + 11.0) / 5 = 52.8 / 5 = 10.56
        assert abs(ma.iloc[-1] - 10.56) < 0.001

    def test_窗口大于数据量返回NaN(self):
        df = _sample_kline()
        ma = calc_ma(df["收盘"], 10)
        assert ma.iloc[-1] is np.nan or pd.isna(ma.iloc[-1])

    def test_窗口2返回正确(self):
        values = pd.Series([10.0, 11.0, 12.0])
        ma = calc_ma(values, 2)
        assert pd.isna(ma.iloc[0])
        assert abs(ma.iloc[1] - 10.5) < 0.001
        assert abs(ma.iloc[2] - 11.5) < 0.001

    def test_空Series返回空(self):
        result = calc_ma(pd.Series([], dtype=float), 5)
        assert len(result) == 0


class Test收益率:
    """区间收益率计算"""

    def test_5日收益率(self):
        df = _sample_kline()
        ret = calc_returns(df["收盘"], 5)
        # 第6日收盘11.0 / 第1日收盘10.0 - 1 = 0.1
        assert len(ret) == len(df)
        assert abs(ret.iloc[-1] - 0.1) < 0.001

    def test_单日收益率为NaN(self):
        df = _sample_kline()
        ret = calc_returns(df["收盘"], 1)
        # 单日收益率：首日为 NaN，次日 = 10.2/10.0 - 1 = 0.02
        assert pd.isna(ret.iloc[0])
        assert abs(ret.iloc[1] - 0.02) < 0.001


class Test成交量均线:
    """成交量均线"""

    def test_量均线计算(self):
        df = _sample_kline()
        vol_ma = calc_volume_ma(df["成交量"], 3)
        assert len(vol_ma) == 6
        # 最后3日均值: (15000 + 20000 + ...)  → (9000+15000+20000)/3
        assert abs(vol_ma.iloc[-1] - 14666.67) < 1.0
