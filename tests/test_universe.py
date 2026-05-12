"""测试 data/universe.py —— 股票池筛选（剔除ST/停牌/次新）"""

import pandas as pd
import pytest
from data.universe import (
    is_st_stock,
    is_new_listing,
    is_old_stock,
    is_high_price,
    filter_universe,
    is_main_board,
    filter_main_board,
)


class TestST剔除:
    """剔除ST股票"""

    def test_ST开头的名称被识别(self):
        assert is_st_stock("ST天润") is True

    def test_ST开头的名称被识别(self):
        assert is_st_stock("*ST华信") is True

    def test_正常名称不被识别为ST(self):
        assert is_st_stock("平安银行") is False

    def test_名称含st但非前缀的不被误判(self):
        assert is_st_stock("best科技") is False


class Test次新剔除:
    """剔除上市不足60日的股票"""

    def test_上市不足60日_被过滤(self):
        listing = pd.Timestamp("2026-03-15")
        today = pd.Timestamp("2026-05-07")
        assert is_new_listing(listing, today) is True

    def test_上市超过60日_保留(self):
        listing = pd.Timestamp("2025-01-01")
        today = pd.Timestamp("2026-05-07")
        assert is_new_listing(listing, today) is False

    def test_恰好60日_保留(self):
        listing = pd.Timestamp("2026-03-08")
        today = pd.Timestamp("2026-05-07")
        assert is_new_listing(listing, today) is False


class Test股票池筛选:
    """全流程筛选：ST + 停牌 + 次新(<60日) + 老股(>10年) + 高价(>80元)"""

    def _sample_df(self):
        """构造模拟股票数据（today=2026-05-07）"""
        return pd.DataFrame({
            "代码": ["000001", "000002", "000003", "000004", "000005", "000006"],
            "名称": ["平安银行", "ST天润", "万科A", "*ST华信", "招商银行", "贵州老窖"],
            "上市日期": pd.to_datetime([
                "2020-01-01",   # 正常
                "2025-01-01",   # ST
                "2026-04-01",   # 次新（不足60日）
                "2021-06-01",   # ST + 停牌
                "2026-03-08",   # 60日保留
                "2010-01-01",   # 老股（>10年）
            ]),
            "停牌": [False, False, False, True, False, False],
            "现价": [45.0, 5.0, 30.0, 8.0, 120.0, 25.0],
        })

    def test_全流程筛选_只保留符合条件的股票(self):
        df = self._sample_df()
        result = filter_universe(df, today=pd.Timestamp("2026-05-07"))
        codes = result["代码"].tolist()
        assert "000001" in codes   # 正常：非ST、非停牌、非次新、非老股、45元
        assert "000002" not in codes  # ST
        assert "000003" not in codes  # 次新（4月1日上市，不足60日）
        assert "000004" not in codes  # ST + 停牌
        assert "000005" not in codes  # 高价 120元 > 80
        assert "000006" not in codes  # 老股 2010年上市 > 10年

    def test_空DataFrame不报错(self):
        df = pd.DataFrame(columns=["代码", "名称", "上市日期", "停牌", "现价"])
        result = filter_universe(df, today=pd.Timestamp("2026-05-07"))
        assert len(result) == 0

    def test_缺少现价列也不报错(self):
        """无现价列时跳过价格过滤"""
        df = pd.DataFrame({
            "代码": ["000001"],
            "名称": ["平安银行"],
            "上市日期": pd.to_datetime(["2020-01-01"]),
        })
        result = filter_universe(df, today=pd.Timestamp("2026-05-07"))
        assert len(result) == 1

    def test_结果保留原始列(self):
        df = self._sample_df()
        result = filter_universe(df, today=pd.Timestamp("2026-05-07"))
        for col in ["代码", "名称", "上市日期"]:
            assert col in result.columns


class Test主板筛选:
    """只保留沪深主板（60/000/001开头），剔除创业板、科创板、北交所"""

    def _sample_df(self):
        return pd.DataFrame({
            "代码": ["000001", "600001", "300750", "688981", "001234", "830001", "002230"],
            "名称": ["平安银行", "浦发银行", "宁德时代", "中芯国际", "深水规院", "北交所股", "科大讯飞"],
        })

    def test_主板代码识别(self):
        assert is_main_board("000001") is True
        assert is_main_board("600001") is True
        assert is_main_board("001234") is True
        assert is_main_board("000") is True  # 补齐后为000000
        assert is_main_board("60") is True   # 补齐后为600000

    def test_非主板代码识别(self):
        assert is_main_board("300750") is False  # 创业板
        assert is_main_board("301000") is False  # 创业板
        assert is_main_board("688981") is False  # 科创板
        assert is_main_board("830001") is False  # 北交所
        assert is_main_board("002230") is False  # 中小板
        assert is_main_board("400001") is False  # 老三板

    def test_主板筛选_只保留沪深主板(self):
        df = self._sample_df()
        result = filter_main_board(df)
        codes = result["代码"].tolist()
        assert "000001" in codes
        assert "600001" in codes
        assert "001234" in codes
        assert "300750" not in codes
        assert "688981" not in codes
        assert "830001" not in codes

    def test_全是非主板返回空(self):
        df = pd.DataFrame({
            "代码": ["300001", "688001", "830001"],
            "名称": ["A", "B", "C"],
        })
        result = filter_main_board(df)
        assert len(result) == 0


class Test老股剔除:
    """剔除上市超过10年的股票"""

    def test_超过10年被识别(self):
        listing = pd.Timestamp("2015-01-01")
        today = pd.Timestamp("2026-05-07")
        assert is_old_stock(listing, today) is True

    def test_不足10年保留(self):
        listing = pd.Timestamp("2020-01-01")
        today = pd.Timestamp("2026-05-07")
        assert is_old_stock(listing, today) is False

    def test_恰好10年保留(self):
        listing = pd.Timestamp("2016-05-07")
        today = pd.Timestamp("2026-05-07")
        assert is_old_stock(listing, today) is False


class Test高价剔除:
    """剔除现价超过80元的股票"""

    def test_超80元被识别(self):
        assert is_high_price(85.0) is True
        assert is_high_price(100.5) is True

    def test_80元以下保留(self):
        assert is_high_price(80.0) is False
        assert is_high_price(45.0) is False
        assert is_high_price(0.0) is False
