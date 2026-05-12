"""真实A股历史数据获取模块

优先使用项目内置的 history.fetch_kline()（东方财富HTTP API，与扫描器同源），
AKShare 作为备用方案。
"""

import json
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional

# 中文列名 → 回测引擎英文列名
_COLUMN_MAP = {
    "日期": "date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "涨跌幅": "pct_change",
    "换手率": "turnover",
}

# 默认股票池：30只沪深300成分股代表（覆盖多行业）
DEFAULT_STOCK_POOL = [
    "000001",  # 平安银行
    "000002",  # 万科A
    "000063",  # 中兴通讯
    "000333",  # 美的集团
    "000568",  # 泸州老窖
    "000651",  # 格力电器
    "000725",  # 京东方A
    "000858",  # 五粮液
    "002142",  # 宁波银行
    "002230",  # 科大讯飞
    "002271",  # 东方雨虹
    "002415",  # 海康威视
    "002594",  # 比亚迪
    "300015",  # 爱尔眼科
    "300059",  # 东方财富
    "300124",  # 汇川技术
    "300274",  # 阳光电源
    "300750",  # 宁德时代
    "600000",  # 浦发银行
    "600009",  # 上海机场
    "600028",  # 中国石化
    "600030",  # 中信证券
    "600036",  # 招商银行
    "600048",  # 保利发展
    "600276",  # 恒瑞医药
    "600519",  # 贵州茅台
    "600585",  # 海螺水泥
    "600809",  # 山西汾酒
    "600887",  # 伊利股份
    "601318",  # 中国平安
]


def _to_english_df(df: pd.DataFrame) -> pd.DataFrame:
    """将中文列名 DataFrame 转为英文列名，date 为索引"""
    df = df.rename(columns=_COLUMN_MAP)
    keep_cols = ["date", "open", "high", "low", "close", "volume"]
    df = df[[c for c in keep_cols if c in df.columns]]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            df = df[df[col] > 0]
    return df


def fetch_stock_daily(
    symbol: str,
    start_date: str = "2022-01-01",
    end_date: str = "2026-01-01",
    adjust: str = "qfq",
) -> pd.DataFrame:
    """获取单只股票日K线数据（前复权）

    优先使用内置 history.fetch_kline()（东方财富API），
    失败时回退到 AKShare。

    symbol:     6位股票代码，如 "000001"
    start_date: 开始日期 YYYY-MM-DD
    end_date:   结束日期 YYYY-MM-DD

    返回 DataFrame，英文列名（date, open, high, low, close, volume）
    若获取失败返回空 DataFrame
    """
    # ── 方案1：内置东方财富 API（与扫描器同源） ──
    try:
        from data.history import fetch_kline

        # 计算需要的日历天数（加30天余量）
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        days_needed = (end_dt - start_dt).days + 30

        df_raw = fetch_kline(symbol, days=max(days_needed, 120))
        if df_raw is not None and not df_raw.empty and "日期" in df_raw.columns:
            df = _to_english_df(df_raw.copy())
            # 过滤到请求的日期范围
            df = df[(df.index >= start_date) & (df.index <= end_date)]
            if len(df) >= 30:
                return df
    except ImportError:
        pass
    except Exception as e:
        # 网络超时/服务不可用，静默回退到 AKShare
        import logging
        logging.getLogger("MindFactor.data").debug(
            "东方财富K线获取失败 %s: %s", symbol, e)

    # ── 方案2：AKShare 备用 ──
    try:
        import akshare as ak
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")
        df_ak = ak.stock_zh_a_hist(
            symbol=symbol, period="daily",
            start_date=start, end_date=end,
            adjust=adjust,
        )
        if df_ak is not None and not df_ak.empty:
            df = _to_english_df(df_ak)
            if len(df) >= 30:
                return df
    except ImportError:
        pass
    except Exception as e:
        import logging
        logging.getLogger("MindFactor.data").debug(
            "AKShare获取失败 %s: %s", symbol, e)

    return pd.DataFrame()


def fetch_multi_stocks(
    symbols: list[str],
    start_date: str = "2022-01-01",
    end_date: str = "2026-01-01",
    adjust: str = "qfq",
    min_days: int = 60,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """批量获取多只股票日K线数据

    返回 {symbol: DataFrame} 字典
    """
    result: dict[str, pd.DataFrame] = {}
    n_total = len(symbols)

    for i, sym in enumerate(symbols):
        if verbose:
            print(f"\r  [数据] {i+1}/{n_total} {sym}...", end="", flush=True)

        df = fetch_stock_daily(sym, start_date, end_date, adjust)
        if df.empty or len(df) < min_days:
            if verbose:
                print(f"\r  [数据] {i+1}/{n_total} {sym} 数据不足，跳过")
            continue

        result[sym] = df

    if verbose:
        print(f"\r  [数据] 完成：{len(result)}/{n_total} 只股票有效")

    return result


def get_default_pool() -> list[str]:
    """返回默认股票池（从 main_board_codes.json 加载，约499只沪深主板股票）"""
    codes_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_board_codes.json")
    if os.path.exists(codes_file):
        with open(codes_file, "r", encoding="utf-8") as f:
            codes = json.load(f)
        if codes:
            return codes
    return list(DEFAULT_STOCK_POOL)
