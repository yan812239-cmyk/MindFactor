"""股票池筛选 —— 剔除ST、停牌、次新、老股、高价、非主板股票"""

import pandas as pd


# 沪深主板代码前缀：60（沪市）、000/001（深市）
MAIN_BOARD_PREFIXES = ("60", "000", "001")
# 剔除：300创业板、688科创板、8北交所、002中小板（可选保留）
EXCLUDED_PREFIXES = ("300", "301", "688", "8", "4", "920")


def is_st_stock(name: str) -> bool:
    """判断股票名称是否为ST股（含*ST）"""
    return name.startswith("ST") or name.startswith("*ST")


def is_new_listing(listing_date: pd.Timestamp, today: pd.Timestamp) -> bool:
    """判断上市日期是否不足60日"""
    return (today - listing_date).days < 60


def is_old_stock(
    listing_date: pd.Timestamp, today: pd.Timestamp, max_years: int = 10
) -> bool:
    """判断上市日期是否超过 max_years 年（用DateOffset处理闰年）"""
    return listing_date < today - pd.DateOffset(years=max_years)


def is_high_price(price: float, max_price: float = 80.0) -> bool:
    """判断现价是否超过阈值"""
    return price > max_price


def is_main_board(code: str) -> bool:
    """判断股票代码是否属于沪深主板（60、000、001开头）"""
    code_str = str(code).zfill(6)
    return code_str.startswith(MAIN_BOARD_PREFIXES)


def filter_main_board(df: pd.DataFrame) -> pd.DataFrame:
    """只保留沪深主板股票，剔除创业板、科创板、北交所等"""
    mask = df["代码"].apply(is_main_board)
    return df[mask].reset_index(drop=True)


def filter_universe(df: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """筛选股票池：剔除ST、停牌、次新（<60日）、老股（>10年）、高价（>80元）"""
    mask = ~df["名称"].apply(is_st_stock)
    if "停牌" in df.columns:
        mask &= ~df["停牌"]
    mask &= ~df["上市日期"].apply(lambda d: is_new_listing(d, today))
    mask &= ~df["上市日期"].apply(lambda d: is_old_stock(d, today))
    if "现价" in df.columns:
        mask &= ~df["现价"].apply(is_high_price)
    return df[mask].reset_index(drop=True)
