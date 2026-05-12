"""历史K线数据处理 —— 腾讯财经K线获取（主力）、东方财富（备用）"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

# ── 腾讯财经K线接口 ──────────────────────
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"

# ── 东方财富K线接口 ──────────────────────
EASTMONEY_KLINE_URL = "http://push2his.eastmoney.com/api/qt/stock/kline/get"

# 当日K线缓存：{code: DataFrame}
_kline_cache: dict[str, pd.DataFrame] = {}
_cache_date: str = ""


def _secid(code: str) -> str:
    """将6位代码转为东方财富 secid 格式
    沪市(60开头) → 1.{code}，深市(00/001开头) → 0.{code}
    """
    code_str = str(code).zfill(6)
    if code_str.startswith("60"):
        return f"1.{code_str}"
    else:
        return f"0.{code_str}"


def _code_to_tencent(code: str) -> str:
    """6位代码 → 腾讯财经格式 (sh600000 / sz000001)"""
    c = str(code).zfill(6)
    return f"sh{c}" if c.startswith(("60", "68")) else f"sz{c}"


def fetch_kline_tencent(code: str, days: int = 70) -> pd.DataFrame:
    """从腾讯财经获取单只股票日K线数据（前复权）

    code: 6位股票代码
    days: 获取天数
    返回 DataFrame，列名与 fetch_kline 一致：
        日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, 涨跌幅, 换手率
    """
    tc_code = _code_to_tencent(code)
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    params = {
        "param": f"{tc_code},day,{start_date},{end_date},{max(days, 500)},qfq"
    }

    try:
        resp = requests.get(TENCENT_KLINE_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return pd.DataFrame()

    stock_data = data.get("data", {}).get(tc_code, {})
    klines = stock_data.get("qfqday", stock_data.get("day", []))
    if not klines:
        return pd.DataFrame()

    rows = []
    for line in klines:
        if len(line) < 6:
            continue
        # 腾讯格式：[日期, 开盘, 收盘, 最高, 最低, 成交量]
        rows.append({
            "日期": line[0],
            "开盘": float(line[1]),
            "收盘": float(line[2]),
            "最高": float(line[3]),
            "最低": float(line[4]),
            "成交量": float(line[5]),
            "成交额": 0.0,       # 腾讯接口不提供成交额
            "涨跌幅": 0.0,       # 腾讯接口不提供涨跌幅，后续自行计算
            "换手率": 0.0,       # 腾讯接口不提供换手率
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期").reset_index(drop=True)

    # 自行计算涨跌幅
    df["涨跌幅"] = df["收盘"].pct_change()

    return df


def fetch_kline(code: str, days: int = 70) -> pd.DataFrame:
    """获取单只股票日K线数据（前复权），带当日缓存

    优先从东方财富获取（字段最全），失败或返回空时回退腾讯财经。
    code: 6位股票代码
    days: 获取天数（含周末自然日，实际交易日约 days*0.7）
    返回 DataFrame，列名：日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, 涨跌幅, 换手率
    """
    global _kline_cache, _cache_date
    today = datetime.now().strftime("%Y-%m-%d")

    # 当日缓存
    if _cache_date != today:
        _kline_cache.clear()
        _cache_date = today
    if code in _kline_cache:
        return _kline_cache[code]

    # ── 先尝试东方财富 ──
    end_date = today
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    params = {
        "secid": _secid(code),
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",       # 日K线
        "fqt": "1",         # 前复权
        "beg": start_date.replace("-", ""),
        "end": end_date.replace("-", ""),
        "ut": "bd1d9ddb04089700cf9c27f6f7426281",
    }

    df = pd.DataFrame()
    try:
        resp = requests.get(EASTMONEY_KLINE_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        if data.get("data") is not None and data["data"].get("klines") is not None:
            rows = []
            for line in data["data"]["klines"]:
                parts = line.split(",")
                if len(parts) < 11:
                    continue
                rows.append({
                    "日期": parts[0],
                    "开盘": float(parts[1]),
                    "收盘": float(parts[2]),
                    "最高": float(parts[3]),
                    "最低": float(parts[4]),
                    "成交量": float(parts[5]),
                    "成交额": float(parts[6]),
                    "涨跌幅": float(parts[8]) / 100.0,
                    "换手率": float(parts[10]),
                })
            df = pd.DataFrame(rows)
            if not df.empty:
                df["日期"] = pd.to_datetime(df["日期"])
                df = df.sort_values("日期").reset_index(drop=True)
    except Exception:
        df = pd.DataFrame()

    # ── 东方财富失败或空数据，回退腾讯财经 ──
    if df.empty:
        df = fetch_kline_tencent(code, days)

    _kline_cache[code] = df
    return df


# ── 因子计算辅助 ──────────────────────────

def calc_ma(series: pd.Series, window: int) -> pd.Series:
    """计算移动均线（SMA）"""
    if len(series) == 0:
        return series
    return series.rolling(window=window).mean()


def calc_returns(series: pd.Series, window: int) -> pd.Series:
    """计算区间收益率 = (当前值 / N日前值) - 1"""
    if len(series) == 0:
        return series
    return series / series.shift(window) - 1


def calc_volume_ma(series: pd.Series, window: int) -> pd.Series:
    """计算成交量移动均线"""
    return calc_ma(series, window)
