"""实时行情快照 —— 腾讯财经HTTP接口为主力，东方财富为备用"""

import pandas as pd
import requests
from datetime import time

# ── 东方财富实时行情接口 ──────────────────
EASTMONEY_URL = "http://82.push2.eastmoney.com/api/qt/clist/get"

# 沪深主板市场段：m:0+t:6(深市主板) + m:0+t:13(沪市主板)
FIELDS = "f2,f3,f4,f5,f6,f8,f10,f12,f14,f15,f16,f17,f18"

# A股每天交易分钟数
TRADING_MINUTES_PER_DAY = 240


def fetch_eastmoney_spot() -> pd.DataFrame:
    """从东方财富获取沪深主板全部实时行情快照（自动翻页）

    返回 DataFrame，列名为中文：代码、名称、现价、涨跌幅、成交量、成交额、
    换手率、量比、最高、最低、今开、昨收
    """
    col_map = {
        "f12": "代码",
        "f14": "名称",
        "f2": "现价",
        "f3": "涨跌幅",
        "f4": "涨跌额",
        "f5": "成交量",
        "f6": "成交额",
        "f8": "换手率",
        "f10": "量比",
        "f15": "最高",
        "f16": "最低",
        "f17": "今开",
        "f18": "昨收",
    }

    PAGE_SIZE = 100
    all_rows = []
    page = 1

    while True:
        params = {
            "pn": page,
            "pz": PAGE_SIZE,
            "po": 1,
            "np": 1,
            "ut": "bd1d9ddb04089700cf9c27f6f7426281",
            "fltt": 2,
            "invt": 2,
            "fid": "f3",
            "fs": "m:0+t:6,m:0+t:13",
            "fields": FIELDS,
        }

        resp = requests.get(EASTMONEY_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if data.get("data") is None:
            break

        diff = data["data"].get("diff")
        if not diff:
            break

        all_rows.extend(diff)

        total = data["data"].get("total", 0)
        if page * PAGE_SIZE >= total:
            break
        page += 1

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df = df.rename(columns=col_map)

    # 只保留映射后的列
    keep_cols = [c for c in col_map.values() if c in df.columns]
    df = df[keep_cols]

    # 数值类型转换
    numeric_cols = ["现价", "涨跌幅", "涨跌额", "成交量", "成交额", "换手率", "量比", "最高", "最低", "今开", "昨收"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 涨跌幅是百分比形式（如 2.35 表示 +2.35%），转为小数
    if "涨跌幅" in df.columns:
        df["涨跌幅"] = df["涨跌幅"] / 100.0

    return df


# ── 以下为工具函数，保留供回测/测试使用 ──

def daily_volume_to_per_minute(daily_volume: float) -> float:
    """将日均成交量（股）转换为每分钟平均成交量"""
    return daily_volume / TRADING_MINUTES_PER_DAY


def calc_volume_ratio(
    total_volume: float,
    avg_volume_per_minute: float,
    minutes_elapsed: int,
) -> float:
    """计算盘中量比 = 当前总成交量 / (过去5日平均每分钟成交量 × 已交易分钟数)"""
    if minutes_elapsed <= 0 or avg_volume_per_minute <= 0:
        return 0.0
    expected = avg_volume_per_minute * minutes_elapsed
    return round(total_volume / expected, 4)


def calc_daily_volume_ratio(
    today_volume: float, avg_5day_daily_volume: float
) -> float:
    """计算全天量比 = 今日总成交量 / 过去5日日均成交量（用于收盘后或非交易时段）"""
    if avg_5day_daily_volume <= 0:
        return 0.0
    return round(today_volume / avg_5day_daily_volume, 4)


def _parse_time(t) -> time:
    """将字符串或 Timestamp 统一转为 time 对象"""
    if isinstance(t, pd.Timestamp):
        return t.time()
    if isinstance(t, str):
        h, m = map(int, t.split(":"))
        return time(h, m)
    return t


def calc_trading_minutes_elapsed(start_time, current_time) -> int:
    """计算从 start_time 到 current_time 之间的交易分钟数

    A股交易时段：
    - 上午 09:30 — 11:30（120分钟）
    - 下午 13:00 — 15:00（120分钟）
    午休 11:30 — 13:00 不交易
    """
    start = _parse_time(start_time)
    current = _parse_time(current_time)

    if current <= start:
        return 0

    def to_minutes(t: time) -> int:
        return t.hour * 60 + t.minute

    cur_min = to_minutes(current)
    start_min = to_minutes(start)

    morning_close = to_minutes(time(11, 30))
    afternoon_open = to_minutes(time(13, 0))

    if cur_min <= morning_close:
        return cur_min - start_min
    elif cur_min <= afternoon_open:
        return morning_close - start_min
    else:
        morning_minutes = morning_close - start_min
        afternoon_minutes = min(cur_min, to_minutes(time(15, 0))) - afternoon_open
        return morning_minutes + max(0, afternoon_minutes)


# ── 腾讯财经接口重新导出（主力数据源）─────────────────
from data.tencent import fetch_tencent_spot  # noqa: F401


def build_snapshot(
    code: str,
    name: str,
    price: float,
    prev_close: float,
    volume: float,
    volume_ratio: float,
) -> dict:
    """构建单只股票的快照数据字典

    volume_ratio 应直接使用接口返回的"量比"字段，不要自行计算。
    """
    change_pct = (price - prev_close) / prev_close if prev_close != 0 else 0.0
    return {
        "代码": code,
        "名称": name,
        "现价": price,
        "涨跌幅": round(change_pct, 6),
        "成交量": volume,
        "量比": volume_ratio,
    }
