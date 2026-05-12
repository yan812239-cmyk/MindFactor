"""A股交易日历 —— 周末 + 节假日判断，支持最近交易日查询"""

from datetime import date, datetime, timedelta
from typing import Iterable


# A股节假日（2024—2026），包含周末调休上班日期
_MARKET_HOLIDAYS: set[date] = set()
_TRADING_SATURDAYS: set[date] = set()


def _init_holidays():
    """初始化内置节假日数据"""
    global _MARKET_HOLIDAYS, _TRADING_SATURDAYS
    if _MARKET_HOLIDAYS:
        return

    # 2025年节假日
    _MARKET_HOLIDAYS |= _date_range("2025-01-01", "2025-01-01")       # 元旦
    _MARKET_HOLIDAYS |= _date_range("2025-01-28", "2025-02-04")       # 春节
    _MARKET_HOLIDAYS |= _date_range("2025-04-04", "2025-04-06")       # 清明
    _MARKET_HOLIDAYS |= _date_range("2025-05-01", "2025-05-05")       # 劳动节
    _MARKET_HOLIDAYS |= _date_range("2025-05-31", "2025-06-02")       # 端午
    _MARKET_HOLIDAYS |= _date_range("2025-10-01", "2025-10-08")       # 中秋+国庆
    # 2025年调休上班的周末
    _TRADING_SATURDAYS |= {date(2025, 1, 26), date(2025, 2, 8),
                           date(2025, 4, 27), date(2025, 9, 28),
                           date(2025, 10, 11)}

    # 2026年节假日
    _MARKET_HOLIDAYS |= _date_range("2026-01-01", "2026-01-03")       # 元旦
    _MARKET_HOLIDAYS |= _date_range("2026-02-16", "2026-02-22")       # 春节 (年初一=2/17)
    _MARKET_HOLIDAYS |= _date_range("2026-04-05", "2026-04-07")       # 清明
    _MARKET_HOLIDAYS |= _date_range("2026-05-01", "2026-05-05")       # 劳动节
    _MARKET_HOLIDAYS |= _date_range("2026-06-19", "2026-06-21")       # 端午
    _MARKET_HOLIDAYS |= _date_range("2026-09-25", "2026-09-27")       # 中秋
    _MARKET_HOLIDAYS |= _date_range("2026-10-01", "2026-10-07")       # 国庆
    # 2026年调休上班的周末（预估）
    _TRADING_SATURDAYS |= {date(2026, 2, 14), date(2026, 2, 28),
                           date(2026, 4, 25), date(2026, 9, 19),
                           date(2026, 10, 10)}

    # 2024年节假日（回测常用）
    _MARKET_HOLIDAYS |= _date_range("2024-01-01", "2024-01-01")       # 元旦
    _MARKET_HOLIDAYS |= _date_range("2024-02-09", "2024-02-18")       # 春节 (年初一=2/10)
    _MARKET_HOLIDAYS |= _date_range("2024-04-04", "2024-04-06")       # 清明
    _MARKET_HOLIDAYS |= _date_range("2024-05-01", "2024-05-05")       # 劳动节
    _MARKET_HOLIDAYS |= _date_range("2024-06-08", "2024-06-10")       # 端午
    _MARKET_HOLIDAYS |= _date_range("2024-09-15", "2024-09-17")       # 中秋
    _MARKET_HOLIDAYS |= _date_range("2024-10-01", "2024-10-07")       # 国庆
    _TRADING_SATURDAYS |= {date(2024, 2, 4), date(2024, 2, 17),
                           date(2024, 4, 28), date(2024, 5, 11),
                           date(2024, 9, 14), date(2024, 10, 12)}


def _date_range(start: str, end: str) -> set[date]:
    """解析日期范围字符串，返回包含首尾的date集合"""
    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()
    days = (e - s).days + 1
    return {s + timedelta(days=i) for i in range(days)}


def is_trading_day(d: date | None = None) -> bool:
    """判断是否为交易日（周一至周五，非法定假日，含调休上班的周末）"""
    _init_holidays()
    if d is None:
        d = date.today()
    if d in _TRADING_SATURDAYS:
        return True
    if d.weekday() >= 5:
        return False
    if d in _MARKET_HOLIDAYS:
        return False
    return True


def get_last_trading_day(d: date | None = None) -> str:
    """获取最近一个交易日日期（YYYY-MM-DD）

    规则：
    - 若今日为交易日且已过9:00，返回今日
    - 否则返回上一个交易日
    """
    _init_holidays()
    if d is None:
        d = date.today()

    now = datetime.now()
    if now.hour < 9:
        d = d - timedelta(days=1)

    while not is_trading_day(d):
        d = d - timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def next_trading_day(d: date | None = None, n: int = 1) -> date:
    """获取往后第 n 个交易日"""
    _init_holidays()
    if d is None:
        d = date.today()
    count = 0
    while count < n:
        d = d + timedelta(days=1)
        if is_trading_day(d):
            count += 1
    return d


def prev_trading_day(d: date | None = None, n: int = 1) -> date:
    """获取往前第 n 个交易日"""
    _init_holidays()
    if d is None:
        d = date.today()
    count = 0
    while count < n:
        d = d - timedelta(days=1)
        if is_trading_day(d):
            count += 1
    return d


def trading_days_between(start: str, end: str) -> list[str]:
    """获取 start~end 之间的所有交易日（含首尾），返回 YYYY-MM-DD 列表"""
    _init_holidays()
    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()
    result = []
    d = s
    while d <= e:
        if is_trading_day(d):
            result.append(d.strftime("%Y-%m-%d"))
        d = d + timedelta(days=1)
    return result


def add_holidays(dates: Iterable[str]):
    """添加自定义节假日（YYYY-MM-DD 格式）"""
    _init_holidays()
    for ds in dates:
        _MARKET_HOLIDAYS.add(datetime.strptime(ds, "%Y-%m-%d").date())


def add_trading_days(dates: Iterable[str]):
    """添加调休上班的周末（YYYY-MM-DD 格式）"""
    _init_holidays()
    for ds in dates:
        _TRADING_SATURDAYS.add(datetime.strptime(ds, "%Y-%m-%d").date())
