"""Qlib 数据转换器 —— 下载沪深主板日K线（baostock），转为 Qlib 二进制格式"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time as time_module
import numpy as np
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import config

MAX_WORKERS = 8
MAX_RETRIES = 3

CODES_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_board_codes.json")


def get_main_board_codes(force: bool = False) -> list[str]:
    """从 baostock 获取沪深主板全部股票代码，缓存到本地 JSON

    过滤条件（与 universe.py 一致）：
    - 代码以 60/000/001 开头（沪深主板）
    - 股票类型=1（普通股）
    - 上市状态=1（正常上市）
    - 排除 ST
    - 排除上市不足60天的新股
    """
    if not force and os.path.exists(CODES_CACHE):
        with open(CODES_CACHE, "r", encoding="utf-8") as f:
            codes = json.load(f)
            print(f"  [获取股票列表] 从缓存加载 {len(codes)} 只主板股票")
            return codes

    import baostock as bs
    bs.login()

    print("  [获取股票列表] 从 baostock 获取全市场股票...")
    rs = bs.query_stock_basic()
    if rs.error_code != "0":
        print(f"  [错误] baostock 查询失败: {rs.error_msg}")
        bs.logout()
        return []

    all_stocks = []
    while rs.next():
        row = rs.get_row_data()
        all_stocks.append(dict(zip(rs.fields, row)))

    bs.logout()
    df_all = pd.DataFrame(all_stocks)
    print(f"  [获取股票列表] 全市场 {len(df_all)} 只标的")

    # 过滤：沪深主板股票
    today = datetime.now().strftime("%Y-%m-%d")
    codes = []

    for _, row in df_all.iterrows():
        code_full = str(row["code"])  # sh.600000 / sz.000001
        code_type = str(row["type"])
        status = str(row["status"])
        code_name = str(row.get("code_name", ""))
        ipo_date = str(row.get("ipoDate", ""))

        # 仅保留股票（type=1）
        if code_type != "1":
            continue
        # 仅保留上市（status=1）
        if status != "1":
            continue
        # 提取数字代码
        if "." not in code_full:
            continue
        code_num = code_full.split(".")[1]
        # 仅保留沪深主板
        if not (code_num.startswith("60") or code_num.startswith("000") or code_num.startswith("001")):
            continue
        # 排除 ST
        if "ST" in code_name.upper():
            continue
        # 排除上市不足60天
        if ipo_date and ipo_date != "" and ipo_date != "0":
            try:
                ipo_dt = datetime.strptime(ipo_date, "%Y-%m-%d")
                if (datetime.now() - ipo_dt).days < 60:
                    continue
            except ValueError:
                pass

        codes.append(code_num)

    with open(CODES_CACHE, "w", encoding="utf-8") as f:
        json.dump(sorted(codes), f, ensure_ascii=False)

    print(f"  [获取股票列表] 筛选后 {len(codes)} 只主板股票")
    return sorted(codes)


def download_kline_batch(codes: list[str], start_date: str = "2022-01-01",
                         end_date: str = None,
                         show_progress: bool = True) -> dict[str, pd.DataFrame]:
    """使用 baostock 单会话顺序下载真实A股K线数据

    baostock 底层C++库不支持多线程并发，必须顺序下载。
    返回 {code: DataFrame} 映射
    """
    import baostock as bs

    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    bs.login()
    total = len(codes)
    results: dict[str, pd.DataFrame] = {}
    done = 0
    failed = 0

    if show_progress:
        print(f"  [下载K线] {total} 只股票，baostock单会话顺序下载")
        print(f"  [下载K线] 区间 {start_date} ~ {end_date}，预计耗时 ~{total * 0.15:.0f} 秒...")

    for code in codes:
        done += 1
        try:
            code_full = f"sh.{code}" if code.startswith("60") else f"sz.{code}"
            rs = bs.query_history_k_data_plus(
                code_full,
                "date,open,high,low,close,volume,amount,turn,pctChg",
                start_date=start_date, end_date=end_date,
                frequency="d", adjustflag="2",
            )
            if rs.error_code == "0":
                data_list = []
                while rs.next():
                    data_list.append(rs.get_row_data())
                if len(data_list) >= 60:
                    df = pd.DataFrame(data_list, columns=rs.fields)
                    for col in ["open", "high", "low", "close", "volume", "amount", "turn", "pctChg"]:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                    df["date"] = pd.to_datetime(df["date"])
                    df = df[df["volume"] > 0]
                    df = df.dropna(subset=["open", "high", "low", "close"])
                    if len(df) >= 60:
                        df = df.rename(columns={
                            "date": "日期", "open": "开盘", "high": "最高",
                            "low": "最低", "close": "收盘", "volume": "成交量",
                            "amount": "成交额", "turn": "换手率", "pctChg": "涨跌幅",
                        })
                        results[code] = df
                    else:
                        failed += 1
                else:
                    failed += 1
            else:
                failed += 1
        except Exception:
            failed += 1

        if show_progress and done % 100 == 0:
            pct = done * 100 // total
            elapsed = done * 0.15
            eta = (total - done) * 0.15
            print(f"\r  [下载K线] {done}/{total} ({pct}%) 成功{len(results)} 失败{failed} "
                  f"已耗时{elapsed:.0f}s 剩余{eta:.0f}s", end="", flush=True)

    bs.logout()

    if show_progress:
        pct = len(results) * 100 // total if total > 0 else 0
        print(f"\r  [下载K线] {len(results)}/{total} ({pct}%) 成功，{failed} 失败")
    return results


def map_chinese_to_qlib(df: pd.DataFrame) -> pd.DataFrame:
    """将中文列名映射为 Qlib 需要的英文 OHLCV 列名"""
    col_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    if all(c in df.columns for c in ["high", "low", "close"]):
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3.0
    return df


def code_to_fname(code: str) -> str:
    """股票代码转 Qlib 文件名（sh600000 / sz000001）"""
    code_str = str(code).zfill(6)
    if code_str.startswith("60"):
        return f"sh{code_str}"
    else:
        return f"sz{code_str}"


def build_calendar(all_kline: dict[str, pd.DataFrame]) -> list[str]:
    """从所有K线数据提取并生成交易日历"""
    dates: set[str] = set()
    for df in all_kline.values():
        col = "日期" if "日期" in df.columns else "date"
        if col in df.columns:
            for d in df[col]:
                if hasattr(d, "strftime"):
                    dates.add(d.strftime("%Y-%m-%d"))
                else:
                    dates.add(str(d)[:10])
    return sorted(dates)


def read_bin_file(filepath: str):
    """读取 Qlib .bin 文件，返回 (values: np.ndarray, start_index: int)"""
    with open(filepath, "rb") as f:
        data = f.read()
    start_index = int(np.frombuffer(data[:4], dtype=np.uint32)[0])
    values = np.frombuffer(data[4:], dtype=np.float32)
    return values, start_index


def write_bin_file(feature_dir: str, instrument: str, field: str,
                   values: np.ndarray, start_index: int):
    """写入 Qlib 二进制特征文件

    格式: 4字节 uint32 start_index (小端) + N×4字节 float32 values
    """
    inst_dir = os.path.join(feature_dir, instrument)
    os.makedirs(inst_dir, exist_ok=True)
    filepath = os.path.join(inst_dir, f"{field}.day.bin")

    with open(filepath, "wb") as f:
        f.write(np.array(start_index, dtype=np.uint32).tobytes())
        f.write(values.astype(np.float32).tobytes())


def convert_to_qlib_format(all_kline: dict[str, pd.DataFrame],
                           target_dir: str = None) -> bool:
    """将所有K线数据转为 Qlib 二进制格式"""
    if target_dir is None:
        target_dir = config.QLIB_DATA_DIR

    if not all_kline:
        print("  [错误] 无K线数据可转换")
        return False

    print("  [Qlib转换] 构建交易日历...")
    calendar = build_calendar(all_kline)
    if len(calendar) < 100:
        print(f"  [错误] 交易日不足: {len(calendar)} 天")
        return False

    cal_dir = os.path.join(target_dir, "calendars")
    os.makedirs(cal_dir, exist_ok=True)
    with open(os.path.join(cal_dir, "day.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(calendar))

    calendar_index = {d: i for i, d in enumerate(calendar)}
    print(f"  [Qlib转换] 日历: {calendar[0]} ~ {calendar[-1]}，共 {len(calendar)} 天")

    print("  [Qlib转换] 构建工具列表...")
    inst_dir = os.path.join(target_dir, "instruments")
    os.makedirs(inst_dir, exist_ok=True)

    instruments: list[str] = []
    with open(os.path.join(inst_dir, "all.txt"), "w", encoding="utf-8") as f:
        for code, df in sorted(all_kline.items()):
            fname = code_to_fname(code)
            date_col = "日期" if "日期" in df.columns else "date"
            if date_col not in df.columns or df.empty:
                continue
            dates = []
            for d in df[date_col]:
                d_str = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
                dates.append(d_str)
            if not dates:
                continue
            f.write(f"{fname}\t{dates[0]}\t{dates[-1]}\n")
            instruments.append(fname)

    print(f"  [Qlib转换] 工具: {len(instruments)} 只")

    print("  [Qlib转换] 写入特征文件...")
    feature_dir = os.path.join(target_dir, "features")
    os.makedirs(feature_dir, exist_ok=True)

    fields = ["open", "high", "low", "close", "volume", "vwap"]
    total_fields = len(instruments) * len(fields)
    done = 0

    for code, df in sorted(all_kline.items()):
        fname = code_to_fname(code)
        if fname not in instruments:
            continue

        df_mapped = map_chinese_to_qlib(df)
        date_col = "date"
        if date_col not in df_mapped.columns:
            continue

        df_mapped = df_mapped.sort_values("date").reset_index(drop=True)

        date_strs = []
        for d in df_mapped["date"]:
            d_str = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
            date_strs.append(d_str)

        indices = [calendar_index.get(d) for d in date_strs if d in calendar_index]
        if not indices:
            continue
        start_idx = min(indices)
        n_cal = len(calendar)

        for field in fields:
            if field not in df_mapped.columns:
                continue
            values = np.full(n_cal - start_idx, np.nan, dtype=np.float32)
            for j, (d_str, idx) in enumerate(zip(date_strs, indices)):
                if idx is not None:
                    val = df_mapped[field].iloc[j]
                    if pd.notna(val) and np.isfinite(val):
                        values[idx - start_idx] = float(val)
            write_bin_file(feature_dir, fname, field, values, start_idx)
            done += 1
        if done % 2000 == 0:
            print(f"\r  [Qlib转换] 特征文件: {done}/{total_fields}", end="", flush=True)

    print(f"\r  [Qlib转换] 特征文件: {done}/{total_fields} 完成")
    print(f"  [Qlib转换] 数据已写入: {target_dir}")
    return True


def download_and_convert(force: bool = False, start_date: str = "2022-01-01",
                         end_date: str = None,
                         max_stocks: int = None) -> bool:
    """一站式：下载真实A股K线 → 转为 Qlib 格式

    force: 是否强制重新下载（忽略缓存）
    max_stocks: 限制股票数量（None=全部，用于快速测试）
    """
    target_dir = config.QLIB_DATA_DIR
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    # 检查是否已有数据
    cal_file = os.path.join(target_dir, "calendars", "day.txt")
    if not force and os.path.exists(cal_file):
        print(f"  Qlib数据已存在: {target_dir}")
        print(f"  如需重新下载，请使用 force=True 或删除该目录")
        return True

    # 1. 获取股票列表
    codes = get_main_board_codes(force=force)
    if not codes:
        print("  [失败] 无法获取主板股票列表")
        return False

    if max_stocks and len(codes) > max_stocks:
        import random
        random.seed(42)
        codes = sorted(random.sample(codes, max_stocks))
        print(f"  [抽样] 随机选取 {len(codes)} 只股票（加速测试）")

    # 2. 批量下载K线（baostock单会话顺序）
    all_kline = download_kline_batch(codes, start_date=start_date,
                                     end_date=end_date)
    if not all_kline:
        print("  [失败] 未下载到任何K线数据")
        return False

    # 3. 转为 Qlib 格式
    success = convert_to_qlib_format(all_kline, target_dir=target_dir)

    # 4. 缓存代码列表
    if success:
        with open(CODES_CACHE, "w", encoding="utf-8") as f:
            json.dump(list(all_kline.keys()), f, ensure_ascii=False)

    return success


def generate_synthetic_data(n_stocks: int = 100, n_days: int = 750,
                            start_date: str = "2022-01-01",
                            seed: int = 42) -> dict[str, pd.DataFrame]:
    """生成合成日K线数据（无网络时测试用）"""
    np.random.seed(seed)
    dates = pd.date_range(start_date, periods=n_days, freq="B")
    start_prices = np.random.uniform(5, 50, n_stocks)

    all_kline: dict[str, pd.DataFrame] = {}
    for i in range(n_stocks):
        if i < n_stocks // 2:
            code = f"60{i:04d}"
        else:
            code = f"00{i:04d}"

        trend = np.random.uniform(-0.3, 0.5)
        returns = np.random.randn(n_days) * 0.02 + trend / n_days
        close = start_prices[i] * np.cumprod(1 + returns)

        daily_range = np.abs(np.random.randn(n_days) * 0.02)
        high = close * (1 + daily_range * np.random.uniform(0.3, 1.0, n_days))
        low = close * (1 - daily_range * np.random.uniform(0.3, 1.0, n_days))
        open_p = low + (high - low) * np.random.uniform(0, 1, n_days)
        volume = np.abs(np.random.randn(n_days) * 0.3 + 1.0) * 1e7 * (1 + np.arange(n_days) / 200)

        df = pd.DataFrame({
            "日期": dates,
            "开盘": open_p,
            "收盘": close,
            "最高": high,
            "最低": low,
            "成交量": volume,
            "成交额": volume * close,
            "涨跌幅": returns,
            "换手率": np.abs(np.random.randn(n_days) * 0.02 + 0.03),
        })
        all_kline[code] = df

    return all_kline


if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv or "-f" in sys.argv
    synthetic = "--synthetic" in sys.argv or "-s" in sys.argv
    n_stocks = None  # None = 全部股票
    for a in sys.argv:
        if a.startswith("--stocks="):
            n_stocks = int(a.split("=")[1])

    print("=" * 55)
    print("  MindFactor Qlib 数据准备")
    print("=" * 55)
    print(f"  目标目录: {config.QLIB_DATA_DIR}")
    print(f"  强制重下载: {'是' if force else '否'}")
    print(f"  合成数据: {'是' if synthetic else '否 (baostock真实数据)'}")
    if n_stocks:
        print(f"  股票数量限制: {n_stocks}")
    else:
        print(f"  股票数量: 全部沪深主板")
    print("-" * 55)

    if synthetic:
        print("  [合成数据] 生成模拟K线数据...")
        all_kline = generate_synthetic_data(n_stocks=n_stocks or 100)
        print(f"  [合成数据] {len(all_kline)} 只股票")
        ok = convert_to_qlib_format(all_kline)
    else:
        ok = download_and_convert(force=force, max_stocks=n_stocks)

    if ok:
        print("\n  数据准备完成。")
    else:
        print("\n  数据准备失败。")
