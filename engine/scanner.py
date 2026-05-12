"""全市场实时扫描引擎 —— 东方财富实时数据 + 手工因子 + Alpha158 因子"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import time as time_module
import numpy as np
import pandas as pd
from datetime import datetime, time, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import config
from data.realtime import fetch_eastmoney_spot, fetch_tencent_spot
from data.universe import is_main_board
from data.history import fetch_kline
from data.calendar import is_trading_day as _calendar_is_trading_day, get_last_trading_day as _calendar_last_trading_day

# 手工因子模块
from factors.momentum import momentum_20d, momentum_60d
from factors.volume import volume_ratio_score, turnover_score
from factors.technical import calc_rsi, rsi_factor_score
from factors.intraday import intraday_reversal_score, low_open_high_walk_score
from factors.composite import composite_score

# Alpha158 因子（从回测引擎导入）
from engine.backtest import compute_alpha158

logger = logging.getLogger("MindFactor.scanner")

MAX_WORKERS = 12


# ── 本地缓存 ────────────────────────────
class DataCache:
    """本地缓存：同一天不重复请求"""

    def __init__(self):
        self._store: dict[str, dict] = {}

    def _key(self, code: str, date: str, mode: str = "") -> str:
        return f"{code}:{date}:{mode}"

    def get(self, code: str, date: str, mode: str = "") -> dict | None:
        return self._store.get(self._key(code, date, mode))

    def set(self, code: str, date: str, data: dict, mode: str = ""):
        self._store[self._key(code, date, mode)] = data

    def clear(self):
        self._store.clear()

    def size(self) -> int:
        return len(self._store)


_cache = DataCache()


# ── 交易时间判断 ────────────────────────
def is_trading_time(current_time: str) -> bool:
    """判断当前是否在交易时段内"""
    t = _parse_time(current_time)
    start = _parse_time(config.TRADING_START)
    end = _parse_time(config.TRADING_END)
    lunch_start = time(11, 30)
    lunch_end = time(13, 0)
    if not (start <= t <= end):
        return False
    if lunch_start <= t < lunch_end:
        return False
    return True


def get_data_mode(current_time: str | None = None) -> str:
    """返回当前数据模式：'实时数据' 或 '收盘数据'"""
    if current_time is None:
        current_time = datetime.now().strftime("%H:%M")
    return "实时数据" if is_trading_time(current_time) else "收盘数据"


def get_last_trading_day() -> str:
    """获取最近一个交易日日期（含节假日判断）"""
    return _calendar_last_trading_day()


def _parse_time(t_str: str) -> time:
    h, m = map(int, t_str.split(":"))
    return time(h, m)


# ── 进度条 ──────────────────────────────
def _print_progress(done: int, total: int, bar_width: int = 30):
    ratio = done / total if total > 0 else 0
    filled = int(bar_width * ratio)
    bar = "=" * max(0, filled - 1) + (">" if filled > 0 else "")
    bar = bar.ljust(bar_width)
    pct = int(ratio * 100)
    print(f"\r  [{bar}] {done}/{total} ({pct}%)", end="", flush=True)


# ── 单股因子计算 ────────────────────────
def _compute_factors(
    code: str, row: dict, data_mode: str
) -> dict:
    """对单只股票计算全部因子得分（手工因子 + Alpha158）

    row 包含东方财富实时快照字段：现价、量比、涨跌幅、涨跌额、换手率、最高、最低、今开、昨收
    返回含所有中间值的字典，供两阶段合成使用
    """
    price = float(row.get("现价", 0))
    volume_ratio = float(row.get("量比", 0))
    change_pct = float(row.get("涨跌幅", 0))
    change_amount = float(row.get("涨跌额", 0))
    turnover = float(row.get("换手率", 0))
    day_high = float(row.get("最高", 0))
    day_low = float(row.get("最低", 0))
    open_price = float(row.get("今开", 0))
    prev_close = float(row.get("昨收", 0))

    # ── 快照级因子（不需要历史数据）──
    vol_score = volume_ratio_score(volume_ratio)
    tn_score = turnover_score(turnover)

    # 日内因子：开盘涨跌幅、日内最低涨跌幅
    open_pct = (open_price - prev_close) / prev_close if prev_close > 0 else 0.0
    day_low_pct = (day_low - prev_close) / prev_close if prev_close > 0 else 0.0
    intra_rev = intraday_reversal_score(open_pct, change_pct, day_low_pct)
    lohw = low_open_high_walk_score(open_pct, change_pct)

    # ── K线级因子（需要历史数据）──
    kline = fetch_kline(code, days=70)
    has_kline = not kline.empty and len(kline) >= 10

    if has_kline:
        close = kline["收盘"]
        mom20 = momentum_20d(close)
        mom60 = momentum_60d(close)
        rsi_val = calc_rsi(close)
        rsi_score = rsi_factor_score(rsi_val) if not np.isnan(rsi_val) else 0.5
    else:
        mom20 = 0.5
        mom60 = 0.5
        rsi_val = 50.0
        rsi_score = 0.5

    # ── 手工因子合成得分 ──
    factor_scores = {
        "动量20日": mom20,
        "动量60日": mom60,
        "量比": vol_score,
        "换手率": tn_score,
        "RSI": rsi_score,
        "分时反包": intra_rev,
        "低开高走": lohw,
    }
    base_score = composite_score(factor_scores)

    # ── Alpha158 因子 ──
    alpha_vector = None  # 1D array of 158 floats, for cross-sectional normalization
    if has_kline:
        try:
            ohclv = pd.DataFrame({
                "open": kline["开盘"].values,
                "high": kline["最高"].values,
                "low": kline["最低"].values,
                "close": close.values,
                "vwap": close.values,  # VWAP用收盘价近似
                "volume": kline["成交量"].values,
            })
            alpha_df = compute_alpha158(ohclv)
            # 取最新一行（最后一个交易日）的158个因子值
            alpha_vector = alpha_df.iloc[-1].values.astype(np.float64)
        except Exception as e:
            logger.debug("Alpha158 计算失败 %s: %s", code, e)
            alpha_vector = None

    return {
        "代码": code,
        "现价": price,
        "量比": volume_ratio,
        "涨跌幅": change_pct,
        "涨跌额": change_amount,
        "RSI": rsi_val,
        "基础得分": base_score,
        "_alpha_vector": alpha_vector,
        "_has_kline": has_kline,
        # 个因子得分（调试用）
        "_mom20": mom20,
        "_mom60": mom60,
        "_vol_score": vol_score,
        "_tn_score": tn_score,
        "_rsi_score": rsi_score,
        "_intra_rev": intra_rev,
        "_lohw": lohw,
    }


def _cross_sectional_alpha(results: list[dict]) -> list[dict]:
    """对 Alpha158 因子做截面归一化，计算 Alpha 综合得分

    results: _compute_factors 返回的字典列表
    修改每个 result，添加 "Alpha得分" 字段
    """
    # 收集所有有效的 alpha_vector
    valid_indices = []
    valid_vectors = []
    for i, r in enumerate(results):
        av = r.get("_alpha_vector")
        if av is not None and len(av) == 158 and not np.all(np.isnan(av)):
            valid_indices.append(i)
            valid_vectors.append(av)

    if len(valid_vectors) < 2:
        for r in results:
            r["Alpha得分"] = 0.5
        return results

    # 堆叠为矩阵 (N_stocks × 158)
    alpha_matrix = np.stack(valid_vectors)  # shape: (N, 158)

    # 对每个因子做截面分位数归一化，累加各因子排名
    alpha_ranks = np.zeros(len(valid_vectors))
    valid_factor_count = 0
    for j in range(158):
        col = alpha_matrix[:, j]
        finite = np.isfinite(col)
        if finite.sum() < 2:
            continue
        valid_factor_count += 1
        valid_vals = col[finite]
        # 截面排名归一化到 0-1
        ranks = np.argsort(np.argsort(valid_vals)).astype(np.float64)
        normalized = ranks / (len(valid_vals) - 1)
        alpha_ranks[finite] += normalized

    # 平均所有有效因子的排名 → 0-1 得分
    alpha_scores = np.full(len(results), 0.5)
    if valid_factor_count > 0:
        for k, i in enumerate(valid_indices):
            alpha_scores[i] = round(float(alpha_ranks[k] / valid_factor_count), 4)

    for i, r in enumerate(results):
        r["Alpha得分"] = alpha_scores[i]

    return results


# ── 单股扫描（兼容旧接口）───────────────
def scan_single_stock(
    code_or_row, name: str = "", date: str = "", data_mode: str = "实时数据",
    verbose: bool = False,
) -> dict | None:
    """对单只股票计算因子得分，返回候选dict或None

    兼容两种调用方式：
    - 新：scan_single_stock(row: dict, date, data_mode)
    - 旧：scan_single_stock(code: str, name, date, data_mode)
    """
    if isinstance(code_or_row, (pd.Series, dict)):
        row = code_or_row
        actual_date = name if name else get_last_trading_day()
        actual_mode = date if date else "实时数据"
    else:
        # 旧接口：无真实数据，用模拟值
        code_str = str(code_or_row).zfill(6)
        actual_date = date if date else get_last_trading_day()
        actual_mode = data_mode
        row = {
            "代码": code_str,
            "名称": name,
            "现价": 0.0,
            "量比": 0.0,
            "涨跌幅": 0.0,
            "涨跌额": 0.0,
            "换手率": 0.0,
            "最高": 0.0,
            "最低": 0.0,
            "今开": 0.0,
            "昨收": 0.0,
        }

    code = str(row["代码"]).zfill(6)
    name_val = str(row.get("名称", ""))
    cached = _cache.get(code, actual_date, mode=actual_mode)
    if cached is not None:
        return cached

    # 计算全部因子
    factors = _compute_factors(code, row, actual_mode)

    # 单股调用时无截面，Alpha得分暂用0.5
    alpha_score = 0.5
    if factors["_alpha_vector"] is not None:
        alpha_score = 0.5  # 单股无法做截面归一化

    final_score = round(factors["基础得分"] * 0.7 + alpha_score * 0.3, 4)

    display_name = name_val
    if actual_mode == "收盘数据":
        display_name = f"{display_name}（收盘数据）"

    result = {
        "代码": code,
        "名称": display_name,
        "现价": factors["现价"],
        "量比": factors["量比"],
        "涨跌幅": factors["涨跌幅"],
        "涨跌额": factors["涨跌额"],
        "RSI": factors["RSI"],
        "合成得分": final_score,
        "数据来源": actual_mode,
    }

    _cache.set(code, actual_date, result, mode=actual_mode)
    return result


# ── 批量扫描 ────────────────────────────
def scan_all_stocks(
    stock_list_or_df,
    date: str = "",
    data_mode: str = "实时数据",
    max_workers: int = MAX_WORKERS,
    show_progress: bool = True,
) -> list[dict]:
    """两阶段批量扫描：并行计算因子 → 截面归一化Alpha158 → 合成最终得分"""
    if isinstance(stock_list_or_df, pd.DataFrame):
        df = stock_list_or_df
        stock_list = df.to_dict("records")
    else:
        stock_list = stock_list_or_df

    if not date:
        date = get_last_trading_day()

    total = len(stock_list)
    raw_results: list[dict] = []
    done = 0

    if show_progress:
        print(f"  扫描 {total} 只股票（{data_mode}，{max_workers}线程）...")

    # ── 阶段1：并行计算每只股票的因子 ──
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for s in stock_list:
            fut = executor.submit(_compute_factors, str(s["代码"]).zfill(6), s, data_mode)
            futures[fut] = s

        for future in as_completed(futures):
            done += 1
            if show_progress:
                _print_progress(done, total)
            try:
                result = future.result()
                if result is not None:
                    raw_results.append(result)
            except Exception as e:
                logger.debug("单股扫描异常: %s", e)

    if show_progress:
        print()

    # ── 阶段2：Alpha158截面归一化 + 最终合成 ──
    raw_results = _cross_sectional_alpha(raw_results)

    # ── 阶段3：合成最终得分，筛选 ──
    # 建立代码→名称映射
    code_to_name: dict[str, str] = {}
    for s in stock_list:
        c = str(s.get("代码", "")).zfill(6)
        if c and c not in code_to_name:
            code_to_name[c] = str(s.get("名称", ""))

    candidates: list[dict] = []
    for r in raw_results:
        base = r.get("基础得分", 0.5)
        alpha = r.get("Alpha得分", 0.5)
        # 手工因子权重70%（更可靠），Alpha158权重30%（辅助信号）
        final_score = round(base * 0.7 + alpha * 0.3, 4)

        if final_score >= config.MIN_COMPOSITE_SCORE:
            code = r["代码"]
            name_val = code_to_name.get(code, "")
            if data_mode == "收盘数据" and name_val:
                name_val = f"{name_val}（收盘数据）"

            candidates.append({
                "代码": code,
                "名称": name_val,
                "现价": r["现价"],
                "量比": r["量比"],
                "涨跌幅": r["涨跌幅"],
                "涨跌额": r["涨跌额"],
                "RSI": r["RSI"],
                "合成得分": final_score,
                "数据来源": data_mode,
            })

    candidates.sort(key=lambda x: x.get("合成得分", 0), reverse=True)
    return candidates


# ── 兼容旧接口 ──────────────────────────
def screen_by_volume_ratio(
    df: pd.DataFrame, threshold: float | None = None
) -> pd.DataFrame:
    """按量比阈值初筛"""
    if threshold is None:
        threshold = config.VOLUME_RATIO_SCREEN
    return df[df["量比"] > threshold].reset_index(drop=True)


def build_candidate_list(
    df: pd.DataFrame,
    factor_scores: dict,
    min_score: float | None = None,
    data_source: str = "实时数据",
) -> list[dict]:
    """构建候选股票列表：量比初筛 + 因子得分过滤"""
    if min_score is None:
        min_score = config.MIN_COMPOSITE_SCORE

    screened = screen_by_volume_ratio(df)
    candidates = []
    for _, row in screened.iterrows():
        code = row["代码"]
        score = factor_scores.get(code, 0.0)
        if score >= min_score:
            display_name = row["名称"]
            if data_source == "收盘数据":
                display_name = f"{display_name}（收盘数据）"
            candidates.append({
                "代码": code,
                "名称": display_name,
                "现价": row.get("现价", 0.0),
                "量比": row["量比"],
                "涨跌幅": row["涨跌幅"],
                "涨跌额": row.get("涨跌额", 0.0),
                "RSI": row.get("RSI", 50.0),
                "合成得分": score,
                "数据来源": data_source,
            })
    return candidates


# ── JSON 持久化 ─────────────────────────
def save_scan_result(candidates: list[dict], filepath: str, mode: str, scan_time: str):
    """将扫描结果写入本地 JSON 文件"""
    result = {
        "扫描时间": scan_time,
        "数据模式": mode,
        "候选数量": len(candidates),
        "候选列表": candidates,
    }
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


# ── 主板过滤 ────────────────────────────
def filter_main_board(df: pd.DataFrame) -> pd.DataFrame:
    """从快照中只保留沪深主板股票"""
    if df.empty:
        return df
    mask = df["代码"].apply(is_main_board)
    return df[mask].reset_index(drop=True)


def run_one_scan(output_dir: str = "data", verify_count: int = 5) -> dict:
    """执行一次扫描：从东方财富获取实时数据 → 因子打分 → 筛选候选 → 写入JSON"""

    _cache.clear()  # 清空缓存，确保每次扫描获取最新实时数据

    current_time = datetime.now().strftime("%H:%M")
    mode = get_data_mode(current_time)
    last_trading_day = get_last_trading_day()

    # ── 从腾讯财经获取沪深主板实时行情（主力），失败时回退东方财富 ──
    print(f"\n  [数据获取] 从腾讯财经接口获取沪深主板实时行情...")
    df = fetch_tencent_spot()
    print(f"  [数据获取] 腾讯财经返回 {len(df)} 只股票")

    if df.empty:
        print("  [回退] 腾讯财经无数据，尝试东方财富备用接口...")
        df = fetch_eastmoney_spot()
        print(f"  [数据获取] 东方财富返回 {len(df)} 只股票")

    if df.empty:
        print("  [警告] 未获取到数据，请检查网络或交易时段")
        return {
            "时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "模式": mode,
            "参考日": last_trading_day,
            "候选数": 0,
            "缓存数": 0,
            "候选列表": [],
        }

    # ── 验证打印：前N只股票的现价和量比 ──
    print(f"\n  [量比/现价验证] 前{verify_count}只股票:")
    print(f"  {'─' * 55}")
    print(f"  {'代码':<8} {'名称':<10} {'现价':>8} {'涨跌幅':>8} {'涨跌额':>8} {'量比':>6}")
    print(f"  {'─' * 65}")
    for _, row in df.head(verify_count).iterrows():
        code = str(row["代码"]).zfill(6)
        name = str(row["名称"])
        price = row.get("现价", 0)
        change = row.get("涨跌幅", 0) * 100
        amount = row.get("涨跌额", 0)
        vol_ratio = row.get("量比", 0)
        print(f"  {code:<8} {name:<10} {price:>8.2f} {change:>7.2f}% {amount:>7.3f} {vol_ratio:>6.2f}")
    print(f"  {'─' * 65}")

    # ── 涨跌幅范围过滤 ──
    df = df[
        (df["涨跌幅"] >= config.CHANGE_RANGE_MIN) &
        (df["涨跌幅"] <= config.CHANGE_RANGE_MAX)
    ].reset_index(drop=True)
    print(f"  [过滤] 涨跌幅 {config.CHANGE_RANGE_MIN*100:.0f}%~{config.CHANGE_RANGE_MAX*100:.0f}% → {len(df)} 只")

    # ── 量比初筛 ──
    df_screened = screen_by_volume_ratio(df)
    print(f"  [初筛] 量比 > {config.VOLUME_RATIO_SCREEN} → {len(df_screened)} 只")

    # ── 两阶段多因子打分（手工因子 + Alpha158 截面归一化）──
    print(f"  [打分] 两阶段因子计算中（手工7因子 + Alpha158截面）...")
    candidates = scan_all_stocks(df_screened, last_trading_day, mode, show_progress=True)
    print(f"  [精筛] 合成得分 >= {config.MIN_COMPOSITE_SCORE} → {len(candidates)} 只")

    # 写出 JSON
    filepath = os.path.join(output_dir, "scan_result.json")
    scan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_scan_result(candidates, filepath, mode, scan_time)

    return {
        "时间": scan_time,
        "模式": mode,
        "参考日": last_trading_day,
        "候选数": len(candidates),
        "缓存数": _cache.size(),
        "候选列表": candidates,
    }


# ── 主入口 ──────────────────────────────
if __name__ == "__main__":
    now = datetime.now()
    mode = get_data_mode(now.strftime("%H:%M"))
    last_trading_day = get_last_trading_day()

    print("=" * 55)
    print("  MindFactor 全市场扫描引擎 v4.0")
    print("=" * 55)
    print(f"  启动时间: {now.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  数据源:   腾讯财经 HTTP 实时接口（主力）/ 东方财富（备用）")
    print(f"  因子体系: 手工7因子 + Alpha158(截面归一化)")
    print(f"  交易时段: {config.TRADING_START} - {config.TRADING_END}")
    print(f"  当前模式: {mode}")
    if mode == "收盘数据":
        print(f"  参考日期: {last_trading_day}")
    print(f"  量比初筛: > {config.VOLUME_RATIO_SCREEN}")
    print(f"  得分阈值: >= {config.MIN_COMPOSITE_SCORE}")
    print(f"  扫描间隔: {config.SCAN_INTERVAL_MINUTES} 分钟")
    print(f"  输出文件: data/scan_result.json")
    print("-" * 55)

    scan_count = 0
    try:
        while True:
            scan_count += 1
            result = run_one_scan()
            print(f"\n  [#{scan_count}] {result['时间']} | 模式={result['模式']} | "
                  f"候选={result['候选数']}只 | 缓存={result['缓存数']}条 | "
                  f"→ 已写入 data/scan_result.json")

            wait = config.SCAN_INTERVAL_MINUTES * 60
            print(f"  等待 {config.SCAN_INTERVAL_MINUTES} 分钟后下次扫描...")
            time_module.sleep(wait)
    except KeyboardInterrupt:
        print("\n  扫描引擎已停止。")
        print("=" * 55)
