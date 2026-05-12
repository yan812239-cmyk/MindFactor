"""Qlib 回测引擎 —— Alpha158因子 + LightGBM模型 + 多股票组合回测

混合架构：
- 数据加载：从 Qlib 二进制格式读取（亦可使用内置表达式引擎计算因子）
- 因子计算：复用现有 Alpha158 表达式引擎（backtest.py）
- 模型训练：现有 LightGBM train_lightgbm()
- 组合回测：自定义多股票 TopK 等权调仓模拟
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any

import config
from engine.backtest import (
    compute_alpha158, compute_ic, compute_ic_summary,
    select_top_factors, train_lightgbm,
    calc_sharpe_ratio, calc_max_drawdown, _check_qlib,
)

QLIB_DATA_DIR = config.QLIB_DATA_DIR


def init_qlib_env(provider_uri: str = None) -> bool:
    """初始化 Qlib 环境，返回是否成功"""
    if provider_uri is None:
        provider_uri = QLIB_DATA_DIR
    try:
        import qlib
        qlib.init(provider_uri=provider_uri, region="cn")
        return True
    except Exception as e:
        warnings.warn(f"Qlib 初始化失败: {e}")
        return False


def load_instruments(provider_uri: str = None) -> list[str]:
    """从 Qlib 数据目录读取工具列表"""
    if provider_uri is None:
        provider_uri = QLIB_DATA_DIR
    inst_file = os.path.join(provider_uri, "instruments", "all.txt")
    if not os.path.exists(inst_file):
        return []
    instruments = []
    with open(inst_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if parts:
                instruments.append(parts[0])
    return instruments


def load_calendar(provider_uri: str = None) -> list[str]:
    """从 Qlib 数据目录读取交易日历"""
    if provider_uri is None:
        provider_uri = QLIB_DATA_DIR
    cal_file = os.path.join(provider_uri, "calendars", "day.txt")
    if not os.path.exists(cal_file):
        return []
    with open(cal_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_bin_file(filepath: str) -> np.ndarray:
    """读取 Qlib .bin 文件，返回 float32 数组

    格式: 4字节 uint32 start_index (LE) + N×4字节 float32
    """
    with open(filepath, "rb") as f:
        data = f.read()
    start_index = int(np.frombuffer(data[:4], dtype=np.uint32)[0])
    values = np.frombuffer(data[4:], dtype=np.float32)
    return values, start_index


def load_ohlcv_from_qlib(instrument: str, calendar: list[str],
                         fields: list[str] = None,
                         provider_uri: str = None) -> pd.DataFrame:
    """从 Qlib 二进制文件加载单只股票的 OHLCV 数据

    instrument: Qlib 格式名称 (sh600000 / sz000001)
    calendar: 全局交易日历
    """
    if provider_uri is None:
        provider_uri = QLIB_DATA_DIR
    if fields is None:
        fields = ["open", "high", "low", "close", "volume", "vwap"]

    feature_dir = os.path.join(provider_uri, "features", instrument)
    if not os.path.exists(feature_dir):
        return pd.DataFrame()

    result: dict[str, pd.Series] = {}
    for field in fields:
        fpath = os.path.join(feature_dir, f"{field}.day.bin")
        if not os.path.exists(fpath):
            continue
        try:
            values, start_idx = read_bin_file(fpath)
            # 构建完整长度序列
            full = np.full(len(calendar), np.nan, dtype=np.float32)
            end_pos = min(start_idx + len(values), len(calendar))
            copy_len = min(len(values), end_pos - start_idx)
            full[start_idx:end_pos] = values[:copy_len]
            result[field] = pd.Series(full, index=pd.Index(calendar, name="date"))
        except Exception:
            continue

    if not result:
        return pd.DataFrame()
    df = pd.DataFrame(result)
    df.index.name = "date"
    return df


def prepare_data_panel(instruments: list[str], calendar: list[str],
                       start_date: str = None, end_date: str = None,
                       max_stocks: int = None) -> dict[str, pd.DataFrame]:
    """批量加载多只股票的 OHLCV 数据

    返回 {instrument: DataFrame}，按日期范围过滤
    """
    if max_stocks and len(instruments) > max_stocks:
        instruments = instruments[:max_stocks]

    all_data: dict[str, pd.DataFrame] = {}
    for i, inst in enumerate(instruments):
        df = load_ohlcv_from_qlib(inst, calendar)
        if not df.empty and len(df) > 60:
            if start_date:
                df = df[df.index >= start_date]
            if end_date:
                df = df[df.index <= end_date]
            if len(df) >= 60:
                all_data[inst] = df
        if (i + 1) % 200 == 0:
            print(f"\r  [数据加载] {i+1}/{len(instruments)}", end="", flush=True)

    if len(all_data) != len(instruments):
        print(f"\r  [数据加载] {len(all_data)}/{len(instruments)} 只有效股票")
    return all_data


def build_multi_stock_df(all_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """将 {instrument: OHLCV_df} 转为带 MultiIndex (date, instrument) 的 DataFrame"""
    records = []
    for inst, df in all_data.items():
        for idx, row in df.iterrows():
            rec = {"instrument": inst, "date": idx}
            for col in df.columns:
                rec[col] = row[col]
            records.append(rec)

    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.set_index(["date", "instrument"]).sort_index()


def run_qlib_alpha158_backtest(
    start_date: str = None,
    end_date: str = None,
    train_ratio: float = None,
    top_k_factors: int = None,
    top_k_stocks: int = None,
    min_abs_ic: float = None,
    initial_capital: float = None,
    commission: float = None,
    max_stocks: int = None,
    verbose: bool = True,
) -> dict:
    """执行 Qlib Alpha158 + LightGBM 多股票回测

    返回包含 ic_analysis, metrics, equity_curve, trades 等字段的 dict
    """
    # 参数默认值
    if start_date is None:
        start_date = config.BACKTEST_START_DATE
    if end_date is None:
        end_date = config.BACKTEST_END_DATE or datetime.now().strftime("%Y-%m-%d")
    if train_ratio is None:
        train_ratio = config.BACKTEST_TRAIN_RATIO
    if top_k_factors is None:
        top_k_factors = config.BACKTEST_TOP_K_FACTORS
    if top_k_stocks is None:
        top_k_stocks = config.BACKTEST_TOP_K_STOCKS
    if min_abs_ic is None:
        min_abs_ic = config.BACKTEST_MIN_ABS_IC
    if initial_capital is None:
        initial_capital = config.BACKTEST_INITIAL_CAPITAL
    if commission is None:
        commission = config.BACKTEST_COMMISSION

    if verbose:
        print("=" * 65)
        print("  MindFactor Qlib Alpha158 + LightGBM 回测")
        print("=" * 65)
        print(f"  回测区间: {start_date} ~ {end_date}")
        print(f"  训练比例: {train_ratio:.0%}")
        print(f"  Top-K 因子: {top_k_factors}")
        print(f"  Top-K 持仓: {top_k_stocks}")
        print(f"  最小 |IC|: {min_abs_ic}")
        print(f"  初始资金: {initial_capital:,.0f}")
        print(f"  手续费: {commission:.0f}元/笔")
        if max_stocks:
            print(f"  最大股票数: {max_stocks}")
        print("-" * 65)

    # Step 1: 加载数据
    if verbose:
        print("  [1/6] 加载 Qlib 数据...")
    calendar = load_calendar()
    if not calendar:
        raise RuntimeError(f"日历文件不存在: {QLIB_DATA_DIR}/calendars/day.txt")

    calendar = [d for d in calendar if isinstance(d, str)]
    instruments = load_instruments()
    if not instruments:
        raise RuntimeError(f"工具文件不存在: {QLIB_DATA_DIR}/instruments/all.txt")

    if verbose:
        print(f"  日历: {calendar[0]} ~ {calendar[-1]}，{len(calendar)} 天")
        print(f"  工具: {len(instruments)} 只")

    all_data = prepare_data_panel(instruments, calendar, start_date, end_date,
                                  max_stocks=max_stocks)
    if not all_data:
        raise RuntimeError("无有效股票数据")

    if verbose:
        print(f"  有效股票: {len(all_data)} 只")

    # Step 2: 计算 Alpha158 因子
    if verbose:
        print("  [2/6] 计算 Alpha158 因子...")
    factor_records = []
    forward_records = []
    valid_instruments = []

    for i, (inst, df) in enumerate(sorted(all_data.items())):
        try:
            ohclv = pd.DataFrame({
                "open": df["open"].values,
                "high": df["high"].values,
                "low": df["low"].values,
                "close": df["close"].values,
                "vwap": df["vwap"].values if "vwap" in df.columns else df["close"].values,
                "volume": df["volume"].values,
            })
            alpha_df = compute_alpha158(ohclv)
            alpha_df.index = df.index

            # 前向1日收益率（预测目标）
            fwd = df["close"].pct_change(fill_method=None).shift(-1)
            fwd.name = "forward_return"

            # 过滤NaN列（因子预热期 + 无有效值的列）
            alpha_df = alpha_df.dropna(axis=1, how="all")
            # 过滤超过50%为NaN的列
            alpha_df = alpha_df.loc[:, alpha_df.isna().mean() <= 0.5]
            if alpha_df.empty:
                continue
            # 只要大部分列有值即可
            valid_mask = (alpha_df.isna().sum(axis=1) <= alpha_df.shape[1] * 0.3) & fwd.notna()
            if valid_mask.sum() < 60:
                continue

            alpha_valid = alpha_df[valid_mask]
            fwd_valid = fwd[valid_mask]

            for date in alpha_valid.index:
                row = {"instrument": inst, "date": date}
                for col in alpha_valid.columns:
                    row[col] = alpha_valid.loc[date, col]
                factor_records.append(row)

                forward_records.append({
                    "instrument": inst,
                    "date": date,
                    "forward_return": fwd_valid.loc[date],
                })

            valid_instruments.append(inst)
        except Exception:
            continue

        if (i + 1) % 100 == 0 and verbose:
            print(f"\r  [因子计算] {i+1}/{len(all_data)}", end="", flush=True)

    if verbose:
        print(f"\r  [因子计算] {len(valid_instruments)} 只有效股票，{len(factor_records)} 条因子记录")

    if len(factor_records) < 500:
        raise RuntimeError(f"因子数据不足: {len(factor_records)} 条")

    factor_df = pd.DataFrame(factor_records).set_index(["date", "instrument"]).sort_index()
    fwd_df = pd.DataFrame(forward_records).set_index(["date", "instrument"]).sort_index()

    # Step 3: 训练/回测分割（必须在IC分析之前，防止测试数据泄露到因子筛选）
    if verbose:
        print("  [3/6] 分割训练/回测日期...")

    dates = sorted(set(d for d, _ in factor_df.index))
    split_idx = int(len(dates) * train_ratio)
    train_dates_all = dates[:split_idx]
    test_dates = dates[split_idx:]

    # 移除训练集最后一天：其forward_return使用了回测集第一天的收盘价
    if len(train_dates_all) > 1:
        train_dates = train_dates_all[:-1]
    else:
        train_dates = train_dates_all

    if verbose:
        print(f"    训练期: {train_dates[0]} ~ {train_dates[-1]} ({len(train_dates)} 天)")
        print(f"    回测期: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)} 天)")

    # Step 4: IC 分析（仅使用训练数据）
    if verbose:
        print("  [4/6] IC 分析（仅训练集）...")

    train_ic_mask = factor_df.index.get_level_values("date").isin(train_dates)
    X_train_ic = factor_df.loc[train_ic_mask]
    y_train_ic = fwd_df.loc[train_ic_mask, "forward_return"]

    factor_names = [c for c in X_train_ic.columns]
    ic_summary = compute_ic_summary(X_train_ic, y_train_ic, method="spearman")
    selected = select_top_factors(ic_summary, min_abs_ic=min_abs_ic, max_factors=top_k_factors)

    if len(selected) == 0:
        selected = ic_summary.head(min(top_k_factors, len(ic_summary)))["因子"].tolist()
        if verbose:
            print(f"    警告: 无因子满足 |IC| >= {min_abs_ic}，使用 Top-{len(selected)}")

    if verbose:
        print(f"    入选因子: {len(selected)} 个")
        for _, row in ic_summary.head(5).iterrows():
            print(f"    {row['因子']:12s}  IC={row['IC_mean']:+.4f}  "
                  f"IC_std={row['IC_std']:.4f}  ICIR={row['ICIR']:.4f}")

    # Step 5: 训练 LightGBM
    if verbose:
        print(f"  [5/6] 训练 LightGBM...")

    train_mask = factor_df.index.get_level_values("date").isin(train_dates)
    X_train_full = factor_df.loc[train_mask, selected]
    y_train_full = fwd_df.loc[train_mask, "forward_return"]

    train_valid = y_train_full.notna() & X_train_full.notna().all(axis=1)
    X_train = X_train_full[train_valid]
    y_train = y_train_full[train_valid]

    model, importance = train_lightgbm(X_train, y_train)

    if verbose:
        print(f"    Top-5 特征重要性:")
        for _, row in importance.head(5).iterrows():
            print(f"      {row['feature']:12s}  {row['importance']:.4f}")

    # Step 6: 多股票组合回测（T-1日预测 → T日开盘价执行，消除未来函数）
    if verbose:
        print("  [6/6] 执行组合回测（T-1日信号 → T日开盘价成交）...")

    # Phase 1: 预计算每个回测日的预测值（仅使用当日EOD因子数据）
    daily_predictions: dict = {}  # {date: {instrument: pred_score}}
    for date in test_dates:
        day_data = factor_df.xs(date, level="date", drop_level=False)
        if day_data.empty:
            daily_predictions[date] = {}
            continue
        try:
            X_day = day_data[selected].fillna(0)
            preds = model.predict(X_day)
            pred_series = pd.Series(
                preds,
                index=day_data.index.get_level_values("instrument"),
            )
            daily_predictions[date] = pred_series.to_dict()
        except Exception:
            daily_predictions[date] = {}

    # Phase 2: 逐日执行（前一日预测决定当日目标持仓，当日开盘价成交）
    portfolio_nav = initial_capital
    cash = initial_capital
    positions: dict[str, dict] = {}  # {instrument: {shares, cost}}
    daily_records = []
    trades = []

    for i, date in enumerate(test_dates):
        # 前一日预测决定今日目标股票
        if i == 0:
            target_insts: list[str] = []
        else:
            prev_date = test_dates[i - 1]
            prev_preds = daily_predictions.get(prev_date, {})
            valid_prev = {
                inst: p for inst, p in prev_preds.items()
                if np.isfinite(p)
            }
            sorted_prev = sorted(valid_prev.items(), key=lambda x: x[1], reverse=True)
            target_insts = [inst for inst, _ in sorted_prev[:top_k_stocks]]

        # 获取当日开盘价（执行）和收盘价（估值）
        open_prices: dict[str, float] = {}
        close_prices: dict[str, float] = {}
        all_insts_today = set(target_insts) | set(positions.keys())
        for inst in all_insts_today:
            if inst in all_data:
                df_inst = all_data[inst]
                if date in df_inst.index:
                    o = float(df_inst.loc[date, "open"])
                    c = float(df_inst.loc[date, "close"])
                    if np.isfinite(o) and o > 0:
                        open_prices[inst] = o
                    if np.isfinite(c) and c > 0:
                        close_prices[inst] = c

        # 卖出不在目标列表中的持仓（以当日开盘价执行）
        to_sell = [inst for inst in positions if inst not in target_insts]
        for inst in to_sell:
            if inst in open_prices:
                sell_price = open_prices[inst]
                shares = positions[inst]["shares"]
                buy_cost = positions[inst]["cost"]
                proceeds = shares * sell_price - commission
                cash += proceeds
                trades.append({
                    "类型": "卖出",
                    "日期": date,
                    "标的": inst,
                    "价格": round(sell_price, 3),
                    "股数": int(shares),
                    "金额": round(proceeds, 2),
                    "收益率": round(sell_price / buy_cost - 1, 4),
                })
        for inst in to_sell:
            del positions[inst]

        # 买入新目标（以当日开盘价执行，等权分配）
        current_insts = set(positions.keys())
        new_insts = [inst for inst in target_insts if inst not in current_insts]

        if new_insts:
            stock_value_current = sum(
                positions[inst]["shares"] * open_prices.get(inst, close_prices.get(inst, 0))
                for inst in current_insts
                if inst in open_prices or inst in close_prices
            )
            total_equity = cash + stock_value_current
            n_targets = len(current_insts) + len(new_insts)
            target_value = total_equity / max(n_targets, 1)

            for inst in new_insts:
                if inst not in open_prices:
                    continue
                buy_price = open_prices[inst]
                max_shares = int(target_value / buy_price / 100) * 100
                if max_shares <= 0:
                    continue
                affordable = int((cash - commission) / buy_price / 100) * 100
                shares = min(max_shares, affordable)
                if shares < 100:
                    continue
                cost = shares * buy_price + commission
                if cost <= cash:
                    cash -= cost
                    positions[inst] = {"shares": shares, "cost": buy_price}
                    trades.append({
                        "类型": "买入",
                        "日期": date,
                        "标的": inst,
                        "价格": round(buy_price, 3),
                        "股数": int(shares),
                        "金额": round(cost, 2),
                    })

        # 计算当日净值（以收盘价估值）
        stock_value = sum(
            positions[inst]["shares"] * close_prices.get(inst, 0)
            for inst in positions
            if inst in close_prices
        )
        portfolio_nav = cash + stock_value

        daily_records.append({
            "date": date,
            "nav": round(portfolio_nav, 2),
            "cash": round(cash, 2),
            "stock_value": round(stock_value, 2),
            "positions": len(positions),
        })

    # 期末清仓
    last_date = test_dates[-1]
    for inst in list(positions.keys()):
        if inst in all_data and last_date in all_data[inst].index:
            close_price = float(all_data[inst].loc[last_date, "close"])
            proceeds = positions[inst]["shares"] * close_price - commission
            cash += proceeds
            trades.append({
                "类型": "清仓",
                "日期": last_date,
                "标的": inst,
                "价格": round(close_price, 3),
                "金额": round(proceeds, 2),
            })

    # Step 7: 计算指标
    if verbose:
        print("  生成报告...")

    daily_df = pd.DataFrame(daily_records)
    metrics = _compute_portfolio_metrics(daily_df, trades, initial_capital)

    # 基准收益（等权持有全部股票）
    benchmark_nav = _compute_benchmark_nav(all_data, test_dates, initial_capital)
    if benchmark_nav and len(benchmark_nav) == len(daily_df):
        daily_df["benchmark"] = benchmark_nav
        benchmark_return = (benchmark_nav[-1] / initial_capital - 1) if benchmark_nav else 0
        metrics["基准收益"] = round(float(benchmark_return), 4)
        metrics["超额收益"] = round(metrics["总收益率"] - benchmark_return, 4)

    result = {
        "strategy": "Alpha158 + LightGBM",
        "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "start_date": start_date,
            "end_date": end_date,
            "train_ratio": train_ratio,
            "top_k_factors": top_k_factors,
            "top_k_stocks": top_k_stocks,
            "min_abs_ic": min_abs_ic,
            "initial_capital": initial_capital,
            "commission": commission,
            "total_stocks": len(valid_instruments),
        },
        "ic_analysis": ic_summary.head(30).to_dict("records"),
        "selected_factors": selected,
        "feature_importance": importance.head(30).to_dict("records"),
        "metrics": metrics,
        "equity_curve": daily_df[["date", "nav"]].to_dict("records"),
        "daily_returns": _compute_daily_returns(daily_df),
        "trades": trades,
        "benchmark": benchmark_nav,
    }

    if verbose:
        print()
        _print_metrics(metrics)
        # 打印前10条交易记录验证
        if trades:
            print()
            print("  【交易记录验证 (前10条)】")
            buy_count = sum(1 for t in trades if t["类型"] == "买入")
            sell_count = sum(1 for t in trades if t["类型"] in ("卖出", "清仓"))
            print(f"  买入: {buy_count} 笔, 卖出/清仓: {sell_count} 笔, 总计: {len(trades)} 笔")
            for i, t in enumerate(trades[:10]):
                ret_str = f" {t.get('收益率', 0):+.2%}" if '收益率' in t else ""
                print(f"  [{i+1}] {t['日期']} {t['类型']} {t['标的']} "
                      f"@{t['价格']} x{t['股数']}股 {t['金额']:,.0f}{ret_str}")

    return result


def _compute_portfolio_metrics(daily_df: pd.DataFrame, trades: list[dict],
                               initial_capital: float) -> dict:
    """计算组合回测绩效指标"""
    # 胜率：仅统计已平仓的卖出交易（有收益率的）
    sell_trades = [t for t in trades if "收益率" in t]
    n_sells = len(sell_trades)
    wins = sum(1 for t in sell_trades if t.get("收益率", 0) > 0)

    if daily_df.empty or len(daily_df) < 2:
        return {"总交易次数": 0, "胜率": 0.0}

    returns = daily_df["nav"].pct_change().dropna()
    final_nav = float(daily_df["nav"].iloc[-1])
    total_return = (final_nav / initial_capital - 1)

    # 年化收益
    years = len(daily_df) / 252
    annual_return = (1 + total_return) ** (1 / max(years, 1/252)) - 1 if years > 0 else 0.0

    # 夏普
    sharpe = calc_sharpe_ratio(returns)

    # 最大回撤
    max_dd = calc_max_drawdown(daily_df["nav"])

    # 日胜率
    daily_win_rate = float((returns > 0).mean()) if len(returns) > 0 else 0.0

    # 日均换手（当日买卖总额 / 2 / 组合净值，平均到每日）
    avg_turnover = 0.0
    if trades and not daily_df.empty:
        from collections import defaultdict
        nav_map = dict(zip(daily_df["date"], daily_df["nav"]))
        daily_amounts = defaultdict(float)
        for t in trades:
            d = t.get("日期", "")
            amt = abs(t.get("金额", 0))
            if d and amt > 0 and d in nav_map:
                daily_amounts[d] += amt
        daily_turnover_rates = []
        for d, amt in daily_amounts.items():
            if nav_map[d] > 0:
                daily_turnover_rates.append(amt / nav_map[d] / 2)
        if daily_turnover_rates:
            avg_turnover = float(np.mean(daily_turnover_rates))

    # 平均盈亏比
    if n_sells > 0:
        win_returns = [t["收益率"] for t in sell_trades if t["收益率"] > 0]
        loss_returns = [abs(t["收益率"]) for t in sell_trades if t["收益率"] <= 0]
        avg_win = sum(win_returns) / len(win_returns) if win_returns else 0
        avg_loss = sum(loss_returns) / len(loss_returns) if loss_returns else 0
        profit_loss_ratio = round(avg_win / avg_loss, 4) if avg_loss > 0 else 0
    else:
        profit_loss_ratio = 0.0

    return {
        "总交易日": len(daily_df),
        "总交易次数": n_sells,
        "最终净值": round(final_nav, 2),
        "总收益率": round(total_return, 4),
        "年化收益率": round(annual_return, 4),
        "最大回撤": max_dd,
        "夏普比率": sharpe,
        "胜率": round(wins / n_sells, 4) if n_sells > 0 else 0.0,
        "日胜率": round(daily_win_rate, 4),
        "日均换手": round(avg_turnover, 4),
        "盈亏比": profit_loss_ratio,
    }


def _compute_benchmark_nav(all_data: dict[str, pd.DataFrame],
                           dates: list[str],
                           initial_capital: float) -> list[float]:
    """计算等权持有基准净值（沪深300等权近似）

    每只股票等权配置，逐日计算平均收益率后累乘。
    """
    instruments = list(all_data.keys())
    if not instruments or len(dates) < 1:
        return []

    # 确定每只股票的基准价（回测期内首个有效收盘价）
    base_prices: dict[str, float] = {}
    for inst in instruments:
        df = all_data[inst]
        for date in dates:
            if date in df.index:
                close = float(df.loc[date, "close"])
                if np.isfinite(close) and close > 0:
                    base_prices[inst] = close
                    break

    if not base_prices:
        return [initial_capital] * len(dates)

    prev_closes = dict(base_prices)  # 上期收盘（用于计算逐日收益率）
    nav = [initial_capital]
    prev_date_has_data = True

    for i, date in enumerate(dates):
        # 累加当日所有有效股票的日收益率
        daily_returns = []
        next_closes: dict[str, float] = {}
        for inst in instruments:
            df = all_data[inst]
            if date in df.index:
                close = float(df.loc[date, "close"])
                if np.isfinite(close) and close > 0:
                    next_closes[inst] = close
                    if inst in prev_closes and prev_closes[inst] > 0:
                        daily_returns.append(close / prev_closes[inst] - 1)

        if daily_returns:
            avg_return = sum(daily_returns) / len(daily_returns)
            nav.append(nav[-1] * (1 + avg_return))
            prev_closes = next_closes
        else:
            nav.append(nav[-1])

    return nav[1:]  # 去掉初始的 initial_capital 占位


def _compute_daily_returns(daily_df: pd.DataFrame) -> list[dict]:
    """计算日收益率序列"""
    if daily_df.empty or len(daily_df) < 2:
        return []
    returns = daily_df["nav"].pct_change().dropna()
    result = []
    for i, (idx, r) in enumerate(returns.items()):
        date = daily_df["date"].iloc[i + 1]
        result.append({"date": str(date), "return": round(float(r), 6)})
    return result


def _print_metrics(metrics: dict):
    """打印回测指标"""
    print("-" * 65)
    print("  【回测绩效】")
    for key, label in [
        ("总交易日", "总交易日"),
        ("总交易次数", "总交易次数"),
        ("最终净值", "最终净值"),
        ("总收益率", "总收益率"),
        ("年化收益率", "年化收益率"),
        ("最大回撤", "最大回撤"),
        ("夏普比率", "夏普比率"),
        ("胜率", "胜率"),
        ("日胜率", "日胜率"),
        ("日均换手", "日均换手"),
        ("基准收益", "基准收益"),
        ("超额收益", "超额收益"),
    ]:
        if key in metrics:
            val = metrics[key]
            if isinstance(val, float) and key not in ("夏普比率", "最终净值", "总交易次数", "总交易日"):
                print(f"    {label}: {val:.2%}")
            else:
                print(f"    {label}: {val:.4f}")
    print("-" * 65)


def save_backtest_result(result: dict, filepath: str = None):
    """将回测结果写入 JSON 文件"""
    if filepath is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        filepath = os.path.join(data_dir, "backtest_result.json")

    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # 转换 numpy 类型为 Python 原生类型
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
            return obj.strftime("%Y-%m-%d")
        if isinstance(obj, dict):
            return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(i) for i in obj]
        return obj

    result_clean = convert(result)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(result_clean, f, ensure_ascii=False, indent=2)

    print(f"  回测结果已保存至: {filepath}")


def main():
    """主入口：运行7因子规则策略回测并保存结果"""
    import argparse
    parser = argparse.ArgumentParser(description="MindFactor 回测引擎 (7因子规则策略)")
    parser.add_argument("--start", type=str, default=None, help="回测起始日期")
    parser.add_argument("--end", type=str, default=None, help="回测结束日期")
    parser.add_argument("--max-stocks", type=int, default=None, help="最大股票数量（加速测试）")
    parser.add_argument("--no-save", action="store_true", help="不保存结果JSON")
    parser.add_argument("--ml", action="store_true", help="使用旧版Alpha158+LightGBM策略")
    parser.add_argument("--top-k-factors", type=int, default=None, help="(仅--ml) Top-K因子数")
    parser.add_argument("--top-k-stocks", type=int, default=None, help="(仅--ml) Top-K持仓数")
    args = parser.parse_args()

    start_d = args.start or config.BACKTEST_START_DATE
    end_d = args.end or config.BACKTEST_END_DATE or datetime.now().strftime("%Y-%m-%d")

    try:
        if args.ml:
            # 旧版: Alpha158 + LightGBM
            result = run_qlib_alpha158_backtest(
                start_date=args.start,
                end_date=args.end,
                top_k_factors=args.top_k_factors,
                top_k_stocks=args.top_k_stocks,
                max_stocks=args.max_stocks,
            )
        else:
            # 默认: 7因子规则策略
            from engine.rule_strategy import run_rule_backtest

            calendar = load_calendar()
            instruments = load_instruments()
            all_data = prepare_data_panel(instruments, calendar, start_d, end_d,
                                           max_stocks=args.max_stocks or config.RULE_MAX_STOCKS)

            rule_result = run_rule_backtest(all_data, calendar, start_d, end_d,
                                            verbose=True)

            # 包装为统一格式
            daily_df = rule_result["daily"]
            result = {
                "strategy": rule_result["strategy"],
                "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "config": {
                    "start_date": start_d, "end_date": end_d,
                    "train_ratio": config.BACKTEST_TRAIN_RATIO,
                    "initial_capital": config.BACKTEST_INITIAL_CAPITAL,
                    "commission": config.BACKTEST_COMMISSION,
                    "max_positions": config.RULE_MAX_POSITIONS,
                    "min_hold_days": config.RULE_MIN_HOLD_DAYS,
                    "rebalance_days": config.RULE_REBALANCE_DAYS,
                    "max_turnover": config.RULE_MAX_TURNOVER_RATIO,
                    "stop_loss": config.RULE_STOP_LOSS,
                    "min_score": config.RULE_MIN_SCORE,
                    "total_stocks": len(all_data),
                },
                "metrics": rule_result["metrics"],
                "trades": rule_result["trades"],
                "equity_curve": [float(r["nav"]) for r in daily_df.to_dict("records")],
                "daily_returns": daily_df["nav"].pct_change().dropna().tolist(),
                "benchmark": rule_result["benchmark"],
                "alpha_selected": rule_result.get("alpha_selected", []),
            }

        if not args.no_save:
            save_backtest_result(result)

    except RuntimeError as e:
        print(f"\n  回测失败: {e}")
        print("  请先运行数据准备: python -m MindFactor.data.qlib_converter")


if __name__ == "__main__":
    main()
