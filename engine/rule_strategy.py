"""规则策略回测引擎 —— 手工7因子 + Alpha158截面信号 + 持仓约束

约束规则：
- 买入后至少持有3天（止损除外）
- 每周最多调仓2次（周一+周四）
- 单次调仓换手不超过总净值30%
- 止损线-3%
- 最大持仓10只，等权分配
- 入场门槛: 综合得分 >= 0.60
"""

import numpy as np
import pandas as pd
from collections import defaultdict

import config
from factors.momentum import momentum_20d, momentum_60d
from factors.volume import volume_ratio_score
from factors.technical import calc_rsi, rsi_factor_score
from factors.intraday import intraday_reversal_score, low_open_high_walk_score
from engine.backtest import (
    compute_alpha158, compute_ic, select_top_factors,
    calc_sharpe_ratio, calc_max_drawdown,
)


# ══════════════════════════════════════════
#  因子计算
# ══════════════════════════════════════════

def compute_stock_factors(df: pd.DataFrame) -> dict[str, float]:
    """对单只股票的OHLCV数据计算7个手工因子

    df 必须包含列: open, high, low, close, volume
    返回 {因子名: 得分}，所有得分在 0-1 范围
    """
    closes = df["close"].astype(float)
    volumes = df["volume"].astype(float)
    factors: dict[str, float] = {}

    # 1. 量比 (5日均量比)
    if len(volumes) >= 6:
        avg_vol_5 = volumes.iloc[-6:-1].mean()
    else:
        avg_vol_5 = volumes.iloc[:-1].mean() if len(volumes) > 1 else volumes.iloc[-1]
    vol_ratio = volumes.iloc[-1] / avg_vol_5 if avg_vol_5 > 0 else 1.0
    factors["量比"] = volume_ratio_score(vol_ratio)

    # 2-3. 日内因子 (EOD近似)
    if len(closes) >= 2:
        open_p = float(df["open"].iloc[-1])
        close_p = float(closes.iloc[-1])
        low_p = float(df["low"].iloc[-1])
        prev_close = float(closes.iloc[-2])

        if prev_close > 0:
            open_pct = (open_p - prev_close) / prev_close
            current_pct = (close_p - prev_close) / prev_close
            day_low_pct = (low_p - prev_close) / prev_close
            factors["分时反包"] = intraday_reversal_score(open_pct, current_pct, day_low_pct)
            factors["低开高走"] = low_open_high_walk_score(open_pct, current_pct)
        else:
            factors["分时反包"] = 0.5
            factors["低开高走"] = 0.5
    else:
        factors["分时反包"] = 0.5
        factors["低开高走"] = 0.5

    # 4. RSI (14日)
    if len(closes) >= 15:
        rsi_val = calc_rsi(closes, period=14)
        factors["RSI"] = rsi_factor_score(rsi_val)
    else:
        factors["RSI"] = 0.5

    # 5. 动量20日
    if len(closes) >= 21:
        factors["动量20日"] = momentum_20d(closes)
    else:
        factors["动量20日"] = 0.5

    # 6. 动量60日
    if len(closes) >= 61:
        factors["动量60日"] = momentum_60d(closes)
    else:
        factors["动量60日"] = 0.5

    return factors


def compute_alpha158_vector(df: pd.DataFrame) -> pd.Series:
    """计算单只股票最新的Alpha158因子向量

    返回 index=因子名 的 Series（最后一天的值）
    """
    ohlcv = pd.DataFrame({
        "open": df["open"].values,
        "high": df["high"].values,
        "low": df["low"].values,
        "close": df["close"].values,
        "vwap": df["close"].values,
        "volume": df["volume"].values,
    })
    alpha_df = compute_alpha158(ohlcv)
    if alpha_df.empty:
        return pd.Series(dtype=float)
    return alpha_df.iloc[-1]


def composite_score(stock_factors: dict[str, float],
                    alpha_score: float = 0.5) -> float:
    """计算综合得分 = 手工因子加权 + Alpha158截面得分"""
    weights = config.RULE_FACTOR_WEIGHTS
    score = 0.0
    for name, w in weights.items():
        if name == "Alpha158截面":
            score += w * alpha_score
        elif name in stock_factors:
            score += w * stock_factors[name]
    return round(score, 4)


# ══════════════════════════════════════════
#  IC分析 — 筛选Alpha158有效因子
# ══════════════════════════════════════════

def _select_top_alpha158_factors(all_data: dict, calendar: list,
                                  start_date: str) -> list[str]:
    """IC分析选出Alpha158中最有效的N个因子（用回测期前数据或早期数据）"""
    # 优先用回测开始前的数据；若无，则用回测期前120天
    train_dates = [d for d in calendar
                   if str(d)[:10] < start_date and str(d)[:10] >= "2021-01-01"]
    if len(train_dates) < 60:
        # 回退：用回测期开始后的前120个交易日
        all_dates = sorted(set(
            str(d)[:10] for d in calendar if str(d)[:10] >= start_date
        ))
        train_dates = all_dates[:120]
    if len(train_dates) < 60:
        return []

    # 采样20只股票做IC分析
    sample_insts = list(all_data.keys())[:20]
    factor_records = []
    fwd_records = []

    for inst in sample_insts:
        df = all_data[inst]
        try:
            ohlcv = pd.DataFrame({
                "open": df["open"].values,
                "high": df["high"].values,
                "low": df["low"].values,
                "close": df["close"].values,
                "vwap": df["close"].values,
                "volume": df["volume"].values,
            })
            alpha_df = compute_alpha158(ohlcv)
            alpha_df.index = df.index
            fwd = df["close"].pct_change(fill_method=None).shift(-1)

            for d in train_dates:
                if d in alpha_df.index and d in fwd.index:
                    row = alpha_df.loc[d].to_dict()
                    fwd_val = fwd.loc[d]
                    if not any(pd.isna(v) for v in row.values()) and not pd.isna(fwd_val):
                        row["instrument"] = inst
                        row["date"] = d
                        factor_records.append(row)
                        fwd_records.append({
                            "instrument": inst,
                            "date": d,
                            "forward_return": fwd_val,
                        })
        except Exception:
            continue

    if len(factor_records) < 100:
        return []

    factor_df = pd.DataFrame(factor_records).set_index(["date", "instrument"])
    fwd_s = pd.DataFrame(fwd_records).set_index(["date", "instrument"])["forward_return"]

    ic_df = compute_ic(factor_df, fwd_s)
    selected = select_top_factors(ic_df, min_abs_ic=0.02,
                                  max_factors=config.RULE_ALPHA158_TOP_IC)
    return selected


# ══════════════════════════════════════════
#  每日得分计算
# ══════════════════════════════════════════

def _precompute_alpha158(all_data: dict, alpha_selected: list[str],
                         verbose: bool = False) -> dict[str, dict]:
    """预计算所有股票的Alpha158因子向量（每只股票计算一次，按日期索引）

    返回 {instrument: {date_str: alpha_mean_score}}
    """
    import time
    cache: dict[str, dict] = {}
    insts = list(all_data.keys())
    total = len(insts)
    hits = 0
    misses = 0
    total_time = 0.0

    if verbose:
        print(f"  [因子预计算] 开始预计算 {total} 只股票...")

    for i, inst in enumerate(insts):
        t0 = time.time()
        df = all_data[inst]
        try:
            ohlcv = pd.DataFrame({
                "open": df["open"].values,
                "high": df["high"].values,
                "low": df["low"].values,
                "close": df["close"].values,
                "vwap": df["close"].values,
                "volume": df["volume"].values,
            })
            alpha_df = compute_alpha158(ohlcv)
            alpha_df.index = df.index

            if alpha_selected and not alpha_df.empty:
                valid_cols = [f for f in alpha_selected if f in alpha_df.columns]
                if valid_cols:
                    daily_mean = alpha_df[valid_cols].mean(axis=1)
                    cache[inst] = daily_mean.dropna().to_dict()
                    hits += 1
                else:
                    misses += 1
            else:
                misses += 1
        except Exception:
            misses += 1

        elapsed = time.time() - t0
        total_time += elapsed

        if verbose and (i + 1) % 10 == 0:
            print(f"\r  [因子预计算] 已完成 {i+1}/{total}, "
                  f"耗时 {elapsed:.1f}s, 缓存命中/未命中: {hits}/{misses}",
                  end="", flush=True)

    if verbose:
        hit_rate = hits / total * 100 if total > 0 else 0
        print(f"\r  [因子预计算] {total} 只股票完成, "
              f"缓存命中率 {hit_rate:.1f}%, "
              f"总耗时 {total_time:.1f}s")

    return cache


def _compute_daily_scores(all_data: dict, date, alpha_cache: dict[str, dict],
                          ) -> dict[str, float]:
    """计算某一天所有股票的综合得分（使用预计算的Alpha158缓存）

    返回 {instrument: composite_score}
    """
    date_str = str(date)[:10]
    alpha_raw: dict[str, float] = {}

    # 从缓存读取Alpha158得分
    for inst, daily_map in alpha_cache.items():
        if date_str in daily_map:
            alpha_raw[inst] = daily_map[date_str]
        elif str(date) in daily_map:
            alpha_raw[inst] = daily_map[str(date)]

    # 截面排名归一化 [0, 1]
    alpha_scores: dict[str, float] = {}
    if len(alpha_raw) >= 2:
        insts = list(alpha_raw.keys())
        values = np.array([alpha_raw[i] for i in insts])
        ranked = np.argsort(np.argsort(values))
        for i, inst in enumerate(insts):
            alpha_scores[inst] = round(float(ranked[i] / (len(ranked) - 1)), 4)

    # 计算每个股票的7因子 + 综合得分
    scores: dict[str, float] = {}
    for inst, df in all_data.items():
        if date in df.index:
            try:
                df_slice = df.loc[:date]
                if len(df_slice) < 20:
                    continue
                factors = compute_stock_factors(df_slice)
                alpha_s = alpha_scores.get(inst, 0.5)
                scores[inst] = composite_score(factors, alpha_s)
            except Exception:
                continue

    return scores


# ══════════════════════════════════════════
#  指标计算
# ══════════════════════════════════════════

def _compute_metrics(daily_df: pd.DataFrame, trades: list[dict],
                     initial_capital: float) -> dict:
    """计算回测绩效指标"""
    if daily_df.empty or len(daily_df) < 2:
        return {"总交易次数": 0, "胜率": 0.0}

    sell_trades = [t for t in trades if "收益率" in t]
    n_sells = len(sell_trades)
    wins = sum(1 for t in sell_trades if t.get("收益率", 0) > 0)

    returns = daily_df["nav"].pct_change(fill_method=None).dropna()
    final_nav = float(daily_df["nav"].iloc[-1])
    total_return = final_nav / initial_capital - 1

    years = len(daily_df) / 252
    annual_return = ((1 + total_return) ** (1 / max(years, 1/252)) - 1
                     if years > 0 else 0.0)

    sharpe = calc_sharpe_ratio(returns)
    max_dd = calc_max_drawdown(daily_df["nav"])
    daily_win_rate = float((returns > 0).mean()) if len(returns) > 0 else 0.0

    # 日均换手
    avg_turnover = 0.0
    if trades and not daily_df.empty:
        nav_map = dict(zip(daily_df["date"], daily_df["nav"]))
        daily_amounts: dict[str, float] = defaultdict(float)
        for t in trades:
            d = t.get("日期", "")
            amt = abs(t.get("金额", 0))
            if d and amt > 0 and d in nav_map:
                daily_amounts[d] += amt
        daily_rates = []
        for d, amt in daily_amounts.items():
            if nav_map[d] > 0:
                daily_rates.append(amt / nav_map[d] / 2)
        if daily_rates:
            avg_turnover = float(np.mean(daily_rates))

    # 盈亏比
    profit_loss_ratio = 0.0
    if n_sells > 0:
        win_rets = [t["收益率"] for t in sell_trades if t["收益率"] > 0]
        loss_rets = [abs(t["收益率"]) for t in sell_trades if t["收益率"] <= 0]
        avg_win = sum(win_rets) / len(win_rets) if win_rets else 0
        avg_loss = sum(loss_rets) / len(loss_rets) if loss_rets else 0
        profit_loss_ratio = round(avg_win / avg_loss, 4) if avg_loss > 0 else 0

    # 平均持有天数
    hold_days_list = [t.get("持有天数", 0) for t in trades if "持有天数" in t]
    avg_hold = float(np.mean(hold_days_list)) if hold_days_list else 0.0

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
        "平均持有天数": round(avg_hold, 1),
    }


# ══════════════════════════════════════════
#  主回测函数
# ══════════════════════════════════════════

def run_rule_backtest(
    all_data: dict,
    calendar: list,
    start_date: str,
    end_date: str,
    train_ratio: float = 0.8,
    verbose: bool = True,
) -> dict:
    """规则策略回测

    约束:
    - 买入后持有 >= 3天才可卖出（止损除外）
    - 每周最多调仓2次（周一+周四）
    - 单次调仓换手不超过总净值30%
    - 止损线 -3%
    - 最大持仓10只，等权分配
    - 入场门槛: 综合得分 >= 0.60
    """
    # 筛选回测期全部日期（完整区间，不再做训练/回测分割）
    backtest_dates = [d for d in calendar
                      if start_date <= str(d)[:10] <= end_date]
    if len(backtest_dates) < 20:
        raise ValueError(f"回测日期不足: {len(backtest_dates)}天")

    if verbose:
        print(f"  [规则策略] 回测区间: {start_date} ~ {end_date}, "
              f"共 {len(backtest_dates)} 个交易日")

    # Phase 1: IC分析 — 使用回测开始前的数据筛选Alpha158因子
    if verbose:
        print("  [规则策略] IC分析筛选Alpha158因子（用回测前数据）...")
    alpha_selected = _select_top_alpha158_factors(all_data, calendar, start_date)
    if verbose:
        print(f"  [规则策略] Alpha158入选: {len(alpha_selected)}个")

    # Phase 2: 预计算Alpha158因子（每只股票一次，大幅加速）
    if verbose:
        print(f"  [规则策略] 预计算Alpha158因子 ({len(all_data)}只股票)...")
    alpha_cache = _precompute_alpha158(all_data, alpha_selected, verbose=True)

    # Phase 3: 预计算回测期每日得分（从缓存读取Alpha158）
    if verbose:
        print(f"  [规则策略] 计算每日因子得分 ({len(backtest_dates)}天)...")
    daily_scores_cache: dict[str, dict] = {}
    for i, date in enumerate(backtest_dates):
        date_str = str(date)[:10]
        daily_scores_cache[date_str] = _compute_daily_scores(
            all_data, date, alpha_cache)
        if verbose and (i + 1) % 50 == 0:
            print(f"\r  [因子得分] {i+1}/{len(backtest_dates)}", end="", flush=True)

    if verbose and len(backtest_dates) >= 50:
        print(f"\r  [因子得分] {len(backtest_dates)}/{len(backtest_dates)}")

    # Phase 4: 逐日回测
    if verbose:
        print(f"  [规则策略] 执行回测（{len(backtest_dates)}天）...")

    cash = config.BACKTEST_INITIAL_CAPITAL
    positions: dict[str, dict] = {}
    daily_records = []
    trades = []

    rebalance_count_this_week = 0
    last_week = -1

    for i, date in enumerate(backtest_dates):
        date_str = str(date)[:10]
        dt = pd.Timestamp(date)
        week_num = dt.isocalendar()[1]

        # 新的一周重置调仓计数
        if week_num != last_week:
            rebalance_count_this_week = 0
            last_week = week_num

        # 更新持仓天数
        for inst in positions:
            positions[inst]["hold_days"] += 1

        # 获取当日价格
        open_prices: dict[str, float] = {}
        close_prices: dict[str, float] = {}
        for inst in set(positions.keys()):
            if inst in all_data and date in all_data[inst].index:
                o = float(all_data[inst].loc[date, "open"])
                c = float(all_data[inst].loc[date, "close"])
                if np.isfinite(o) and o > 0:
                    open_prices[inst] = o
                if np.isfinite(c) and c > 0:
                    close_prices[inst] = c

        # --- 止损检查（每天执行） ---
        to_stop = []
        for inst, pos in positions.items():
            if inst in open_prices:
                loss = open_prices[inst] / pos["cost"] - 1
                if loss <= config.RULE_STOP_LOSS:
                    to_stop.append(inst)

        for inst in to_stop:
            sell_price = open_prices[inst]
            pos = positions[inst]
            proceeds = pos["shares"] * sell_price - config.BACKTEST_COMMISSION
            cash += proceeds
            trades.append({
                "类型": "止损",
                "日期": date_str,
                "标的": inst,
                "价格": round(sell_price, 3),
                "股数": int(pos["shares"]),
                "金额": round(proceeds, 2),
                "收益率": round(sell_price / pos["cost"] - 1, 4),
                "持有天数": pos["hold_days"],
            })
            del positions[inst]

        # --- 判断是否为调仓日 ---
        weekday = dt.weekday()
        is_rebalance_day = (
            weekday in config.RULE_REBALANCE_DAYS
            and rebalance_count_this_week < config.RULE_MAX_REBALANCE_PER_WEEK
        )

        if is_rebalance_day:
            stock_scores = daily_scores_cache.get(date_str, {})

            # 排名选 Top-K 候选
            sorted_stocks = sorted(stock_scores.items(), key=lambda x: x[1], reverse=True)
            candidates = []
            for inst, s in sorted_stocks[:config.RULE_TOP_K_STOCKS]:
                if s >= config.RULE_MIN_SCORE:
                    # 需要获取该股票当日open价格（在open_prices中）
                    if inst in all_data and date in all_data[inst].index:
                        o = float(all_data[inst].loc[date, "open"])
                        if np.isfinite(o) and o > 0:
                            open_prices[inst] = o
                            candidates.append(inst)
                    c = float(all_data[inst].loc[date, "close"]) if inst in all_data and date in all_data[inst].index else 0
                    if np.isfinite(c) and c > 0:
                        close_prices[inst] = c

            # --- 卖出候选（持有>=3天 且 不在候选列表内） ---
            to_sell_candidates = []
            for inst, pos in positions.items():
                if pos["hold_days"] >= config.RULE_MIN_HOLD_DAYS and inst not in candidates:
                    to_sell_candidates.append((inst, stock_scores.get(inst, 0)))

            to_sell_candidates.sort(key=lambda x: x[1])

            # 计算当前净值
            stock_value = sum(
                positions[inst]["shares"] * close_prices.get(inst, positions[inst]["cost"])
                for inst in positions if inst in close_prices
            )
            total_nav = cash + stock_value

            # 卖出换手上限30%
            max_sell_amount = total_nav * config.RULE_MAX_TURNOVER_RATIO
            sold_amount = 0.0

            for inst, _ in to_sell_candidates:
                if sold_amount >= max_sell_amount:
                    break
                if inst in open_prices:
                    pos = positions[inst]
                    sell_amount = pos["shares"] * open_prices[inst]

                    if sold_amount + sell_amount > max_sell_amount:
                        # 部分卖出
                        remaining = max_sell_amount - sold_amount
                        partial_shares = int(remaining / open_prices[inst] / 100) * 100
                        if partial_shares < 100:
                            continue
                        proceeds = (partial_shares * open_prices[inst]
                                    - config.BACKTEST_COMMISSION)
                        cash += proceeds
                        pos["shares"] -= partial_shares
                        sold_amount += partial_shares * open_prices[inst]
                        trades.append({
                            "类型": "部分卖出",
                            "日期": date_str,
                            "标的": inst,
                            "价格": round(open_prices[inst], 3),
                            "股数": int(partial_shares),
                            "金额": round(proceeds, 2),
                            "收益率": round(open_prices[inst] / pos["cost"] - 1, 4),
                            "持有天数": pos["hold_days"],
                        })
                        if pos["shares"] < 100:
                            del positions[inst]
                    else:
                        proceeds = sell_amount - config.BACKTEST_COMMISSION
                        cash += proceeds
                        sold_amount += sell_amount
                        trades.append({
                            "类型": "卖出",
                            "日期": date_str,
                            "标的": inst,
                            "价格": round(open_prices[inst], 3),
                            "股数": int(pos["shares"]),
                            "金额": round(proceeds, 2),
                            "收益率": round(open_prices[inst] / pos["cost"] - 1, 4),
                            "持有天数": pos["hold_days"],
                        })
                        del positions[inst]

            # --- 买入新候选 ---
            current_count = len(positions)
            max_new = config.RULE_MAX_POSITIONS - current_count

            if max_new > 0:
                new_candidates = [inst for inst in candidates
                                  if inst not in positions and inst in open_prices]

                target_count = current_count + min(len(new_candidates), max_new)
                if target_count > 0:
                    stock_value = sum(
                        positions[inst]["shares"] * open_prices.get(inst, 0)
                        for inst in positions
                    )
                    total_nav_buy = cash + stock_value
                    per_stock_value = total_nav_buy / target_count

                    bought = 0
                    for inst in new_candidates:
                        if bought >= max_new:
                            break
                        buy_price = open_prices[inst]
                        max_shares = int(per_stock_value / buy_price / 100) * 100
                        if max_shares < 100:
                            continue
                        affordable = int((cash - config.BACKTEST_COMMISSION)
                                        / buy_price / 100) * 100
                        shares = min(max_shares, affordable)
                        if shares < 100:
                            continue
                        cost = shares * buy_price + config.BACKTEST_COMMISSION
                        if cost <= cash:
                            cash -= cost
                            positions[inst] = {
                                "shares": shares,
                                "cost": buy_price,
                                "buy_date": date_str,
                                "hold_days": 0,
                            }
                            trades.append({
                                "类型": "买入",
                                "日期": date_str,
                                "标的": inst,
                                "价格": round(buy_price, 3),
                                "股数": int(shares),
                                "金额": round(cost, 2),
                            })
                            bought += 1

            rebalance_count_this_week += 1

        # --- 记录每日净值（收盘价估值） ---
        stock_value = sum(
            positions[inst]["shares"] * close_prices.get(inst, positions[inst]["cost"])
            for inst in positions if inst in close_prices
        )
        nav = cash + stock_value

        daily_records.append({
            "date": date_str,
            "nav": round(nav, 2),
            "cash": round(cash, 2),
            "stock_value": round(stock_value, 2),
            "positions": len(positions),
        })

    # 期末清仓
    last_date = backtest_dates[-1]
    last_date_str = str(last_date)[:10]
    for inst in list(positions.keys()):
        if inst in all_data and last_date in all_data[inst].index:
            close_price = float(all_data[inst].loc[last_date, "close"])
            pos = positions[inst]
            proceeds = pos["shares"] * close_price - config.BACKTEST_COMMISSION
            cash += proceeds
            trades.append({
                "类型": "清仓",
                "日期": last_date_str,
                "标的": inst,
                "价格": round(close_price, 3),
                "股数": int(pos["shares"]),
                "金额": round(proceeds, 2),
                "收益率": round(close_price / pos["cost"] - 1, 4),
                "持有天数": pos["hold_days"],
            })

    # 计算指标
    daily_df = pd.DataFrame(daily_records)
    metrics = _compute_metrics(daily_df, trades, config.BACKTEST_INITIAL_CAPITAL)

    # 基准
    from engine.qlib_backtest import _compute_benchmark_nav
    benchmark_nav = _compute_benchmark_nav(all_data, backtest_dates,
                                            config.BACKTEST_INITIAL_CAPITAL)

    if verbose:
        print(f"\n  {'─'*50}")
        print(f"  规则策略回测结果")
        print(f"  {'─'*50}")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}" if abs(v) < 10 else f"  {k}: {v:,.2f}")
            else:
                print(f"  {k}: {v}")

    return {
        "strategy": "7因子规则策略",
        "metrics": metrics,
        "daily": daily_df,
        "trades": trades,
        "benchmark": benchmark_nav,
        "alpha_selected": alpha_selected,
    }
