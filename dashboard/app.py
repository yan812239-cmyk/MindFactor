"""MindFactor 实时看板 —— Streamlit 可视化，含实时扫描 + 回测报告"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import re
import time
from datetime import datetime, time as dt_time
import numpy as np
import pandas as pd
import streamlit as st

logger = logging.getLogger("MindFactor.dashboard")
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import config

from engine.scanner import is_trading_time, run_one_scan

RESULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "scan_result.json")
BACKTEST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "backtest_result.json")


# ══════════════════════════════════════════
#  通用工具
# ══════════════════════════════════════════

@st.cache_data(ttl=3)
def load_scan_result(filepath: str) -> dict | None:
    """读取扫描/回测结果 JSON，缺失返回 None（缓存3秒）"""
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_candidate_table(candidates: list[dict]) -> pd.DataFrame:
    if not candidates:
        return pd.DataFrame()
    return pd.DataFrame(candidates)


def filter_candidates_by_change(candidates: list[dict], min_change: float, max_change: float) -> list[dict]:
    return [c for c in candidates if min_change <= c.get("涨跌幅", 0) <= max_change]


def compute_summary_stats(candidates: list[dict]) -> dict:
    if not candidates:
        return {"候选数量": 0, "平均量比": 0.0, "平均合成得分": 0.0}
    n = len(candidates)
    avg_vol = sum(c.get("量比", 0) for c in candidates) / n
    avg_score = sum(c.get("合成得分", 0) for c in candidates) / n
    return {
        "候选数量": n,
        "平均量比": round(avg_vol, 2),
        "平均合成得分": round(avg_score, 4),
    }


# ══════════════════════════════════════════
#  侧边栏
# ══════════════════════════════════════════

def render_sidebar():
    st.sidebar.header("参数设置")
    st.sidebar.write(f"量比初筛阈值: > {config.VOLUME_RATIO_SCREEN}")
    st.sidebar.write(f"量比精筛阈值: > {config.VOLUME_RATIO_FINE}")
    st.sidebar.write(f"涨跌幅范围: {config.CHANGE_RANGE_MIN*100:.0f}% ~ {config.CHANGE_RANGE_MAX*100:.0f}%")
    st.sidebar.write(f"RSI超卖线: < {config.RSI_OVERSOLD}")
    st.sidebar.write(f"因子合成最低得分: {config.MIN_COMPOSITE_SCORE}")
    st.sidebar.write(f"止损比例: {config.STOP_LOSS_RATIO*100:.0f}%")
    st.sidebar.write(f"单票最大仓位: {config.MAX_SINGLE_POSITION*100:.0f}%")
    st.sidebar.write(f"扫描间隔: {config.SCAN_INTERVAL_MINUTES} 分钟")
    st.sidebar.write(f"交易时段: {config.TRADING_START} - {config.TRADING_END}")


# ══════════════════════════════════════════
#  实时扫描页面
# ══════════════════════════════════════════

def render_scan_page():
    render_sidebar()

    # ── 初始化 session state ──
    if "scan_data" not in st.session_state:
        st.session_state["scan_data"] = None
    if "last_scan_ts" not in st.session_state:
        st.session_state["last_scan_ts"] = 0.0
    if "scan_error" not in st.session_state:
        st.session_state["scan_error"] = None

    # ── 判断刷新间隔（交易时段30s，非交易时段10min）──
    now = datetime.now()
    t = now.time()
    morning = dt_time(9, 30) <= t <= dt_time(11, 30)
    afternoon = dt_time(13, 0) <= t <= dt_time(14, 40)
    in_active = morning or afternoon
    refresh_interval = 30 if in_active else 600

    # ── 是否需要扫描 ──
    elapsed = time.time() - st.session_state["last_scan_ts"]
    need_auto = elapsed >= refresh_interval
    need_scan = st.session_state["scan_data"] is None or need_auto

    # ── 工具栏 ──
    col1, col2, col3, _ = st.columns([1, 1.2, 1.2, 2.6])
    with col1:
        refresh = st.button("刷新扫描", type="primary", width="stretch")
    with col2:
        auto_enabled = st.checkbox("自动刷新", value=True)
    with col3:
        st.caption(f"间隔 {refresh_interval}s | {'交易时段' if in_active else '非交易时段'}")

    if refresh:
        need_scan = True

    # ── 执行扫描 ──
    if need_scan:
        st.session_state["scan_error"] = None
        status = st.status("正在从腾讯财经获取实时数据...", expanded=False)
        try:
            result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
            result = run_one_scan(output_dir=result_dir, verify_count=0)
            st.session_state["scan_data"] = result
            st.session_state["last_scan_ts"] = time.time()
            status.update(label=f"扫描完成 — {result.get('候选数', 0)} 只候选", state="complete")
        except Exception as e:
            st.session_state["scan_error"] = str(e)
            status.update(label="扫描失败", state="error")
            logger.warning("扫描失败: %s", e)

    # ── 错误提示 ──
    if st.session_state["scan_error"]:
        st.error(f"扫描失败: {st.session_state['scan_error']}")

    # ── 数据展示 ──
    data = st.session_state.get("scan_data")

    if data is None:
        if not st.session_state.get("scan_error"):
            st.warning("等待数据加载... 请点击「刷新扫描」按钮获取实时数据。")
            st.info(f"期望文件路径: {RESULT_FILE}")
        return

    candidates = data.get("候选列表", [])
    scan_time = data.get("扫描时间") or data.get("时间", "未知")
    data_mode = data.get("数据模式") or data.get("模式", "未知")

    if candidates:
        col1, col2, col3, col4 = st.columns(4)
        stats = compute_summary_stats(candidates)
        col1.metric("候选数量", stats["候选数量"])
        col2.metric("平均量比", stats["平均量比"])
        col3.metric("平均得分", stats["平均合成得分"])
        col4.metric("数据模式", data_mode)

        st.caption(f"最近扫描: {scan_time}")
        st.subheader("高分候选股")

        df = prepare_candidate_table(candidates)
        display_cols = ["代码", "名称", "现价", "涨跌额", "涨跌幅", "量比", "RSI", "合成得分", "数据来源"]
        available = [c for c in display_cols if c in df.columns]
        st.dataframe(
            df[available],
            width="stretch",
            hide_index=True,
            column_config={
                "现价": st.column_config.NumberColumn(format="%.2f"),
                "涨跌额": st.column_config.NumberColumn(format="%+.3f"),
                "涨跌幅": st.column_config.NumberColumn(format="+.2%"),
                "RSI": st.column_config.NumberColumn(format="%.1f"),
                "合成得分": st.column_config.NumberColumn(format="%.4f"),
                "量比": st.column_config.NumberColumn(format="%.2f"),
            },
        )
    else:
        st.info(f"当前无符合条件的候选股。（扫描时间: {scan_time}）")

    # ── 自动刷新计时 ──
    if auto_enabled and st.session_state["last_scan_ts"] > 0:
        next_scan = st.session_state["last_scan_ts"] + refresh_interval
        wait = max(1.0, next_scan - time.time())
        time.sleep(wait)
        st.rerun()


# ══════════════════════════════════════════
#  回测报告页面
# ══════════════════════════════════════════

def render_stock_kline(instrument: str, stock_trades: pd.DataFrame,
                       backtest_start: str, backtest_end: str):
    """绘制单只股票的K线图，标记买卖点，底部显示累计收益曲线"""
    # 去掉 sz/sh 前缀，统一为6位纯数字代码
    clean_code = re.sub(r'^(sz|sh)', '', instrument.lower())

    # 加载OHLCV数据（优先Qlib，回退到fetch_kline）
    ohlcv = _load_stock_ohlcv(clean_code, backtest_start, backtest_end)
    if ohlcv is None or ohlcv.empty:
        # 回退：通过 fetch_kline 获取真实K线数据
        try:
            from data.history import fetch_kline
            start_dt = pd.to_datetime(backtest_start)
            end_dt = pd.to_datetime(backtest_end)
            days_needed = (end_dt - start_dt).days + 30
            kline_df = fetch_kline(clean_code, days=max(days_needed, 120))
            if not kline_df.empty:
                kline_df = kline_df.rename(columns={
                    "日期": "date", "开盘": "open", "收盘": "close",
                    "最高": "high", "最低": "low", "成交量": "volume",
                })
                kline_df["date"] = pd.to_datetime(kline_df["date"])
                ohlcv = kline_df[["date", "open", "high", "low", "close", "volume"]]
        except Exception:
            pass
    if ohlcv is None or ohlcv.empty:
        st.warning(f"无法加载 {instrument} ({clean_code}) 的K线数据")
        return

    # 确保日期列
    if ohlcv.index.name != "date" and "date" not in ohlcv.columns:
        ohlcv = ohlcv.reset_index()
    if "date" not in ohlcv.columns:
        st.warning("K线数据缺少日期列")
        return

    ohlcv["date"] = pd.to_datetime(ohlcv["date"])
    ohlcv = ohlcv.sort_values("date").reset_index(drop=True)

    # 过滤回测区间
    start_dt = pd.to_datetime(backtest_start)
    end_dt = pd.to_datetime(backtest_end)
    ohlcv = ohlcv[(ohlcv["date"] >= start_dt) & (ohlcv["date"] <= end_dt)]

    if ohlcv.empty:
        st.warning(f"{instrument} 在回测区间内无数据")
        return

    # 计算累计收益
    stock_trades = stock_trades.copy()
    stock_trades["日期"] = pd.to_datetime(stock_trades["日期"])

    # 用OHLCV的收盘价计算持有收益曲线
    ohlcv["daily_return"] = ohlcv["close"].pct_change(fill_method=None)
    ohlcv["cum_return"] = (1 + ohlcv["daily_return"].fillna(0)).cumprod() - 1

    # 准备买卖标记
    buys = stock_trades[stock_trades["类型"] == "买入"].copy()
    sells = stock_trades[stock_trades["类型"].isin(("卖出", "清仓", "止损", "部分卖出"))].copy()

    # 创建双面板图：上方K线，下方累计收益
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f"{instrument} K线图", "累计收益率"),
    )

    # ── 上方：K线图 ──
    fig.add_trace(
        go.Candlestick(
            x=ohlcv["date"],
            open=ohlcv["open"],
            high=ohlcv["high"],
            low=ohlcv["low"],
            close=ohlcv["close"],
            name="K线",
            showlegend=False,
        ),
        row=1, col=1,
    )

    # 买入标记（绿色上三角，标在最低价下方）
    if not buys.empty:
        buy_dates = buys["日期"].tolist()
        buy_prices = []
        for d in buy_dates:
            row = ohlcv[ohlcv["date"] == d]
            if not row.empty:
                buy_prices.append(float(row["low"].iloc[0]) * 0.97)  # 低于最低价3%
            else:
                buy_prices.append(None)

        valid = [(d, p) for d, p in zip(buy_dates, buy_prices) if p is not None]
        if valid:
            fig.add_trace(
                go.Scatter(
                    x=[v[0] for v in valid],
                    y=[v[1] for v in valid],
                    mode="markers",
                    marker=dict(symbol="triangle-up", size=12, color="green", line=dict(width=1, color="darkgreen")),
                    name=f"买入 ({len(valid)})",
                    hovertemplate="买入<br>%{x}<br>%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )

    # 卖出标记（红色下三角，标在最高价上方）
    if not sells.empty:
        sell_dates = sells["日期"].tolist()
        sell_prices = []
        for d in sell_dates:
            row = ohlcv[ohlcv["date"] == d]
            if not row.empty:
                sell_prices.append(float(row["high"].iloc[0]) * 1.03)  # 高于最高价3%
            else:
                sell_prices.append(None)

        valid = [(d, p) for d, p in zip(sell_dates, sell_prices) if p is not None]
        if valid:
            fig.add_trace(
                go.Scatter(
                    x=[v[0] for v in valid],
                    y=[v[1] for v in valid],
                    mode="markers",
                    marker=dict(symbol="triangle-down", size=12, color="red", line=dict(width=1, color="darkred")),
                    name=f"卖出 ({len(valid)})",
                    hovertemplate="卖出<br>%{x}<br>%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )

    # ── 下方：累计收益曲线 ──
    fig.add_trace(
        go.Scatter(
            x=ohlcv["date"],
            y=ohlcv["cum_return"] * 100,
            mode="lines",
            line=dict(color="blue", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(0,100,200,0.1)",
            name="累计收益",
            hovertemplate="%{x}<br>累计: %{y:.1f}%<extra></extra>",
        ),
        row=2, col=1,
    )

    # 零线
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=2, col=1)

    # 布局
    fig.update_layout(
        height=700,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    fig.update_xaxes(title_text="日期", row=2, col=1)
    fig.update_yaxes(title_text="价格 (元)", row=1, col=1)
    fig.update_yaxes(title_text="累计收益率 (%)", row=2, col=1)

    st.plotly_chart(fig, width="stretch")

    # 交易统计
    col_b, col_s, col_r = st.columns(3)
    col_b.metric("买入次数", len(buys))
    col_s.metric("卖出次数", len(sells))
    if not sells.empty and "收益率" in stock_trades.columns:
        avg_ret = stock_trades[stock_trades["类型"].isin(("卖出", "清仓"))]["收益率"].mean()
        col_r.metric("平均单笔收益率", f"{avg_ret:+.2%}")
    elif not sells.empty:
        col_r.metric("平均单笔收益率", "N/A")


def _load_stock_ohlcv(instrument: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    """从 Qlib 二进制数据加载单只股票的 OHLCV"""
    import config as cfg
    qlib_dir = cfg.QLIB_DATA_DIR
    feature_dir = os.path.join(qlib_dir, "features", instrument)
    if not os.path.exists(feature_dir):
        return None

    # 加载日历
    cal_file = os.path.join(qlib_dir, "calendars", "day.txt")
    if not os.path.exists(cal_file):
        return None
    with open(cal_file, "r", encoding="utf-8") as f:
        calendar = [line.strip() for line in f if line.strip()]

    fields = ["open", "high", "low", "close", "volume"]
    result: dict[str, pd.Series] = {}

    for field in fields:
        fpath = os.path.join(feature_dir, f"{field}.day.bin")
        if not os.path.exists(fpath):
            continue
        try:
            with open(fpath, "rb") as f:
                data = f.read()
            start_index = int(np.frombuffer(data[:4], dtype=np.uint32)[0])
            values = np.frombuffer(data[4:], dtype=np.float32)
            full = np.full(len(calendar), np.nan, dtype=np.float32)
            end_pos = min(start_index + len(values), len(calendar))
            copy_len = min(len(values), end_pos - start_index)
            full[start_index:end_pos] = values[:copy_len]
            result[field] = pd.Series(full, index=calendar)
        except Exception:
            continue

    if not result:
        return None

    df = pd.DataFrame(result)
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    # 去除非交易日（全NaN行）
    df = df.dropna(subset=["open", "close"], how="all")

    # 日期过滤
    start_dt = pd.to_datetime(start_date) - pd.Timedelta(days=30)
    end_dt = pd.to_datetime(end_date)
    df = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)]

    return df if not df.empty else None


def render_backtest_page():
    st.sidebar.header("回测参数 — 7因子规则策略")
    st.sidebar.write(f"因子体系: 手工7因子 + Alpha158截面")
    st.sidebar.write(f"模型: 规则加权（无ML）")
    st.sidebar.write(f"回测区间: {config.BACKTEST_START_DATE} ~ {config.BACKTEST_END_DATE or '至今'}")
    st.sidebar.write(f"训练比例: {config.BACKTEST_TRAIN_RATIO:.0%}")
    st.sidebar.write(f"最大持仓: {config.RULE_MAX_POSITIONS} 只")
    st.sidebar.write(f"最小持有: {config.RULE_MIN_HOLD_DAYS} 天")
    st.sidebar.write(f"调仓日: 周{'、周'.join(['一二三四五六日'[d] for d in config.RULE_REBALANCE_DAYS])}")
    st.sidebar.write(f"换手上限: {config.RULE_MAX_TURNOVER_RATIO:.0%}")
    st.sidebar.write(f"止损线: {config.RULE_STOP_LOSS:.0%}")
    st.sidebar.write(f"入场门槛: 得分 ≥ {config.RULE_MIN_SCORE}")
    st.sidebar.write(f"初始资金: {config.BACKTEST_INITIAL_CAPITAL:,.0f}")
    st.sidebar.write(f"手续费: {config.BACKTEST_COMMISSION:.0f}元/笔")

    # ── AKShare 回测参数 ──
    st.sidebar.divider()
    st.sidebar.caption("AKShare 真实数据回测")
    ak_pool_size = st.sidebar.selectbox(
        "股票池大小",
        options=[50, 100, 150, 200],
        index=0,
        help="从沪深主板股票池（499只）中选取前N只进行组合回测",
        key="ak_pool_size",
    )
    st.sidebar.caption(f"Alpha158 + LightGBM 组合回测 (最多{ak_pool_size}只)")

    # ── 运行回测按钮 ──
    col_btn1, col_btn2, _ = st.columns([1, 1.3, 2])
    with col_btn1:
        run_clicked = st.button("运行回测", type="primary", width="stretch",
                                help="使用Qlib二进制数据运行7因子规则策略回测")
    with col_btn2:
        run_ak_clicked = st.button("AKShare真实数据回测", type="secondary", width="stretch",
                                   help="使用AKShare获取真实A股数据，运行多股票组合回测")

    if run_clicked:
        # 先清除旧回测结果，避免Qlib不可用时仍显示过期数据
        if os.path.exists(BACKTEST_FILE):
            os.remove(BACKTEST_FILE)
            load_scan_result.clear()

        with st.spinner("正在初始化 Qlib 环境..."):
            from engine.qlib_backtest import (
                init_qlib_env, load_calendar, load_instruments,
                prepare_data_panel, save_backtest_result,
            )
            from engine.rule_strategy import run_rule_backtest
            from datetime import datetime

            ok = init_qlib_env()
            if not ok:
                load_scan_result.clear()
                st.error("Qlib 初始化失败，请先运行: python -m MindFactor.data.qlib_converter")
                st.stop()

        with st.spinner("正在加载股票数据..."):
            calendar = load_calendar()
            instruments = load_instruments()
            st.info(f"股票池上限: {config.RULE_MAX_STOCKS} / 全市场: {len(instruments)} 只")

        with st.spinner("正在预计算因子得分（约2-5分钟）..."):
            all_data = prepare_data_panel(instruments, calendar,
                                          config.BACKTEST_START_DATE,
                                          config.BACKTEST_END_DATE,
                                          max_stocks=config.RULE_MAX_STOCKS)
            st.info(f"有效股票: {len(all_data)} 只")

        with st.spinner("正在执行回测..."):
            result = run_rule_backtest(all_data, calendar,
                                       config.BACKTEST_START_DATE,
                                       config.BACKTEST_END_DATE,
                                       verbose=False)

        with st.spinner("正在保存结果..."):
            daily_df = result["daily"]
            save_data = {
                "strategy": result["strategy"],
                "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "config": {
                    "start_date": config.BACKTEST_START_DATE,
                    "end_date": config.BACKTEST_END_DATE or str(calendar[-1])[:10],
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
                "metrics": result["metrics"],
                "trades": result["trades"],
                "equity_curve": [float(r["nav"]) for r in daily_df.to_dict("records")],
                "daily_returns": daily_df["nav"].pct_change().dropna().tolist(),
                "benchmark": result["benchmark"],
                "alpha_selected": result.get("alpha_selected", []),
            }
            save_backtest_result(save_data)

        st.success("回测完成！")
        load_scan_result.clear()
        st.rerun()

    elif run_ak_clicked:
        print(f"\n{'='*60}")
        print(f"  [看板] AKShare回测按钮被点击")
        print(f"{'='*60}")
        with st.spinner("正在通过东方财富获取真实A股数据（约1-3分钟）..."):
            from data.akshare_fetcher import fetch_multi_stocks, get_default_pool
            from engine.backtest import run_portfolio_backtest
            from engine.qlib_backtest import save_backtest_result
            from datetime import datetime

            end_date = datetime.now().strftime("%Y-%m-%d")
            pool_size = st.session_state.get("ak_pool_size", 5)
            symbols = get_default_pool()[:pool_size]
            stock_data = fetch_multi_stocks(
                symbols,
                config.BACKTEST_START_DATE,
                end_date,
                verbose=False,
            )
            print(f"  [看板] 数据获取完成: {len(stock_data) if stock_data else 0} 只股票, symbols={symbols}")

        if not stock_data or len(stock_data) < 2:
            # 清除旧缓存，避免显示过期数据
            if os.path.exists(BACKTEST_FILE):
                os.remove(BACKTEST_FILE)
            st.error(f"有效股票不足（{len(stock_data) if stock_data else 0}只），至少需要2只，请检查网络后重试")
            st.stop()

        st.info(f"股票池: {len(stock_data)} 只 | 区间: {config.BACKTEST_START_DATE} ~ {end_date}")

        with st.spinner("正在运行多股票组合回测（约2-5分钟）..."):
            try:
                result = run_portfolio_backtest(
                    stock_data,
                    initial_capital=config.BACKTEST_INITIAL_CAPITAL,
                    max_positions=min(10, len(stock_data)),
                    min_shares=100,
                    commission=config.BACKTEST_COMMISSION,
                    train_ratio=config.BACKTEST_TRAIN_RATIO,
                    top_k_factors=config.BACKTEST_TOP_K_FACTORS,
                    min_abs_ic=config.BACKTEST_MIN_ABS_IC,
                    verbose=False,
                )
                print(f"  [看板] run_portfolio_backtest 返回成功, 交易笔数={len(result.get('trades',[]))}")
            except Exception as e:
                print(f"  [看板] run_portfolio_backtest 异常: {e}")
                if os.path.exists(BACKTEST_FILE):
                    os.remove(BACKTEST_FILE)
                st.error(f"回测失败: {e}")
                st.stop()

        with st.spinner("正在保存结果..."):
            daily_df = result["daily"]
            # 组合回测的交易记录已包含 标的、股数 → 转为看板展示格式
            trades_out = []
            for t in result["trades"]:
                entry_dt = pd.Timestamp(t["入场日期"])
                exit_dt = pd.Timestamp(t["出场日期"])
                hold_days = (exit_dt - entry_dt).days
                sym = t.get("标的", "组合")
                shares = int(t.get("股数", 0))
                trades_out.append({
                    "标的": sym,
                    "类型": "买入",
                    "日期": str(entry_dt)[:10],
                    "价格": float(t["入场价"]),
                    "股数": shares,
                })
                trades_out.append({
                    "标的": sym,
                    "类型": "卖出",
                    "日期": str(exit_dt)[:10],
                    "价格": float(t["出场价"]),
                    "收益率": float(t["收益率"]),
                    "持有天数": int(hold_days),
                    "股数": shares,
                })

            save_data = {
                "strategy": f"Alpha158因子 + LightGBM 组合策略（{len(stock_data)}只）",
                "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "config": {
                    "start_date": config.BACKTEST_START_DATE,
                    "end_date": end_date,
                    "train_ratio": config.BACKTEST_TRAIN_RATIO,
                    "initial_capital": config.BACKTEST_INITIAL_CAPITAL,
                    "commission": config.BACKTEST_COMMISSION,
                    "total_stocks": len(stock_data),
                    "max_positions": min(10, len(stock_data)),
                },
                "metrics": result["metrics"],
                "trades": trades_out,
                "equity_curve": [float(r["净值"]) for r in daily_df.to_dict("records")],
                "daily_returns": daily_df["净值"].pct_change().dropna().tolist(),
                "benchmark": [],
                "alpha_selected": result.get("selected_factors", []),
            }
            print(f"\n  [看板] 准备保存回测结果到: {BACKTEST_FILE}")
            save_backtest_result(save_data)
            print(f"  [看板] 保存成功，文件路径: {BACKTEST_FILE}")
            if os.path.exists(BACKTEST_FILE):
                print(f"  [看板] 验证: 文件存在，大小={os.path.getsize(BACKTEST_FILE)} bytes, mtime={os.path.getmtime(BACKTEST_FILE)}")

        st.success("AKShare 多股票组合回测完成！")
        load_scan_result.clear()
        st.rerun()

    data = load_scan_result(BACKTEST_FILE)

    if data is None:
        st.warning("尚未运行回测。请点击上方「运行回测」按钮，或使用命令行：")
        st.code("python -m MindFactor.engine.qlib_backtest", language="bash")
        st.info(f"期望文件路径: {BACKTEST_FILE}")
        return

    # 基本配置信息
    cfg = data.get("config", {})
    strategy = data.get("strategy", "未知")
    gen_time = data.get("generated_time", "未知")

    st.subheader(f"回测报告 — {strategy}")
    st.caption(f"生成时间: {gen_time} | 区间: {cfg.get('start_date', '?')} ~ {cfg.get('end_date', '?')} | "
               f"股票池: {cfg.get('total_stocks', '?')} 只")

    # ── 核心指标 ──
    metrics = data.get("metrics", {})
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("年化收益率", f"{metrics.get('年化收益率', 0):.2%}")
    col2.metric("最大回撤", f"{metrics.get('最大回撤', 0):.2%}")
    col3.metric("夏普比率", f"{metrics.get('夏普比率', 0):.2f}")
    col4.metric("胜率", f"{metrics.get('胜率', 0):.1%}")
    col5.metric("总收益率", f"{metrics.get('总收益率', 0):.2%}")
    col6.metric("最终净值", f"¥{metrics.get('最终净值', 0):,.0f}")

    col1b, col2b, col3b, col4b, col5b = st.columns(5)
    col1b.metric("总交易日", metrics.get("总交易日", 0))
    col2b.metric("总交易次数", metrics.get("总交易次数", 0))
    col3b.metric("日胜率", f"{metrics.get('日胜率', 0):.1%}")
    col4b.metric("日均换手", f"{metrics.get('日均换手', 0):.2%}")
    col5b.metric("平均持有(天)", f"{metrics.get('平均持有天数', 0):.1f}")

    # 盈亏比
    if "盈亏比" in metrics and metrics["盈亏比"] > 0:
        col_p1, _ = st.columns([1, 5])
        col_p1.metric("盈亏比", f"{metrics['盈亏比']:.2f}")

    # 基准对比
    benchmark_data = data.get("benchmark", [])
    if benchmark_data:
        bench_nav = benchmark_data[-1] if isinstance(benchmark_data, list) else benchmark_data
        init_cap = cfg.get("initial_capital", config.BACKTEST_INITIAL_CAPITAL)
        bench_return = (bench_nav / init_cap - 1) if isinstance(bench_nav, (int, float)) else 0
        excess = metrics.get("总收益率", 0) - bench_return
        col_ex1, col_ex2 = st.columns(2)
        col_ex1.metric("基准收益 (等权持仓)", f"{bench_return:.2%}")
        col_ex2.metric("超额收益", f"{excess:.2%}",
                       delta=f"{excess:.2%}")

    st.divider()

    # ── 单股K线买卖点可视化 ──
    st.subheader("个股K线回测可视化")
    trades_list = data.get("trades", [])
    if trades_list:
        trades_df = pd.DataFrame(trades_list)
        if "标的" in trades_df.columns:
            stock_codes = sorted(trades_df["标的"].unique())
            default_idx = 0
            if "kline_stock" in st.session_state and st.session_state["kline_stock"] in stock_codes:
                default_idx = stock_codes.index(st.session_state["kline_stock"])

            selected_stock = st.selectbox(
                "选择股票查看买卖点",
                options=stock_codes,
                index=default_idx,
                key="kline_stock",
            )

            if selected_stock:
                render_stock_kline(
                    selected_stock,
                    trades_df[trades_df["标的"] == selected_stock],
                    cfg.get("start_date", "2022-01-01"),
                    cfg.get("end_date", "2025-01-01"),
                )

    st.divider()

    # ── 净值曲线 ──
    st.subheader("净值曲线")
    equity = data.get("equity_curve", [])
    if equity:
        if isinstance(equity[0], dict):
            eq_values = [e["nav"] for e in equity]
        else:
            eq_values = equity
        eq_df = pd.DataFrame({"净值": eq_values})
        eq_df.index.name = "交易日"
        st.line_chart(eq_df["净值"])

    # 基准曲线
    if benchmark_data and len(benchmark_data) > 1:
        with st.expander("基准对比 (净值曲线)"):
            if isinstance(benchmark_data[0], dict):
                bench_values = [b["nav"] if isinstance(b, dict) else b for b in benchmark_data]
            else:
                bench_values = benchmark_data
            comp_df = pd.DataFrame({
                "策略净值": eq_values[:len(bench_values)] if 'eq_values' in dir() else [0],
                "基准净值": bench_values,
            })
            st.line_chart(comp_df)

    st.divider()

    # ── 交易明细（买卖配对） ──
    trades = data.get("trades", [])
    if trades:
        # 按时间顺序配对：每个买入匹配下一个同股票的卖出
        paired = []
        pending_buys: dict[str, list] = {}  # {标的: [买入记录]}
        for t in trades:
            inst = t.get("标的", "")
            if t["类型"] == "买入":
                pending_buys.setdefault(inst, []).append(t)
            elif t["类型"] in ("卖出", "止损", "部分卖出", "清仓") and inst in pending_buys and pending_buys[inst]:
                buy = pending_buys[inst].pop(0)
                ret = t.get("收益率", 0) * 100
                hold = t.get("持有天数", 0)
                shares = buy.get("股数", t.get("股数", 0))
                is_stop = t["类型"] == "止损"
                paired.append({
                    "股票代码": inst,
                    "买入日期": str(buy["日期"])[:10],
                    "买入价": round(buy["价格"], 3),
                    "卖出日期": str(t["日期"])[:10],
                    "卖出价": round(t["价格"], 3),
                    "股数": int(shares),
                    "持有天数": int(hold),
                    "收益率%": round(ret, 2),
                    "_ret_raw": ret,
                    "_is_stop": is_stop,
                })

        if paired:
            # 按收益率从高到低排序
            paired.sort(key=lambda x: x["_ret_raw"], reverse=True)

            with st.expander(f"交易明细 ({len(paired)} 笔买卖配对)"):
                # 着色函数
                def color_row(row):
                    base = "color: #000000; "
                    if row["_is_stop"]:
                        return [base + "background-color: #fff0f0"] * len(row)
                    elif row["_ret_raw"] > 0:
                        return [base + "background-color: #f0fff0"] * len(row)
                    else:
                        return [base] * len(row)

                display_df = pd.DataFrame(paired)

                st.dataframe(
                    display_df.style.apply(color_row, axis=1)
                    .format({"买入价": "{:.3f}", "卖出价": "{:.3f}",
                             "收益率%": "{:+.2f}%", "股数": "{:,d}"}),
                    column_order=["股票代码", "买入日期", "买入价",
                                  "卖出日期", "卖出价", "股数", "持有天数", "收益率%"],
                    width="stretch",
                    hide_index=True,
                )

                # 底部汇总
                rets = [p["_ret_raw"] for p in paired]
                n = len(rets)
                col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                col_s1.metric("总交易次数", n)
                col_s2.metric("平均收益率", f"{sum(rets)/n:+.2f}%")
                col_s3.metric("最高单笔收益", f"{max(rets):+.2f}%")
                col_s4.metric("最大单笔亏损", f"{min(rets):+.2f}%")
        else:
            st.caption("无完整的买卖配对记录")

    st.divider()

    # ── 策略规则说明 ──
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        with st.expander("因子权重配置"):
            weights = config.RULE_FACTOR_WEIGHTS
            w_str = "\n".join(f"  {k}: {v:.0%}" for k, v in weights.items())
            st.code(f"因子权重:\n{w_str}", language=None)

    with col_r2:
        with st.expander("策略规则"):
            st.code(f"策略类型: 7因子规则加权（无ML）\n"
                    f"训练比例: {cfg.get('train_ratio', config.BACKTEST_TRAIN_RATIO):.0%}\n"
                    f"最大持仓: {cfg.get('max_positions', config.RULE_MAX_POSITIONS)} 只\n"
                    f"最小持有: {cfg.get('min_hold_days', config.RULE_MIN_HOLD_DAYS)} 天\n"
                    f"调仓日: {cfg.get('rebalance_days', config.RULE_REBALANCE_DAYS)}\n"
                    f"换手上限: {cfg.get('max_turnover', config.RULE_MAX_TURNOVER_RATIO):.0%}\n"
                    f"止损线: {cfg.get('stop_loss', config.RULE_STOP_LOSS):.0%}\n"
                    f"入场门槛: 得分 ≥ {cfg.get('min_score', config.RULE_MIN_SCORE)}\n"
                    f"初始资金: {cfg.get('initial_capital', config.BACKTEST_INITIAL_CAPITAL):,.0f}\n"
                    f"手续费: {cfg.get('commission', config.BACKTEST_COMMISSION):.0f}元/笔\n"
                    f"Alpha158入选: {len(data.get('alpha_selected', []))} 个")


# ══════════════════════════════════════════
#  主入口
# ══════════════════════════════════════════

def main():
    st.set_page_config(page_title="MindFactor 交易看板", layout="wide")
    st.title("MindFactor — 心理纪律驱动的多因子A股交易看板")

    # 页面导航
    if "page" not in st.session_state:
        st.session_state["page"] = "实时扫描"

    page = st.sidebar.radio(
        "页面导航",
        ["实时扫描", "回测报告"],
        key="nav",
    )
    st.session_state["page"] = page

    if page == "实时扫描":
        render_scan_page()
    else:
        render_backtest_page()


if __name__ == "__main__":
    main()
