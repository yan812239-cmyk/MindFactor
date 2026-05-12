# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MindFactor is a Streamlit web application for A-share (沪深主板) real-time quantitative scanning,
built on Python 3.14. It combines a multi-factor scoring model (hand-crafted 7-factor + Alpha158)
with Douglas psychology discipline filters to generate trading signals — no auto-execution, alerts only.

## Tech Stack

- **UI**: Streamlit 1.57
- **Data**: pandas 3.0, numpy 2.4, pyarrow 24.0
- **Market Data**: 腾讯财经 HTTP API（主力实时行情）/ 东方财富（K线历史/备用）
- **Visualization**: altair 6.1, pydeck 0.9
- **Serving**: uvicorn 0.46, starlette 1.0
- **Spreadsheet I/O**: openpyxl 3.1, xlrd 2.0
- **AI Advisor**: DeepSeek V4 Pro / Qwen3.6 Plus (optional)

## Commands

```bash
# Activate virtual environment（从nb目录）
..\venv\Scripts\activate

# Run the Streamlit dashboard
cd MindFactor && streamlit run dashboard/app.py

# Run the scanner engine standalone
cd MindFactor && python engine/scanner.py

# Run all tests
cd MindFactor && pytest tests/ -v
```

## Project Structure

```
MindFactor/
├── config.py              # 统一参数配置
├── conftest.py            # 项目级pytest fixtures
├── data/
│   ├── realtime.py        # 腾讯财经实时行情（主力）/ 东方财富（备用）
│   ├── history.py         # 东方财富K线获取 + 均线/收益率计算
│   ├── universe.py        # 股票池筛选（剔除ST/次新/老股/高价/非主板）
│   └── calendar.py        # A股交易日历（节假日判断 + 最近交易日查询）
├── factors/
│   ├── momentum.py        # 动量因子（20日/60日）
│   ├── volume.py          # 量价因子（量比sigmoid / 换手率sigmoid）
│   ├── technical.py       # 技术因子（RSI）
│   ├── intraday.py        # 日内因子（分时反包 / 低开高走）
│   └── composite.py       # 等权/加权多因子合成
├── psychology/
│   ├── checklist.py       # 道格拉斯入场三问
│   ├── risk.py            # 止损位计算 / 仓位管理
│   └── journal.py         # 交易日志 + 胜率统计
├── engine/
│   ├── scanner.py         # 实时扫描引擎 v4.0（手工7因子 + Alpha158截面归一化）
│   ├── backtest.py        # 回测框架（东方财富真实K线数据）
│   ├── alert.py           # 桌面信号推送
│   └── ai_advisor.py      # LLM多模型AI操作建议
├── dashboard/
│   └── app.py             # Streamlit实时看板（30s自动刷新+实时扫描）
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_realtime.py
    ├── test_history.py
    ├── test_universe.py
    ├── test_factors.py
    ├── test_psychology.py
    ├── test_scanner.py
    ├── test_backtest.py
    ├── test_ai_advisor.py
    └── test_dashboard.py
```

## Core Parameters (config.py)

| Parameter | Value | Description |
|-----------|-------|-------------|
| VOLUME_RATIO_SCREEN | 2 | 量比初筛阈值 |
| VOLUME_RATIO_FINE | 5 | 量比精筛阈值 |
| CHANGE_RANGE_MIN | -0.03 (-3%) | 涨跌幅下限 |
| CHANGE_RANGE_MAX | 0.07 (+7%) | 涨跌幅上限 |
| RSI_OVERSOLD | 35 | RSI超卖线 |
| MIN_COMPOSITE_SCORE | 0.60 | 合成得分最低阈值 |
| STOP_LOSS_RATIO | 0.03 (3%) | 止损比例 |
| MAX_SINGLE_POSITION | 0.50 (50%) | 单票最大仓位 |
| SCAN_INTERVAL_MINUTES | 5 | 扫描间隔 |
| TRADING_START / END | 09:30 - 14:55 | 交易时段 |

## Factor System (v4.0)

Two-stage real-time scoring with 165 factors total:

### Stage 1 — Parallel Computation (12 threads)
- **Hand-crafted 7 factors**: momentum_20d, momentum_60d, volume_ratio_score, turnover_score, RSI, intraday_reversal, low_open_high_walk
- **Alpha158**: 158 standardized factors computed via expression engine

### Stage 2 — Cross-sectional Normalization
- Final score = hand-crafted 70% + Alpha158 30%

## Data Sources

- **实时行情（主力）**: 腾讯财经 `https://qt.gtimg.cn/q={codes}`
- **实时行情（备用）**: 东方财富 `push2.eastmoney.com`（503时自动切换）
- **K线历史**: 东方财富 `push2his.eastmoney.com`
- **注意**: pytdx已放弃（通达信服务器无法连接）

## Known Issues（当前待修复）

### 🔴 严重
1. **实时扫描面板不刷新**
   - 原因：东方财富API返回503，fetch_eastmoney_spot()返回空DataFrame
   - scanner.py拿到空数据直接return，不写scan_result.json
   - 看板读不到新数据，一直显示旧数据
   - 修复方案：改用腾讯财经接口 `https://qt.gtimg.cn/q={codes}` 作为主力

2. **回测面板数据不更新（一直显示597%/1755万）**
   - 原因A：回测结果是旧缓存，backtest_result.json没有更新
   - 原因B：dashboard/app.py第548行load_scan_result在按钮逻辑前执行，缓存命中旧数据
   - 原因C：资金管理bug——100只股票各用全额资金买入，相当于放大100倍
   - 修复方案：
     * 把 load_scan_result(BACKTEST_FILE) 移到按钮点击逻辑之后
     * 修复资金管理：总资金10000元，最多10只，每只分配1000元
     * 运行回测后强制clear缓存再读取

### 🟡 中等
3. **@st.cache_data(ttl=10)** 扫描缓存ttl改为3秒

## Test Commands

```bash
pytest MindFactor/tests/ -v
pytest MindFactor/tests/test_scanner.py -v
pytest MindFactor/tests/ --cov=MindFactor --cov-report=term-missing
```

## Development Rules

1. Each module must have corresponding tests/test_*.py
2. Data fetch functions must have mock tests, no real network dependency in CI
3. All factor scores must normalize to 0-1
4. Run pytest after each module change; fix failures before proceeding
5. No auto-order execution code
6. Functions must have Chinese comments
7. 修复bug前先读取相关文件确认现状，不要盲目修改

## 已完成

- [x] 基础框架搭建
- [x] 165因子系统（7因子+Alpha158）
- [x] 实时扫描引擎
- [x] 回测框架（东方财富真实K线数据，881笔交易，胜率74%）
- [x] AI操作建议（DeepSeek/Qwen多模型）
- [x] 看板可视化
- [x] 修复实时扫描（改用腾讯财经接口）
- [x] 修复回测面板缓存和资金管理


## 待完成
- [ ] 请阅读bugs.md文件进行bug修改，请优先按其中标记的条目进行修改。
- [ ] 同花顺题材数据接入
- [ ] 服务器部署（手机访问）
