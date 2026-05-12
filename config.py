"""MindFactor 核心参数配置"""

import os

# ── 量比阈值 ──────────────────────────
VOLUME_RATIO_SCREEN = 2   # 初筛量比
VOLUME_RATIO_FINE = 5     # 精筛量比

# ── 涨跌幅范围 ────────────────────────
CHANGE_RANGE_MIN = -0.03  # -3%
CHANGE_RANGE_MAX = 0.07   # +7%

# ── RSI超卖线 ─────────────────────────
RSI_OVERSOLD = 35  # RSI < 35 视为超卖

# ── 因子合成 ──────────────────────────
MIN_COMPOSITE_SCORE = 0.60  # 最低得分阈值（手工7因子+Alpha158联合）

# ── 风险管理 ──────────────────────────
STOP_LOSS_RATIO = 0.03       # 止损比例 3%
MAX_SINGLE_POSITION = 0.50   # 单票最大仓位 50%

# ── 扫描参数 ──────────────────────────
SCAN_INTERVAL_MINUTES = 5    # 扫描间隔（分钟）

# ── 交易时段 ──────────────────────────
TRADING_START = "09:30"      # 交易开始时间
TRADING_END = "14:55"        # 交易结束时间

# ── AI 顾问：多模型配置 ──────────────────
AI_ADVISOR_ENABLED = True    # 是否启用AI操作建议
AI_ADVISOR_MIN_SCORE = 0.75  # 触发AI建议的最低因子得分

AI_DEFAULT_MODEL = "deepseek_v4_pro"

AI_MODELS = {
    "deepseek_v4_pro": {
        "name": "DeepSeek V4 Pro",
        "api_key": "sk-7d43a366282e4b40823777e9ab4dfd2d",
        "endpoint": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "qwen3": {
        "name": "Qwen3.6 Plus",
        "api_key": "sk-b7589f2f7b5043eea108eca3cb6dbd79",
        "endpoint": "https://dashscope.aliyuncs.com/api/v1",
        "model": "qwen-plus",
    },
}

# ── 回测参数 ──────────────────────────
BACKTEST_START_DATE = "2022-01-01"
BACKTEST_END_DATE = "2026-01-01"        # 回测结束日期
BACKTEST_TRAIN_RATIO = 0.8
BACKTEST_TOP_K_FACTORS = 50
BACKTEST_MIN_ABS_IC = 0.02
BACKTEST_TOP_K_STOCKS = 50           # 持仓股票数
BACKTEST_N_DROP = 5                  # 调仓阈值
BACKTEST_INITIAL_CAPITAL = 10000.0
BACKTEST_COMMISSION = 5.0            # 单边固定佣金5元
BACKTEST_BENCHMARK = "SH000300"      # 沪深300

# ── 规则策略参数 ──────────────────────
RULE_TOP_K_STOCKS = 20              # 每日候选股票数
RULE_MAX_POSITIONS = 10             # 最大持仓数
RULE_MIN_HOLD_DAYS = 3              # 最小持有天数
RULE_MAX_REBALANCE_PER_WEEK = 2     # 每周最大调仓次数
RULE_REBALANCE_DAYS = [0, 3]        # 调仓日: 0=周一, 3=周四
RULE_MAX_TURNOVER_RATIO = 0.30      # 单次调仓换手上限30%
RULE_STOP_LOSS = -0.03              # 止损线-3%
RULE_MIN_SCORE = 0.60               # 入场最低得分
RULE_ALPHA158_TOP_IC = 3            # Alpha158取IC最高的N个因子
RULE_MAX_STOCKS = 100              # 回测股票池上限
RULE_FACTOR_WEIGHTS = {             # 因子权重 (总和=1.0)
    "量比": 0.25,
    "分时反包": 0.15,
    "低开高走": 0.15,
    "RSI": 0.15,
    "动量20日": 0.10,
    "动量60日": 0.05,
    "Alpha158截面": 0.15,
}

# ── Qlib 路径 ────────────────────────
QLIB_DATA_DIR = os.path.expanduser("~/.qlib/qlib_data/cn_data")
QLIB_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qlib_research")
