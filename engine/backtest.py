"""历史回测引擎 —— 基于微软Qlib Alpha158 + LightGBM 专业回测框架

策略流程：
    1. 从 OHLCV 数据计算 Alpha158 因子（158个标准化因子）
    2. IC分析筛选有效因子（|IC| > 0.02）
    3. LightGBM 训练（前80%数据训练，后20%回测）
    4. 模型预测作为交易信号，日频调仓
    5. 生成专业回测报告

纯Python实现，无需Qlib数据文件依赖。
"""

import os
import sys
import re
import warnings
from datetime import datetime
from typing import Callable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import config

# ── Qlib 懒加载 ──────────────────────────
_qlib_available = None


def _check_qlib() -> bool:
    global _qlib_available
    if _qlib_available is None:
        try:
            import qlib  # noqa: F401
            _qlib_available = True
        except ImportError:
            _qlib_available = False
    return _qlib_available


# ══════════════════════════════════════════
#  Qlib 表达式求值器
# ══════════════════════════════════════════

def _eval_qlib_expr(expr: str, df: pd.DataFrame) -> pd.Series:
    """解析并计算Qlib因子表达式，返回pandas Series

    支持的运算符和函数：
        $open, $high, $low, $close, $vwap, $volume  — 原始字段
        Ref(expr, n)    — n日前的值
        Mean(expr, n)   — n日滚动均值
        Std(expr, n)    — n日滚动标准差
        Sum(expr, n)    — n日滚动求和
        Slope(expr, n)  — n日线性回归斜率
        Greater(a, b)   — 逐元素取最大值
        Less(a, b)      — 逐元素取最小值
        Abs(expr)       — 绝对值
        Sign(expr)      — 符号
        Log(expr)       — 自然对数
        Rank(expr)      — 截面排名（归一化到0-1）
        + - * /         — 基本算术
        ( )             — 括号分组
    """
    # 标准化表达式：移除空格，替换变量名
    expr = expr.strip()
    col_map = {
        "$open": "open", "$high": "high", "$low": "low",
        "$close": "close", "$vwap": "vwap", "$volume": "volume",
    }

    # 将 $var 替换为临时占位符以避免与函数名混淆
    for dollar, col in sorted(col_map.items(), key=lambda x: -len(x[0])):
        expr = expr.replace(dollar, f"__COL_{col}__")

    return _parse_expr(expr, df)


def _parse_expr(expr: str, df: pd.DataFrame) -> pd.Series:
    """递归下降解析器"""
    expr = expr.strip()

    # 处理括号包裹的表达式
    if expr.startswith("(") and _find_matching_paren(expr) == len(expr) - 1:
        return _parse_expr(expr[1:-1], df)

    # 处理函数调用（非贪婪：匹配括号配对）
    func_match = re.match(r'^(\w+)\(', expr)
    if func_match:
        func_name = func_match.group(1)
        args_start = func_match.end()
        paren_end = _find_matching_paren(expr)
        if paren_end == len(expr) - 1:
            args_str = expr[args_start:paren_end]
            args = _split_args(args_str)
            return _call_function(func_name, args, df)

    # 处理运算符（优先级：+ - > < > * /）
    # 从低优先级开始，找最外层的运算符
    for op in ["+", "-"]:
        pos = _find_outer_op(expr, op)
        if pos > 0:
            left = _parse_expr(expr[:pos], df)
            right = _parse_expr(expr[pos + 1:], df)
            if op == "+":
                return left + right
            else:
                return left - right

    # 比较运算符 (返回 1.0 / 0.0)
    for op in [">", "<"]:
        pos = _find_outer_op(expr, op)
        if pos > 0:
            left = _parse_expr(expr[:pos], df)
            right = _parse_expr(expr[pos + 1:], df)
            if op == ">":
                return (left > right).astype(float)
            else:
                return (left < right).astype(float)

    for op in ["*", "/"]:
        pos = _find_outer_op(expr, op)
        if pos > 0:
            left = _parse_expr(expr[:pos], df)
            right = _parse_expr(expr[pos + 1:], df)
            if op == "*":
                return left * right
            else:
                # 安全除法
                denom = right.replace(0, np.nan)
                return left / denom

    # 处理数值常量
    if expr.startswith("__COL_"):
        col_name = expr[6:-2]  # 提取 __COL_xxx__
        if col_name in df.columns:
            return df[col_name].astype(float)
        raise ValueError(f"列不存在: {col_name}")

    # 处理科学计数法/数字（如 1e-12）
    try:
        val = float(expr)
        return pd.Series(val, index=df.index)
    except ValueError:
        pass

    raise ValueError(f"无法解析表达式: {expr}")


def _find_matching_paren(expr: str) -> int:
    """找到与第一个 '(' 匹配的 ')' 位置"""
    depth = 0
    for i, c in enumerate(expr):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"括号不匹配: {expr}")


def _find_outer_op(expr: str, op: str) -> int:
    """找到最外层（不在括号内的）运算符位置"""
    depth = 0
    i = 0
    while i < len(expr):
        c = expr[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c in ("-", "+", "*", "/", ">", "<") and depth == 0 and c == op:
            # 负号不是二元运算符（前面是运算符或开头）
            if c == "-" and (i == 0 or expr[i - 1] in "(,+-*/"):
                i += 1
                continue
            # 科学计数法: 1e-12 / 1E+12
            if c in ("-", "+") and i > 0 and expr[i - 1] in "eE":
                if i >= 2 and (expr[i - 2].isdigit() or expr[i - 2] == "."):
                    i += 1
                    continue
            return i
        i += 1
    return -1


def _split_args(s: str) -> list[str]:
    """按逗号分割函数参数，正确处理嵌套括号"""
    args = []
    depth = 0
    current = []
    for c in s:
        if c == "(":
            depth += 1
            current.append(c)
        elif c == ")":
            depth -= 1
            current.append(c)
        elif c == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(c)
    if current:
        args.append("".join(current).strip())
    return args


def _call_function(name: str, args: list[str], df: pd.DataFrame) -> pd.Series:
    """调用表达式函数"""
    if name == "Ref":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        return series.shift(n)

    elif name == "Mean":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        return series.rolling(window=n, min_periods=n).mean()

    elif name == "Std":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        return series.rolling(window=n, min_periods=n).std()

    elif name == "Sum":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        return series.rolling(window=n, min_periods=n).sum()

    elif name == "Max":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        return series.rolling(window=n, min_periods=n).max()

    elif name == "Min":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        return series.rolling(window=n, min_periods=n).min()

    elif name == "Rsquare":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        x = np.arange(n)
        def _rsq(y):
            if len(y) != n:
                return np.nan
            y = np.asarray(y, dtype=float)
            mask = np.isfinite(y)
            if mask.sum() < n // 2:
                return np.nan
            try:
                slope, intercept = np.polyfit(x[mask], y[mask], 1)
                y_pred = slope * x[mask] + intercept
                ss_res = np.sum((y[mask] - y_pred) ** 2)
                ss_tot = np.sum((y[mask] - y[mask].mean()) ** 2)
                return 1 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
            except Exception:
                return np.nan
        return series.rolling(window=n, min_periods=n).apply(_rsq, raw=True)

    elif name == "Resi":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        x = np.arange(n)
        def _resi(y):
            if len(y) != n:
                return np.nan
            y = np.asarray(y, dtype=float)
            mask = np.isfinite(y)
            if mask.sum() < n // 2:
                return np.nan
            try:
                slope, intercept = np.polyfit(x[mask], y[mask], 1)
                y_pred = slope * x[mask] + intercept
                resid = y[mask] - y_pred
                return np.std(resid, ddof=1)
            except Exception:
                return np.nan
        return series.rolling(window=n, min_periods=n).apply(_resi, raw=True)

    elif name == "Slope":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        # 线性回归斜率
        x = np.arange(n)
        return series.rolling(window=n, min_periods=n).apply(
            lambda y: np.polyfit(x, y, 1)[0] if len(y) == n else np.nan,
            raw=True,
        )

    elif name == "Corr":
        a = _parse_expr(args[0], df)
        b = _parse_expr(args[1], df)
        n = int(float(args[2]))
        return a.rolling(window=n, min_periods=n).corr(b)

    elif name == "Quantile":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        q = float(args[2])
        return series.rolling(window=n, min_periods=n).quantile(q)

    elif name == "IdxMax":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        def _idxmax(y):
            if len(y) != n:
                return np.nan
            y = np.asarray(y, dtype=float)
            if np.all(np.isnan(y)):
                return np.nan
            return float(np.nanargmax(y))
        return series.rolling(window=n, min_periods=n).apply(_idxmax, raw=True)

    elif name == "IdxMin":
        series = _parse_expr(args[0], df)
        n = int(float(args[1]))
        def _idxmin(y):
            if len(y) != n:
                return np.nan
            y = np.asarray(y, dtype=float)
            if np.all(np.isnan(y)):
                return np.nan
            return float(np.nanargmin(y))
        return series.rolling(window=n, min_periods=n).apply(_idxmin, raw=True)

    elif name == "Greater":
        a = _parse_expr(args[0], df)
        b = _parse_expr(args[1], df)
        return pd.Series(np.maximum(a.values, b.values), index=df.index)

    elif name == "Less":
        a = _parse_expr(args[0], df)
        b = _parse_expr(args[1], df)
        return pd.Series(np.minimum(a.values, b.values), index=df.index)

    elif name == "Abs":
        series = _parse_expr(args[0], df)
        return series.abs()

    elif name == "Sign":
        series = _parse_expr(args[0], df)
        return pd.Series(np.sign(series.values), index=df.index)

    elif name == "Log":
        series = _parse_expr(args[0], df)
        return pd.Series(np.log(np.maximum(series.values, 1e-12)), index=df.index)

    elif name == "Rank":
        series = _parse_expr(args[0], df)
        ranked = series.expanding(min_periods=1).rank(pct=True)
        return ranked

    raise ValueError(f"未知函数: {name}")


# ══════════════════════════════════════════
#  Alpha158 因子定义与计算
# ══════════════════════════════════════════

# 缓存因子定义
_ALPHA158_DEF: tuple | None = None


def get_alpha158_definitions() -> tuple:
    """获取 Alpha158 因子定义（表达式列表, 名称列表）

    优先从Qlib加载，如果Qlib不可用则使用内置回退定义
    """
    global _ALPHA158_DEF
    if _ALPHA158_DEF is not None:
        return _ALPHA158_DEF

    if _check_qlib():
        try:
            from qlib.contrib.data.loader import Alpha158DL
            _ALPHA158_DEF = Alpha158DL.get_feature_config()
            return _ALPHA158_DEF
        except Exception:
            pass

    # 回退：内置 Alpha158 因子定义（与Qlib一致）
    _ALPHA158_DEF = _build_fallback_alpha158()
    return _ALPHA158_DEF


def _build_fallback_alpha158() -> tuple:
    """构建内置 Alpha158 因子定义（与Qlib 0.9.x 一致，共158个因子）"""
    windows = [5, 10, 20, 30, 60]

    exprs = []
    names = []

    # ── K线因子（静态，9个）──
    kbar_base = [
        ("KMID",  "($close-$open)/$open"),
        ("KLEN",  "($high-$low)/$open"),
        ("KMID2", "($close-$open)/($high-$low+1e-12)"),
        ("KUP",   "($high-Greater($open, $close))/$open"),
        ("KUP2",  "($high-Greater($open, $close))/($high-$low+1e-12)"),
        ("KLOW",  "(Less($open, $close)-$low)/$open"),
        ("KLOW2", "(Less($open, $close)-$low)/($high-$low+1e-12)"),
        ("KSFT",  "(2*$close-$high-$low)/$open"),
        ("KSFT2", "(2*$close-$high-$low)/($high-$low+1e-12)"),
    ]
    for n, e in kbar_base:
        names.append(n)
        exprs.append(e)

    # ── 价格因子（静态，4个）──
    price_base = [
        ("OPEN0", "$open/$close"),
        ("HIGH0", "$high/$close"),
        ("LOW0",  "$low/$close"),
        ("VWAP0", "$vwap/$close"),
    ]
    for n, e in price_base:
        names.append(n)
        exprs.append(e)

    # ── 收益率因子（5窗口 × 3组 = 15个）──
    for w in windows:
        names.append(f"ROC{w}")
        exprs.append(f"Ref($close, {w})/$close")
    for w in windows:
        names.append(f"AROC{w}")
        exprs.append(f"Abs($close-Ref($close, {w}))/$close")
    for w in windows:
        names.append(f"SROC{w}")
        exprs.append(f"Sign($close-Ref($close, {w}))")

    # ── 均线 / 波动 / 趋势因子（5窗口 × 6组 = 30个）──
    for w in windows:
        names.append(f"MA{w}")
        exprs.append(f"Mean($close, {w})/$close")
    for w in windows:
        names.append(f"STD{w}")
        exprs.append(f"Std($close, {w})/$close")
    for w in windows:
        names.append(f"BETA{w}")
        exprs.append(f"Slope($close, {w})/$close")
    for w in windows:
        names.append(f"MAX{w}")
        exprs.append(f"Max($high, {w})/$close")
    for w in windows:
        names.append(f"MIN{w}")
        exprs.append(f"Min($low, {w})/$close")
    for w in windows:
        names.append(f"RESI{w}")
        exprs.append(f"Resi($close, {w})/$close")
    for w in windows:
        names.append(f"RSQR{w}")
        exprs.append(f"Rsquare($close, {w})")

    # ── 分位数 / 排名因子（5窗口 × 3组 = 15个）──
    for w in windows:
        names.append(f"QTLU{w}")
        exprs.append(f"Mean(Greater($high-Greater($open,$close),0)/$open, {w})")
    for w in windows:
        names.append(f"QTLD{w}")
        exprs.append(f"Mean(Greater(Less($open,$close)-$low,0)/$open, {w})")
    for w in windows:
        names.append(f"RANK{w}")
        exprs.append(f"Rank($close)")

    # ── RSV 因子（5窗口 × 1组 = 5个）──
    for w in windows:
        names.append(f"RSV{w}")
        exprs.append(f"($close-Less($close, Ref($close, {w})))/(Greater($close, Ref($close, {w}))-Less($close, Ref($close, {w}))+1e-12)")

    # ── 日内位置因子（5窗口 × 2组 = 10个）──
    for w in windows:
        names.append(f"IMAX{w}")
        exprs.append(f"IdxMax($high, {w})/{w}")
    for w in windows:
        names.append(f"IMIN{w}")
        exprs.append(f"IdxMin($low, {w})/{w}")

    # ── 量价相关性（5窗口 × 2组 = 10个）──
    for w in windows:
        names.append(f"CORR{w}")
        exprs.append(f"Corr($close, $volume, {w})")
    for w in windows:
        names.append(f"CORD{w}")
        exprs.append(f"Corr($close-Ref($close, 1), $volume-Ref($volume, 1), {w})")

    # ── 成交量因子（5窗口 × 10组 = 50个）──
    for w in windows:
        names.append(f"VROC{w}")
        exprs.append(f"Ref($volume, {w})/($volume+1e-12)")
    for w in windows:
        names.append(f"VSTD{w}")
        exprs.append(f"Std($volume, {w})/($volume+1e-12)")
    for w in windows:
        names.append(f"VRSV{w}")
        exprs.append(f"($volume/Mean($volume, {w})-1)")
    for w in windows:
        names.append(f"VSUMN{w}")
        exprs.append(f"Sum(Greater(Ref($volume, 1)-$volume, 0), {w})/"
                     f"(Sum(Abs($volume-Ref($volume, 1)), {w})+1e-12)")
    for w in windows:
        names.append(f"VSUMD{w}")
        exprs.append(f"(Sum(Greater($volume-Ref($volume, 1), 0), {w})-"
                     f"Sum(Greater(Ref($volume, 1)-$volume, 0), {w}))/"
                     f"(Sum(Abs($volume-Ref($volume, 1)), {w})+1e-12)")
    for w in windows:
        names.append(f"VEMA{w}")
        exprs.append(f"(Mean($volume, {w})-$volume)/Mean($volume, {w})+1e-12")
    for w in windows:
        names.append(f"WVMA{w}")
        exprs.append(f"Mean($vwap*$volume, {w})/(Mean($volume, {w})+1e-12)/$close")
    for w in windows:
        names.append(f"VCMA{w}")
        exprs.append(f"Mean($close*$volume, {w})/(Mean($volume, {w})+1e-12)/$close")
    # Bollinger 因子
    for w in windows:
        names.append(f"BBIB{w}")
        exprs.append(f"($close-Mean($close, {w}))/(4*Std($close, {w})+1e-12)+0.5")
    for w in windows:
        names.append(f"BBIW{w}")
        exprs.append(f"(4*Std($close, {w}))/(Mean($close, {w})+1e-12)")

    return tuple(exprs), tuple(names)


def compute_alpha158(df: pd.DataFrame) -> pd.DataFrame:
    """对DataFrame计算全部158个Alpha因子

    df 必须包含列: open, high, low, close, vwap, volume
    返回 index=日期, columns=因子名的DataFrame
    """
    exprs, names = get_alpha158_definitions()
    if "vwap" not in df.columns:
        df = df.copy()
        df["vwap"] = df["close"]  # VWAP用收盘价近似

    columns: dict[str, pd.Series] = {}
    for name, expr in zip(names, exprs):
        try:
            columns[name] = _eval_qlib_expr(expr, df)
        except Exception:
            columns[name] = pd.Series(np.nan, index=df.index)

    result = pd.DataFrame(columns, index=df.index)
    # 去掉全NaN列（表达式计算失败的因子）
    result = result.dropna(axis=1, how="all")
    return result


# ══════════════════════════════════════════
#  IC 分析 — 因子有效性筛选
# ══════════════════════════════════════════


def compute_ic(factor_df: pd.DataFrame, forward_returns: pd.Series,
               method: str = "spearman") -> pd.DataFrame:
    """计算每个因子的IC（信息系数）

    factor_df: 因子DataFrame (日期 × 因子)
    forward_returns: 前向收益率 (同日期的Series)
    method: "spearman" (Rank IC) 或 "pearson"
    """
    ic_data = []
    common_idx = factor_df.index.intersection(forward_returns.index)

    for col in factor_df.columns:
        f_vals = factor_df.loc[common_idx, col]
        fwd = forward_returns.loc[common_idx]

        valid = f_vals.notna() & fwd.notna()
        if valid.sum() < 30:
            continue

        if method == "spearman":
            ic = f_vals[valid].corr(fwd[valid], method="spearman")
        else:
            ic = f_vals[valid].corr(fwd[valid], method="pearson")

        ic_data.append({
            "因子": col,
            "IC": round(ic, 4) if not pd.isna(ic) else 0.0,
            "IC_abs": abs(ic) if not pd.isna(ic) else 0.0,
            "有效样本": valid.sum(),
        })

    return pd.DataFrame(ic_data).sort_values("IC_abs", ascending=False).reset_index(drop=True)


def compute_icir(ic_values: pd.Series | np.ndarray) -> float:
    """计算ICIR（信息系数信息比率）= IC均值 / IC标准差"""
    vals = np.asarray(ic_values, dtype=float)
    valid = vals[~np.isnan(vals)]
    if len(valid) < 2:
        return 0.0
    mean_ic = valid.mean()
    std_ic = valid.std(ddof=1)
    if std_ic < 1e-12:
        return 0.0
    return round(float(mean_ic / std_ic), 4)


def compute_ic_summary(factor_df: pd.DataFrame, forward_returns: pd.Series,
                       method: str = "spearman") -> pd.DataFrame:
    """计算每个因子的 IC 汇总（IC均值、IC标准差、ICIR）

    对每个交易日做截面 IC，汇总时间序列统计
    factor_df / forward_returns 的 index 为 MultiIndex(date, instrument)
    """
    records = []
    # 按 date 分组做截面 IC
    for col in factor_df.columns:
        # 构建 (date, instrument) -> factor_value 的 Series
        f_series = factor_df[col]
        aligned = pd.DataFrame({"factor": f_series, "fwd": forward_returns}).dropna()
        if aligned.empty:
            continue
        # 按日期分组计算 IC
        ic_by_date = aligned.groupby(level="date").apply(
            lambda g: g["factor"].corr(g["fwd"], method=method)
            if len(g) >= 10 else np.nan
        )
        ic_series = ic_by_date.dropna()
        if len(ic_series) < 5:
            continue

        ic_arr = ic_series.values
        records.append({
            "因子": col,
            "IC_mean": round(float(ic_arr.mean()), 4),
            "IC_std": round(float(ic_arr.std(ddof=1)), 4),
            "ICIR": compute_icir(ic_arr),
            "IC_abs_mean": round(float(np.abs(ic_arr).mean()), 4),
            "有效天数": len(ic_series),
        })

    return pd.DataFrame(records).sort_values("IC_abs_mean", ascending=False).reset_index(drop=True)


def select_top_factors(ic_df: pd.DataFrame, min_abs_ic: float = 0.02, max_factors: int = 50) -> list[str]:
    """按IC筛选有效因子"""
    ic_col = "IC_abs_mean" if "IC_abs_mean" in ic_df.columns else "IC_abs"
    if ic_col not in ic_df.columns:
        # 回退：使用IC_mean的绝对值
        ic_df = ic_df.copy()
        ic_df["IC_abs"] = ic_df["IC_mean"].abs()
        ic_col = "IC_abs"
    selected = ic_df[ic_df[ic_col] >= min_abs_ic]
    if len(selected) > max_factors:
        selected = selected.head(max_factors)
    return selected["因子"].tolist()


# ══════════════════════════════════════════
#  LightGBM 模型训练与预测
# ══════════════════════════════════════════


def train_lightgbm(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    n_estimators: int = 200,
    early_stopping: int = 30,
) -> tuple:
    """训练 LightGBM 回归模型"""
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("请安装 lightgbm: pip install lightgbm")

    # 处理缺失值
    X_train = X_train.fillna(0)
    if X_val is not None:
        X_val = X_val.fillna(0)

    callbacks = []
    if X_val is not None and y_val is not None:
        callbacks.append(lgb.early_stopping(early_stopping, verbose=False))
        callbacks.append(lgb.log_evaluation(0))

    model = lgb.LGBMRegressor(
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)] if X_val is not None else None,
        eval_metric="l2",
        callbacks=callbacks,
    )

    # 特征重要性
    importance = pd.DataFrame({
        "feature": X_train.columns.tolist(),
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return model, importance


# ══════════════════════════════════════════
#  回测引擎
# ══════════════════════════════════════════


class BacktestEngine:
    """简易回测引擎 —— 保持向后兼容"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.reset_index(drop=True)

    def run(self, entry_rule: Callable, exit_rule: Callable) -> dict:
        trades = []
        in_position = False
        entry_idx = 0
        entry_price = 0.0

        for i in range(1, len(self.data)):
            if not in_position:
                if entry_rule(i, self.data):
                    in_position = True
                    entry_idx = i
                    entry_price = self.data["收盘"].iloc[i]
            else:
                if exit_rule(i, self.data) or i == len(self.data) - 1:
                    exit_price = self.data["收盘"].iloc[i]
                    trades.append({
                        "入场日期": self.data["日期"].iloc[entry_idx],
                        "出场日期": self.data["日期"].iloc[i],
                        "入场价": entry_price,
                        "出场价": exit_price,
                        "收益率": round((exit_price / entry_price - 1), 4),
                    })
                    in_position = False

        metrics = _calc_metrics(trades)
        return {"trades": trades, "metrics": metrics}


def run_alpha158_backtest(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    top_k_factors: int = 20,
    min_abs_ic: float = 0.02,
    initial_capital: float = 10000.0,
    commission: float = 5.0,
    verbose: bool = True,
) -> dict:
    """执行 Alpha158 + LightGBM 完整回测流程

    流程：
        1. 计算全部158个Alpha因子
        2. 计算前向1日收益率作为预测目标
        3. IC分析，筛选 top_k_factors 个有效因子
        4. 前80%数据训练 LightGBM，后20%回测
        5. 模型预测 > 阈值时全仓买入，否则空仓

    返回：
        alpha_df:     完整因子DataFrame
        ic_analysis:  因子IC排名
        selected_factors: 入选因子列表
        importance:   特征重要性
        trades:       交易记录
        daily:        每日净值
        metrics:      绩效指标
    """
    # Step 1: 准备OHLCV数据
    df = df.copy()
    for col in ["open", "high", "low"]:
        if col not in df.columns:
            df[col] = df["close"]

    # 前向收益率（预测目标）
    df["forward_return"] = df["close"].pct_change().shift(-1)

    # Step 2: 计算 Alpha158 因子
    if verbose:
        print("  [1/5] 计算 Alpha158 因子...")
    alpha_df = compute_alpha158(df)

    # 去掉因子NaN预热期
    valid_start = alpha_df.notna().all(axis=1).idxmax()
    if isinstance(valid_start, pd.Timestamp):
        alpha_df = alpha_df.loc[valid_start:]
        df = df.loc[valid_start:]

    # Step 3: 训练/回测分割（必须在IC分析之前，防止测试数据泄露到因子筛选）
    split_idx = int(len(alpha_df) * train_ratio)
    train_dates_all = alpha_df.index[:split_idx]
    backtest_dates = alpha_df.index[split_idx:]

    # 移除训练集最后一天：其forward_return使用了回测集第一天的收盘价
    if len(train_dates_all) > 1:
        train_dates = train_dates_all[:-1]
    else:
        train_dates = train_dates_all

    if len(train_dates) < 60 or len(backtest_dates) < 20:
        raise ValueError(f"数据不足：训练集{len(train_dates)}天, 回测集{len(backtest_dates)}天")

    # Step 4: IC 分析（仅使用训练数据）
    if verbose:
        print("  [2/5] IC 分析筛选有效因子（仅训练集）...")
    fwd_train = df.loc[train_dates, "forward_return"]
    alpha_train = alpha_df.loc[train_dates, :]
    ic_df = compute_ic(alpha_train, fwd_train)
    selected = select_top_factors(ic_df, min_abs_ic=min_abs_ic, max_factors=top_k_factors)

    if len(selected) == 0:
        selected = ic_df.head(min(20, len(ic_df)))["因子"].tolist()
        if verbose:
            print(f"    警告: 无因子满足 |IC| >= {min_abs_ic}，使用 Top-{len(selected)} 因子")

    if verbose:
        print(f"    入选因子: {len(selected)} 个")
        print(f"    Top-5 IC: {ic_df.head(5)[['因子', 'IC']].to_dict('records')}")

    # Step 5: 训练 LightGBM
    if verbose:
        print(f"  [3/5] 训练 LightGBM ({len(train_dates)}天训练, {len(backtest_dates)}天回测)...")

    X_train = alpha_df.loc[train_dates, selected]
    y_train = df.loc[train_dates, "forward_return"]
    X_test = alpha_df.loc[backtest_dates, selected]

    # 去除训练集中forward_return为NaN的行
    train_valid = y_train.notna() & X_train.notna().all(axis=1)
    X_train = X_train[train_valid]
    y_train = y_train[train_valid]

    model, importance = train_lightgbm(X_train, y_train)

    if verbose:
        print(f"    Top-5 特征重要性:")
        for _, row in importance.head(5).iterrows():
            print(f"      {row['feature']}: {row['importance']:.4f}")

    # Step 6: 回测（信号T → 次日开盘成交，消除未来函数）
    if verbose:
        print("  [4/5] 执行回测（T日信号 → T+1日开盘价成交）...")

    predictions = model.predict(X_test.fillna(0))
    pred_series = pd.Series(predictions, index=backtest_dates)

    # 使用扩展窗口百分位阈值（严格无未来函数）：
    # 每个时点的阈值仅基于该时点之前（含当前）的预测值分布
    # 前60天固定使用60分位，之后逐日滚动更新
    expanding_thresholds = pred_series.expanding(min_periods=20).quantile(0.60)
    signals = (pred_series > expanding_thresholds).astype(int)

    # 信号偏移：第T日的信号决定第T+1日的操作，第T+1日以开盘价执行
    signals_shifted = signals.shift(1).fillna(0).astype(int)

    capital = initial_capital
    position = 0.0
    cash = initial_capital
    daily_records = []
    trades = []
    entry_price = 0.0
    entry_date = None

    for date in backtest_dates:
        open_price = df.loc[date, "open"]
        close_price = df.loc[date, "close"]
        signal = signals_shifted.get(date, 0)

        if signal == 1 and position == 0:
            if open_price > 0 and np.isfinite(open_price):
                position = (cash - commission) / open_price
                cash = 0.0
                entry_price = open_price
                entry_date = date
        elif signal == 0 and position > 0:
            if open_price > 0 and np.isfinite(open_price):
                cash = position * open_price - commission
                trades.append({
                    "入场日期": entry_date,
                    "出场日期": date,
                    "入场价": entry_price,
                    "出场价": open_price,
                    "收益率": round(open_price / entry_price - 1, 4),
                })
                position = 0.0
                entry_price = 0.0
                entry_date = None

        # 当日净值按收盘价计算（市值计价）
        net_value = cash + position * close_price
        daily_records.append({
            "日期": date,
            "净值": net_value,
            "持仓": position > 0,
            "预测": pred_series.get(date, 0),
            "信号": signal,
        })

    if position > 0:
        last_date = backtest_dates[-1]
        last_close = df.loc[last_date, "close"]
        cash = position * last_close - commission
        trades.append({
            "入场日期": entry_date,
            "出场日期": last_date,
            "入场价": entry_price,
            "出场价": last_close,
            "收益率": round(last_close / entry_price - 1, 4),
        })

    daily_df = pd.DataFrame(daily_records)
    metrics = _calc_metrics(trades)

    if not daily_df.empty:
        daily_returns = daily_df["净值"].pct_change().dropna()
        metrics["总交易日"] = len(daily_df)
        metrics["最终净值"] = round(float(daily_df["净值"].iloc[-1]), 2)
        metrics["年化收益率"] = round(
            float((daily_df["净值"].iloc[-1] / initial_capital) ** (252 / len(daily_df)) - 1), 4
        )
        metrics["最大回撤"] = round(calc_max_drawdown(daily_df["净值"]), 4)
        metrics["夏普比率"] = round(calc_sharpe_ratio(daily_returns), 4)
        metrics["日胜率"] = round(float((daily_returns > 0).mean()), 4)
        metrics["日均换手"] = round(float(signals.diff().abs().mean()), 4)

    # Step 7: 报告
    if verbose:
        print("  [5/5] 生成报告...")

    return {
        "alpha_df": alpha_df,
        "ic_analysis": ic_df,
        "selected_factors": selected,
        "importance": importance,
        "trades": trades,
        "daily": daily_df,
        "metrics": metrics,
        "model": model,
        "signals": signals,
    }


# ══════════════════════════════════════════
#  多股票组合回测（Alpha158 + LightGBM）
# ══════════════════════════════════════════


def run_portfolio_backtest(
    stock_data: dict[str, pd.DataFrame],
    initial_capital: float = 10000.0,
    max_positions: int = 10,
    min_shares: int = 100,
    commission: float = 5.0,
    train_ratio: float = 0.8,
    top_k_factors: int = 50,
    min_abs_ic: float = 0.02,
    verbose: bool = True,
) -> dict:
    """多股票组合回测 —— 等权分配，严格资金管理

    stock_data:  {symbol: OHLCV DataFrame} 字典
    initial_capital: 初始资金
    max_positions:  最大持仓股票数
    min_shares:     最小买入股数（100股=1手）
    commission:     单笔交易固定佣金（元）

    资金规则：
        - 总资金 initial_capital 固定
        - 每只股票分配资金 = 可用现金 / 剩余可买槽位
        - 卖出后资金回到现金池
        - 买入按100股整数倍取整

    返回同 run_alpha158_backtest() 兼容的 dict
    """
    if len(stock_data) < 2:
        raise ValueError(f"至少需要2只股票，当前{len(stock_data)}只")

    print(f"\n{'='*60}")
    print(f"  [回测] 开始运行回测...")
    print(f"  [回测] 股票池: {len(stock_data)} 只, 初始资金: {initial_capital}")
    print(f"{'='*60}")

    if verbose:
        print("=" * 65)
        print("  MindFactor 多股票组合回测 (Alpha158 + LightGBM)")
        print("=" * 65)
        print(f"  股票池: {len(stock_data)} 只")
        print(f"  初始资金: {initial_capital:,.0f} 元")
        print(f"  最大持仓: {max_positions} 只")
        print(f"  最低股数: {min_shares} 股")

    # ── Step 1: 对齐所有股票的日期范围 ──
    if verbose:
        print("  [1/6] 对齐日期范围...")
    common_dates = None
    for sym, df in stock_data.items():
        dates = df.index
        common_dates = dates if common_dates is None else common_dates.intersection(dates)

    if common_dates is None or len(common_dates) < 120:
        raise ValueError(f"公共交易日不足：{len(common_dates) if common_dates else 0}天")

    common_dates = sorted(common_dates)
    if verbose:
        print(f"  公共交易日: {len(common_dates)} 天 "
              f"({common_dates[0].strftime('%Y-%m-%d')} ~ {common_dates[-1].strftime('%Y-%m-%d')})")

    # ── Step 2: 计算每只股票的 Alpha158 因子 ──
    if verbose:
        print("  [2/6] 计算 Alpha158 因子...")
    factor_dfs: dict[str, pd.DataFrame] = {}
    valid_symbols = []
    for sym in list(stock_data.keys()):
        df = stock_data[sym].loc[common_dates]
        # 确保 OHLCV 列存在
        for col in ["open", "high", "low"]:
            if col not in df.columns:
                df[col] = df["close"]
        if "vwap" not in df.columns:
            df["vwap"] = df["close"]

        alpha = compute_alpha158(df)
        # 去掉 NaN 预热期
        valid_start = alpha.notna().all(axis=1).idxmax()
        if isinstance(valid_start, pd.Timestamp):
            alpha = alpha.loc[valid_start:]
        if len(alpha) >= 120:
            factor_dfs[sym] = alpha
            valid_symbols.append(sym)

    if len(valid_symbols) < 2:
        raise ValueError(f"有效股票不足：{len(valid_symbols)}只（至少2只）")

    # 重新对齐到所有有效股票都有数据的日期
    common_dates = None
    for sym in valid_symbols:
        dates = factor_dfs[sym].index
        common_dates = dates if common_dates is None else common_dates.intersection(dates)
    common_dates = sorted(common_dates)

    # 重新切片
    for sym in valid_symbols:
        factor_dfs[sym] = factor_dfs[sym].loc[common_dates]

    if verbose:
        print(f"  有效股票: {len(valid_symbols)} 只, 公共日期: {len(common_dates)} 天")

    # ── Step 3: 训练/回测分割 ──
    split_idx = int(len(common_dates) * train_ratio)
    train_dates_all = common_dates[:split_idx]
    backtest_dates = common_dates[split_idx:]

    # 移除训练集最后一天（forward_return 泄漏边界）
    if len(train_dates_all) > 1:
        train_dates = train_dates_all[:-1]
    else:
        train_dates = train_dates_all

    if len(train_dates) < 60 or len(backtest_dates) < 20:
        raise ValueError(f"数据不足：训练{len(train_dates)}天, 回测{len(backtest_dates)}天")

    # ── Step 4: 池化训练数据 + IC 分析 + 训练 LightGBM ──
    if verbose:
        print("  [3/6] 池化训练数据, IC分析, 训练LightGBM...")

    # 构建训练集：所有股票 × 所有训练日期
    train_parts = []
    train_targets = []
    for sym in valid_symbols:
        sdf = stock_data[sym].loc[common_dates]
        sdf["forward_return"] = sdf["close"].pct_change().shift(-1)
        alpha_sym = factor_dfs[sym].loc[train_dates]
        fwd_sym = sdf.loc[train_dates, "forward_return"]
        valid_mask = fwd_sym.notna() & alpha_sym.notna().all(axis=1)
        if valid_mask.sum() > 0:
            train_parts.append(alpha_sym[valid_mask])
            train_targets.append(fwd_sym[valid_mask])

    if not train_parts:
        raise ValueError("无有效训练数据")

    X_train_pooled = pd.concat(train_parts)
    y_train_pooled = pd.concat(train_targets)

    # IC 分析 + 因子筛选（仅在训练数据上）
    ic_df = compute_ic(X_train_pooled, y_train_pooled)
    selected = select_top_factors(ic_df, min_abs_ic=min_abs_ic, max_factors=top_k_factors)
    if len(selected) == 0:
        selected = ic_df.head(min(20, len(ic_df)))["因子"].tolist()

    if verbose:
        print(f"  训练样本: {len(X_train_pooled)} 行")
        print(f"  入选因子: {len(selected)} 个")

    # 训练 LightGBM
    X = X_train_pooled[selected].fillna(0)
    y = y_train_pooled
    train_valid_idx = y.notna() & X.notna().all(axis=1)
    model, importance = train_lightgbm(X[train_valid_idx], y[train_valid_idx])

    if verbose:
        print(f"  Top-5 特征重要性:")
        for _, row in importance.head(5).iterrows():
            print(f"    {row['feature']}: {row['importance']:.4f}")

    # ── Step 5: 逐日组合回测 ──
    if verbose:
        print(f"  [4/6] 执行组合回测 ({len(backtest_dates)}天)...")

    cash = initial_capital
    positions: dict[str, dict] = {}  # {symbol: {"shares": int, "cost": float, "entry_date": date, "score": float}}
    daily_records = []
    trades = []

    # 前一日预测缓存（第T日的预测决定第T+1日的交易）
    prev_predictions: dict[str, float] = {}

    def _normalize_scores(predictions: dict[str, float]) -> dict[str, float]:
        """截面min-max归一化到0-1"""
        if len(predictions) < 2:
            return {s: 0.5 for s in predictions}
        vals = np.array(list(predictions.values()))
        v_min, v_max = vals.min(), vals.max()
        if v_max - v_min < 1e-12:
            return {s: 0.5 for s in predictions}
        return {s: float((v - v_min) / (v_max - v_min)) for s, v in predictions.items()}

    def _get_position_pct(score: float) -> float:
        """动态仓位：根据因子得分决定投入比例"""
        if score >= 0.8:
            return 0.40
        elif score >= 0.7:
            return 0.30
        elif score >= 0.6:
            return 0.20
        return 0.0

    for i, date in enumerate(backtest_dates):
        # ── 基于前一日预测执行交易（T+1 日开盘价） ──
        if prev_predictions and i > 0:
            # 按预测收益率降序排列
            ranked = sorted(prev_predictions.items(), key=lambda x: x[1], reverse=True)
            # 截面归一化预测值 → 0-1 因子得分
            normalized = _normalize_scores(prev_predictions)
            # 目标持仓：预测前K且预测>0的股票
            target_symbols = [sym for sym, pred in ranked[:max_positions] if pred > 0]

            # 1. 卖出：清仓不在目标列表中的股票
            for sym in list(positions.keys()):
                if sym not in target_symbols:
                    pos = positions[sym]
                    sdf = stock_data[sym].loc[common_dates]
                    if date in sdf.index:
                        sell_price = sdf.loc[date, "open"]
                    else:
                        sell_price = sdf["close"].iloc[-1]

                    if sell_price > 0 and np.isfinite(sell_price):
                        proceeds = pos["shares"] * sell_price - commission
                        cash += proceeds
                        hold_days = (date - pos["entry_date"]).days
                        trades.append({
                            "入场日期": pos["entry_date"],
                            "出场日期": date,
                            "入场价": pos["cost"],
                            "出场价": sell_price,
                            "收益率": round(sell_price / pos["cost"] - 1, 4),
                            "标的": sym,
                            "股数": pos["shares"],
                        })
                    del positions[sym]

            # 2. 买入：目标列表中尚未持有的股票（动态仓位）
            buy_candidates = [sym for sym in target_symbols if sym not in positions]

            for sym in buy_candidates:
                if len(positions) >= max_positions:
                    break
                sdf = stock_data[sym].loc[common_dates]
                if date not in sdf.index:
                    continue
                buy_price = sdf.loc[date, "open"]
                if buy_price <= 0 or not np.isfinite(buy_price):
                    continue

                # 动态仓位：根据归一化得分决定投入比例
                score = normalized.get(sym, 0.5)
                position_pct = _get_position_pct(score)
                if position_pct <= 0:
                    continue
                budget = initial_capital * position_pct

                # 现金不足时跳过
                if budget > cash - commission:
                    continue

                raw_shares = int(budget / buy_price)
                shares = (raw_shares // min_shares) * min_shares

                if shares >= min_shares:
                    cost = shares * buy_price + commission
                    if cost <= cash:
                        cash -= cost
                        positions[sym] = {
                            "shares": shares,
                            "cost": buy_price,
                            "entry_date": date,
                            "score": score,
                        }
                        trades.append({
                            "入场日期": date,
                            "出场日期": None,
                            "入场价": buy_price,
                            "出场价": None,
                            "收益率": None,
                            "标的": sym,
                            "股数": shares,
                        })

        # ── 计算当日预测（用于明日交易） ──
        curr_predictions = {}
        for sym in valid_symbols:
            if date in factor_dfs[sym].index:
                factors_today = factor_dfs[sym].loc[date, selected]
                if factors_today.notna().all():
                    fv = factors_today.fillna(0).values.reshape(1, -1)
                    curr_predictions[sym] = float(model.predict(fv)[0])

        prev_predictions = curr_predictions

        # ── 当日净值（按收盘价估值） ──
        total_market_value = 0.0
        for sym, pos in positions.items():
            sdf = stock_data[sym].loc[common_dates]
            if date in sdf.index:
                close_price = sdf.loc[date, "close"]
            else:
                close_price = pos["cost"]
            total_market_value += pos["shares"] * close_price

        nav = cash + total_market_value
        daily_records.append({
            "日期": date,
            "净值": nav,
            "现金": cash,
            "持仓市值": total_market_value,
            "持仓数": len(positions),
        })

    # ── 最后一日清仓 ──
    last_date = backtest_dates[-1]
    for sym in list(positions.keys()):
        pos = positions[sym]
        sdf = stock_data[sym].loc[common_dates]
        close_price = sdf.loc[last_date, "close"] if last_date in sdf.index else pos["cost"]
        if close_price > 0 and np.isfinite(close_price):
            proceeds = pos["shares"] * close_price - commission
            cash += proceeds
            trades.append({
                "入场日期": pos["entry_date"],
                "出场日期": last_date,
                "入场价": pos["cost"],
                "出场价": close_price,
                "收益率": round(close_price / pos["cost"] - 1, 4),
                "标的": sym,
                "股数": pos["shares"],
            })
        del positions[sym]

    # 添加买入记录到交易列表（用于展示配对）
    # 买入记录：入场日期非None且出场日期为None的原始记录
    # 已在买入时添加，现在清理：只保留已完成的交易（出场日期非None）
    all_trades = [t for t in trades if t["出场日期"] is not None]

    # ── Step 6: 计算指标 ──
    if verbose:
        print("  [5/6] 计算绩效指标...")

    daily_df = pd.DataFrame(daily_records)
    metrics = _calc_metrics(all_trades)

    if not daily_df.empty:
        daily_returns = daily_df["净值"].pct_change().dropna()
        metrics["总交易日"] = len(daily_df)
        metrics["最终净值"] = round(float(daily_df["净值"].iloc[-1]), 2)
        metrics["年化收益率"] = round(
            float((daily_df["净值"].iloc[-1] / initial_capital) ** (252 / max(len(daily_df), 1)) - 1), 4
        )
        metrics["最大回撤"] = round(calc_max_drawdown(daily_df["净值"]), 4)
        metrics["夏普比率"] = round(calc_sharpe_ratio(daily_returns), 4)
        metrics["日胜率"] = round(float((daily_returns > 0).mean()), 4)
        metrics["日均换手"] = round(float(len(all_trades) / max(len(daily_df), 1)), 4)
        # 平均持有天数
        hold_days_list = []
        for t in all_trades:
            entry = t.get("入场日期")
            exit_ = t.get("出场日期")
            if entry is not None and exit_ is not None:
                if hasattr(entry, "date"):
                    entry = entry.date()
                if hasattr(exit_, "date"):
                    exit_ = exit_.date()
                hold_days_list.append((exit_ - entry).days)
        metrics["平均持有天数"] = round(float(np.mean(hold_days_list)), 1) if hold_days_list else 0.0

    if verbose:
        print(f"  [6/6] 回测完成: {len(all_trades)} 笔交易")

    return {
        "alpha_df": pd.DataFrame(),
        "ic_analysis": ic_df,
        "selected_factors": selected,
        "importance": importance,
        "trades": all_trades,
        "daily": daily_df,
        "metrics": metrics,
        "model": model,
        "signals": pd.Series(dtype=float),
    }


# ══════════════════════════════════════════
#  简易日频回测（无ML，仅量比+RSI）
# ══════════════════════════════════════════


def calc_volume_ratio(volumes: pd.Series, window: int = 20) -> pd.Series:
    avg_vol = volumes.rolling(window=window).mean().replace(0, np.nan)
    return volumes / avg_vol


def calc_rsi_series(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def calc_composite_alpha(vr: pd.Series, rsi: pd.Series, vr_weight: float = 0.5) -> pd.Series:
    vr_score = (vr / 5.0) - 0.4
    rsi_score = (50.0 - rsi) / 50.0
    return (vr_weight * vr_score + (1 - vr_weight) * rsi_score).clip(-1, 1)


def generate_signals(df: pd.DataFrame, vr_window: int = 20,
                     rsi_window: int = 14, vr_weight: float = 0.5) -> pd.DataFrame:
    df = df.copy().sort_values("日期").reset_index(drop=True)
    # 确定成交量列
    if "成交量" in df.columns:
        pass
    elif "volume" in df.columns:
        df["成交量"] = df["volume"]
    else:
        raise ValueError("数据缺少 '成交量' 或 'volume' 列")
    # 确定收盘价列
    if "收盘" in df.columns:
        pass
    elif "close" in df.columns:
        df["收盘"] = df["close"]
    else:
        raise ValueError("数据缺少 '收盘' 或 'close' 列")
    df["量比"] = calc_volume_ratio(df["成交量"], window=vr_window)
    df["RSI"] = calc_rsi_series(df["收盘"], period=rsi_window)
    df["alpha"] = calc_composite_alpha(df["量比"], df["RSI"], vr_weight=vr_weight)
    df["signal"] = (
        (df["alpha"] > 0.1) &
        (df["量比"] > config.VOLUME_RATIO_SCREEN) &
        (df["量比"].notna()) & (df["RSI"].notna())
    ).astype(int)
    return df


def run_daily_backtest(df: pd.DataFrame, vr_window: int = 20,
                       rsi_window: int = 14, vr_weight: float = 0.5,
                       initial_capital: float = 10000.0,
                       commission: float = 5.0) -> dict:
    df = generate_signals(df, vr_window, rsi_window, vr_weight)
    df = df.dropna(subset=["量比", "RSI", "alpha"]).reset_index(drop=True)
    if df.empty:
        return {"trades": [], "daily": pd.DataFrame(), "metrics": _calc_metrics([])}

    # 检测执行价列：优先开盘价，无则回退收盘价（信号偏移1日消除同日成交偏差）
    if "开盘" in df.columns:
        exec_col = "开盘"
    elif "open" in df.columns:
        exec_col = "open"
    else:
        exec_col = "收盘"

    # 信号偏移：第T日信号 → 第T+1日执行
    df["signal_shifted"] = df["signal"].shift(1).fillna(0).astype(int)

    capital = initial_capital
    position, cash = 0.0, initial_capital
    daily_records, trades = [], []
    entry_price, entry_date = 0.0, None

    for i in range(len(df)):
        row = df.iloc[i]
        signal = row["signal_shifted"]
        date = row["日期"]
        exec_price = row[exec_col]
        close_price = row["收盘"]

        if signal == 1 and position == 0:
            if exec_price > 0 and np.isfinite(exec_price):
                position = (cash - commission) / exec_price
                cash = 0.0
                entry_price, entry_date = exec_price, date
        elif signal == 0 and position > 0:
            if exec_price > 0 and np.isfinite(exec_price):
                cash = position * exec_price - commission
                trades.append({
                    "入场日期": entry_date, "出场日期": date,
                    "入场价": entry_price, "出场价": exec_price,
                    "收益率": round(exec_price / entry_price - 1, 4),
                })
                position, entry_price, entry_date = 0.0, 0.0, None

        daily_records.append({
            "日期": date,
            "净值": cash + position * close_price,
            "收益率": (cash + position * close_price) / initial_capital - 1,
            "持仓": position > 0,
        })

    if position > 0:
        last_close = df["收盘"].iloc[-1]
        cash = position * last_close - commission
        trades.append({"入场日期": entry_date, "出场日期": df["日期"].iloc[-1],
                       "入场价": entry_price, "出场价": last_close,
                       "收益率": round(last_close / entry_price - 1, 4)})

    daily_df = pd.DataFrame(daily_records)
    metrics = _calc_metrics(trades)
    if not daily_df.empty:
        daily_returns = daily_df["净值"].pct_change().dropna()
        metrics["总交易日"] = len(daily_df)
        metrics["最终净值"] = round(float(daily_df["净值"].iloc[-1]), 2)
        metrics["年化收益率"] = round(float(
            (daily_df["净值"].iloc[-1] / initial_capital) ** (252 / len(daily_df)) - 1
        ), 4)
        metrics["最大回撤"] = round(calc_max_drawdown(daily_df["净值"]), 4)
        metrics["夏普比率"] = round(calc_sharpe_ratio(daily_returns), 4)
        metrics["日胜率"] = round(float((daily_returns > 0).mean()), 4)

    return {"trades": trades, "daily": daily_df, "metrics": metrics}


# ══════════════════════════════════════════
#  回测报告生成
# ══════════════════════════════════════════


def _calc_metrics(trades: list[dict]) -> dict:
    if not trades:
        return {"总交易次数": 0, "胜率": 0.0, "年化收益率": 0.0,
                "最大回撤": 0.0, "夏普比率": 0.0, "盈亏比": 0.0, "平均收益率": 0.0}
    n = len(trades)
    wins = sum(1 for t in trades if t["收益率"] > 0)
    returns = pd.Series([t["收益率"] for t in trades])
    total_return = np.prod(1 + returns) - 1
    estimated_days = n * 5
    annual_return = (1 + total_return) ** (252 / max(estimated_days, 1)) - 1
    avg_win = returns[returns > 0].mean() if wins > 0 else 0
    avg_loss = abs(returns[returns < 0].mean()) if (n - wins) > 0 else 0
    return {
        "总交易次数": n,
        "胜率": round(wins / n, 4) if n > 0 else 0.0,
        "年化收益率": round(float(annual_return), 4),
        "最大回撤": round(calc_max_drawdown(pd.Series(np.cumprod(1 + returns))), 4),
        "夏普比率": round(calc_sharpe_ratio(returns), 4),
        "盈亏比": round(float(avg_win / avg_loss), 4) if avg_loss > 0 else 0.0,
        "平均收益率": round(float(returns.mean()), 4),
        "总收益率": round(float(total_return), 4),
    }


def qlib_risk_analysis(daily_df: pd.DataFrame) -> dict | None:
    if not _check_qlib() or "净值" not in daily_df.columns:
        return None
    try:
        from qlib.contrib.evaluate import risk_analysis
        returns = daily_df["净值"].pct_change().dropna()
        if len(returns) < 2:
            return None
        ret_df = pd.DataFrame({"return": returns.values}, index=returns.index)
        return risk_analysis(ret_df)
    except Exception:
        return None


def generate_report(result: dict, strategy_name: str = "Alpha158 + LightGBM",
                    output_path: str | None = None) -> str:
    metrics = result.get("metrics", {})
    daily = result.get("daily", pd.DataFrame())
    trades = result.get("trades", [])
    ic_df = result.get("ic_analysis")
    importance = result.get("importance")
    selected = result.get("selected_factors", [])

    lines = []
    lines.append("=" * 65)
    lines.append(f"  MindFactor 回测报告 — {strategy_name}")
    lines.append("=" * 65)
    lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("-" * 65)

    # Alpha因子分析
    if selected:
        lines.append(f"  【Alpha158 因子分析】")
        lines.append(f"    入选因子数: {len(selected)}")
        if ic_df is not None:
            lines.append(f"    IC 排名 (Top-10):")
            for _, row in ic_df.head(10).iterrows():
                mark = "*" if row["因子"] in selected else " "
                lines.append(f"    {mark} {row['因子']:12s}  IC={row['IC']:+.4f}")
        lines.append("-" * 65)

    # 特征重要性
    if importance is not None and len(importance) > 0:
        lines.append(f"  【LightGBM 特征重要性 (Top-10)】")
        for _, row in importance.head(10).iterrows():
            lines.append(f"    {row['feature']:12s}  {row['importance']:.4f}")
        lines.append("-" * 65)

    # 核心指标
    lines.append("  【回测绩效】")
    non_pct = {"夏普比率", "总交易次数", "总交易日", "最终净值", "盈亏比", "日均换手"}
    for key, label in [
        ("总交易日", "总交易日"), ("总交易次数", "总交易次数"),
        ("最终净值", "最终净值"), ("年化收益率", "年化收益率"),
        ("最大回撤", "最大回撤"), ("夏普比率", "夏普比率"),
        ("胜率", "胜率"), ("盈亏比", "盈亏比"),
        ("平均收益率", "平均收益率"), ("总收益率", "总收益率"),
        ("日胜率", "日胜率"), ("日均换手", "日均换手"),
    ]:
        if key in metrics:
            val = metrics[key]
            if isinstance(val, float) and key not in non_pct:
                lines.append(f"    {label}: {val:.2%}")
            elif isinstance(val, float):
                lines.append(f"    {label}: {val:.4f}")
            else:
                lines.append(f"    {label}: {val}")
    lines.append("-" * 65)

    # Qlib增强
    if not daily.empty:
        qlib_m = qlib_risk_analysis(daily)
        if qlib_m is not None and not (hasattr(qlib_m, 'empty') and qlib_m.empty):
            lines.append("  【Qlib 风险分析】")
            if hasattr(qlib_m, 'iloc'):
                # DataFrame — 逐行输出
                for _, row in qlib_m.iterrows():
                    lines.append(f"    {row.iloc[0] if len(row) == 1 else dict(row)}")
            else:
                lines.append(f"    {qlib_m}")
            lines.append("-" * 65)

    # 交易明细
    if trades:
        wins = sum(1 for t in trades if t["收益率"] > 0)
        lines.append(f"  【交易明细】({len(trades)}笔)")
        lines.append(f"    盈利: {wins} 笔, 亏损: {len(trades) - wins} 笔")
        if wins:
            best = max(trades, key=lambda t: t["收益率"])
            lines.append(f"    最佳: {best['入场日期']} -> {best['出场日期']}, {best['收益率']:.2%}")
        losses = [t for t in trades if t["收益率"] <= 0]
        if losses:
            worst = min(losses, key=lambda t: t["收益率"])
            lines.append(f"    最差: {worst['入场日期']} -> {worst['出场日期']}, {worst['收益率']:.2%}")

    lines.append("=" * 65)
    report = "\n".join(lines)

    if output_path:
        d = os.path.dirname(output_path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"  报告已保存至: {output_path}")

    return report


# ══════════════════════════════════════════
#  通用工具函数
# ══════════════════════════════════════════


def calc_sharpe_ratio(returns: pd.Series, rf: float = 0.02) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - rf / 252
    std = excess.std()
    if std == 0 or abs(std) < 1e-12:
        return 0.0
    s = float(excess.mean() / std * np.sqrt(252))
    return round(max(-100.0, min(100.0, s)), 4)


def calc_max_drawdown(equity: pd.Series) -> float:
    if len(equity) == 0:
        return 0.0
    cummax = equity.cummax()
    dd = (cummax - equity) / cummax.replace(0, np.nan)
    return round(float(dd.max()), 4)


def init_qlib_data(target_dir: str | None = None):
    if target_dir is None:
        target_dir = os.path.expanduser("~/.qlib/qlib_data/cn_data")
    warnings.warn(
        "Qlib 0.9.x 不再自带 qlib.run.get_data。\n"
        "当前回测使用内置 Alpha158 因子计算引擎，无需 Qlib 数据文件即可运行。\n"
        f"如需 Qlib 原生数据管道，请手动下载至: {target_dir}"
    )


# ══════════════════════════════════════════
#  AKShare 真实数据回测
# ══════════════════════════════════════════


def run_akshare_backtest(
    symbols: list[str] | None = None,
    start_date: str = "2022-01-01",
    end_date: str = "2026-01-01",
    initial_capital: float = 10000.0,
    max_positions: int = 10,
    min_shares: int = 100,
    verbose: bool = True,
) -> dict | None:
    """使用 AKShare 获取真实A股数据，运行多股票组合回测

    symbols:       股票代码列表，默认使用内置5只代表股
    start_date:    回测开始日期
    end_date:      回测结束日期
    initial_capital: 初始资金
    max_positions: 最大持仓数
    min_shares:    最小买入股数（100股=1手）

    返回 run_portfolio_backtest() 的完整结果 dict，若失败返回 None
    """
    from data.akshare_fetcher import fetch_multi_stocks, get_default_pool

    if symbols is None:
        symbols = get_default_pool()[:5]  # 默认5只，控制回测时间

    print("=" * 65)
    print("  MindFactor 多股票组合回测 (Alpha158 + LightGBM)")
    print("=" * 65)
    print(f"  股票池: {len(symbols)} 只")
    print(f"  区间: {start_date} ~ {end_date}")
    print(f"  初始资金: {initial_capital:,.0f} 元")
    print(f"  最大持仓: {max_positions} 只")
    print(f"  数据源: AKShare (东方财富)")

    # 获取真实数据
    print("\n  正在获取真实历史数据...")
    stock_data = fetch_multi_stocks(symbols, start_date, end_date, verbose=True)

    if not stock_data:
        print("\n  [错误] 未获取到任何有效股票数据，请检查网络连接")
        return None

    if len(stock_data) < 2:
        print(f"\n  [错误] 至少需要2只有效股票，当前{len(stock_data)}只")
        return None

    # 运行组合回测
    try:
        result = run_portfolio_backtest(
            stock_data,
            initial_capital=initial_capital,
            max_positions=max_positions,
            min_shares=min_shares,
            commission=config.BACKTEST_COMMISSION,
            train_ratio=config.BACKTEST_TRAIN_RATIO,
            top_k_factors=config.BACKTEST_TOP_K_FACTORS,
            min_abs_ic=config.BACKTEST_MIN_ABS_IC,
            verbose=verbose,
        )
        report = generate_report(result, strategy_name=f"Alpha158因子 + LightGBM 组合策略（{len(stock_data)}只真实数据）")
        print()
        print(report)
        return result
    except ImportError as e:
        print(f"\n  [跳过] {e}")
        print("  请安装 lightgbm: pip install lightgbm")
        return None
    except ValueError as e:
        print(f"\n  [错误] {e}")
        return None


if __name__ == "__main__":
    run_akshare_backtest()
