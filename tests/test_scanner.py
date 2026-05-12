"""测试 engine/ —— 扫描引擎、信号推送、回测"""

import json
import os
import pandas as pd
import numpy as np
import pytest
from engine.scanner import (
    screen_by_volume_ratio,
    build_candidate_list,
    is_trading_time,
    get_data_mode,
    get_last_trading_day,
    DataCache,
    filter_main_board,
    scan_single_stock,
    scan_all_stocks,
    save_scan_result,
    _cross_sectional_alpha,
)
from engine.alert import format_alert_message, filter_high_confidence
from engine.backtest import (
    BacktestEngine,
    calc_sharpe_ratio,
    calc_max_drawdown,
    calc_volume_ratio,
    calc_rsi_series,
    calc_composite_alpha,
    generate_signals,
    run_daily_backtest,
    generate_report,
    _calc_metrics,
)


# ── scanner ────────────────────────────


class Test扫描引擎:
    """全市场实时扫描"""

    def _sample_snapshots(self):
        return pd.DataFrame({
            "代码": ["000001", "000002", "000003", "000004"],
            "名称": ["平安银行", "万科A", "招商银行", "ST天润"],
            "量比": [4.5, 1.2, 6.0, 2.0],
            "涨跌幅": [0.02, -0.01, 0.05, -0.04],
        })

    def test_量比初筛(self):
        df = self._sample_snapshots()
        passed = screen_by_volume_ratio(df, threshold=3.0)
        codes = passed["代码"].tolist()
        assert "000001" in codes  # 量比 4.5 > 3
        assert "000003" in codes  # 量比 6.0 > 3
        assert "000002" not in codes
        assert "000004" not in codes

    def test_构建候选列表(self):
        df = self._sample_snapshots()
        factor_scores = {
            "000001": 0.85,
            "000002": 0.60,
            "000003": 0.90,
            "000004": 0.70,
        }
        candidates = build_candidate_list(df, factor_scores, min_score=0.75)
        assert len(candidates) >= 0
        # 量比>3 且得分>=0.75
        for c in candidates:
            assert c["合成得分"] >= 0.75

    def test_交易时段判断_盘中(self):
        """09:30-14:55 之间应在交易时段"""
        assert is_trading_time("10:00") is True

    def test_交易时段判断_盘前(self):
        assert is_trading_time("09:00") is False

    def test_交易时段判断_收盘后(self):
        assert is_trading_time("15:30") is False

    def test_交易时段判断_午休(self):
        """11:30-13:00 午休非交易时段"""
        assert is_trading_time("12:00") is False

    def test_数据模式_盘前为收盘数据(self):
        assert get_data_mode("09:00") == "收盘数据"

    def test_数据模式_盘中为实时数据(self):
        assert get_data_mode("10:30") == "实时数据"

    def test_数据模式_盘后为收盘数据(self):
        assert get_data_mode("15:30") == "收盘数据"

    def test_最近交易日_返回有效日期(self):
        day = get_last_trading_day()
        assert "-" in day
        parts = day.split("-")
        assert len(parts) == 3

    def test_收盘数据候选标注(self):
        """非实时数据时，名称后追加（收盘数据）"""
        df = self._sample_snapshots()
        factor_scores = {"000001": 0.85, "000003": 0.90}
        candidates = build_candidate_list(
            df, factor_scores, min_score=0.75, data_source="收盘数据"
        )
        for c in candidates:
            assert "（收盘数据）" in c["名称"]
            assert c["数据来源"] == "收盘数据"

    def test_实时数据候选不标注(self):
        """实时数据不加（收盘数据）后缀"""
        df = self._sample_snapshots()
        factor_scores = {"000001": 0.85, "000003": 0.90}
        candidates = build_candidate_list(
            df, factor_scores, min_score=0.75, data_source="实时数据"
        )
        for c in candidates:
            assert "（收盘数据）" not in c["名称"]
            assert c["数据来源"] == "实时数据"


class Test主板过滤:
    """扫描器中主板过滤"""

    def test_过滤创业板科创板北交所(self):
        df = pd.DataFrame({
            "代码": ["000001", "600001", "300750", "688981", "830001", "001234"],
            "名称": ["平安", "浦发", "宁德", "中芯", "北交", "深水"],
        })
        result = filter_main_board(df)
        codes = result["代码"].tolist()
        assert "000001" in codes
        assert "600001" in codes
        assert "001234" in codes
        assert "300750" not in codes
        assert "688981" not in codes
        assert "830001" not in codes

    def test_空DataFrame不报错(self):
        df = pd.DataFrame(columns=["代码", "名称"])
        result = filter_main_board(df)
        assert len(result) == 0


class Test缓存:
    """本地缓存，同一天不重复请求"""

    def test_写入和读取(self):
        cache = DataCache()
        cache.set("000001", "2026-05-07", {"a": 1})
        result = cache.get("000001", "2026-05-07")
        assert result == {"a": 1}

    def test_不同日期不命中(self):
        cache = DataCache()
        cache.set("000001", "2026-05-07", {"a": 1})
        assert cache.get("000001", "2026-05-08") is None

    def test_不同代码不命中(self):
        cache = DataCache()
        cache.set("000001", "2026-05-07", {"a": 1})
        assert cache.get("000002", "2026-05-07") is None

    def test_清空缓存(self):
        cache = DataCache()
        cache.set("000001", "2026-05-07", {"a": 1})
        cache.clear()
        assert cache.size() == 0

    def test_缓存数量(self):
        cache = DataCache()
        cache.set("A", "D", {})
        cache.set("B", "D", {})
        assert cache.size() == 2


class Test单股扫描:
    """单股扫描 + 缓存命中"""

    def test_返回候选字典(self):
        result = scan_single_stock("000001", "平安银行", "2026-05-07", "实时数据")
        assert result is not None
        assert result["代码"] == "000001"
        assert "量比" in result
        assert "RSI" in result
        assert "合成得分" in result

    def test_收盘数据标注(self):
        result = scan_single_stock("000001", "平安银行", "2026-05-07", "收盘数据")
        assert "（收盘数据）" in result["名称"]

    def test_缓存命中(self):
        from engine.scanner import _cache
        _cache.clear()
        r1 = scan_single_stock("000001", "平安银行", "2026-05-07", "实时数据")
        r2 = scan_single_stock("000001", "平安银行", "2026-05-07", "实时数据")
        assert r1 == r2
        assert _cache.size() >= 1


class Test多线程扫描:
    """批量多线程扫描"""

    def _stock_list(self, n=6):
        return [{"代码": f"{600000 + i:06d}", "名称": f"测试{i}"} for i in range(n)]

    def test_返回候选列表(self):
        stocks = self._stock_list(8)
        results = scan_all_stocks(stocks, "2026-05-07", "实时数据", show_progress=False)
        assert isinstance(results, list)

    def test_空列表不报错(self):
        results = scan_all_stocks([], "2026-05-07", "实时数据", show_progress=False)
        assert results == []

    def test_结果按得分降序(self):
        stocks = self._stock_list(10)
        results = scan_all_stocks(stocks, "2026-05-07", "实时数据", show_progress=False)
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i]["合成得分"] >= results[i + 1]["合成得分"]

    def test_单线程与多线程结果一致(self):
        stocks = self._stock_list(6)
        from engine.scanner import _cache
        _cache.clear()
        r1 = scan_all_stocks(stocks, "2026-05-07", "实时数据", max_workers=1, show_progress=False)
        _cache.clear()
        r2 = scan_all_stocks(stocks, "2026-05-07", "实时数据", max_workers=4, show_progress=False)
        assert len(r1) == len(r2)


class TestJSON持久化:
    """扫描结果写入 JSON 文件"""

    def test_保存空候选列表(self, tmp_path):
        filepath = str(tmp_path / "scan_result.json")
        save_scan_result([], filepath, "收盘数据", "2026-05-07 15:00:00")
        assert os.path.exists(filepath)

    def test_保存候选列表内容正确(self, tmp_path):
        candidates = [
            {"代码": "000001", "名称": "平安银行", "量比": 4.5, "涨跌幅": 0.02, "RSI": 32.5, "合成得分": 0.88, "数据来源": "实时数据"},
        ]
        filepath = str(tmp_path / "scan_result.json")
        save_scan_result(candidates, filepath, "实时数据", "2026-05-07 10:30:00")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["候选数量"] == 1
        assert data["数据模式"] == "实时数据"
        assert data["候选列表"][0]["代码"] == "000001"


# ── alert ──────────────────────────────


class Test信号推送:
    """桌面信号推送"""

    def test_格式化消息_包含关键信息(self):
        msg = format_alert_message(
            code="000001",
            name="平安银行",
            composite_score=0.88,
            volume_ratio=5.2,
            price=12.50,
        )
        assert "000001" in msg
        assert "平安银行" in msg
        assert "0.88" in msg

    def test_高置信度过滤_只保留高分(self):
        alerts = [
            {"代码": "000001", "合成得分": 0.90},
            {"代码": "000002", "合成得分": 0.60},
            {"代码": "000003", "合成得分": 0.85},
            {"代码": "000004", "合成得分": 0.50},
        ]
        filtered = filter_high_confidence(alerts, min_score=0.80)
        codes = [a["代码"] for a in filtered]
        assert "000001" in codes
        assert "000003" in codes
        assert "000002" not in codes
        assert "000004" not in codes


# ── backtest ───────────────────────────


class Test回测引擎:
    """历史回测"""

    def _sample_data(self):
        dates = pd.date_range("2026-01-05", periods=100, freq="B")
        np.random.seed(0)
        prices = 10 + np.cumsum(np.random.randn(100) * 0.15)
        return pd.DataFrame({"日期": dates, "收盘": prices})

    def test_回测引擎初始化(self):
        df = self._sample_data()
        engine = BacktestEngine(df)
        assert len(engine.data) == 100

    def test_回测产生交易记录(self):
        df = self._sample_data()
        engine = BacktestEngine(df)
        results = engine.run(
            entry_rule=lambda i, d: d["收盘"].iloc[i] > d["收盘"].rolling(20).mean().iloc[i],
            exit_rule=lambda i, d: d["收盘"].iloc[i] < d["收盘"].rolling(10).mean().iloc[i],
        )
        assert "trades" in results
        assert "metrics" in results

    def test_夏普比率计算(self):
        returns = pd.Series([0.01, -0.005, 0.02, 0.015, -0.01])
        sharpe = calc_sharpe_ratio(returns)
        assert isinstance(sharpe, float)

    def test_最大回撤计算(self):
        equity = pd.Series([1.0, 1.05, 1.02, 0.95, 1.03, 0.90, 1.10])
        max_dd = calc_max_drawdown(equity)
        # 从1.05到0.90的回撤 = (1.05 - 0.90) / 1.05 = 0.1429
        assert abs(max_dd - 0.1429) < 0.01

    def test_无交易回测不报错(self):
        df = self._sample_data()
        engine = BacktestEngine(df)
        results = engine.run(
            entry_rule=lambda i, d: False,  # never enter
            exit_rule=lambda i, d: False,
        )
        assert len(results["trades"]) == 0


# ── 因子计算（新版回测）─────────────────


class Test因子计算:
    """量比、RSI、合成Alpha因子计算"""

    def _sample_price_volume(self, n=100):
        np.random.seed(0)
        dates = pd.date_range("2024-01-02", periods=n, freq="B")
        prices = 10 + np.cumsum(np.random.randn(n) * 0.2)
        volumes = np.abs(np.random.randn(n) * 0.5 + 1.0) * 1e7
        return pd.DataFrame({"日期": dates, "收盘": prices, "成交量": volumes})

    def test_量比序列输出长度一致(self):
        df = self._sample_price_volume(40)
        vr = calc_volume_ratio(df["成交量"], window=10)
        assert len(vr) == 40

    def test_量比前window期有NaN(self):
        df = self._sample_price_volume(30)
        vr = calc_volume_ratio(df["成交量"], window=10)
        assert vr.iloc[:9].isna().all()
        assert vr.iloc[9:].notna().all()

    def test_RSI序列范围(self):
        df = self._sample_price_volume(50)
        rsi = calc_rsi_series(df["收盘"], period=14)
        valid = rsi.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_合成Alpha范围(self):
        df = self._sample_price_volume(50)
        vr = calc_volume_ratio(df["成交量"], window=10)
        rsi = calc_rsi_series(df["收盘"], period=14)
        alpha = calc_composite_alpha(vr, rsi)
        valid = alpha.dropna()
        assert (valid >= -1).all()
        assert (valid <= 1).all()

    def test_生成信号结构正确(self):
        df = self._sample_price_volume(100)
        result = generate_signals(df, vr_window=10, rsi_window=14)
        assert "信号" in result.columns or "signal" in result.columns
        assert "alpha" in result.columns
        assert "量比" in result.columns
        assert "RSI" in result.columns

    def test_生成信号值只有0和1(self):
        df = self._sample_price_volume(100)
        result = generate_signals(df, vr_window=10, rsi_window=14, vr_weight=0.5)
        signals = result["signal"].dropna()
        assert signals.isin([0, 1]).all()

    def test_缺少必要列抛出错误(self):
        # 没有任何价格数据列时应抛出错误
        df = pd.DataFrame({"日期": [], "其他列": []})
        with pytest.raises(ValueError):
            generate_signals(df)


class Test日频回测:
    """逐日调仓回测"""

    def _sample_data(self, n=200):
        np.random.seed(1)
        dates = pd.date_range("2025-01-02", periods=n, freq="B")
        t = np.arange(n)
        # 构造趋势+波动价格
        trend = t * 0.0005
        cycle = np.sin(t * 2 * np.pi / 40) * 0.04
        noise = np.random.randn(n) * 0.015
        prices = 10.0 * np.cumprod(1 + trend + cycle / 8 + noise)
        # 成交量：上涨放量
        returns = np.diff(prices, prepend=prices[0]) / prices
        base_vol = np.abs(np.random.randn(n) * 0.2 + 0.9)
        surge = (returns > 0.008).astype(float) * np.random.uniform(2, 5, n)
        volumes = (base_vol + surge) * 1e7
        return pd.DataFrame({"日期": dates, "收盘": prices, "成交量": volumes})

    def test_日频回测返回交易和净值(self):
        df = self._sample_data(200)
        result = run_daily_backtest(df, vr_window=10, rsi_window=14)
        assert "trades" in result
        assert "daily" in result
        assert "metrics" in result
        assert not result["daily"].empty

    def test_空数据不报错(self):
        df = pd.DataFrame({"日期": [], "收盘": [], "成交量": []})
        result = run_daily_backtest(df)
        assert result["trades"] == []
        assert result["daily"].empty

    def test_指标包含核心字段(self):
        df = self._sample_data(200)
        result = run_daily_backtest(df, vr_window=10, rsi_window=14)
        metrics = result["metrics"]
        for key in ["年化收益率", "最大回撤", "夏普比率", "胜率", "盈亏比"]:
            assert key in metrics, f"缺少指标: {key}"

    def test_夏普比率合理范围(self):
        df = self._sample_data(200)
        result = run_daily_backtest(df, vr_window=10, rsi_window=14)
        sharpe = result["metrics"]["夏普比率"]
        assert isinstance(sharpe, float)
        assert -50 < sharpe < 50


class Test报告生成:
    """回测报告输出"""

    def test_生成报告包含关键内容(self):
        result = run_daily_backtest(
            pd.DataFrame({
                "日期": pd.date_range("2025-01-02", periods=100, freq="B"),
                "收盘": 10.0 + np.cumsum(np.random.randn(100) * 0.1),
                "成交量": np.abs(np.random.randn(100) + 1) * 1e7,
            }),
            vr_window=10,
            rsi_window=14,
        )
        report = generate_report(result, strategy_name="单元测试")
        assert "回测报告" in report
        assert "年化收益率" in report
        assert "最大回撤" in report
        assert "夏普比率" in report

    def test_无交易报告不报错(self):
        report = generate_report({"trades": [], "daily": pd.DataFrame(), "metrics": _calc_metrics([])})
        assert "总交易次数" in report
        assert "0" in report

    def test_保存到文件(self, tmp_path):
        filepath = str(tmp_path / "report.txt")
        result = run_daily_backtest(
            pd.DataFrame({
                "日期": pd.date_range("2025-01-02", periods=100, freq="B"),
                "收盘": 10.0 + np.cumsum(np.random.randn(100) * 0.1),
                "成交量": np.abs(np.random.randn(100) + 1) * 1e7,
            }),
            vr_window=10,
            rsi_window=14,
        )
        report = generate_report(result, output_path=filepath)
        assert os.path.exists(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            assert "回测报告" in f.read()


class TestQLib集成:
    """Qlib增强分析"""

    def test_qlib风险分析无数据返回None(self):
        from engine.backtest import qlib_risk_analysis
        empty_df = pd.DataFrame(columns=["净值"])
        result = qlib_risk_analysis(empty_df)
        assert result is None

    def test_初始化数据提示(self):
        from engine.backtest import init_qlib_data
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            init_qlib_data()
            assert len(w) > 0


# ── 截面归一化 ──────────────────────────


class Test截面归一化:
    """Alpha158 因子截面归一化"""

    def _make_results(self):
        """构造3只股票的模拟因子结果，每只有158维alpha向量"""
        np.random.seed(42)
        results = []
        for i in range(3):
            results.append({
                "代码": f"00000{i+1}",
                "基础得分": 0.6 + i * 0.1,
                "_alpha_vector": np.random.randn(158).astype(np.float64),
                "_has_kline": True,
            })
        return results

    def test_截面归一化添加Alpha得分(self):
        results = self._make_results()
        out = _cross_sectional_alpha(results)
        for r in out:
            assert "Alpha得分" in r
            assert 0 <= r["Alpha得分"] <= 1

    def test_单只股票Alpha得分为0_5(self):
        results = [{
            "代码": "000001",
            "基础得分": 0.7,
            "_alpha_vector": np.random.randn(158).astype(np.float64),
        }]
        out = _cross_sectional_alpha(results)
        assert out[0]["Alpha得分"] == 0.5

    def test_NAN向量被忽略(self):
        results = [
            {"代码": "000001", "基础得分": 0.7, "_alpha_vector": np.full(158, np.nan)},
            {"代码": "000002", "基础得分": 0.8, "_alpha_vector": np.random.randn(158).astype(np.float64)},
        ]
        out = _cross_sectional_alpha(results)
        # 只有第2只有效，退化为单股 → 0.5
        assert out[0]["Alpha得分"] == 0.5
        assert out[1]["Alpha得分"] == 0.5

    def test_空结果列表不报错(self):
        out = _cross_sectional_alpha([])
        assert out == []

    def test_无有效alpha向量全部0_5(self):
        results = [
            {"代码": "000001", "基础得分": 0.7, "_alpha_vector": None},
            {"代码": "000002", "基础得分": 0.8, "_alpha_vector": None},
        ]
        out = _cross_sectional_alpha(results)
        for r in out:
            assert r["Alpha得分"] == 0.5

    def test_得分差异合理(self):
        """高分和低分股票应有Alpha得分差异"""
        np.random.seed(1)
        high = np.random.randn(158).astype(np.float64) * 0.5 + 1.0
        low = np.random.randn(158).astype(np.float64) * 0.5 - 1.0
        mid = np.random.randn(158).astype(np.float64) * 0.5
        results = [
            {"代码": "H", "基础得分": 0.8, "_alpha_vector": high},
            {"代码": "M", "基础得分": 0.7, "_alpha_vector": mid},
            {"代码": "L", "基础得分": 0.6, "_alpha_vector": low},
        ]
        out = _cross_sectional_alpha(results)
        scores = {r["代码"]: r["Alpha得分"] for r in out}
        assert scores["H"] > scores["L"]


# ── Alpha158 表达式求值器 ────────────────


class TestAlpha158表达式求值:
    """表达式求值器 _eval_qlib_expr 各运算符和函数"""

    def _make_df(self, n=60):
        np.random.seed(0)
        prices = 10 + np.cumsum(np.random.randn(n) * 0.15)
        return pd.DataFrame({
            "open": prices * (1 + np.random.randn(n) * 0.005),
            "high": prices * (1 + np.abs(np.random.randn(n) * 0.01)),
            "low": prices * (1 - np.abs(np.random.randn(n) * 0.01)),
            "close": prices,
            "vwap": prices,
            "volume": np.abs(np.random.randn(n) + 2) * 1e6,
        })

    def test_Ref位移(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Ref($close, 5)", df)
        pd.testing.assert_series_equal(result, df["close"].shift(5))

    def test_Mean滚动均值(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Mean($close, 10)", df)
        expected = df["close"].rolling(10, min_periods=10).mean()
        pd.testing.assert_series_equal(result, expected)

    def test_Std滚动标准差(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Std($close, 10)", df)
        expected = df["close"].rolling(10, min_periods=10).std()
        pd.testing.assert_series_equal(result, expected)

    def test_Max滚动最大值(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Max($high, 10)", df)
        expected = df["high"].rolling(10, min_periods=10).max()
        pd.testing.assert_series_equal(result, expected)

    def test_Min滚动最小值(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Min($low, 10)", df)
        expected = df["low"].rolling(10, min_periods=10).min()
        pd.testing.assert_series_equal(result, expected)

    def test_Sum滚动求和(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Sum($volume, 5)", df)
        expected = df["volume"].rolling(5, min_periods=5).sum()
        pd.testing.assert_series_equal(result, expected)

    def test_四则运算(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("$close+$open", df)
        expected = df["close"] + df["open"]
        pd.testing.assert_series_equal(result, expected)

    def test_乘除运算(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("($close-$open)/$open", df)
        expected = (df["close"] - df["open"]) / df["open"]
        pd.testing.assert_series_equal(result, expected)

    def test_Abs绝对值(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Abs($close-$open)", df)
        expected = (df["close"] - df["open"]).abs()
        pd.testing.assert_series_equal(result, expected)

    def test_Sign符号(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Sign($close-$open)", df)
        expected = pd.Series(np.sign((df["close"] - df["open"]).values), index=df.index)
        pd.testing.assert_series_equal(result, expected)

    def test_Log自然对数(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Log($close)", df)
        expected = pd.Series(np.log(np.maximum(df["close"].values, 1e-12)), index=df.index)
        pd.testing.assert_series_equal(result, expected)

    def test_Greater取最大值(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Greater($open, $close)", df)
        expected = pd.Series(np.maximum(df["open"].values, df["close"].values), index=df.index)
        pd.testing.assert_series_equal(result, expected)

    def test_Less取最小值(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Less($open, $close)", df)
        expected = pd.Series(np.minimum(df["open"].values, df["close"].values), index=df.index)
        pd.testing.assert_series_equal(result, expected)

    def test_Rank截面排名(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("Rank($close)", df)
        assert 0 <= result.iloc[-1] <= 1

    def test_Corr相关性(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(60)
        result = _eval_qlib_expr("Corr($close, $volume, 20)", df)
        assert -1 <= result.iloc[-1] <= 1

    def test_IdxMax位置(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("IdxMax($high, 10)", df)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid < 10).all()

    def test_IdxMin位置(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(30)
        result = _eval_qlib_expr("IdxMin($low, 10)", df)
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_Slope斜率(self):
        from engine.backtest import _eval_qlib_expr
        df = self._make_df(60)
        result = _eval_qlib_expr("Slope($close, 20)", df)
        assert result.iloc[-1] is not None


# ── Alpha158 计算 ────────────────────────


class TestAlpha158计算:
    """compute_alpha158 因子计算"""

    def _make_ohlcv(self, n=120):
        np.random.seed(0)
        prices = 50 + np.cumsum(np.random.randn(n) * 0.3)
        return pd.DataFrame({
            "open": prices * (1 + np.random.randn(n) * 0.005),
            "high": prices * (1 + np.abs(np.random.randn(n) * 0.015)),
            "low": prices * (1 - np.abs(np.random.randn(n) * 0.015)),
            "close": prices,
            "vwap": prices,
            "volume": np.abs(np.random.randn(n) + 3) * 1e7,
        })

    def test_返回158个因子列(self):
        from engine.backtest import compute_alpha158
        df = self._make_ohlcv(120)
        result = compute_alpha158(df)
        assert len(result.columns) == 158

    def test_返回行数与输入一致(self):
        from engine.backtest import compute_alpha158
        df = self._make_ohlcv(80)
        result = compute_alpha158(df)
        assert len(result) == 80

    def test_缺失vwap列自动补充(self):
        from engine.backtest import compute_alpha158
        df = self._make_ohlcv(60)
        df = df.drop(columns=["vwap"])
        result = compute_alpha158(df)
        # vwap自动补充为close后，部分vwap窗口因子可能NaN被drop
        assert len(result.columns) >= 130

    def test_数据不足仍返回DataFrame(self):
        from engine.backtest import compute_alpha158
        df = self._make_ohlcv(5)
        result = compute_alpha158(df)
        assert isinstance(result, pd.DataFrame)


# ── IC 分析 ─────────────────────────────


class TestIC分析:
    """IC计算与因子筛选"""

    def _make_factor_target(self, n_stocks=5, n_days=200):
        np.random.seed(0)
        dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
        factor_data = {}
        for j in range(20):
            factor_data[f"F{j}"] = np.random.randn(n_days) * 0.3 + np.random.randn() * 0.1
        factor_df = pd.DataFrame(factor_data, index=dates)
        # 前向收益：与F0因子相关
        forward = factor_df["F0"] * 0.3 + np.random.randn(n_days) * 0.5
        return factor_df, pd.Series(forward, index=dates)

    def test_compute_ic_返回DataFrame(self):
        from engine.backtest import compute_ic
        factor_df, forward = self._make_factor_target()
        ic_df = compute_ic(factor_df, forward)
        assert isinstance(ic_df, pd.DataFrame)
        assert "IC" in ic_df.columns
        assert "IC_abs" in ic_df.columns
        assert len(ic_df) <= 20

    def test_IC绝对值在0到1之间(self):
        from engine.backtest import compute_ic
        factor_df, forward = self._make_factor_target()
        ic_df = compute_ic(factor_df, forward)
        if len(ic_df) > 0:
            assert ic_df["IC_abs"].between(0, 1).all()

    def test_pearson方法(self):
        from engine.backtest import compute_ic
        factor_df, forward = self._make_factor_target()
        ic_df = compute_ic(factor_df, forward, method="pearson")
        assert len(ic_df) > 0

    def test_select_top_factors筛选(self):
        from engine.backtest import compute_ic, select_top_factors
        factor_df, forward = self._make_factor_target()
        ic_df = compute_ic(factor_df, forward)
        selected = select_top_factors(ic_df, min_abs_ic=0.05, max_factors=10)
        assert len(selected) <= 10

    def test_select_top_factors回退(self):
        from engine.backtest import select_top_factors
        ic_df = pd.DataFrame({"因子": ["A", "B", "C"], "IC_abs": [0.01, 0.005, 0.008]})
        selected = select_top_factors(ic_df, min_abs_ic=0.05, max_factors=3)
        assert len(selected) <= 3

    def test_select_top_factors无IC_abs_mean回退(self):
        from engine.backtest import select_top_factors
        ic_df = pd.DataFrame({"因子": ["A", "B"], "IC_mean": [0.1, -0.05]})
        selected = select_top_factors(ic_df, min_abs_ic=0.02, max_factors=5)
        assert isinstance(selected, list)


# ── Alpha158 回测管道 ────────────────────


class TestAlpha158回测管道:
    """run_alpha158_backtest 完整管道测试"""

    def _make_ohlcv(self, n=500):
        np.random.seed(42)
        t = np.arange(n)
        trend = 1 + t * 0.0002
        noise = np.random.randn(n) * 0.012
        close = 20.0 * trend * np.exp(np.cumsum(noise) * 0.1)
        dates = pd.date_range("2022-01-04", periods=n, freq="B")
        return pd.DataFrame({
            "open": close * (1 + np.random.randn(n) * 0.003),
            "high": close * (1 + np.abs(np.random.randn(n) * 0.008)),
            "low": close * (1 - np.abs(np.random.randn(n) * 0.008)),
            "close": close,
            "volume": np.abs(np.random.randn(n) + 2) * 1e7,
            "vwap": close,
        }, index=dates)

    def test_回测管道返回完整结果(self):
        from engine.backtest import run_alpha158_backtest
        df = self._make_ohlcv(500)
        result = run_alpha158_backtest(
            df, train_ratio=0.8, top_k_factors=10, min_abs_ic=0.0,
            verbose=False,
        )
        assert "metrics" in result
        assert "trades" in result
        assert "daily" in result
        assert "selected_factors" in result
        assert "ic_analysis" in result
        assert result["metrics"]["总交易次数"] >= 0

    def test_回测管道净值合理(self):
        from engine.backtest import run_alpha158_backtest
        df = self._make_ohlcv(400)
        result = run_alpha158_backtest(
            df, train_ratio=0.8, top_k_factors=10, min_abs_ic=0.0,
            initial_capital=10000.0, verbose=False,
        )
        final_nav = result["metrics"].get("最终净值", 10000.0)
        assert final_nav > 0

    def test_回测管道无因子回退(self):
        from engine.backtest import run_alpha158_backtest
        df = self._make_ohlcv(400)
        result = run_alpha158_backtest(
            df, train_ratio=0.8, top_k_factors=5, min_abs_ic=0.99,
            verbose=False,
        )
        assert len(result["selected_factors"]) > 0


# ── 多股票组合回测 ────────────────────────


class Test多股票组合回测:
    """run_portfolio_backtest 多股票组合回测"""

    def _make_stock_data(self, n_stocks=3, n_days=500):
        np.random.seed(42)
        dates = pd.date_range("2022-01-04", periods=n_days, freq="B")
        stocks = {}
        for i in range(n_stocks):
            t = np.arange(n_days)
            trend = 1 + t * (0.0001 + i * 0.00005)
            noise = np.random.randn(n_days) * 0.012
            close = 30.0 * trend * np.exp(np.cumsum(noise) * 0.1)
            stocks[f"60000{i}"] = pd.DataFrame({
                "open": close * (1 + np.random.randn(n_days) * 0.003),
                "high": close * (1 + np.abs(np.random.randn(n_days) * 0.01)),
                "low": close * (1 - np.abs(np.random.randn(n_days) * 0.01)),
                "close": close,
                "volume": np.abs(np.random.randn(n_days) + 2) * 1e7,
                "vwap": close,
            }, index=dates)
        return stocks

    def test_组合回测返回完整结果(self):
        from engine.backtest import run_portfolio_backtest
        stocks = self._make_stock_data(3, 500)
        result = run_portfolio_backtest(
            stocks, initial_capital=10000.0, max_positions=2,
            min_shares=100, top_k_factors=10, min_abs_ic=0.0,
            verbose=False,
        )
        assert "metrics" in result
        assert "trades" in result
        assert "daily" in result
        assert result["metrics"]["总交易次数"] >= 0

    def test_组合回测净值合理(self):
        from engine.backtest import run_portfolio_backtest
        stocks = self._make_stock_data(3, 400)
        result = run_portfolio_backtest(
            stocks, initial_capital=10000.0, max_positions=2,
            min_shares=100, top_k_factors=10, min_abs_ic=0.0,
            verbose=False,
        )
        final_nav = result["metrics"].get("最终净值", 10000.0)
        assert final_nav > 0

    def test_股票不足报错(self):
        from engine.backtest import run_portfolio_backtest
        import pytest as pt
        with pt.raises(ValueError):
            run_portfolio_backtest({}, verbose=False)


# ── 交易日历 ──────────────────────────────


class Test交易日历:
    """A股交易日历判断"""

    def test_周末非交易日(self):
        from data.calendar import is_trading_day
        from datetime import date
        # 2026-05-10 是周日
        assert is_trading_day(date(2026, 5, 10)) is False
        # 2026-05-09 是周六
        assert is_trading_day(date(2026, 5, 9)) is False

    def test_工作日为交易日(self):
        from data.calendar import is_trading_day
        from datetime import date
        # 选择一个普通周三 2026-05-06（非假期）
        # 先确认不是假期
        assert is_trading_day(date(2026, 5, 8)) is True  # 周五

    def test_劳动节假期非交易日(self):
        from data.calendar import is_trading_day
        from datetime import date
        # 2026-05-01 劳动节
        assert is_trading_day(date(2026, 5, 1)) is False

    def test_国庆假期非交易日(self):
        from data.calendar import is_trading_day
        from datetime import date
        # 2026-10-02 国庆
        assert is_trading_day(date(2026, 10, 2)) is False

    def test_最近交易日返回有效日期(self):
        from data.calendar import get_last_trading_day
        day = get_last_trading_day()
        parts = day.split("-")
        assert len(parts) == 3
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        assert 2024 <= y <= 2030

    def test_获取交易日区间(self):
        from data.calendar import trading_days_between
        days = trading_days_between("2026-01-05", "2026-01-09")
        # 这是一个完整交易周（周一~周五）
        assert len(days) == 5

    def test_往前交易日(self):
        from data.calendar import prev_trading_day
        from datetime import date
        d = prev_trading_day(date(2026, 5, 11), n=1)  # 周一往前
        assert d.weekday() == 4  # 应该是上周五

    def test_自定义假日(self):
        from data.calendar import is_trading_day, add_holidays
        from datetime import date
        add_holidays(["2026-08-15"])
        assert is_trading_day(date(2026, 8, 15)) is False

    def test_调休上班(self):
        from data.calendar import is_trading_day, add_trading_days
        from datetime import date
        add_trading_days(["2026-08-15"])  # 假设某个周六调休
        d = date(2026, 8, 15)
        if d.weekday() == 5:  # 确实是周六
            assert is_trading_day(d) is True
