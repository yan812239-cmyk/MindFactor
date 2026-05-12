"""测试 Qlib 回测模块 —— ICIR、数据转换、配置文件"""

import os
import json
import tempfile
import numpy as np
import pandas as pd
import pytest
from engine.backtest import compute_icir, compute_ic_summary
from data.qlib_converter import (
    code_to_fname, map_chinese_to_qlib, write_bin_file, read_bin_file,
    build_calendar,
)


class TestICIR:
    """ICIR 计算"""

    def test_icir_basic(self):
        ic = pd.Series([0.03, 0.04, 0.02, 0.05, 0.01])
        ir = compute_icir(ic)
        assert ir > 0
        assert np.isfinite(ir)

    def test_icir_single_value(self):
        ic = pd.Series([0.03])
        ir = compute_icir(ic)
        assert ir == 0.0

    def test_icir_all_nan(self):
        ic = pd.Series([np.nan, np.nan, np.nan])
        ir = compute_icir(ic)
        assert ir == 0.0

    def test_icir_std_zero(self):
        ic = pd.Series([0.05, 0.05, 0.05, 0.05])
        ir = compute_icir(ic)
        assert ir == 0.0

    def test_icir_negative_ic(self):
        ic = pd.Series([-0.03, -0.02, -0.04, -0.01, -0.05])
        ir = compute_icir(ic)
        assert ir < 0   # 负IC均值 → 负ICIR
        assert np.isfinite(ir)


class TestICSummary:
    """IC 横截面汇总"""

    def test_ic_summary_basic(self):
        n_dates, n_stocks, n_factors = 30, 50, 5
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
        instruments = [f"stock_{i}" for i in range(n_stocks)]
        idx = pd.MultiIndex.from_product([dates, instruments], names=["date", "instrument"])

        np.random.seed(42)
        factor_data = np.random.randn(len(idx), n_factors) * 0.1
        factor_df = pd.DataFrame(factor_data, index=idx,
                                 columns=[f"factor_{j}" for j in range(n_factors)])
        fwd = pd.Series(np.random.randn(len(idx)) * 0.01, index=idx, name="forward_return")

        summary = compute_ic_summary(factor_df, fwd)
        assert not summary.empty
        assert "IC_mean" in summary.columns
        assert "IC_std" in summary.columns
        assert "ICIR" in summary.columns
        assert "IC_abs_mean" in summary.columns
        assert all(np.isfinite(summary["ICIR"]))


class TestQlibConverter:
    """Qlib 数据格式转换"""

    def test_code_to_fname_sh(self):
        assert code_to_fname("600000") == "sh600000"

    def test_code_to_fname_sz(self):
        assert code_to_fname("000001") == "sz000001"

    def test_code_to_fname_sz_001(self):
        assert code_to_fname("001979") == "sz001979"

    def test_code_to_fname_padding(self):
        assert code_to_fname("1") == "sz000001"

    def test_map_chinese_columns(self):
        df = pd.DataFrame({
            "日期": ["2024-01-02"],
            "开盘": [10.0],
            "收盘": [10.5],
            "最高": [11.0],
            "最低": [9.8],
            "成交量": [1e6],
        })
        result = map_chinese_to_qlib(df)
        assert "open" in result.columns
        assert "close" in result.columns
        assert "high" in result.columns
        assert "low" in result.columns
        assert "volume" in result.columns
        assert "vwap" in result.columns  # 自动计算
        assert result["open"].iloc[0] == 10.0

    def test_vwap_computation(self):
        df = pd.DataFrame({
            "日期": ["2024-01-02"],
            "收盘": [10.5],
            "最高": [11.0],
            "最低": [9.8],
        })
        result = map_chinese_to_qlib(df)
        expected_vwap = (11.0 + 9.8 + 10.5) / 3.0
        assert abs(result["vwap"].iloc[0] - expected_vwap) < 0.01

    def test_build_calendar(self):
        dates1 = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"])
        dates2 = pd.to_datetime(["2024-01-02", "2024-01-04", "2024-01-05"])
        all_kline = {
            "000001": pd.DataFrame({"日期": dates1}),
            "000002": pd.DataFrame({"日期": dates2}),
        }
        cal = build_calendar(all_kline)
        assert len(cal) == 4  # 2024-01-02, 03, 04, 05
        assert cal[0] == "2024-01-02"
        assert cal[-1] == "2024-01-05"

    def test_write_and_read_bin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            feature_dir = os.path.join(tmpdir, "features")
            values = np.array([1.0, 2.0, np.nan, 4.0], dtype=np.float32)
            write_bin_file(feature_dir, "sh600000", "close", values, 0)

            fpath = os.path.join(feature_dir, "sh600000", "close.day.bin")
            assert os.path.exists(fpath)

            # 读取验证
            read_vals, start = read_bin_file(fpath)
            assert start == 0
            assert len(read_vals) == 4
            assert read_vals[0] == 1.0
            assert read_vals[1] == 2.0
            assert np.isnan(read_vals[2])
            assert read_vals[3] == 4.0

    def test_bin_file_start_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            feature_dir = os.path.join(tmpdir, "features")
            values = np.array([3.0, 5.0], dtype=np.float32)
            write_bin_file(feature_dir, "sz000001", "open", values, 100)

            from data.qlib_converter import read_bin_file
            read_vals, start = read_bin_file(
                os.path.join(feature_dir, "sz000001", "open.day.bin"))
            assert start == 100
            assert len(read_vals) == 2
            assert read_vals[0] == 3.0


class TestBacktestResultSchema:
    """backtest_result.json 格式验证"""

    def test_minimal_schema(self):
        result = {
            "strategy": "Test",
            "generated_time": "2024-01-01 00:00:00",
            "config": {},
            "ic_analysis": [],
            "selected_factors": ["f1"],
            "feature_importance": [],
            "metrics": {
                "总交易日": 100,
                "总交易次数": 10,
                "最终净值": 105000.0,
                "总收益率": 0.05,
                "年化收益率": 0.12,
                "最大回撤": 0.08,
                "夏普比率": 1.5,
                "胜率": 0.6,
                "日胜率": 0.52,
                "日均换手": 0.15,
            },
            "equity_curve": [{"date": "2024-01-02", "nav": 100000}],
            "daily_returns": [{"date": "2024-01-03", "return": 0.005}],
            "trades": [],
        }
        # 验证可序列化
        dumped = json.dumps(result, ensure_ascii=False)
        loaded = json.loads(dumped)
        assert loaded["strategy"] == "Test"
        assert loaded["metrics"]["年化收益率"] == 0.12


class TestConfig:
    """回测配置参数"""

    def test_backtest_config_exists(self):
        import config
        assert hasattr(config, "BACKTEST_START_DATE")
        assert hasattr(config, "BACKTEST_TOP_K_STOCKS")
        assert hasattr(config, "BACKTEST_TRAIN_RATIO")
        assert hasattr(config, "QLIB_DATA_DIR")

    def test_backtest_config_ranges(self):
        import config
        assert 0 < config.BACKTEST_TRAIN_RATIO < 1
        assert config.BACKTEST_TOP_K_STOCKS > 0
        assert config.BACKTEST_INITIAL_CAPITAL > 0
        assert config.BACKTEST_COMMISSION >= 0
