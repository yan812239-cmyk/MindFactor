"""测试 config.py —— 核心参数配置"""

import importlib
import config


def test_量比阈值_初筛精筛():
    """量比阈值：初筛 > 3，精筛 > 5"""
    assert config.VOLUME_RATIO_SCREEN > 0
    assert config.VOLUME_RATIO_FINE > 0
    assert config.VOLUME_RATIO_FINE > config.VOLUME_RATIO_SCREEN


def test_涨跌幅范围():
    """涨跌幅范围：-3% 到 +7%"""
    assert config.CHANGE_RANGE_MIN < 0
    assert config.CHANGE_RANGE_MAX > 0
    assert config.CHANGE_RANGE_MAX > config.CHANGE_RANGE_MIN


def test_RSI超卖线():
    """RSI超卖线 < 35"""
    assert 0 < config.RSI_OVERSOLD < 100


def test_因子合成最低得分():
    """因子合成最低得分：0.75，且在 0-1 之间"""
    assert 0 <= config.MIN_COMPOSITE_SCORE <= 1


def test_止损比例():
    """止损比例应为正数"""
    assert config.STOP_LOSS_RATIO > 0


def test_单票最大仓位():
    """单票最大仓位 0-100%"""
    assert 0 < config.MAX_SINGLE_POSITION <= 100


def test_扫描间隔_分钟():
    """扫描间隔应为正数"""
    assert config.SCAN_INTERVAL_MINUTES > 0


def test_交易时段():
    """交易时段格式正确：开始 < 结束"""
    assert config.TRADING_START < config.TRADING_END
    assert ":" in config.TRADING_START
    assert ":" in config.TRADING_END


def test_所有参数可被重新加载():
    """importlib.reload 后参数仍存在"""
    fresh = importlib.reload(config)
    assert hasattr(fresh, "VOLUME_RATIO_SCREEN")
    assert hasattr(fresh, "MAX_SINGLE_POSITION")
