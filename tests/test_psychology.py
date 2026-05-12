"""测试 psychology/ —— 道格拉斯心理执行层"""

import pytest
from psychology.checklist import (
    check_trend_clear,
    check_risk_reward,
    entry_checklist,
)
from psychology.risk import calc_stop_loss, calc_position_size
from psychology.journal import TradeJournal, calc_win_rate


# ── checklist ──────────────────────────


class Test入场三问:
    """道格拉斯入场三问"""

    def test_趋势明确条件(self):
        """MA5 > MA20 判断为趋势向上"""
        assert check_trend_clear(ma5=10.5, ma20=10.0) is True
        assert check_trend_clear(ma5=9.5, ma20=10.0) is False

    def test_风险回报比合适(self):
        """潜在收益 / 潜在风险 >= 2 才入场"""
        assert check_risk_reward(potential_gain=0.06, potential_loss=0.03) is True
        assert check_risk_reward(potential_gain=0.03, potential_loss=0.03) is False

    def test_入场检查全部通过(self):
        result = entry_checklist(
            ma5=10.5, ma20=10.0,
            potential_gain=0.06, potential_loss=0.02,
            is_calm=True,
        )
        assert result["通过"] is True

    def test_入场检查趋势不通过(self):
        result = entry_checklist(
            ma5=9.5, ma20=10.0,
            potential_gain=0.06, potential_loss=0.02,
            is_calm=True,
        )
        assert result["通过"] is False
        assert "趋势" in result["原因"][0]

    def test_入场检查心态不冷静(self):
        result = entry_checklist(
            ma5=10.5, ma20=10.0,
            potential_gain=0.06, potential_loss=0.02,
            is_calm=False,
        )
        assert result["通过"] is False


# ── risk ───────────────────────────────


class Test风险管理:
    """止损位计算、仓位管理"""

    def test_止损价计算(self):
        stop_loss = calc_stop_loss(entry_price=10.00, ratio=0.03)
        assert abs(stop_loss - 9.70) < 0.01

    def test_止损价与入场价不同(self):
        stop_loss = calc_stop_loss(entry_price=20.00, ratio=0.03)
        assert stop_loss < 20.00
        assert abs(stop_loss - 19.40) < 0.01

    def test_仓位计算_不超过最大仓位(self):
        position = calc_position_size(
            capital=100000,
            entry_price=10.00,
            stop_loss_price=9.70,
            max_position_ratio=0.50,
        )
        # 100000 * 0.5 / 10 = 5000 股
        assert 0 < position <= 5000

    def test_仓位计算_小额资金(self):
        position = calc_position_size(
            capital=10000,
            entry_price=20.00,
            stop_loss_price=19.40,
            max_position_ratio=0.50,
        )
        assert position > 0


# ── journal ────────────────────────────


class Test交易日志:
    """交易日志记录和胜率统计"""

    def test_添加交易记录(self):
        journal = TradeJournal()
        journal.add_trade("000001", "平安银行", 10.00, 11.00, "2026-05-07")
        assert len(journal.trades) == 1

    def test_胜率计算_全胜(self):
        journal = TradeJournal()
        journal.add_trade("000001", "A", 10, 11, "2026-05-01")
        journal.add_trade("000002", "B", 20, 22, "2026-05-02")
        rate = calc_win_rate(journal.trades)
        assert rate == 1.0

    def test_胜率计算_一半胜(self):
        journal = TradeJournal()
        journal.add_trade("000001", "A", 10, 11, "2026-05-01")  # 盈
        journal.add_trade("000002", "B", 20, 18, "2026-05-02")  # 亏
        rate = calc_win_rate(journal.trades)
        assert abs(rate - 0.5) < 0.01

    def test_胜率计算_空日志(self):
        rate = calc_win_rate([])
        assert rate == 0.0

    def test_盈亏统计(self):
        journal = TradeJournal()
        journal.add_trade("000001", "A", 10, 11, "2026-05-01")
        journal.add_trade("000002", "B", 20, 18, "2026-05-02")
        stats = journal.get_stats()
        assert stats["总交易次数"] == 2
        assert stats["盈利次数"] == 1
        assert stats["亏损次数"] == 1
        assert "总盈亏" in stats
