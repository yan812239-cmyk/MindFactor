"""交易日志 —— 交易记录与胜率统计"""


class TradeJournal:
    """交易日志"""

    def __init__(self):
        self.trades: list[dict] = []

    def add_trade(
        self,
        code: str,
        name: str,
        entry_price: float,
        exit_price: float,
        date: str,
    ):
        """添加一笔交易记录"""
        self.trades.append({
            "代码": code,
            "名称": name,
            "入场价": entry_price,
            "出场价": exit_price,
            "日期": date,
            "盈亏": exit_price - entry_price,
        })

    def get_stats(self) -> dict:
        """获取交易统计"""
        if not self.trades:
            return {"总交易次数": 0, "盈利次数": 0, "亏损次数": 0, "总盈亏": 0.0}

        wins = sum(1 for t in self.trades if t["盈亏"] > 0)
        losses = sum(1 for t in self.trades if t["盈亏"] < 0)
        total_pnl = sum(t["盈亏"] for t in self.trades)
        return {
            "总交易次数": len(self.trades),
            "盈利次数": wins,
            "亏损次数": losses,
            "总盈亏": round(total_pnl, 2),
        }


def calc_win_rate(trades: list[dict]) -> float:
    """计算胜率 = 盈利次数 / 总次数"""
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t["盈亏"] > 0)
    return round(wins / len(trades), 4)
