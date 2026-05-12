"""风险管理 —— 止损位计算、仓位管理"""


def calc_stop_loss(entry_price: float, ratio: float) -> float:
    """计算止损价 = 入场价 × (1 - 止损比例)"""
    return round(entry_price * (1 - ratio), 2)


def calc_position_size(
    capital: float,
    entry_price: float,
    stop_loss_price: float,
    max_position_ratio: float,
) -> int:
    """计算仓位（股数），不超过最大仓位限制

    capital: 总资金
    entry_price: 入场价
    stop_loss_price: 止损价
    max_position_ratio: 单票最大仓位比例
    """
    max_value = capital * max_position_ratio
    max_shares = int(max_value / entry_price)
    return max(0, max_shares)
