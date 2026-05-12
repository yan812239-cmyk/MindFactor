"""道格拉斯入场三问 —— 心理纪律过滤"""


def check_trend_clear(ma5: float, ma20: float) -> bool:
    """趋势明确：MA5 > MA20 表示短期趋势向上"""
    return ma5 > ma20


def check_risk_reward(potential_gain: float, potential_loss: float) -> bool:
    """风险回报比：潜在收益 / 潜在风险 >= 2"""
    if potential_loss == 0:
        return False
    return (potential_gain / potential_loss) >= 2.0


def entry_checklist(
    ma5: float,
    ma20: float,
    potential_gain: float,
    potential_loss: float,
    is_calm: bool,
) -> dict:
    """道格拉斯入场三问检查

    返回 {"通过": bool, "原因": list}
    """
    reasons = []

    if not check_trend_clear(ma5, ma20):
        reasons.append("趋势不明确：MA5未大于MA20")

    if not check_risk_reward(potential_gain, potential_loss):
        reasons.append("风险回报比不足2:1")

    if not is_calm:
        reasons.append("交易心态不冷静")

    return {
        "通过": len(reasons) == 0,
        "原因": reasons,
    }
