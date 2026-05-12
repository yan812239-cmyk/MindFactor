"""信号推送 —— 桌面通知和信号格式化"""

import config


def format_alert_message(
    code: str,
    name: str,
    composite_score: float,
    volume_ratio: float,
    price: float,
) -> str:
    """格式化交易提醒消息"""
    return (
        f"🔔 MindFactor信号\n"
        f"股票: {code} {name}\n"
        f"现价: {price:.2f}\n"
        f"量比: {volume_ratio:.2f}\n"
        f"合成得分: {composite_score:.2f}\n"
        f"阈值: {config.MIN_COMPOSITE_SCORE}"
    )


def filter_high_confidence(
    alerts: list[dict], min_score: float | None = None
) -> list[dict]:
    """高置信度过滤：只保留得分 >= 阈值的信号"""
    if min_score is None:
        min_score = config.MIN_COMPOSITE_SCORE
    return [a for a in alerts if a.get("合成得分", 0) >= min_score]
