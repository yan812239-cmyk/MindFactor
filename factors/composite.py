"""IC加权多因子合成 —— 多个因子得分加权求和，归一化到 0-1"""

import config


def composite_score(
    factor_scores: dict, weights: dict | None = None
) -> float:
    """多因子加权合成得分

    factor_scores: {"因子名": 得分, ...}，得分范围 0-1
    weights: {"因子名": 权重, ...}，为空则等权
    """
    if not factor_scores:
        return 0.0

    if weights is None:
        # 默认等权
        total = sum(factor_scores.values())
        return round(total / len(factor_scores), 4)

    # 加权求和
    total = 0.0
    weight_sum = 0.0
    for name, score in factor_scores.items():
        w = weights.get(name, 0.0)
        total += score * w
        weight_sum += w

    if weight_sum == 0:
        return 0.0
    return round(total / weight_sum, 4)


def meets_threshold(score: float) -> bool:
    """判断合成得分是否达到最低阈值"""
    return score >= config.MIN_COMPOSITE_SCORE
