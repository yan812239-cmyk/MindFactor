"""AI操作建议 —— 基于道格拉斯交易原则，调用大模型API生成简短操作建议"""

import json
import urllib.request
import urllib.error
import config


# ── 会话级缓存：同一股票+相同数据+相同模型不重复请求 ──
_cache: dict[str, str] = {}


def _cache_key(model_key: str, code: str, volume_ratio: float, rsi: float,
               change_pct: float, score: float) -> str:
    """生成缓存键"""
    return f"{model_key}:{code}:{volume_ratio:.2f}:{rsi:.1f}:{change_pct:.3f}:{score:.3f}"


def _build_prompt(name: str, code: str, volume_ratio: float, rsi: float,
                  change_pct: float, score: float) -> str:
    """构建道格拉斯交易原则分析提示词"""
    return (
        f"你是一位遵循马克·道格拉斯《交易心理分析》原则的A股交易顾问。"
        f"请根据以下数据给出100字以内的简短操作建议（不要买卖指令，只给观察建议）：\n"
        f"股票：{name}（{code}）\n"
        f"量比：{volume_ratio:.2f}  "
        f"RSI：{rsi:.1f}  "
        f"涨跌幅：{change_pct*100:.2f}%  "
        f"因子得分：{score:.2f}\n"
        f"请基于以下道格拉斯原则分析：\n"
        f"1. 趋势跟随：不预测，只观察当前信号\n"
        f"2. 风险意识：评估止损位和仓位合理性\n"
        f"3. 概率思维：接受不确定性，关注期望值\n"
        f"4. 纪律执行：信号出现时按计划行动\n"
        f"只输出建议文字，不要标题、编号或换行。"
    )


def get_model_choices() -> list[tuple[str, str]]:
    """返回模型下拉选项列表 [(key, display_name), ...]"""
    return [(k, v["name"]) for k, v in config.AI_MODELS.items()]


def get_ai_advice(code: str, name: str, volume_ratio: float, rsi: float,
                  change_pct: float, score: float,
                  model_key: str = "") -> str:
    """调用大模型API获取操作建议，返回建议文字或空字符串

    model_key: 模型标识，默认使用 config.AI_DEFAULT_MODEL
    """
    if not config.AI_ADVISOR_ENABLED:
        return ""

    model_key = model_key or config.AI_DEFAULT_MODEL
    model_cfg = config.AI_MODELS.get(model_key)
    if not model_cfg or not model_cfg.get("api_key"):
        return ""

    if score < config.AI_ADVISOR_MIN_SCORE:
        return ""

    # 检查缓存
    ck = _cache_key(model_key, code, volume_ratio, rsi, change_pct, score)
    if ck in _cache:
        return _cache[ck]

    # 构建请求
    prompt = _build_prompt(name, code, volume_ratio, rsi, change_pct, score)
    body = json.dumps({
        "model": model_cfg["model"],
        "messages": [
            {"role": "system", "content": "你是A股交易心理顾问，严格遵循道格拉斯交易纪律原则。回答必须简短，100字以内，只输出建议本身。"},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 150,
        "temperature": 0.6,
    }).encode("utf-8")

    url = f"{model_cfg['endpoint']}/chat/completions"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {model_cfg['api_key']}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            advice = data["choices"][0]["message"]["content"].strip()
            if len(advice) > 100:
                advice = advice[:100]
            _cache[ck] = advice
            return advice
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError,
            json.JSONDecodeError, OSError):
        return ""


def clear_cache():
    """清空建议缓存"""
    _cache.clear()


def cache_size() -> int:
    """返回当前缓存条目数"""
    return len(_cache)
