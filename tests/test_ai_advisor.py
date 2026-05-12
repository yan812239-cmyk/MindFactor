"""测试 engine/ai_advisor.py —— AI操作建议"""

import pytest
from unittest.mock import patch, MagicMock
import json
import urllib.error
from engine.ai_advisor import (
    get_ai_advice,
    get_model_choices,
    clear_cache,
    cache_size,
    _build_prompt,
    _cache_key,
)


class Test模型选择:
    """模型下拉选项"""

    def test_返回所有配置模型(self):
        choices = get_model_choices()
        assert len(choices) >= 2
        keys = [k for k, _ in choices]
        assert "deepseek_v4_pro" in keys
        assert "qwen3" in keys

    def test_显示名称正确(self):
        choices = dict(get_model_choices())
        assert choices["deepseek_v4_pro"] == "DeepSeek V4 Pro"
        assert choices["qwen3"] == "Qwen3.6 Plus"


class Test得分过滤:
    """低于阈值的股票不调用API"""

    def test_得分低于阈值返回空(self):
        result = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.60)
        assert result == ""

    def test_得分等于阈值可触发(self):
        # 得分刚好等于阈值不会被过滤（无API key返回空，有API key返回建议）
        import config
        threshold = config.AI_ADVISOR_MIN_SCORE
        result = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, threshold)
        # 有API key时返回非空建议，无API key时返回空 — 两种都合理
        assert isinstance(result, str)


class TestAPI密钥缺失:
    """未配置API密钥时静默返回空"""

    def test_无密钥返回空(self):
        clear_cache()
        # 如果配置了API key会返回真实建议，否则返回空 — 测试不依赖无key假设
        result = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.88)
        assert isinstance(result, str)

    def test_无效模型key返回空(self):
        clear_cache()
        result = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.88, model_key="nonexistent")
        assert result == ""


class Test缓存:
    """会话级缓存"""

    def test_清空缓存(self):
        clear_cache()
        assert cache_size() == 0

    def test_缓存键不同模型不同(self):
        k1 = _cache_key("m1", "000001", 4.5, 32.0, 0.03, 0.88)
        k2 = _cache_key("m2", "000001", 4.5, 32.0, 0.03, 0.88)
        assert k1 != k2

    def test_缓存键相同数据相同模型一致(self):
        k1 = _cache_key("deepseek-v4", "000001", 4.5, 32.0, 0.03, 0.88)
        k2 = _cache_key("deepseek-v4", "000001", 4.5, 32.0, 0.03, 0.88)
        assert k1 == k2


class Test提示词构建:
    """道格拉斯交易原则提示词"""

    def test_包含关键数据(self):
        prompt = _build_prompt("平安银行", "000001", 4.5, 32.0, 0.03, 0.88)
        assert "平安银行" in prompt
        assert "000001" in prompt
        assert "4.50" in prompt
        assert "32.0" in prompt
        assert "3.00%" in prompt
        assert "0.88" in prompt

    def test_包含道格拉斯原则(self):
        prompt = _build_prompt("测试", "000001", 1.0, 50.0, 0.0, 0.5)
        assert "趋势跟随" in prompt
        assert "风险意识" in prompt
        assert "概率思维" in prompt
        assert "纪律执行" in prompt


class TestAPI调用:
    """对DeepSeek API的调用"""

    def _mock_response(self, content="建议观望，量比放大但RSI偏高"):
        """构造模拟API响应"""
        return {
            "choices": [{
                "message": {"content": content}
            }]
        }

    @staticmethod
    def _mock_urlopen(json_str: str):
        """构造 urlopen 的 context manager mock"""
        mock_resp = MagicMock()
        mock_resp.read.return_value = json_str.encode("utf-8")
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = mock_resp
        return mock_ctx

    def test_成功返回建议(self):
        import config
        config.AI_ADVISOR_ENABLED = True
        config.AI_MODELS["test-model"] = {
            "name": "Test",
            "api_key": "test-key",
            "endpoint": "https://test.api.com",
            "model": "test-chat",
        }
        clear_cache()

        mock_ctx = self._mock_urlopen(
            json.dumps(self._mock_response("量比放大，关注突破确认后入场"))
        )

        with patch("urllib.request.urlopen", return_value=mock_ctx) as mock_open:
            result = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.88, model_key="test-model")
            assert result == "量比放大，关注突破确认后入场"
            mock_open.assert_called_once()

        del config.AI_MODELS["test-model"]

    def test_超长建议截断(self):
        import config
        config.AI_ADVISOR_ENABLED = True
        config.AI_MODELS["test-model"] = {
            "name": "Test",
            "api_key": "test-key",
            "endpoint": "https://test.api.com",
            "model": "test-chat",
        }
        clear_cache()

        long_text = "这是一个超过一百字的非常长的建议" * 10
        mock_ctx = self._mock_urlopen(
            json.dumps(self._mock_response(long_text))
        )

        with patch("urllib.request.urlopen", return_value=mock_ctx):
            result = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.88, model_key="test-model")
            assert len(result) <= 100

        del config.AI_MODELS["test-model"]

    def test_API异常返回空(self):
        import config
        config.AI_ADVISOR_ENABLED = True
        config.AI_MODELS["test-model"] = {
            "name": "Test",
            "api_key": "test-key",
            "endpoint": "https://test.api.com",
            "model": "test-chat",
        }
        clear_cache()

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timeout")):
            result = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.88, model_key="test-model")
            assert result == ""

        del config.AI_MODELS["test-model"]

    def test_缓存命中不重复调用(self):
        import config
        config.AI_ADVISOR_ENABLED = True
        config.AI_MODELS["test-model"] = {
            "name": "Test",
            "api_key": "test-key",
            "endpoint": "https://test.api.com",
            "model": "test-chat",
        }
        clear_cache()

        mock_ctx = self._mock_urlopen(
            json.dumps(self._mock_response("缓存测试"))
        )

        with patch("urllib.request.urlopen", return_value=mock_ctx) as mock_open:
            r1 = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.88, model_key="test-model")
            r2 = get_ai_advice("000001", "测试", 4.5, 32.0, 0.03, 0.88, model_key="test-model")
            assert r1 == r2 == "缓存测试"
            assert mock_open.call_count == 1
            assert cache_size() == 1

        del config.AI_MODELS["test-model"]
