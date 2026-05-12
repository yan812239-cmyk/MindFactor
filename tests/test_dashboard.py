"""测试 dashboard/app.py —— 可视化看板数据处理"""

import json
import os
import pandas as pd
import pytest
from dashboard.app import (
    prepare_candidate_table,
    filter_candidates_by_change,
    compute_summary_stats,
    load_scan_result,
)


class TestJSON加载:
    """从 scan_result.json 读取数据"""

    def test_文件不存在返回None(self):
        result = load_scan_result("/nonexistent/path/scan_result.json")
        assert result is None

    def test_正常读取(self, tmp_path):
        filepath = str(tmp_path / "scan_result.json")
        data = {
            "扫描时间": "2026-05-07 15:00:00",
            "数据模式": "收盘数据",
            "候选数量": 2,
            "候选列表": [
                {"代码": "000001", "名称": "平安银行", "量比": 4.5, "RSI": 32.0},
                {"代码": "600036", "名称": "招商银行", "量比": 6.0, "RSI": 28.5},
            ],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        result = load_scan_result(filepath)
        assert result is not None
        assert result["候选数量"] == 2
        assert len(result["候选列表"]) == 2


class Test看板数据处理:
    """看板数据准备和筛选"""

    def _sample_candidates(self):
        return [
            {"代码": "000001", "名称": "平安银行", "涨跌幅": 0.03, "量比": 4.5, "RSI": 32.0, "合成得分": 0.88},
            {"代码": "000002", "名称": "万科A", "涨跌幅": -0.02, "量比": 1.2, "RSI": 45.0, "合成得分": 0.60},
            {"代码": "000003", "名称": "招商银行", "涨跌幅": 0.06, "量比": 6.0, "RSI": 28.5, "合成得分": 0.92},
        ]

    def test_准备表格数据(self):
        candidates = self._sample_candidates()
        df = prepare_candidate_table(candidates)
        assert len(df) == 3
        assert "代码" in df.columns
        assert "合成得分" in df.columns

    def test_涨幅过滤_只保留范围内(self):
        candidates = self._sample_candidates()
        filtered = filter_candidates_by_change(candidates, -0.03, 0.07)
        codes = [c["代码"] for c in filtered]
        assert "000001" in codes
        assert "000002" in codes  # -2% 在范围内
        assert "000003" in codes  # 6% 在范围内

    def test_涨幅过滤_剔除超范围(self):
        candidates = self._sample_candidates()
        # 限制涨幅 < 5%
        filtered = filter_candidates_by_change(candidates, -0.03, 0.05)
        codes = [c["代码"] for c in filtered]
        assert "000003" not in codes  # 6% > 5%
        assert "000001" in codes

    def test_汇总统计(self):
        candidates = self._sample_candidates()
        stats = compute_summary_stats(candidates)
        assert stats["候选数量"] == 3
        assert "平均量比" in stats
        assert "平均合成得分" in stats
        assert stats["平均合成得分"] > 0

    def test_空候选列表不报错(self):
        df = prepare_candidate_table([])
        assert len(df) == 0
        stats = compute_summary_stats([])
        assert stats["候选数量"] == 0
