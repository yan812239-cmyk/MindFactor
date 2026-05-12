"""腾讯财经实时行情接口 —— 主力数据源，替换东方财富

API: https://qt.gtimg.cn/q={codes}
     codes 格式: sh600519,sz000001,...
     单次请求支持批量（约500只），返回 GBK 编码文本

字段映射（v4.0 实时行情，共88字段）：
    [1]  名称       [2]  代码       [3]  现价
    [4]  昨收       [5]  今开       [6]  成交量(股)
    [31] 涨跌额     [32] 涨跌幅(%)  [33] 最高
    [34] 最低       [37] 成交额(万元) [38] 换手率(%)
    [49] 量比
"""

import json
import os
import re
import requests
import pandas as pd
from typing import Optional

TENCENT_URL = "https://qt.gtimg.cn/q="

# 本地主板股票池
_CODES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_board_codes.json")


def _load_main_board_codes() -> list[str]:
    """加载沪深主板股票代码列表"""
    if os.path.exists(_CODES_FILE):
        with open(_CODES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _code_to_tencent(code: str) -> str:
    """6位代码 → 腾讯财经格式 (sh600000 / sz000001)"""
    c = str(code).zfill(6)
    return f"sh{c}" if c.startswith(("60", "68")) else f"sz{c}"


def _batch_codes(codes: list[str], batch_size: int = 400) -> list[str]:
    """将代码列表拆分为腾讯API可接受的批次（返回逗号分隔的字符串列表）"""
    tc_codes = [_code_to_tencent(c) for c in codes]
    batches = []
    for i in range(0, len(tc_codes), batch_size):
        batches.append(",".join(tc_codes[i : i + batch_size]))
    return batches


def _parse_response(text: str) -> list[dict]:
    """解析腾讯财经响应文本，返回股票数据字典列表"""
    results = []
    # 匹配 v_sh600519="..." 或 v_sz000001="..."
    pattern = re.compile(r'v_(\w+)="([^"]*)"')
    for match in pattern.finditer(text):
        fields = match.group(2).split("~")
        if len(fields) < 50:
            continue
        try:
            price = float(fields[3]) if fields[3] else 0
            last_close = float(fields[4]) if fields[4] else 0
            if price <= 0 or last_close <= 0:
                continue
            code = str(fields[2]).zfill(6)
            name = fields[1] if fields[1] else code
            results.append({
                "代码": code,
                "名称": name,
                "现价": price,
                "昨收": last_close,
                "今开": float(fields[5]) if fields[5] else 0.0,
                "成交量": float(fields[6]) if fields[6] else 0.0,
                "涨跌额": float(fields[31]) if fields[31] else 0.0,
                "涨跌幅": float(fields[32]) / 100.0 if fields[32] else 0.0,  # % → 小数
                "最高": float(fields[33]) if fields[33] else 0.0,
                "最低": float(fields[34]) if fields[34] else 0.0,
                "成交额": float(fields[37]) * 10000 if fields[37] else 0.0,  # 万元 → 元
                "换手率": float(fields[38]) if fields[38] else 0.0,
                "量比": float(fields[49]) if fields[49] else 0.0,
            })
        except (ValueError, IndexError):
            continue
    return results


def fetch_tencent_spot(codes: Optional[list[str]] = None) -> pd.DataFrame:
    """从腾讯财经获取沪深主板实时行情快照

    codes: 股票代码列表，默认使用 main_board_codes.json 中的499只主板股票

    返回 DataFrame，列名与 fetch_eastmoney_spot() 一致：
        代码, 名称, 现价, 涨跌幅, 涨跌额, 成交量, 成交额,
        换手率, 量比, 最高, 最低, 今开, 昨收
    """
    if codes is None:
        codes = _load_main_board_codes()
    if not codes:
        return pd.DataFrame()

    all_rows = []
    for batch_str in _batch_codes(codes):
        url = TENCENT_URL + batch_str
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            # 腾讯财经返回 GBK 编码
            resp.encoding = "gbk"
            rows = _parse_response(resp.text)
            all_rows.extend(rows)
        except Exception:
            continue

    if not all_rows:
        return pd.DataFrame()

    return pd.DataFrame(all_rows)


def is_tencent_available() -> bool:
    """检测腾讯财经接口是否可达"""
    try:
        resp = requests.get(TENCENT_URL + "sz000001", timeout=10)
        return resp.status_code == 200
    except Exception:
        return False
