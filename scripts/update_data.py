"""一键数据更新

依次运行:
    1) pipeline.main   13指数 -> webapp/public/data/{overview,breadth,history}
                       (在线拉K线并写缓存 kline/klines.json)
    2) etf_fgi.main    90只ETF -> webapp/public/data/{etf_fgi,etf_history}
                       (复用刚写入的缓存,不再重复在线拉取)

用法(仓库根目录运行):
    python scripts/update_data.py              # 完整更新
    python scripts/update_data.py --check      # 附带 ETF vs 指数对照校验
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etf_fgi  # noqa: E402
import pipeline  # noqa: E402


def main(days: int = 15, check: bool = False) -> None:
    print("======== [1/2] 13指数 pipeline ========")
    pipeline.main(days)
    print("\n======== [2/2] 90只ETF etf_fgi ========")
    etf_fgi.main(check)
    print("\n全部完成: webapp/public/data/ 已刷新")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="一键更新:13指数 + 90只ETF")
    ap.add_argument("--days", type=int, default=15, help="overview 概览最近日数")
    ap.add_argument("--check", action="store_true", help="附带 ETF vs 指数对照校验")
    a = ap.parse_args()
    main(a.days, a.check)
