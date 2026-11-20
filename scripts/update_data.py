"""一键数据更新

依次运行:
    0) etf-coef 日线母本   python ../etf-coef/pipeline/core/update_kline.py daily
                       (A股ETF + US10Y 腾讯qfq增量,写 ../etf-coef/data/kline/daily_full.json;
                        标的数随上游池变动,当前 97 只ETF + US10Y)
    1) pipeline.main   13指数 -> webapp/public/data/{overview,breadth,history}
                       (在线拉K线并写缓存 kline/klines.json)
    2) 日期对齐校验  指数末日期 vs ETF母本末日期(US10Y除外),滞后即中止
    3) etf_fgi.main    ETF -> webapp/public/data/{etf_fgi,etf_history}
                       (复用刚写入的缓存,不再重复在线拉取)

为什么第 0 步不可省(2026-11-05 踩坑):
    etf_fgi.py 只读母本,不在线拉取;母本不刷新则 ETF 滞后一天,
    页面当日列显示空值、信号状态机大面积落 C(空)。

用法(仓库根目录运行):
    python scripts/update_data.py              # 完整更新
    python scripts/update_data.py --check      # 附带 ETF vs 指数对照校验
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etf_fgi  # noqa: E402
import pipeline  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ETF_COEF = os.path.normpath(os.path.join(os.path.dirname(ROOT), "etf-coef"))
KLINE_CACHE = os.path.join(ROOT, "kline", "klines.json")
DAILY = etf_fgi.DAILY


def refresh_etf_master() -> None:
    """[0/3] 增量更新 etf-coef 日线母本(失败即中止,防止滞后数据继续往下走)

    注意: etf-coef 已重构,脚本挪到 pipeline/core/,相对 data/kline/daily_full.json
    必须 cd 到 etf-coef 根目录运行;只传 daily 模块(不拉 stocks/分钟频)。
    """
    script = os.path.join(ETF_COEF, "pipeline", "core", "update_kline.py")
    if not os.path.exists(script):
        sys.exit(f"未找到 ETF 日线母本更新脚本: {script}\n"
                 f"(etf-coef 项目需与 fear-greedy-coef 同级目录)")
    r = subprocess.run([sys.executable, script, "daily"], cwd=ETF_COEF)
    if r.returncode != 0:
        sys.exit(f"etf-coef 日线母本更新失败(exit {r.returncode}),已中止;"
                 "请检查网络/腾讯WAF后重跑")


def assert_fresh() -> None:
    """[2/3] 指数缓存与 ETF 母本末日期必须一致(US10Y 走 FRED,天然滞后,排除)"""
    try:
        with open(KLINE_CACHE, encoding="utf-8") as f:
            k = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"指数K线缓存不可读 {KLINE_CACHE}: {e}")
    idx_last = max(rows[-1][0] for rows in k.values() if rows)
    try:
        with open(DAILY, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"ETF 日线母本不可读 {DAILY}: {e}")
    etf_last = max(rows[-1][0] for code, rows in d.items()
                   if code != "US10Y" and rows)
    print(f"日期对齐: 指数 {idx_last} / ETF母本 {etf_last}")
    if etf_last < idx_last:
        sys.exit(f"ETF 日线母本({etf_last})滞后于指数({idx_last}),已中止;"
                 "重跑 etf-coef pipeline/core/update_kline.py daily 排查")


def main(days: int = 15, check: bool = False) -> None:
    print("======== [0/3] etf-coef 日线母本更新 ========")
    refresh_etf_master()
    print("\n======== [1/3] 13指数 pipeline ========")
    pipeline.main(days)
    print("\n======== [2/3] 日期对齐校验 ========")
    assert_fresh()
    print("\n======== [3/3] ETF etf_fgi ========")
    etf_fgi.main(check)
    print("\n全部完成: webapp/public/data/ 已刷新")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="一键更新:ETF母本 + 13指数 + 全部ETF")
    ap.add_argument("--days", type=int, default=15, help="overview 概览最近日数")
    ap.add_argument("--check", action="store_true", help="附带 ETF vs 指数对照校验")
    a = ap.parse_args()
    main(a.days, a.check)
