# -*- coding: utf-8 -*-
"""
每周调优流水线(调优方案总入口)
========================
串联: 1) 站点官方面板增量采集 -> 2) K线在线刷新 + 基线评估报告
产物: output/tuning/baseline_<date>.md + 控制台摘要

建议每周一至周五任一时刻运行一次(官方接口只回看5个交易日,漏跑可用
compare 反推部分补录,但连续漏跑超过一周将产生不可逆缺口)。

用法(仓库根目录运行):
    python3 scripts/analyze/run_tuning.py            # 完整流水线
    python3 scripts/analyze/run_tuning.py --no-eval  # 只采集不评估
"""
from __future__ import annotations
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable or "python3"


def run(step: str, cmd: list[str]) -> bool:
    print(f"\n===== {step} =====")
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"[error] {step} 失败(exit={r.returncode}),中止流水线。")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-eval", action="store_true", help="只采集,不评估")
    args = ap.parse_args()

    ok = run("1/2 采集站点官方面板", [PY, os.path.join("scripts", "analyze", "collect_site.py")])
    if not ok:
        sys.exit(1)
    if args.no_eval:
        return
    ok = run("2/2 刷新K线并评估基线", [PY, os.path.join("scripts", "analyze", "evaluate.py"), "--refresh"])
    if ok:
        print("\n流水线完成。报告见 output/tuning/。")


if __name__ == "__main__":
    main()