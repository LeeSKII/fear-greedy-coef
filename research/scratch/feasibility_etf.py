# -*- coding: utf-8 -*-
"""可行性校准 v2: ETF 池因果 buy&hold 年化分布(daily/ 目录, 167 只)"""
import os, glob, json
import numpy as np

files = sorted(glob.glob("../etf-coef/data/kline/daily/*.json"))
rows = []
for fp in files:
    code = os.path.splitext(os.path.basename(fp))[0]
    try:
        d = json.load(open(fp, encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(d, list) or len(d) < 500:
        continue
    dates = [r[0] for r in d]
    closes = np.array([float(r[2]) for r in d])
    if dates[-1] < "2025-06":   # 要求接近当前
        continue
    yrs = (len(closes)) / 244
    # 用全程(若起点早)
    ann = (closes[-1] / closes[0]) ** (1 / yrs) - 1
    eq = np.cumprod(1 + np.r_[0, closes[1:] / closes[:-1] - 1])
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    rows.append((code, len(closes), dates[0], dates[-1], ann * 100, dd * 100))

rows.sort(key=lambda r: -r[4])
print(f"满足条件(>=500根,末日>=2025-06)的 ETF: {len(rows)} 只")
print("\n年化 top20(因果 buy&hold, 无成本):")
for code, n, d0, d1, ann, dd in rows[:20]:
    print(f"  {code} n={n:<5} {d0}~{d1} 年化={ann:+7.1f}% 回撤={dd:6.0f}%")
anns = np.array([r[4] for r in rows])
print(f"\n分布: p50={np.percentile(anns,50):+.1f}%  p90={np.percentile(anns,90):+.1f}%  "
      f"max={anns.max():+.1f}%")
print(f"年化>=30%: {int((anns>=30).sum())} 只 / {len(anns)}")
print(f"年化>=20%: {int((anns>=20).sum())} 只 / {len(anns)}")
# 短历史(2024后上市)的单独看
short = [r for r in rows if r[2] >= "2024-01"]
if short:
    sa = np.array([r[4] for r in short])
    print(f"\n2024年后上市的 {len(short)} 只: max={sa.max():+.1f}% >=30%的 {int((sa>=30).sum())} 只")
    for code, n, d0, d1, ann, dd in sorted(short, key=lambda r:-r[4])[:8]:
        print(f"  {code} {d0}~{d1} 年化={ann:+7.1f}%")