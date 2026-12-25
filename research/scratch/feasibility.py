# -*- coding: utf-8 -*-
"""可行性校准: 13指数 + ETF 池的因果 buy&hold 年化分布(2016~今)"""
import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.getcwd()
# 13 指数
df = pd.read_csv("output/fgi_long.csv")
df["date"] = df["date"].astype(str)
print("=== 13 指数因果 buy&hold(2016-01~今, 含成本0) ===")
rows = []
for code, g in df.groupby("code"):
    g = g.sort_values("date")
    c = g["close"].values.astype(float)
    if len(c) < 300:
        continue
    yrs = len(c) / 244
    ann = (c[-1] / c[0]) ** (1 / yrs) - 1
    eq = np.cumprod(1 + np.r_[0, c[1:] / c[:-1] - 1])
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    rows.append((g["name"].iloc[0], code, len(c), ann * 100, dd * 100))
for name, code, n, ann, dd in sorted(rows, key=lambda r: -r[3]):
    print(f"  {name:<8} {code} n={n:<5} 年化={ann:+6.1f}% 回撤={dd:6.0f}%")

# ETF 池
etf_coef = os.path.normpath("../etf-coef")
daily = os.path.join(etf_coef, "data", "kline", "daily_full.json")
names_fp = os.path.join(etf_coef, "webapp", "public", "data", "etfs.json")
print("\n=== ETF 池因果 buy&hold(仅 >=500 根, 2016~今) ===")
if os.path.exists(daily):
    d = json.load(open(daily, encoding="utf-8"))
    names = json.load(open(names_fp, encoding="utf-8")) if os.path.exists(names_fp) else {}
    nm = {k: (v.get("name") if isinstance(v, dict) else v) for k, v in names.items()} if isinstance(names, dict) else {}
    etf_rows = []
    for code, rows_k in d.items():
        if not isinstance(rows_k, list) or len(rows_k) < 500:
            continue
        dates = [r[0] for r in rows_k]
        closes = np.array([float(r[2]) for r in rows_k])
        yrs = len(closes) / 244
        if dates[-1] < "2016-06" or dates[0] > "2024-12":
            continue
        ann = (closes[-1] / closes[0]) ** (1 / yrs) - 1
        etf_rows.append((nm.get(code, code), code, len(closes), dates[0], dates[-1], ann * 100))
    etf_rows.sort(key=lambda r: -r[5])
    print(f"  共 {len(etf_rows)} 只满足条件; 年化 top15:")
    for name, code, n, d0, d1, ann in etf_rows[:15]:
        print(f"  {code} {name:<10} n={n:<5} {d0}~{d1} 年化={ann:+6.1f}%")
    anns = np.array([r[5] for r in etf_rows])
    print(f"  分布: p50={np.percentile(anns,50):+.1f}% p90={np.percentile(anns,90):+.1f}% "
          f"max={anns.max():+.1f}%  >=30%的有 {int((anns>=30).sum())} 只 / {len(anns)}")
else:
    print("  daily_full.json 不存在")