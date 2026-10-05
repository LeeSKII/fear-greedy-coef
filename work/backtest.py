# -*- coding: utf-8 -*-
"""用等权FGI全历史回测:分区前瞻收益 + 左侧规则策略 vs 买入持有"""
import json, numpy as np, pandas as pd
import warnings; warnings.filterwarnings("ignore")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fg_model import fetch_klines, factor_scores, FACTORS, INDICES, compute_fgi, add_signals

frames = fetch_klines(use_cache=True)
L = compute_fgi(frames, "equal")
L = L.dropna(subset=["FGI"]).copy()

# ---------- 1) 分区 -> 前瞻收益 ----------
fwd = {}
for h in [5, 10, 20, 60]:
    fwd[h] = {}
    for code, df in frames.items():
        fwd[h][code] = df.close.shift(-h)/df.close - 1
rows = []
for r in L.itertuples():
    z = ("极度恐惧" if r.FGI <= -60 else "恐惧" if r.FGI <= -20 else
         "中性" if r.FGI < 20 else "贪婪" if r.FGI < 60 else "极度贪婪")
    row = {"zone": z, "FGI": r.FGI}
    for h in [5,10,20,60]:
        row[f"f{h}"] = fwd[h][r.code].get(r.date, np.nan)
    rows.append(row)
Z = pd.DataFrame(rows).dropna()
print("=== 分区 -> 前瞻收益(13指数池化,2025-03以来,n=%d) ===" % len(Z))
g = Z.groupby("zone")
summ = g.agg(n=("FGI","size"),
             mean5=("f5","mean"), win5=("f5", lambda x: (x>0).mean()),
             mean20=("f20","mean"), win20=("f20", lambda x: (x>0).mean()),
             mean60=("f60","mean"), win60=("f60", lambda x: (x>0).mean())).round(4)
summ = summ.reindex(["极度恐惧","恐惧","中性","贪婪","极度贪婪"])
print(summ.to_string())

# ---------- 2) 左侧规则策略回测 ----------
# 规则A(纯左侧): FGI<=-60 全仓买入,FGI>=0 清仓(否则持有/空仓)
# 规则B(左侧+动能确认,即重建信号B): 空仓时 FGI<=-60 且日环比>0 买入; FGI>=0 卖出
# 对照: 买入持有
def run_strategy(code, entry_fn, exit_fn, cost=0.0006):
    g = L[L.code == code].sort_values("date").reset_index(drop=True)
    px = frames[code].close.reindex(g.date).values
    fgi, cmp_ = g.FGI.values, g["compare"].values
    pos, rets = 0, []
    for i in range(1, len(g)):
        if pos == 0 and entry_fn(fgi[i], cmp_[i]):
            pos = 1; rets.append(px[i+1]/px[i]-1-cost if i+1 < len(g) else 0)
        elif pos == 1 and exit_fn(fgi[i]):
            pos = 0; rets.append(px[i+1]/px[i]-1-cost if i+1 < len(g) else 0)
        else:
            rets.append(px[i+1]/px[i]-1-cost if (pos==1 and i+1 < len(g)) else 0.0)
    r = pd.Series(rets).fillna(0)
    eq = (1+r).cumprod()
    bh = px[-1]/px[0]
    dd = (eq/eq.cummax()-1).min()
    return eq.iloc[-1], bh, dd, r.std()*np.sqrt(250)

print("\n=== 策略回测(2025-03 ~ 2026-09-30,单边成本万6) ===")
print(f"{'指数':8s} {'A纯左侧':>9s} {'B+动能确认':>9s} {'买入持有':>9s}   (A回撤, B回撤)")
tot = {"A":[], "BH":[]}
for code in list(INDICES):
    g = L[L.code == code]
    if len(g) < 100: continue
    eA = (lambda f,c: f <= -60);        xA = (lambda f: f >= 0)
    eB = (lambda f,c: f <= -60 and c is not None and c == c and c > 0)
    rA = run_strategy(code, eA, xA)
    rB = run_strategy(code, eB, xA)
    tot["A"].append(rA[0]); tot["BH"].append(rB[2])
    print(f"{INDICES[code][1]:8s} {rA[0]:9.3f} {rB[0]:9.3f} {rA[1]:9.3f}   ({rA[2]:.1%}, {rB[2]:.1%})")
print(f"{'等权组合':8s} {np.mean(tot['A']):9.3f} {'':9s} {np.mean(tot['BH']):9.3f}")

# ---------- 3) 当前状态 ----------
print("\n=== 当前状态(最后交易日) ===")
last = L.groupby("code").tail(1)
print(last[["name","FGI","compare","deviation"]].round(1).sort_values("FGI").to_string(index=False))
sent = pd.read_csv("data/market_sentiment_series.csv", encoding="utf-8-sig").tail(8)
print("\n近8日全市场贪恐家数:")
print(sent.to_string(index=False))
print("\n年内极值参考: etf_fear_max=%d (历史日=%s), stock_fear_max=%d" % (
    pd.read_csv("data/market_sentiment_series.csv", encoding="utf-8-sig").etf_fear_count.max(),
    pd.read_csv("data/market_sentiment_series.csv", encoding="utf-8-sig").loc[
        pd.read_csv("data/market_sentiment_series.csv", encoding="utf-8-sig").etf_fear_count.idxmax(), "date"],
    pd.read_csv("data/market_sentiment_series.csv", encoding="utf-8-sig").stock_fear_count.max()))
