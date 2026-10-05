# -*- coding: utf-8 -*-
"""振荡器委员会搜索:RSI家族×周期×平滑 + 辅因子的最优组合"""
import json, numpy as np, pandas as pd, itertools
from scipy.stats import norm
from scipy.optimize import minimize
import warnings; warnings.filterwarnings("ignore")

KL = json.load(open("kline/klines.json", encoding="utf-8"))
frames = {}
for code, rows in KL.items():
    df = pd.DataFrame(rows, columns=["date","open","close","high","low","volume"])[["date","open","close","high","low","volume"]]
    for c in ["open","close","high","low","volume"]:
        df[c] = pd.to_numeric(df[c])
    frames[code] = df.set_index("date")

mat = pd.read_csv("data/fear_greed_matrix.csv", encoding="utf-8-sig").set_index("index_code").drop(columns=["index_name"])
dates = list(mat.columns)
raw = pd.read_csv("data/fear_greed_raw.csv", encoding="utf-8-sig")
fgi_0922 = {code: g[g.date=="2026-09-23"].iloc[0]["fear_greed_index"] - g[g.date=="2026-09-23"].iloc[0]["compare"]
            for code, g in raw.groupby("index_code")}
target_dates = ["2026-09-22"] + dates

sent = pd.read_csv("data/market_sentiment_series.csv", encoding="utf-8-sig").set_index("date")
BR = {}
for d, r in sent.iterrows():
    BR[d] = np.array([(r.etf_greed_count-r.etf_fear_count)/(r.etf_greed_count+r.etf_fear_count)*100,
                      (r.stock_greed_count-r.stock_fear_count)/(r.stock_greed_count+r.stock_fear_count)*100])

def rsi(c, n, wilder):
    d = c.diff(); up, dn = d.clip(lower=0), -d.clip(upper=0)
    if wilder:
        au, ad = up.ewm(alpha=1/n, adjust=False).mean(), dn.ewm(alpha=1/n, adjust=False).mean()
    else:
        au, ad = up.rolling(n).mean(), dn.rolling(n).mean()
    return 100*au/(au+ad)

def build_scores(df):
    """返回 DataFrame:每列一个 [-100,100] 打分"""
    c, v, h, l = df.close, df.volume, df.high, df.low
    ret = c.pct_change()
    sd60 = ret.rolling(60, min_periods=30).std()
    S = pd.DataFrame(index=df.index)
    for n in [2,3,4,5,6,8,10,12,14,16,20,24]:
        S[f"rsi{n}w"] = 2*rsi(c,n,True)-100
        S[f"rsi{n}c"] = 2*rsi(c,n,False)-100
    for n in [7,14,28]:
        hh, ll = h.rolling(n).max(), l.rolling(n).min()
        S[f"willr{n}"] = (hh-c)/(hh-ll).replace(0,np.nan)*200-100     # Williams %R 映射到 [-100,100]
        S[f"stochK{n}"] = (c-ll)/(hh-ll).replace(0,np.nan)*200-100
    m20 = c.rolling(20).mean(); s20 = c.rolling(20).std(ddof=0)
    S["bollz"] = pd.Series(np.clip((c-m20)/(2*s20.replace(0,np.nan))*100, -100, 100), index=c.index)
    for n in [5,10,20,60]:
        z = c.pct_change(n)/(sd60*np.sqrt(n))
        S[f"shz{n}"] = pd.Series(np.clip(100*np.tanh(z), -100, 100), index=c.index)
    S["vr"] = pd.Series(np.clip((v/v.rolling(60, min_periods=30).mean()-1)*100, -100, 100), index=c.index)
    return S

SC = {code: build_scores(df) for code, df in frames.items()}
BR_cols = ["br_etf","br_stock"]
all_cols = list(next(iter(SC.values())).columns) + BR_cols

samples = [(code, d, fgi_0922[code] if d=="2026-09-22" else float(mat.loc[code, d]))
           for code in frames for d in target_dates if d in SC[code].index]
y = np.array([s[2] for s in samples])
codes_arr = np.array([s[0] for s in samples])
Xall = np.full((len(samples), len(all_cols)), np.nan)
for j, col in enumerate(all_cols):
    for i,(code,d,_) in enumerate(samples):
        if col in BR_cols:
            if d in BR: Xall[i,j] = BR[d][0 if col=="br_etf" else 1]
        elif d in SC[code].index:
            Xall[i,j] = SC[code][col].loc[d]

def fit_weights(X, y):
    def loss(w):
        r = X@w - y
        return np.mean(r**2)
    best = None
    n = X.shape[1]
    for seed in [np.ones(n)/n, np.full(n, 0.5), np.full(n, 2.0)]:
        res = minimize(loss, seed, method="Nelder-Mead", options={"maxiter":4000,"xatol":1e-5,"fatol":1e-10})
        w = np.clip(res.x, 0, None)
        if best is None or res.fun < best[1]: best = (w, res.fun)
    return best[0]

def loio(X, y, codes):
    errs = []
    for co in np.unique(codes):
        tr, te = codes!=co, codes==co
        w = fit_weights(X[tr], y[tr])
        errs.append(np.abs(X[te]@w - y[te]).mean())
    return float(np.mean(errs))

def report(cols, label):
    idx = [all_cols.index(c) for c in cols]
    m = ~np.isnan(Xall[:, idx]).any(axis=1)
    X, yj, cj = Xall[m][:, idx], y[m], codes_arr[m]
    w = fit_weights(X, yj)
    p = X@w
    mae, rmse, r2 = np.abs(p-yj).mean(), np.sqrt(((p-yj)**2).mean()), 1-((p-yj)**2).mean()/yj.var()
    print(f"{label:44s} MAE={mae:5.2f} R2={r2:.4f} LOIO={loio(X,yj,cj):5.2f}")
    return r2, mae

print("=== 单振荡器 ===")
res = []
for col in all_cols[:-2]:
    idx = [all_cols.index(col)]
    m = ~np.isnan(Xall[:, idx]).any(axis=1)
    X, yj = Xall[m][:, idx], y[m]
    if np.std(X) < 1e-9: continue
    w = fit_weights(X, yj)
    p = X@w
    r2 = 1-((p-yj)**2).mean()/yj.var()
    res.append((np.abs(p-yj).mean(), r2, col))
res.sort()
for mae, r2, col in res[:18]:
    print(f"  {col:10s} MAE={mae:5.2f} R2={r2:.4f}")

print("\n=== 委员会组合 ===")
c1 = ["rsi6w","rsi14w"]; report(c1, "rsi6w+rsi14w")
report(["rsi6w","rsi14c"], "rsi6w+rsi14c")
report(["rsi5w","rsi14w","willr14"], "rsi5w+rsi14w+willr14")
report(["rsi6w","rsi14w","stochK14"], "rsi6w+rsi14w+stochK14")
report(["rsi6w","rsi14w","shz20"], "rsi6w+rsi14w+shz20")
report(["rsi6w","rsi14w","bollz"], "rsi6w+rsi14w+bollz")
report(["rsi6w","rsi14w","shz20","bollz"], "rsi6w+rsi14w+shz20+bollz")
report(["rsi6w","rsi14w","shz20","bollz","vr"], "rsi6w+rsi14w+shz20+bollz+vr(量)")
report(["rsi6w","rsi14w","shz20","bollz","willr14","stochK14"], "6因子全振荡器")
report(["rsi6w","rsi14w","shz20","bollz","willr14","stochK14","vr"], "7因子+量能")
print("\n=== +宽度 ===")
report(["rsi6w","rsi14w","shz20","bollz","br_etf"], "4因子+ETF宽度")
report(["rsi6w","rsi14w","shz20","bollz","br_etf","br_stock"], "4因子+双宽度")

# 前向贪心(LOIO)
print("\n=== 前向贪心(LOIO) ===")
sel = []
for step in range(7):
    best = None
    for col in all_cols:
        if col in sel: continue
        trial = sel+[col]
        idx = [all_cols.index(c) for c in trial]
        m = ~np.isnan(Xall[:, idx]).any(axis=1)
        X, yj, cj = Xall[m][:, idx], y[m], codes_arr[m]
        cv = loio(X, yj, cj)
        if best is None or cv < best[0]: best = (cv, col)
    sel.append(best[1])
    r2, mae = report(sel, f"greedy{''.join(['+'+s for s in sel])}")
