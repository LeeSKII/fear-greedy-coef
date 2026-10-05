# -*- coding: utf-8 -*-
"""NNLS凸求解的委员会搜索 + 详细验证"""
import json, numpy as np, pandas as pd
from scipy.optimize import nnls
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
    c, v, h, l = df.close, df.volume, df.high, df.low
    ret = c.pct_change()
    sd60 = ret.rolling(60, min_periods=30).std()
    sd120 = ret.rolling(120, min_periods=60).std()
    S = pd.DataFrame(index=df.index)
    for n in [2,4,6,10,14,20]:
        S[f"rsi{n}w"] = 2*rsi(c,n,True)-100
        S[f"rsi{n}c"] = 2*rsi(c,n,False)-100
    for n in [14,28]:
        hh, ll = h.rolling(n).max(), l.rolling(n).min()
        S[f"willr{n}"] = (hh-c)/(hh-ll).replace(0,np.nan)*200-100
        S[f"stochK{n}"] = (c-ll)/(hh-ll).replace(0,np.nan)*200-100
    m20 = c.rolling(20).mean(); s20 = c.rolling(20).std(ddof=0)
    S["bollz"] = pd.Series(np.clip((c-m20)/(2*s20.replace(0,np.nan))*100, -100, 100), index=c.index)
    # 波动率标准化动量(t统计量风格)
    for n, sd in [(5,sd60),(10,sd60),(20,sd60),(20,sd120),(60,sd120)]:
        z = c.pct_change(n)/(sd*np.sqrt(n))
        S[f"shz{n}{'b' if sd is sd120 else 'a'}"] = pd.Series(np.clip(100*np.tanh(z), -100, 100), index=c.index)
    S["vr"] = pd.Series(np.clip((v/v.rolling(60, min_periods=30).mean()-1)*100, -100, 100), index=c.index)
    lo, hi = c.rolling(250, min_periods=120).min(), c.rolling(250, min_periods=120).max()
    S["pos250"] = (c-lo)/(hi-lo)*200-100
    return S

SC = {code: build_scores(df) for code, df in frames.items()}
BR_cols = ["br_etf","br_stock"]
all_cols = list(next(iter(SC.values())).columns) + BR_cols
samples = [(code, d, fgi_0922[code] if d=="2026-09-22" else float(mat.loc[code, d]))
           for code in frames for d in target_dates if d in SC[code].index]
y = np.array([s[2] for s in samples])
codes_arr = np.array([s[0] for s in samples]); dates_arr = np.array([s[1] for s in samples])
Xall = np.full((len(samples), len(all_cols)), np.nan)
for j, col in enumerate(all_cols):
    for i,(code,d,_) in enumerate(samples):
        if col in BR_cols:
            if d in BR: Xall[i,j] = BR[d][0 if col=="br_etf" else 1]
        elif d in SC[code].index:
            Xall[i,j] = SC[code][col].loc[d]

def fit(X, y):
    """带常数项的NNLS"""
    A = np.hstack([X, np.ones((len(X),1))])
    w, _ = nnls(A, y)
    return w[:-1], w[-1]

def metrics(cols, X, y, detail=False):
    idx = [all_cols.index(c) for c in cols]
    m = ~np.isnan(Xall[:, idx]).any(axis=1)
    Xs, ys, cs, ds = Xall[m][:, idx], y[m], codes_arr[m], dates_arr[m]
    w, b = fit(Xs, ys)
    p = np.clip(Xs@w + b, -100, 100)
    mae, rmse = np.abs(p-ys).mean(), np.sqrt(((p-ys)**2).mean())
    r2 = 1-((p-ys)**2).mean()/ys.var()
    # LOIO
    errs = []
    for co in np.unique(cs):
        tr, te = cs!=co, cs==co
        wt, bt = fit(Xs[tr], ys[tr])
        errs += list(np.abs(np.clip(Xs[te]@wt+bt,-100,100) - ys[te]))
    loio_mae = np.mean(errs)
    print(f"{'+'.join(cols)[:56]:58s} MAE={mae:5.2f} RMSE={rmse:5.2f} R2={r2:.4f} LOIO={loio_mae:5.2f}")
    if detail:
        print("   w =", dict(zip(cols, np.round(w,3))), " b =", round(b,2))
        dfres = pd.DataFrame({"code":cs,"date":ds,"err":p-ys})
        piv = dfres.pivot_table(index="code", columns="date", values="err").round(0)
        print(piv.to_string())
    return mae, r2, loio_mae

print("=== 单因子(NNLS) ===")
res = []
for col in all_cols[:-2]:
    idx = [all_cols.index(col)]
    m = ~np.isnan(Xall[:, idx]).any(axis=1)
    Xs, ys = Xall[m][:, idx], y[m]
    if np.std(Xs) < 1e-9: continue
    w, b = fit(Xs, ys)
    p = Xs@w+b
    res.append((np.abs(p-ys).mean(), 1-((p-ys)**2).mean()/ys.var(), col))
res.sort()
for mae, r2, col in res[:15]: print(f"  {col:10s} MAE={mae:5.2f} R2={r2:.4f}")

print("\n=== 委员会(NNLS) ===")
for cols in [
    ["shz20a"], ["rsi6w","rsi14w"],
    ["rsi6w","rsi14w","shz20a"],
    ["rsi6w","rsi14c","shz20a"],
    ["rsi6w","rsi14w","shz20a","bollz"],
    ["rsi6w","rsi14w","shz20a","willr14"],
    ["rsi6w","rsi14w","shz20a","stochK14"],
    ["rsi6w","rsi14w","shz20a","vr"],
    ["rsi6w","rsi14w","shz20a","pos250"],
    ["rsi6w","rsi14w","shz20a","br_etf"],
    ["rsi6w","rsi14w","shz20a","br_etf","br_stock"],
    ["rsi6w","rsi14w","shz20a","bollz","vr"],
    ["rsi6w","rsi14w","shz20a","bollz","vr","pos250"],
    ["rsi6w","rsi14w","shz20a","bollz","vr","br_etf","br_stock"],
    ["rsi6w","rsi14w","shz20a","bollz","vr","br_etf","br_stock","pos250"],
]:
    metrics(cols, Xall, y)

print("\n=== 前向贪心(NNLS+LOIO) ===")
sel = []
for step in range(6):
    best = None
    for col in all_cols:
        if col in sel: continue
        trial = sel+[col]
        idx = [all_cols.index(c) for c in trial]
        m = ~np.isnan(Xall[:, idx]).any(axis=1)
        Xs, ys, cs = Xall[m][:, idx], y[m], codes_arr[m]
        w, b = fit(Xs, ys); errs=[]
        for co in np.unique(cs):
            tr, te = cs!=co, cs==co
            wt, bt = fit(Xs[tr], ys[tr])
            errs += list(np.abs(np.clip(Xs[te]@wt+bt,-100,100)-ys[te]))
        cv = np.mean(errs)
        if best is None or cv < best[0]: best = (cv, col)
    sel.append(best[1])
    print(f"step{step+1}: +{best[1]:10s} LOIO={best[0]:.2f}")
metrics(sel, Xall, y, detail=True)
