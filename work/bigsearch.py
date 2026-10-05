# -*- coding: utf-8 -*-
"""全面假设空间搜索 + LOIO前向选择"""
import json, numpy as np, pandas as pd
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

def raw_factors(df):
    c, v, h, l = df.close, df.volume, df.high, df.low
    ret = c.pct_change()
    sd60 = ret.rolling(60, min_periods=30).std()
    F = pd.DataFrame(index=df.index)
    for n in [1,2,3,5,10,20,40,60]:
        F[f"chg{n}"] = c.pct_change(n)*100
        F[f"sharpe{n}"] = c.pct_change(n) / (sd60*np.sqrt(n))   # 波动率标准化动量
    F["rsi6w"], F["rsi14w"] = rsi(c,6,True), rsi(c,14,True)
    F["rsi6c"], F["rsi14c"] = rsi(c,6,False), rsi(c,14,False)
    for n in [5,10,20,60]:
        F[f"vsma{n}"] = (c/c.rolling(n).mean()-1)*100
    m20 = c.rolling(20).mean()
    F["boll"] = (c-m20)/(2*c.rolling(20).std(ddof=0))
    lo, hi = c.rolling(250, min_periods=120).min(), c.rolling(250, min_periods=120).max()
    F["pos250"] = (c-lo)/(hi-lo)*100
    F["dd250"] = (c/c.rolling(250, min_periods=120).max()-1)*100
    F["vr60"] = v/v.rolling(60, min_periods=30).mean()
    F["rv_ratio"] = ret.rolling(5).std()/ret.rolling(60, min_periods=30).std()
    sgn = np.sign(ret)
    streak = np.zeros(len(c)); 
    for i in range(1, len(c)):
        streak[i] = streak[i-1]+1 if sgn.iloc[i]==sgn.iloc[i-1] and sgn.iloc[i]!=0 else (1 if sgn.iloc[i]!=0 else 0)
    F["streak"] = pd.Series(streak, index=c.index)*np.sign(ret.reindex(c.index))
    F["gt20_20d"] = (c>m20).rolling(20).sum()/20*100
    return F

RF = {code: raw_factors(df) for code, df in frames.items()}
FACTOR_COLS = [c for c in next(iter(RF.values())).columns]

# ---- 打分库 ----
LIB = {}   # (name) -> {code: Series}
def add(name, fn):
    LIB[name] = {code: fn(RF[code]) for code in RF}

WINDOWS = [60, 120, 250]
for col in FACTOR_COLS:
    if col.startswith("rsi"):
        add(f"{col}|osc", lambda s, col=col: 2*s[col]-100)
    for w in WINDOWS:
        add(f"{col}|z{w}",  lambda s,col=col,w=w: (s[col]-s[col].rolling(w, min_periods=w).mean())/s[col].rolling(w, min_periods=w).std(ddof=0))
        add(f"{col}|cdf{w}", lambda s,col=col,w=w: pd.Series((2*norm.cdf(np.clip((s[col]-s[col].rolling(w,min_periods=w).mean())/s[col].rolling(w,min_periods=w).std(ddof=0).replace(0,np.nan),-8,8))-1)*100, index=s.index))
        add(f"{col}|pct{w}", lambda s,col=col,w=w: s[col].rolling(w, min_periods=w).apply(lambda x:(np.sum(x<=x[-1])-0.5)/len(x)*200-100, raw=True))
# 宽度(全市场同值)
add("br_etf", lambda s: pd.Series(np.nan, index=s.index))
add("br_stock", lambda s: pd.Series(np.nan, index=s.index))

print("打分库大小:", len(LIB))

samples = [(code, d, fgi_0922[code] if d=="2026-09-22" else float(mat.loc[code, d]))
           for code in frames for d in target_dates if d in RF[code].index]
print("样本:", len(samples))

# 预取所有样本的打分矩阵
names = list(LIB.keys())
Xall = np.full((len(samples), len(names)), np.nan)
for j, nm in enumerate(names):
    if nm.startswith("br_"):
        which = 0 if nm=="br_etf" else 1
        for i,(code,d,_) in enumerate(samples):
            if d in BR: Xall[i,j] = BR[d][which]
    else:
        for i,(code,d,_) in enumerate(samples):
            s = LIB[nm][code]
            if d in s.index: Xall[i,j] = s.loc[d]
y = np.array([s[2] for s in samples])
codes_arr = np.array([s[0] for s in samples])
ok_rows = ~np.isnan(Xall).all(axis=1)

def fit_weights(X, y):
    def loss(w):
        r = X@w - y
        return np.mean(r**2)
    best = None
    for seed in [np.ones(X.shape[1])/X.shape[1], np.eye(1, X.shape[1])[0]*0+0.3]:
        res = minimize(loss, seed, method="Nelder-Mead", options={"maxiter":3000,"xatol":1e-5,"fatol":1e-9})
        w = np.clip(res.x, 0, None)
        if best is None or res.fun < best[1]: best = (w, res.fun)
    return best[0]

def cv_mae(X, y, codes):
    """留一指数CV"""
    errs = []
    for co in np.unique(codes):
        tr, te = codes!=co, codes==co
        if te.sum()==0 or tr.sum()<10: continue
        w = fit_weights(X[tr], y[tr])
        errs.append(np.abs(X[te]@w - y[te]).mean())
    return float(np.mean(errs))

def metrics(X, y):
    w = fit_weights(X, y)
    p = X@w
    return np.abs(p-y).mean(), np.sqrt(((p-y)**2).mean()), 1-((p-y)**2).mean()/y.var(), w

# ---- 单因子排行(按LOIO) ----
print("\n=== 单因子 LOIO 排行(top 25) ===")
single = []
for j, nm in enumerate(names):
    col = Xall[:, j]
    m = ~np.isnan(col)
    if m.sum() < 70: continue
    Xj = col[m,None]; yj = y[m]; cj = codes_arr[m]
    if np.std(Xj) < 1e-9: continue
    mae, rmse, r2, w = metrics(Xj, yj)
    single.append((cv_mae(Xj, yj, cj), mae, r2, nm))
single.sort()
for cv, mae, r2, nm in single[:25]:
    print(f"  {nm:24s} MAE={mae:5.2f} R2={r2:.4f} LOIO={cv:5.2f}")

# ---- 前向选择(LOIO 驱动) ----
print("\n=== 前向选择(优化LOIO) ===")
cand_idx = [j for j,(cv,mae,r2,nm) in enumerate(single[:40]) for nm2 in [names[j]] if nm2==nm]
cand_idx = [j for j in range(len(names)) if j in {names.index(s[3]) for s in single[:40]}]
sel = []
for step in range(5):
    best = None
    for j in cand_idx:
        if j in sel: continue
        trial = sel+[j]
        m = ok_rows & ~np.isnan(Xall[:, trial]).any(axis=1)
        X, yj, cj = Xall[m][:, trial], y[m], codes_arr[m]
        cv = cv_mae(X, yj, cj)
        if best is None or cv < best[0]: best = (cv, j)
    sel.append(best[1])
    m = ok_rows & ~np.isnan(Xall[:, sel]).any(axis=1)
    X, yj, cj = Xall[m][:, sel], y[m], codes_arr[m]
    mae, rmse, r2, w = metrics(X, yj)
    print(f"step{step+1}: +{names[best[1]]:24s} MAE={mae:5.2f} R2={r2:.4f} LOIO-MAE={best[0]:5.2f}  weights={np.round(w,3)}")
