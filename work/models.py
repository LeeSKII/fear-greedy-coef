# -*- coding: utf-8 -*-
"""模型对比:分位数 vs 正态CDF,不同因子集,LOIO交叉验证,残差结构"""
import json, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize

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
BREADTH = {}   # 日期 -> (etf_score, stock_score) in [-1,1]
for d, r in sent.iterrows():
    tg, tf = r.etf_greed_count + r.etf_fear_count, r.stock_greed_count + r.stock_fear_count
    BREADTH[d] = ((r.etf_greed_count - r.etf_fear_count)/tg, (r.stock_greed_count - r.stock_fear_count)/tf)

def base_factors(df):
    c, v = df.close, df.volume
    ret = c.pct_change()
    F = pd.DataFrame(index=df.index)
    d = c.diff()
    up, dn = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    F["rsi14"] = 100*up/(up+dn)
    up6, dn6 = d.clip(lower=0).rolling(6).mean(), (-d.clip(upper=0)).rolling(6).mean()
    F["rsi6"] = 100*up6/(up6+dn6)
    for n in [5,10,20,60,125]:
        F[f"ret{n}"] = c.pct_change(n)
    m20 = c.rolling(20).mean()
    F["boll"] = (c - m20)/(2*c.rolling(20).std(ddof=0))
    F["vsma20"] = c/m20 - 1
    F["vsma125"] = c/c.rolling(125, min_periods=60).mean() - 1
    lo, hi = c.rolling(250, min_periods=120).min(), c.rolling(250, min_periods=120).max()
    F["pos250"] = (c - lo)/(hi - lo)
    F["dd"] = c/c.rolling(250, min_periods=120).max() - 1
    F["vvol"] = v.rolling(20).mean()/v.rolling(120, min_periods=60).mean()
    F["rvol"] = ret.rolling(20).std()/ret.rolling(120, min_periods=60).std()
    return F
BF = {code: base_factors(df) for code, df in frames.items()}

def pct_score(s, w):
    return s.rolling(w, min_periods=w).apply(lambda x: (np.sum(x<=x[-1])-0.5)/len(x)*200-100, raw=True)

def zcdf_score(s, w):
    """滚动z -> 正态CDF -> [-100,100]"""
    m, sd = s.rolling(w, min_periods=w).mean(), s.rolling(w, min_periods=w).std(ddof=0)
    z = (s - m)/sd.replace(0, np.nan)
    return pd.Series((2*norm.cdf(np.clip(z, -8, 8))-1)*100, index=s.index)

TRANS = {"pct": pct_score, "cdf": zcdf_score}
_cache = {}
def score(code, fn, w, tr):
    key = (code, fn, w, tr)
    if key not in _cache:
        _cache[key] = TRANS[tr](BF[code][fn], w)
    return _cache[key]

samples = [(code, d, fgi_0922[code] if d=="2026-09-22" else float(mat.loc[code, d]))
           for code in frames for d in target_dates if d in BF[code].index]

def build(factor_list, extra_breadth=False):
    X = np.full((len(samples), len(factor_list)+ (2 if extra_breadth else 0)), np.nan)
    y = np.zeros(len(samples))
    meta = []
    for i,(code,d,fgi) in enumerate(samples):
        y[i] = fgi; meta.append((code,d))
        for j,(fn,w,tr) in enumerate(factor_list):
            X[i,j] = score(code,fn,w,tr).loc[d]
        if extra_breadth and d in BREADTH:
            X[i,-2], X[i,-1] = BREADTH[d][0]*100, BREADTH[d][1]*100
    return X, y, meta

def fit_nnls_weights(X, y):
    """非负最小二乘 + 截距0"""
    n = X.shape[1]
    def loss(w):
        r = X@w - y
        return np.mean(r**2)
    res = minimize(loss, np.ones(n)/n, method="Nelder-Mead",
                   options={"maxiter":6000,"xatol":1e-5,"fatol":1e-10})
    w = np.clip(res.x, 0, None)
    return w, res.fun

def evaluate(factor_list, extra_breadth=False, label="", detail=False):
    X, y, meta = build(factor_list, extra_breadth)
    mask = ~np.isnan(X).any(axis=1)
    Xm, ym, mm = X[mask], y[mask], [m for m,k in zip(meta,mask) if k]
    w, _ = fit_nnls_weights(Xm, ym)
    pred = Xm@w
    mae = np.abs(pred-ym).mean(); rmse = np.sqrt(((pred-ym)**2).mean())
    r2 = 1 - ((pred-ym)**2).mean()/ym.var()
    # LOIO CV
    codes = sorted(set(c for c,_ in mm))
    errs = []
    for co in codes:
        tr = np.array([c!=co for c,_ in mm]); te = ~tr
        wtr,_ = fit_nnls_weights(Xm[tr], ym[tr])
        errs += list(Xm[te]@wtr - ym[te])
    cv_mae = np.mean(np.abs(errs))
    print(f"{label:48s} MAE={mae:5.2f} RMSE={rmse:5.2f} R2={r2:.4f} LOIO-MAE={cv_mae:5.2f}")
    if detail:
        print("   weights:", ", ".join(f"{f}@{w0}/{tr}:{wi:.3f}" for (f,w0,tr),wi in zip(factor_list,w) if wi>0.01))
        # 残差按指数
        res_df = pd.DataFrame({"code":[c for c,_ in mm],"err":pred-ym})
        print("   残差(预测-实际)按指数:", res_df.groupby("code")["err"].agg(["mean","std"]).round(1).to_dict("index"))
    return mae, r2, cv_mae

F = lambda fn,w,tr: (fn,w,tr)
print("=== CNN 经典四因子(动量/强度/宽度类比/波动率) ===")
evaluate([F("vsma125",250,"pct"), F("pos250",250,"pct"), F("vvol",250,"pct"), F("rvol",250,"pct")],
         label="pct: mom/strength/vol/vola @250", detail=True)
evaluate([F("vsma125",250,"cdf"), F("pos250",250,"cdf"), F("vvol",250,"cdf"), F("rvol",250,"cdf")],
         label="cdf: mom/strength/vol/vola @250", detail=True)

print("\n=== 动量族扩展 ===")
evaluate([F("rsi14",250,"pct")], label="pct: rsi14@250")
evaluate([F("rsi14",250,"pct"), F("ret60",250,"pct")], label="pct: rsi14+ret60@250")
evaluate([F("rsi14",250,"pct"), F("rsi6",250,"pct")], label="pct: rsi14+rsi6@250")
evaluate([F("rsi14",250,"pct"), F("rsi6",250,"pct"), F("ret60",250,"pct"), F("ret10",250,"pct")],
         label="pct: rsi14+rsi6+ret60+ret10@250", detail=True)
evaluate([F("rsi14",250,"cdf"), F("rsi6",250,"cdf"), F("ret60",250,"cdf"), F("ret10",250,"cdf")],
         label="cdf: rsi14+rsi6+ret60+ret10@250", detail=True)

print("\n=== 加宽度因子 ===")
evaluate([F("rsi14",250,"pct"), F("rsi6",250,"pct"), F("ret60",250,"pct"), F("ret10",250,"pct")],
         extra_breadth=True, label="上 + etf/stock breadth", detail=True)

print("\n=== 波动率单独贡献检查 ===")
for f in ["vvol","rvol"]:
    for tr in ["pct","cdf"]:
        evaluate([F(f,250,tr)], label=f"{tr}: {f}@250")
    evaluate([F("rsi14",250,"pct"), F("rsi6",250,"pct"), F("ret60",250,"pct"), F("ret10",250,"pct"), F(f,250,"pct")],
             label=f"4动量 + {f}@250")
