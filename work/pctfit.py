# -*- coding: utf-8 -*-
"""分位数合成框架:因子 -> 滚动窗口分位数 -> [-100,100] -> 加权合成,搜索最优组合"""
import json, itertools, numpy as np, pandas as pd
from scipy.optimize import nnls

np.set_printoptions(suppress=True)
KL = json.load(open("kline/klines.json", encoding="utf-8"))
frames = {}
for code, rows in KL.items():
    df = pd.DataFrame(rows, columns=["date","open","close","high","low","volume"])[
        ["date","open","close","high","low","volume"]]
    for c in ["open","close","high","low","volume"]:
        df[c] = pd.to_numeric(df[c])
    frames[code] = df.set_index("date")

mat = pd.read_csv("data/fear_greed_matrix.csv", encoding="utf-8-sig").set_index("index_code").drop(columns=["index_name"])
dates = list(mat.columns)
raw = pd.read_csv("data/fear_greed_raw.csv", encoding="utf-8-sig")
fgi_0922 = {code: g[g.date=="2026-09-23"].iloc[0]["fear_greed_index"] - g[g.date=="2026-09-23"].iloc[0]["compare"]
            for code, g in raw.groupby("index_code")}
target_dates = ["2026-09-22"] + dates

# ---------- 基础因子库(原始值) ----------
def base_factors(df):
    c, h, l, v = df.close, df.high, df.low, df.volume
    ret = c.pct_change()
    F = pd.DataFrame(index=df.index)
    F["rsi6"] = 100 - 100/(1 + c.diff().clip(lower=0).rolling(6).mean() / (-c.diff().clip(upper=0)).rolling(6).mean())
    d = c.diff()
    up, dn = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    F["rsi14"] = 100*up/(up+dn)
    for n in [5,10,20,60,125]:
        F[f"ret{n}"] = c.pct_change(n)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    F["boll"] = (c - m20)/(2*s20)
    lo, hi = c.rolling(250, min_periods=120).min(), c.rolling(250, min_periods=120).max()
    F["pos250"] = (c - lo)/(hi - lo)
    F["vsma20"] = c/m20 - 1
    F["vsma125"] = c/c.rolling(125, min_periods=60).mean() - 1
    F["vvol"] = v.rolling(20).mean()/v.rolling(120, min_periods=60).mean()
    F["rvol"] = ret.rolling(20).std()/ret.rolling(120, min_periods=60).std()
    F["dd"] = c/c.rolling(250, min_periods=120).max() - 1
    return F

BF = {code: base_factors(df) for code, df in frames.items()}

def pct_score(series, window):
    """当日值在过去 window 天(含当日)中的分位数 -> [-100,100]"""
    def _pct(x):
        v = x[-1]
        if np.isnan(v): return np.nan
        return (np.sum(x <= v) - 0.5) / len(x) * 200 - 100
    return series.rolling(window, min_periods=window).apply(_pct, raw=True)

# ---------- 生成所有 (因子, 窗口) 的打分 ----------
FACTOR_NAMES = ["rsi6","rsi14","ret5","ret10","ret20","ret60","ret125","boll","pos250","vsma20","vsma125","vvol","rvol","dd"]
WINDOWS = [60, 120, 250]
score_cache = {}  # (code, fname, win) -> Series
for code in frames:
    for fn in FACTOR_NAMES:
        for w in WINDOWS:
            score_cache[(code, fn, w)] = pct_score(BF[code][fn], w)

# ---------- 样本矩阵 ----------
samples = []
for code in frames:
    for d in target_dates:
        if d not in BF[code].index: continue
        fgi = fgi_0922[code] if d == "2026-09-22" else float(mat.loc[code, d])
        samples.append((code, d, fgi))
print("样本:", len(samples))

def build_X(factor_list):
    """factor_list: [(fname, win), ...] -> X, y"""
    X = np.zeros((len(samples), len(factor_list)))
    y = np.zeros(len(samples))
    for i, (code, d, fgi) in enumerate(samples):
        y[i] = fgi
        for j, (fn, w) in enumerate(factor_list):
            s = score_cache[(code, fn, w)]
            X[i, j] = s.loc[d] if d in s.index else np.nan
    return X, y

def eval_combo(factor_list, verbose=False):
    X, y = build_X(factor_list)
    mask = ~np.isnan(X).any(axis=1)
    X, y = X[mask], y[mask]
    if len(y) < len(y) * 0.9:  # 缺太多
        return None
    # 非负权重,归一
    from scipy.optimize import minimize
    def loss(w):
        w = np.abs(w); w = w/w.sum()
        r = X @ w - y
        return np.mean(r**2)
    res = minimize(loss, np.ones(X.shape[1])/X.shape[1], method="Nelder-Mead",
                   options={"maxiter":4000, "xatol":1e-4, "fatol":1e-8})
    w = np.abs(res.x); w = w/w.sum()
    pred = X @ w
    mae = np.mean(np.abs(pred - y)); rmse = np.sqrt(np.mean((pred-y)**2))
    r2 = 1 - np.mean((pred-y)**2)/np.var(y)
    if verbose:
        print("  权重:", [f"{fn}@{w0}: {wi:.3f}" for (fn,w0),wi in zip(factor_list,w)])
        print(f"  MAE={mae:.2f} RMSE={rmse:.2f} R2={r2:.4f} n={len(y)}")
    return mae, rmse, r2, w, mask, X, y

# 等权基线:单因子 & 常见组合
print("\n=== 单因子分位数(等权即本身) ===")
results = []
for fn in FACTOR_NAMES:
    for w in WINDOWS:
        r = eval_combo([(fn, w)])
        if r: results.append((r[0], fn, w, r[2]))
results.sort()
for mae, fn, w, r2 in results[:15]:
    print(f"  {fn:8s}@{w:3d}d  MAE={mae:6.2f}  R2={r2:.4f}")

print("\n=== 前向贪心选择(每次加入使MAE最小的因子) ===")
pool = [(fn, w) for fn in FACTOR_NAMES for w in WINDOWS]
sel = []
for step in range(6):
    best = None
    for cand in pool:
        if cand in sel: continue
        r = eval_combo(sel + [cand])
        if r and (best is None or r[0] < best[0]):
            best = (r[0], cand, r)
    sel.append(best[1])
    print(f"step{step+1}: +{best[1]}  MAE={best[0]:.2f} R2={best[2][2]:.4f}")
eval_combo(sel, verbose=True)
