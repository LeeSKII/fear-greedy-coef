# -*- coding: utf-8 -*-
"""无拟合参数版本:等权 / CRITIC客观权重 / IC加权 —— 权重全部由数据计算"""
import json, numpy as np, pandas as pd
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

def rsi(c, n):
    d = c.diff(); up, dn = d.clip(lower=0), -d.clip(upper=0)
    return 100*up.rolling(n).mean()/(up.rolling(n).mean()+dn.rolling(n).mean())

FACTORS = ["pos250","bollz","rsi6c","shz10a"]
def factor_scores(df):
    c = df.close; ret = c.pct_change()
    sd60 = ret.rolling(60, min_periods=30).std()
    S = pd.DataFrame(index=df.index)
    lo, hi = c.rolling(250, min_periods=120).min(), c.rolling(250, min_periods=120).max()
    S["pos250"] = ((c-lo)/(hi-lo)*200-100).clip(-100,100)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    S["bollz"] = ((c-m20)/(2*s20.replace(0,np.nan))*100).clip(-100,100)
    S["rsi6c"] = 2*rsi(c,6)-100
    S["shz10a"] = (100*np.tanh(c.pct_change(10)/(sd60*np.sqrt(10)))).clip(-100,100)
    return S

SC = {code: factor_scores(df) for code, df in frames.items()}
codes = list(frames)
# 统一时间轴的面板 [date, code, factor]
panel = pd.concat([SC[c].assign(code=c) for c in codes])
panel = panel.reset_index().rename(columns={"index":"date"}).sort_values(["date","code"])
fwd5 = {}
for code, df in frames.items():
    fwd5[code] = df.close.shift(-5)/df.close - 1
panel["fwd5"] = [fwd5[r.code].get(r.date, np.nan) for r in panel.itertuples()]

def weights_equal(date):
    return dict(zip(FACTORS, [0.25]*4))

def weights_critic(date, win=250):
    """CRITIC客观权重:对比强度σ × 冲突性Σ(1-r),只用date之前win日数据"""
    hist = panel[(panel.date < date)].tail(win*13)
    if len(hist) < 100: return weights_equal(date)
    C = {}
    for f in FACTORS:
        sd = hist[f].std()
        conflict = sum(1 - hist[f].corr(hist[g]) for g in FACTORS)
        C[f] = sd*conflict if sd == sd else 0
    tot = sum(C.values())
    return {f: (C[f]/tot if tot > 0 else 0.25) for f in FACTORS}

def weights_ic(date, win=250):
    """IC加权:因子对横截面5日前瞻收益的滚动IC,负IC截断,全负回退等权"""
    hist = panel[(panel.date < date)].tail(win*13)
    if len(hist) < 100: return weights_equal(date)
    ics = {f: hist.groupby("date").apply(lambda g: g[f].corr(g.fwd5), include_groups=False).mean() for f in FACTORS}
    pos = {f: max(v, 0) for f, v in ics.items() if v == v}
    tot = sum(pos.values())
    if tot <= 0: return weights_equal(date)
    return {f: pos.get(f, 0)/tot for f in FACTORS}

def evaluate(w_fun, label):
    preds, acts = [], []
    for code in codes:
        S = SC[code]
        for d in target_dates:
            if d not in S.index: continue
            w = w_fun(d)
            val = sum(w[f]*S[f].loc[d] for f in FACTORS if S[f].loc[d] == S[f].loc[d])
            preds.append(min(max(val, -100), 100))
            acts.append(fgi_0922[code] if d == "2026-09-22" else float(mat.loc[code, d]))
    p, a = np.array(preds), np.array(acts)
    mae = np.abs(p-a).mean(); rmse = np.sqrt(((p-a)**2).mean())
    r2 = 1-((p-a)**2).mean()/a.var(); r = np.corrcoef(p,a)[0,1]
    print(f"{label:28s} MAE={mae:5.2f} RMSE={rmse:5.2f} R2={r2:.4f} r={r:.4f}")
    return mae, r2

print("=== 无拟合参数方案 vs 拟合版 ===")
evaluate(weights_equal, "A. 等权(纯CNN范式)")
evaluate(weights_critic, "B. CRITIC客观权重(滚动250d)")
evaluate(weights_ic,    "C. IC加权(滚动250d)")
print("对照: 拟合版 NNLS 单纯形     MAE=10.99 R2=0.9254 (65样本)")

# 展示各方案在目标日的权重
print("\n=== 各计算式权重(2026-09-23 与 09-30) ===")
for d in ["2026-09-23","2026-09-30"]:
    print(d, " CRITIC:", {k: round(v,3) for k,v in weights_critic(d).items()},
          " IC:", {k: round(v,3) for k,v in weights_ic(d).items()})
