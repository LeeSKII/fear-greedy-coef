# -*- coding: utf-8 -*-
"""探索:对齐官方贪恐值与候选因子,寻找公式方向"""
import json, pandas as pd, numpy as np

KL = json.load(open("kline/klines.json", encoding="utf-8"))

frames = {}
for code, rows in KL.items():
    df = pd.DataFrame(rows, columns=["date","open","close","high","low","volume"])[
        ["date","open","close","high","low","volume"]]
    for c in ["open","close","high","low","volume"]:
        df[c] = pd.to_numeric(df[c])
    df = df.set_index("date")
    frames[code] = df

# 官方贪恐矩阵
mat = pd.read_csv("data/fear_greed_matrix.csv", encoding="utf-8-sig").set_index("index_code")
mat = mat.drop(columns=["index_name"])
dates = list(mat.columns)
print("目标日期:", dates)

# 用 compare 反推出 2026-09-22 的 FGI(每天 13 个额外样本)
raw = pd.read_csv("data/fear_greed_raw.csv", encoding="utf-8-sig")
fgi_0922 = {}
for code, g in raw.groupby("index_code"):
    r23 = g[g.date == "2026-09-23"].iloc[0]
    fgi_0922[code] = r23["fear_greed_index"] - r23["compare"]
print("09-22 反推FGI:", {k: round(v,2) for k,v in list(fgi_0922.items())[:4]})

# ---------- 因子构造 ----------
def zscore(s, win):
    m, sd = s.rolling(win).mean(), s.rolling(win).std(ddof=0)
    return (s - m) / sd

feat = {}  # {code: DataFrame of features}
for code, df in frames.items():
    c, h, l, v = df.close, df.high, df.low, df.volume
    ret = c.pct_change()
    F = pd.DataFrame(index=df.index)
    for n in [3,5,10,20,60,120,250]:
        F[f"ret_{n}"] = c.pct_change(n)
    for n in [5,10,20,60,120,250]:
        F[f"vsMA_{n}"] = c / c.rolling(n).mean() - 1
    # RSI
    for n in [6,14,24]:
        d = c.diff()
        up = d.clip(lower=0).rolling(n).mean()
        dn = (-d.clip(upper=0)).rolling(n).mean()
        F[f"rsi_{n}"] = 100 * up / (up + dn)
    # 52周(250d)区间位置
    lo, hi = c.rolling(250, min_periods=120).min(), c.rolling(250, min_periods=120).max()
    F["pos250"] = (c - lo) / (hi - lo)
    F["dd_high250"] = c / c.rolling(250, min_periods=120).max() - 1
    # 波动率比
    F["vol20_vol120"] = ret.rolling(20).std() / ret.rolling(120, min_periods=60).std()
    # 量能
    F["v20_v120"] = v.rolling(20).mean() / v.rolling(120, min_periods=60).mean()
    # 布林带位置
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    F["boll_pos"] = (c - m20) / (2 * s20)
    # 短期收益 z-score(CNN 动量思想的变体)
    for n in [5,10,20]:
        F[f"zret_{n}"] = zscore(c.pct_change(n), 250)
    feat[code] = F

# ---------- 汇总样本 ----------
target_dates = ["2026-09-22"] + dates
rows = []
for code in frames:
    F, df = feat[code], frames[code]
    for d in target_dates:
        if d not in F.index:
            continue
        fgi = fgi_0922[code] if d == "2026-09-22" else mat.loc[code, d]
        rows.append({"code": code, "date": d, "fgi": float(fgi), **F.loc[d].to_dict()})
S = pd.DataFrame(rows).set_index(["code","date"])
print("样本数:", len(S), " FGI范围:", S.fgi.min(), S.fgi.max())

# ---------- 相关性 ----------
num = S.select_dtypes(float)
corr = num.corr()["fgi"].drop("fgi").sort_values(key=abs, ascending=False)
print("\n=== 与FGI的相关性(皮尔逊) ===")
print(corr.round(3).to_string())

# 斯皮尔曼(秩)
sp = num.corr(method="spearman")["fgi"].drop("fgi").sort_values(key=abs, ascending=False)
print("\n=== 斯皮尔曼 ===")
print(sp.round(3).to_string())
