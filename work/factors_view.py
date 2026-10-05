# -*- coding: utf-8 -*-
"""因子值与FGI并排对照,寻找结构"""
import json, numpy as np, pandas as pd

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
NAME = pd.read_csv("data/fear_greed_matrix.csv", encoding="utf-8-sig").set_index("index_code")["index_name"].to_dict()

def rsi(c, n, wilder=False):
    d = c.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    if wilder:
        au = up.ewm(alpha=1/n, adjust=False).mean()
        ad = dn.ewm(alpha=1/n, adjust=False).mean()
    else:
        au, ad = up.rolling(n).mean(), dn.rolling(n).mean()
    return 100*au/(au+ad)

rows = []
for code, df in frames.items():
    c = df.close
    F = pd.DataFrame(index=df.index)
    F["rsi6w"] = rsi(c, 6, True); F["rsi14w"] = rsi(c, 14, True)
    F["rsi6c"] = rsi(c, 6, False); F["rsi14c"] = rsi(c, 14, False)
    F["chg1"] = c.pct_change()*100
    F["chg5"] = c.pct_change(5)*100; F["chg20"] = c.pct_change(20)*100
    F["chg60"] = c.pct_change(60)*100; F["chg120"] = c.pct_change(120)*100
    m20 = c.rolling(20).mean()
    F["boll"] = (c-m20)/(2*c.rolling(20).std(ddof=0))
    F["vsma5"] = (c/c.rolling(5).mean()-1)*100
    F["vsma10"] = (c/c.rolling(10).mean()-1)*100
    F["vsma20"] = (c/m20-1)*100
    F["vsma60"] = (c/c.rolling(60).mean()-1)*100
    lo, hi = c.rolling(250, min_periods=120).min(), c.rolling(250, min_periods=120).max()
    F["pos250"] = (c-lo)/(hi-lo)*100
    # 252日内创新高/新低计数
    F["gt_ma20_days"] = (c > m20).rolling(20).sum()
    for d in target_dates:
        if d not in F.index: continue
        fgi = fgi_0922[code] if d == "2026-09-22" else float(mat.loc[code, d])
        r = {"idx": NAME[code], "date": d[5:], "FGI": fgi}
        r.update(F.loc[d].round(2).to_dict())
        rows.append(r)

T = pd.DataFrame(rows)
pd.set_option("display.width", 250)
cols = ["idx","date","FGI","chg1","chg5","chg20","rsi6w","rsi14w","rsi6c","rsi14c","vsma5","vsma10","vsma20","vsma60","boll","pos250","gt_ma20_days"]
print(T[cols].to_string(index=False))
