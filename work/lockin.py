# -*- coding: utf-8 -*-
"""锁定最终公式:4因子单纯形 + 6因子自由版,完整验证表"""
import json, numpy as np, pandas as pd
from scipy.optimize import nnls
import warnings; warnings.filterwarnings("ignore")

exec(open("work/nnlsfit.py", encoding="utf-8").read().split("print(\"=== 单因子(NNLS) ===\")")[0])

def fit_simplex(X, y, lam=1e6):
    A = np.vstack([X, lam*np.ones((1, X.shape[1]))])
    b = np.concatenate([y, [lam]])
    w, _ = nnls(A, b)
    return w/w.sum()

FINAL4 = ["pos250","bollz","rsi6c","shz10a"]
FINAL6 = ["pos250","bollz","willr14","rsi6c","shz10a","br_stock"]

idx = [all_cols.index(c) for c in FINAL4]
m = ~np.isnan(Xall[:, idx]).any(axis=1)
Xs, ys, cs, ds = Xall[m][:, idx], y[m], codes_arr[m], dates_arr[m]
w4 = fit_simplex(Xs, ys)

idx6 = [all_cols.index(c) for c in FINAL6]
X6 = Xall[m][:, idx6]
w6, b6 = fit(X6, ys)

p4 = np.clip(Xs@w4, -100, 100)
p6 = np.clip(X6@w6 + b6, -100, 100)

print("=== 最终公式(单纯形4因子) ===")
print("FGI = clip(", " + ".join(f"{wi:.4f}·{c}" for wi,c in zip(w4, FINAL4) if wi>1e-4), ", -100, 100)")
print(f"  R2={1-((p4-ys)**2).mean()/ys.var():.4f}  r={np.corrcoef(p4,ys)[0,1]:.4f}  MAE={np.abs(p4-ys).mean():.2f}  RMSE={np.sqrt(((p4-ys)**2).mean()):.2f}")
print("\n=== 最大保真(自由6因子+截距) ===")
print("FGI = clip(", " + ".join(f"{wi:.4f}·{c}" for wi,c in zip(w6, FINAL6) if wi>1e-4), f" + {b6:.3f}, -100, 100)")
print(f"  R2={1-((p6-ys)**2).mean()/ys.var():.4f}  r={np.corrcoef(p6,ys)[0,1]:.4f}  MAE={np.abs(p6-ys).mean():.2f}  RMSE={np.sqrt(((p6-ys)**2).mean()):.2f}")

# LOIO
for name, X, w_fun in [("simplex4", Xs, lambda A,b: (fit_simplex(A,b), 0.0)), ("free6", X6, fit)]:
    errs = []
    for co in np.unique(cs):
        tr, te = cs!=co, cs==co
        wt, bt = w_fun(X[tr], ys[tr])
        errs += list(np.abs(np.clip(X[te]@wt+bt,-100,100) - ys[te]))
    print(f"LOIO {name}: MAE={np.mean(errs):.2f}")

# ---- 详细对照表 ----
NAME = pd.read_csv("data/fear_greed_matrix.csv", encoding="utf-8-sig").set_index("index_code")["index_name"].to_dict()
tab = pd.DataFrame({"code":cs, "name":[NAME[c] for c in cs], "date":ds, "site":ys,
                    "model4":p4.round(2), "model6":p6.round(2)})
tab["err4"] = (tab.model4-tab.site).round(2)
tab["err6"] = (tab.model6-tab.site).round(2)
tab = tab.sort_values(["code","date"])
pd.set_option("display.width", 200)
print("\n=== 逐样本对照(后13行) ===")
print(tab.tail(13).to_string(index=False))
tab.to_csv("work/final_comparison.csv", index=False, encoding="utf-8-sig")

# 日变化(compare)相关性
ch = tab.groupby("code").apply(lambda g: pd.Series({
    "site_chg": g.site.diff().iloc[1:], "m4_chg": g.model4.diff().iloc[1:], "m6_chg": g.model6.diff().iloc[1:]}), include_groups=False)
allc = pd.concat([ch.reset_index()[["site_chg","m4_chg","m6_chg"]].dropna()])
print(f"\n日变化相关: model4 r={allc.site_chg.corr(allc.m4_chg):.3f}, model6 r={allc.site_chg.corr(allc.m6_chg):.3f}")
