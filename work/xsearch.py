# -*- coding: utf-8 -*-
"""扩展搜索:横截面因子 + 贪心深度测试"""
import json, numpy as np, pandas as pd
from scipy.optimize import nnls
import warnings; warnings.filterwarnings("ignore")

exec(open("work/nnlsfit.py", encoding="utf-8").read().split("print(\"=== 单因子(NNLS) ===\")")[0])

# ---- 加入横截面排名因子(当日13个指数间的相对动量) ----
def xs_rank_series(n):
    """每日截面:chg_n 在 13 个指数中的排名 -> [-100,100]"""
    out = {}
    chgs = {code: frames[code].close.pct_change(n)*100 for code in frames}
    allidx = sorted(set().union(*[set(s.index) for s in chgs.values()]))
    for d in allidx:
        vals = {c: chgs[c].get(d, np.nan) for c in chgs}
        v = {c: x for c, x in vals.items() if not np.isnan(x)}
        if len(v) < 3: continue
        order = sorted(v, key=v.get)
        for rank, c in enumerate(order):
            out[(c, d)] = (rank/(len(order)-1))*200 - 100
    return out

XS5, XS20 = xs_rank_series(5), xs_rank_series(20)
for j, col in enumerate(all_cols):
    pass
xs_cols = ["xs5","xs20"]
all_cols2 = all_cols + xs_cols
Xall2 = np.hstack([Xall, np.full((len(samples), 2), np.nan)])
for i,(code,d,_) in enumerate(samples):
    if (code,d) in XS5: Xall2[i,-2] = XS5[(code,d)]
    if (code,d) in XS20: Xall2[i,-1] = XS20[(code,d)]

def metrics2(cols, Xa, detail=False, quiet=False):
    idx = [all_cols2.index(c) for c in cols]
    m = ~np.isnan(Xa[:, idx]).any(axis=1)
    Xs, ys, cs, ds = Xa[m][:, idx], y[m], codes_arr[m], dates_arr[m]
    w, b = fit(Xs, ys)
    p = np.clip(Xs@w + b, -100, 100)
    mae, rmse = np.abs(p-ys).mean(), np.sqrt(((p-ys)**2).mean())
    r2 = 1-((p-ys)**2).mean()/ys.var()
    errs = []
    for co in np.unique(cs):
        tr, te = cs!=co, cs==co
        wt, bt = fit(Xs[tr], ys[tr])
        errs += list(np.abs(np.clip(Xs[te]@wt+bt,-100,100) - ys[te]))
    loio_mae = np.mean(errs)
    if not quiet:
        print(f"{'+'.join(cols)[:60]:62s} MAE={mae:5.2f} RMSE={rmse:5.2f} R2={r2:.4f} LOIO={loio_mae:5.2f}")
        if detail:
            print("   w =", {c: round(float(wi),3) for c,wi in zip(cols,w) if wi>1e-6}, " b =", round(b,2))
    return loio_mae, mae, r2

print("=== 含横截面因子的组合 ===")
metrics2(["rsi10w","pos250","bollz","willr14","rsi6c","shz10a"], Xall2)
metrics2(["rsi10w","pos250","bollz","willr14","rsi6c","shz10a","xs5"], Xall2)
metrics2(["rsi10w","pos250","bollz","willr14","rsi6c","shz10a","xs5","xs20"], Xall2)
metrics2(["rsi6w","rsi14w","shz20a","pos250","xs5"], Xall2)
metrics2(["rsi6w","rsi14w","shz20a","pos250","xs5","xs20"], Xall2, detail=True)

print("\n=== 贪心深度(LOIO 轨迹) ===")
sel = []
for step in range(10):
    best = None
    for col in all_cols2:
        if col in sel: continue
        cv, mae, r2 = metrics2(sel+[col], Xall2, quiet=True)
        if best is None or cv < best[0]: best = (cv, col)
    sel.append(best[1])
    cv, mae, r2 = metrics2(sel, Xall2, quiet=True)
    print(f"step{step+1}: +{best[1]:10s} n={len(sel)}  MAE={mae:5.2f} R2={r2:.4f} LOIO={cv:5.2f}")

print("\n=== 最终模型详细残差 ===")
cv, mae, r2 = metrics2(sel, Xall2, detail=True)
