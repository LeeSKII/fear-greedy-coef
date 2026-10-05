# -*- coding: utf-8 -*-
"""最终:单纯形约束(权重和=1,无截距)精确拟合"""
import json, numpy as np, pandas as pd
from scipy.optimize import nnls
import warnings; warnings.filterwarnings("ignore")

exec(open("work/nnlsfit.py", encoding="utf-8").read().split("print(\"=== 单因子(NNLS) ===\")")[0])

def fit_simplex(X, y, lam=1e6):
    A = np.vstack([X, lam*np.ones((1, X.shape[1]))])
    b = np.concatenate([y, [lam]])
    w, _ = nnls(A, b)
    return w/w.sum()

def evalm(cols, mode="simplex", detail=False):
    idx = [all_cols.index(c) for c in cols]
    m = ~np.isnan(Xall[:, idx]).any(axis=1)
    Xs, ys, cs, ds = Xall[m][:, idx], y[m], codes_arr[m], dates_arr[m]
    if mode == "simplex":
        w, b = fit_simplex(Xs, ys), 0.0
    else:
        w, b = fit(Xs, ys)
    p = np.clip(Xs@w + b, -100, 100)
    mae = np.abs(p-ys).mean(); r2 = 1-((p-ys)**2).mean()/ys.var()
    corr = np.corrcoef(p, ys)[0,1]
    errs = []
    for co in np.unique(cs):
        tr, te = cs!=co, cs==co
        if mode=="simplex": wt, bt = fit_simplex(Xs[tr], ys[tr]), 0.0
        else: wt, bt = fit(Xs[tr], ys[tr])
        errs += list(np.abs(np.clip(Xs[te]@wt+bt,-100,100) - ys[te]))
    print(f"{'+'.join(cols)[:50]:52s} {mode:7s} MAE={mae:5.2f} R2={r2:.4f} r={corr:.4f} LOIO={np.mean(errs):5.2f}")
    if detail:
        print("   w =", {c: round(float(wi),4) for c,wi in zip(cols,w) if wi>1e-6}, " b =", round(float(b),3))
    return mae, r2

C6 = ["pos250","bollz","willr14","rsi6c","shz10a","br_stock"]
C5 = ["pos250","bollz","willr14","rsi6c","shz10a"]            # 纯指数数据
C7 = ["rsi10w","pos250","bollz","willr14","rsi6c","shz10a","br_stock"]
for cols in [C6, C5, C7]:
    evalm(cols, "simplex", True)
    evalm(cols, "free", True)
