# -*- coding: utf-8 -*-
"""约束版拟合 + 信号规则树提取"""
import json, numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.tree import DecisionTreeClassifier, export_text
import warnings; warnings.filterwarnings("ignore")

exec(open("work/nnlsfit.py", encoding="utf-8").read().split("print(\"=== 单因子(NNLS) ===\")")[0])

def fit_constrained(X, y, lam=50.0):
    """w>=0, sum(w)=1, b=0 的近似:增广行惩罚"""
    A = np.vstack([X, lam*np.ones((1, X.shape[1]))])
    b = np.concatenate([y, [lam]])
    w, _ = nnls(A, b)
    return w

def evalm(cols, constrained=False, detail=False):
    idx = [all_cols.index(c) for c in cols]
    m = ~np.isnan(Xall[:, idx]).any(axis=1)
    Xs, ys, cs = Xall[m][:, idx], y[m], codes_arr[m]
    if constrained:
        w = fit_constrained(Xs, ys); b = 0.0
    else:
        w, b = fit(Xs, ys)
    p = np.clip(Xs@w + b, -100, 100)
    mae = np.abs(p-ys).mean(); r2 = 1-((p-ys)**2).mean()/ys.var()
    errs = []
    for co in np.unique(cs):
        tr, te = cs!=co, cs==co
        if constrained: wt = fit_constrained(Xs[tr], ys[tr]); bt = 0.0
        else: wt, bt = fit(Xs[tr], ys[tr])
        errs += list(np.abs(np.clip(Xs[te]@wt+bt,-100,100) - ys[te]))
    print(f"{'+'.join(cols)[:52]:54s} {'约束' if constrained else '自由':4s} MAE={mae:5.2f} R2={r2:.4f} LOIO={np.mean(errs):5.2f}")
    if detail: print("   w =", {c: round(float(wi),3) for c,wi in zip(cols,w)})
    return mae, r2

BEST8 = ["rsi10w","pos250","bollz","willr14","rsi6c","shz10a","br_stock"]
BEST6 = ["pos250","bollz","willr14","rsi6c","shz10a","br_stock"]
IDX5  = ["rsi10w","pos250","bollz","willr14","shz20a"]   # 纯指数数据
print("=== 最终候选对比 ===")
evalm(BEST8, False, True); evalm(BEST8, True, True)
evalm(BEST6, False, True); evalm(BEST6, True, True)
evalm(IDX5,  False, True); evalm(IDX5,  True, True)

# ---------- 信号规则树 ----------
print("\n=== H/S/C/B 决策树 ===")
raw = pd.read_csv("data/fear_greed_raw.csv", encoding="utf-8-sig")
raw["prev_sig"] = raw.groupby("index_code")["trend_signal"].shift(1)
feat = raw[["fear_greed_index","compare","deviation","prev_sig"]].copy()
feat["prev_H"] = (feat.prev_sig=="H").astype(int); feat["prev_S"] = (feat.prev_sig=="S").astype(int)
Xsig = feat[["fear_greed_index","compare","deviation","prev_H","prev_S"]].values
ysig = raw["trend_signal"].values
for depth in [3,4]:
    tr = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=3, random_state=0)
    tr.fit(Xsig, ysig)
    acc = tr.score(Xsig, ysig)
    print(f"\n-- depth={depth} 训练准确率={acc:.3f} --")
    print(export_text(tr, feature_names=["FGI","compare","deviation","prev_H","prev_S"]))
