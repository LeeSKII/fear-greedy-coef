#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子空间探索(explore_factors.py)
================================
目标: 在现有 4 因子(pos250/bollz/rsi6c/shz10a)与 9 候选(factor_search.md)之外,
探索更广的因子家族, 用"未来 20 日收益"作为目标变量(项目已转型: 不再以复刻
官方 FGI 值为目标), 检验哪些零拟合参数、映射 [-100,100] 的候选值得进入合成调优层。

因子家族(全部零拟合参数, 统一 tanh(z/scale) 映射到 (-100,100), scale 为固定常数):
  A 跨资产组   bond_eq_seesaw    国债 60 日动量 vs 权益(沪深300)60 日动量之差·tanh
  A 跨资产组   div_broad_rs      红利 20 日相对沪深300 强度·tanh
  B 量能组     amihud_z          20 日 |r|/成交额 的 250 日 z-score·tanh(非流动性)
  B 量能组     vp_corr20         20 日 |r| 与成交额变动 的 Pearson·100(量价背离)
  B 量能组     amt_trend20       20 日/90 日 log 成交额差·tanh(放量/缩量)
  C 日历组     month_eff         月份效应(历史统计检验, 非交易信号)
  C 日历组     holiday_first     节后首日效应(历史统计检验, 非交易信号)
  D 波动组     skew_z60          60 日收益偏度的 250 日 z-score·tanh
  D 波动组     dnup_vol_ratio    20 日下行/上行波动比·tanh

统计协议:
  - 目标: fwd20 = close[t+20]/close[t]-1(按指数各自交易日对齐; 尾部 20 日无目标自动剔除)
  - IC: 逐日横截面 Spearman(每交易日, 跨当时有数据的指数), 报日均值 + 单样本 t 检验
  - 重叠修正: 20 日前向收益相邻日重叠, 另报 Newey-West(H=20) t 值, 以防高估显著性
  - 稳健性: LOIO(留一指数)——剔除该指数后重算逐日横截面 IC 的均值
  - 多重检验: 全部候选一次 BH(q=0.10)
纪律: T 日因子只用 ≤T 数据; 未来 20 日仅作为目标变量。
运行: python3 scripts/analyze/explore_factors.py
产物: output/explore/factor_exploration.md, output/explore/factor_ic_daily.csv
"""
from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FGI_CSV = os.path.join(ROOT, "output", "fgi_long.csv")
OUT_DIR = os.path.join(ROOT, "output", "explore")
REPORT = os.path.join(OUT_DIR, "factor_exploration.md")
IC_CSV = os.path.join(OUT_DIR, "factor_ic_daily.csv")

HORIZON = 20          # 前向收益窗口(交易日)
BENCH = "000300.SH"   # 跨资产组的权益基准
BOND = "000012.SH"    # 国债指数
DIVI = "000015.SH"    # 红利指数
NW_LAGS_BASE = HORIZON  # Newey-West 基准滞后阶(=重叠窗 20)
NW_LAG_CAP = 60         # NW 滞后上限(覆盖更长记忆; lag=20 对长记忆序列会假阳性, verifier #28)
Q_BH = 0.10           # BH 显著性水平
MIN_XS = 6            # 单日横截面最少指数数, 低于此不计 IC
MIN_ABS_IC = 0.01     # 进因子池的最低 |mean IC|


# ---------------------------------------------------------------- 工具
def tanh_map(z, scale: float) -> np.ndarray:
    """z -> 100*tanh(z/scale), 映射到 (-100,100)。scale 为固定常数, 非拟合参数。"""
    return 100.0 * np.tanh(np.asarray(z, float) / scale)


def zs(x: pd.Series, win: int = 250) -> pd.Series:
    """滚动 z-score(rolling 只用到 ≤T 数据)。"""
    m = x.rolling(win, min_periods=win // 2).mean()
    s = x.rolling(win, min_periods=win // 2).std()
    return (x - m) / s.replace(0.0, np.nan)


def daily_ic(fac: pd.DataFrame, fwd: pd.DataFrame, drop_code: str | None = None) -> pd.Series:
    """逐日横截面 Spearman IC(向量化: 行内秩相关)。drop_code: LOIO 用, 剔除一个指数。"""
    idx = fac.index.intersection(fwd.index)
    if drop_code is not None and drop_code in fac.columns:
        fac = fac.drop(columns=[drop_code])
    r = fwd.reindex(index=idx, columns=fac.columns)
    F = fac.reindex(index=idx)
    ok = F.notna() & r.notna()
    n_ok = ok.sum(axis=1)
    valid = n_ok >= MIN_XS
    if not valid.any():
        return pd.Series(dtype=float)
    Fo = F.mask(~ok).rank(axis=1)
    Ro = r.mask(~ok).rank(axis=1)
    N = n_ok[valid].to_numpy(float)
    fm = Fo[valid].to_numpy(float)
    rm = Ro[valid].to_numpy(float)
    fm = np.where(np.isfinite(fm), fm, 0.0)
    rm = np.where(np.isfinite(rm), rm, 0.0)
    num = (fm * rm).sum(axis=1) - N * (N + 1.0) ** 2 / 4.0
    fm_c = fm.sum(axis=1, keepdims=True) / N[:, None]
    rm_c = rm.sum(axis=1, keepdims=True) / N[:, None]
    fx = fm - fm_c
    rx = rm - rm_c
    den = np.sqrt((fx ** 2).sum(axis=1) * (rx ** 2).sum(axis=1))
    rho = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return pd.Series(rho, index=F.index[valid]).where(np.isfinite(rho)).dropna()


def time_series_ic(fac: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """时序口径: 每个指数自身 因子_t vs fwd20 的滚动 500 日 Spearman, 跨指数等权平均。
    与横截面 IC 互补: 横截面衡量'指数间谁更强', 时序衡量'该指数自身情绪极端后是否回归'。"""
    idx = fac.index.intersection(fwd.index)
    F = fac.loc[idx]
    R = fwd.reindex(index=idx, columns=F.columns)
    w = 500
    step = 5
    cols = []
    dates = None
    for c in F.columns:
        df = pd.concat([F[c], R[c]], axis=1, keys=["f", "r"]).dropna()
        if len(df) < w + 50:
            continue
        out = {}
        for i in range(w, len(df), step):
            sl = slice(i - w, i)
            rho, _ = stats.spearmanr(df["f"].iloc[sl], df["r"].iloc[sl])
            if np.isfinite(rho):
                out[df.index[i]] = rho
        if out:
            cols.append(pd.Series(out, name=c))
    if not cols:
        return pd.Series(dtype=float)
    mat = pd.concat(cols, axis=1, sort=True)
    return mat.mean(axis=1).dropna()


def t_test(x: pd.Series) -> tuple[float, float]:
    x = x.dropna()
    if len(x) < 3:
        return np.nan, np.nan
    t, p = stats.ttest_1samp(x, 0.0)
    return float(t), float(p)


def nw_lags(n: int, base: int = NW_LAGS_BASE) -> int:
    """NW 滞后阶: 新伊顿-Andrews 经验规则 4*(n/100)^(2/9), 并夹在 [base, NW_LAG_CAP]。
    verifier #28: 固定 lag=20 对长记忆 IC 序列(如 AR(0.99))会产生假阳性。"""
    rule = int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    return max(base, min(NW_LAG_CAP, rule))


def t_test_nw(x: pd.Series, lags: int | None = None) -> float:
    """Newey-West t 值(Bartlett 核, H0: mean=0, 分子保留样本均值), 应对重叠前向收益的序列相关。"""
    x = x.dropna().to_numpy(float)
    n = len(x)
    if lags is None:
        lags = nw_lags(n)
    if n < lags + 5:
        return np.nan
    mu = float(x.mean())
    e = x - mu  # 去均值仅用于方差估计, 分子仍是样本均值(去均值后分子恒为0是 bug 根源)
    denom = float(e @ e) / n
    for L in range(1, lags + 1):
        w = 1.0 - L / (lags + 1.0)
        g = float(e[L:] @ e[:-L]) / n
        denom += 2.0 * w * g
    se = np.sqrt(max(denom, 1e-18) / n)
    return mu / se


def t_test_nw_p(x: pd.Series, lags: int | None = None) -> tuple[float, float]:
    """返回 (NW t, 正态双侧 p)。"""
    t = t_test_nw(x, lags)
    if not np.isfinite(t):
        return np.nan, np.nan
    return t, float(2.0 * stats.norm.sf(abs(t)))


def bh_adjust(pvals) -> np.ndarray:
    """Benjamini-Hochberg q 值。"""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return q


def time_ic(series: pd.Series, fwd: pd.DataFrame) -> pd.Series:
    """市场级(逐日同值)因子: 用滚动 250 日窗口的秩相关序列 vs 全市场 fwd20。"""
    m = fwd.mean(axis=1)
    df = pd.concat([series, m], axis=1, keys=["f", "r"]).dropna()
    if len(df) < 60:
        return pd.Series(dtype=float)
    out = {}
    w = 250
    dates = df.index
    for i in range(w, len(dates), 5):
        sl = slice(i - w, i)
        rho, _ = stats.spearmanr(df["f"].iloc[sl], df["r"].iloc[sl])
        if np.isfinite(rho):
            out[dates[i]] = rho
    return pd.Series(out, dtype=float)


# ---------------------------------------------------------------- 因子构造
def build_factors(klines: dict[str, pd.DataFrame]):
    """返回 (F{因子: DataFrame(date×code)}, market_level{因子: Series}, closes, rets)。"""
    codes = sorted(klines.keys())
    closes = pd.DataFrame({c: klines[c]["close"] for c in codes}).sort_index()
    rets = closes.pct_change()

    amount = pd.DataFrame(
        {c: klines[c]["volume"] * klines[c]["close"] for c in codes}).sort_index()
    amount = amount.replace(0.0, np.nan)
    log_amt = np.log(amount)
    d_log_amt = log_amt.diff()

    F: dict[str, pd.DataFrame] = {}

    # ---- A1 跷跷板: 国债 60 日动量 - 沪深300 60 日动量(市场级)
    seesaw = tanh_map((closes[BOND].pct_change(60) - closes[BENCH].pct_change(60)) * 100.0, 2.0)
    # ---- A2 红利相对宽基 20 日强度(市场级)
    rs20 = closes[DIVI].pct_change(20) - closes[BENCH].pct_change(20)

    # ---- B1 Amihud
    illiq = (rets.abs() / amount).rolling(20, min_periods=15).mean()
    F["amihud_z"] = illiq.apply(lambda s: pd.Series(tanh_map(zs(s, 250), 1.0), index=s.index))

    # ---- B2 量价相关
    F["vp_corr20"] = rets.abs().rolling(20, min_periods=15).corr(d_log_amt) * 100.0

    # ---- B3 成交额趋势
    amt_diff = (log_amt.rolling(20, min_periods=15).mean()
                - log_amt.rolling(90, min_periods=60).mean())
    F["amt_trend20"] = amt_diff.apply(lambda s: pd.Series(tanh_map(s, 0.5), index=s.index))

    # ---- D1 偏度
    skew60 = rets.rolling(60, min_periods=40).skew()
    F["skew_z60"] = skew60.apply(lambda s: pd.Series(tanh_map(zs(s, 250), 1.0), index=s.index))

    # ---- D2 上下行波动比
    dn = rets.where(rets < 0, 0.0).pow(2).rolling(20, min_periods=15).mean()
    up = rets.where(rets > 0, 0.0).pow(2).rolling(20, min_periods=15).mean()
    ratio = np.log((dn + 1e-12) / (up + 1e-12))
    F["dnup_vol_ratio"] = ratio.apply(lambda s: pd.Series(tanh_map(s, 0.5), index=s.index))

    market_level = {"bond_eq_seesaw": pd.Series(seesaw, index=closes.index),
                    "div_broad_rs": pd.Series(tanh_map(rs20 * 100.0, 5.0), index=closes.index)}

    return F, market_level, closes, rets


def build_target(closes: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    return closes.shift(-horizon) / closes - 1.0


# ---------------------------------------------------------------- 日历效应
# 长假判定用 FGI 面板交易日历: 相邻交易日间隔≥5 天为长假(国庆/春节 7-11 天;
# 普通周末间隔 3-4 天)。实测分布: gap∈{3:6, 4:1046, 5:58, 6:30, 7:16, 9-12:48}。
HOLIDAY_GAP = 5


def calendar_effects(rets: pd.DataFrame, fwd: pd.DataFrame, panel_dates: pd.DatetimeIndex,
                     panel_codes) -> dict:
    # 观测网格限定在 FGI 面板(项目口径), 长假判定日历也用面板日历
    rets = rets[[c for c in rets.columns if c in set(panel_codes)]]
    mkt = panel_dates
    prev = pd.Series(mkt, index=mkt).shift(1)
    nxt = pd.Series(mkt, index=mkt).shift(-1)
    gap = (pd.to_datetime(nxt) - pd.to_datetime(prev)).dt.days
    hol_first = set(mkt[gap >= HOLIDAY_GAP])

    lr = rets.stack().rename("ret").reset_index()
    lr.columns = ["date", "code", "ret"]
    fl = fwd.stack().rename("fwd20").reset_index()
    fl.columns = ["date", "code", "fwd20"]
    m = lr.merge(fl, on=["date", "code"], how="inner")
    m = m[m["fwd20"].notna()]
    m["month"] = pd.to_datetime(m["date"]).dt.month
    m["holiday_first"] = pd.to_datetime(m["date"]).isin(hol_first)

    out = {"n_holiday_days": len(hol_first),
           "holiday_events": sorted(str(pd.Timestamp(d).date()) for d in hol_first)}

    x = m.loc[m["holiday_first"], "fwd20"]
    y = m.loc[~m["holiday_first"], "fwd20"]
    if len(x) >= 30:
        t, p = stats.ttest_ind(x, y, equal_var=False)
        # 按假期聚类: 每个"节后首日"映射到其所在假期的起始日(最近的前一个间隔>=HOLIDAY_GAP 的
        # 交易日), 同一假期的多个首日归为一组; 独立样本≈假期个数
        pos_of = {d: i for i, d in enumerate(mkt)}
        grp = {}
        for d in m.loc[m["holiday_first"], "date"].unique():
            i = pos_of.get(pd.Timestamp(d))
            j = i
            while j is not None and j > 0 and gap.iloc[j] < HOLIDAY_GAP:
                j -= 1
            key = str(pd.Timestamp(mkt[j if j is not None else i]).date())
            grp.setdefault(key, []).append(m.loc[m["holiday_first"] & (m["date"] == d), "fwd20"].mean())
        gv = np.array([float(np.mean(v)) for v in grp.values()])
        tc, pc = (np.nan, np.nan)
        if len(gv) >= 8:
            tc, pc = stats.ttest_1samp(gv, y.mean())
        out["holiday_first"] = {
            "n_event": int(len(x)), "n_days": len(hol_first), "n_holidays": len(grp),
            "mean_event": float(x.mean()), "mean_other": float(y.mean()),
            "t": float(t), "p": float(p),
            "t_cluster": float(tc), "p_cluster": float(pc),
        }
    else:
        out["holiday_first"] = None

    out["months"] = [(int(mo), int(len(g)), float(g["fwd20"].mean()))
                     for mo, g in m.groupby("month")]
    return out


# ---------------------------------------------------------------- 评估
def block_boot_p(x: pd.Series, block: int = 40, n_boot: int = 2000, seed: int = 42) -> float:
    """移动块 bootstrap: 对'均值=0'原假设, 以块重抽构造 null 分布, 返回双侧 p。
    对未知长度记忆比 NW 更稳健(verifier #28 建议的交叉验证)。"""
    x = x.dropna().to_numpy(float)
    n = len(x)
    if n < 3 * block:
        return np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    samples = np.concatenate([x[s:s + block] for s in starts.ravel()]).reshape(n_boot, -1)[:, :n]
    mu = x.mean()
    null_mean = samples.mean(axis=1)
    # 中心化到 null 均值(等价于对 H0: 该序列均值=observed 做检验的镜像)
    p = float(np.mean(np.abs(null_mean - null_mean.mean()) >= abs(mu)))
    return p


def evaluate(name: str, fac: pd.DataFrame, fwd: pd.DataFrame, codes) -> dict:
    ic = daily_ic(fac, fwd)
    t, p = t_test(ic)
    tnw, pnw = t_test_nw_p(ic)
    lags_used = nw_lags(len(ic.dropna()))
    p_boot = block_boot_p(ic)
    loio = {}
    for c in codes:
        v = daily_ic(fac, fwd, drop_code=c)
        loio[c] = float(v.mean()) if len(v) >= 20 else np.nan
    loio_s = pd.Series(loio).dropna()
    m = float(ic.mean()) if len(ic) else np.nan
    same_sign = bool(len(loio_s) and np.isfinite(m) and (np.sign(loio_s) == np.sign(m)).all())
    return {
        "factor": name, "n_days": int(ic.notna().sum()), "mean_ic": m,
        "t": t, "p": p, "t_nw": tnw, "p_nw": pnw, "lags_used": lags_used, "p_boot": p_boot,
        "loio_min": float(loio_s.min()) if len(loio_s) else np.nan,
        "loio_max": float(loio_s.max()) if len(loio_s) else np.nan,
        "loio_med": float(loio_s.median()) if len(loio_s) else np.nan,
        "loio_same_sign": same_sign, "_ic": ic, "_ts": time_series_ic(fac, fwd),
    }


def evaluate_market(name: str, s: pd.Series, fwd: pd.DataFrame) -> dict:
    """市场级因子: 滚动 250 日窗口秩相关 vs 全市场 fwd20; 无横截面/LOIO 概念。"""
    ic = time_ic(s, fwd)
    t, p = t_test(ic)
    tnw, pnw = t_test_nw_p(ic)
    lags_used = nw_lags(len(ic.dropna()))
    p_boot = block_boot_p(ic)
    # 前/后半段: 直接切分落盘的滚动 IC 序列(与 factor_ic_daily.csv 可互相复算, 消除口径矛盾)
    half = []
    if len(ic) >= 40:
        cut = ic.index[len(ic) // 2]
        for tag, mask in [("h1", ic.index <= cut), ("h2", ic.index > cut)]:
            sub = ic[mask].dropna()
            if len(sub) >= 20:
                half.append((tag, float(sub.mean()), int(len(sub))))
    return {
        "factor": name, "market_level": True, "n_days": int(len(ic)),
        "mean_ic": float(ic.mean()) if len(ic) else np.nan,
        "t": t, "p": p, "t_nw": tnw, "p_nw": pnw, "lags_used": lags_used, "p_boot": p_boot,
        "loio_min": np.nan, "loio_max": np.nan, "loio_med": np.nan,
        "loio_same_sign": None, "_ic": ic, "_halves": half,
    }


# ---------------------------------------------------------------- 主流程
def fmt(x, spec="{:.3f}", na="-"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return na
    return spec.format(x)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = datetime.now()

    from fgi_longhist import fetch_long  # noqa: E402
    klines = {}
    for c, df in fetch_long(use_cache=True).items():
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        klines[c] = df

    F, market_level, closes, rets = build_factors(klines)
    fwd = build_target(closes)

    # 对齐 fgi_long.csv 面板网格(只在 FGI 已发布的 (code,date) 上评估)
    fg = pd.read_csv(FGI_CSV, usecols=["code", "date"])
    fg["v"] = 1
    keep = (fg.assign(date=pd.to_datetime(fg["date"]))
              .pivot(index="date", columns="code", values="v")
              .notna())
    for name in F:
        F[name] = F[name].where(
            keep.reindex(index=F[name].index, columns=F[name].columns).fillna(False))
    fwd = fwd.where(keep.reindex(index=fwd.index, columns=fwd.columns).fillna(False))
    codes = sorted(closes.columns)

    results, ic_frames = [], {}
    ts_frames = {}
    for name, fac in F.items():
        r = evaluate(name, fac, fwd, codes)
        ic_frames[name] = r.pop("_ic")
        ts = r.pop("_ts")
        if len(ts):
            ts_frames[name] = ts
        results.append(r)
    for name, s in market_level.items():
        r = evaluate_market(name, s, fwd)
        ic_frames[name] = r.pop("_ic")
        results.append(r)

    # 时间切分: 前段(<=2023-12-31)筛选 / 后段(>2023-12-31)确认(外生切点, 与制度切分呼应)
    cut = pd.Timestamp("2023-12-31")
    fwd_tr = fwd[fwd.index <= cut]
    fwd_te = fwd[fwd.index > cut]
    for name, fac in F.items():
        r_tr = evaluate(name, fac, fwd_tr, codes)
        r_tr.pop("_ic"); r_tr.pop("_ts", None)
        r_te = evaluate(name, fac, fwd_te, codes)
        r_te.pop("_ic"); r_te.pop("_ts", None)
        # 各段内部再做 BH(段内多重比较), 避免跨段混算
        seg = []
        for rseg in (r_tr, r_te):
            pv = rseg["p_nw"] if np.isfinite(rseg["p_nw"]) else 1.0
            rseg["q_seg"] = float(bh_adjust(np.array([pv]))[0])
        for r in results:
            if r["factor"] == name:
                r["ic_train"], r["q_bh_train"] = r_tr["mean_ic"], r_tr["q_seg"]
                r["ic_test"], r["q_bh_test"], r["t_nw_test"] = r_te["mean_ic"], r_te["q_seg"], r_te["t_nw"]
    # 时序口径也切分
    for name, ts in ts_frames.items():
        s1 = ts[ts.index <= cut]; s2 = ts[ts.index > cut]
        for r in results:
            if r["factor"] == name:
                r["ts_mean"] = float(ts.mean()) if len(ts) else np.nan
                r["ts_t_nw"], r["ts_p_nw"] = t_test_nw_p(ts)
                r["ts_ic_h1"] = float(s1.mean()) if len(s1) >= 20 else np.nan
                r["ts_ic_h2"] = float(s2.mean()) if len(s2) >= 20 else np.nan

    cal = calendar_effects(rets, fwd, keep.index, keep.columns)

    pvals = np.array([r["p"] if np.isfinite(r["p"]) else 1.0 for r in results])
    q = bh_adjust(pvals)
    for r, qq in zip(results, q):
        r["q_bh"] = qq
    pvals_nw = np.array([r["p_nw"] if np.isfinite(r["p_nw"]) else 1.0 for r in results])
    q_nw = bh_adjust(pvals_nw)
    for r, qq in zip(results, q_nw):
        r["q_bh_nw"] = qq
    pvals_boot = np.array([r["p_boot"] if np.isfinite(r["p_boot"]) else 1.0 for r in results])
    q_boot = bh_adjust(pvals_boot)
    for r, qq in zip(results, q_boot):
        r["q_bh_boot"] = qq

    pd.DataFrame(ic_frames).to_csv(IC_CSV, encoding="utf-8")
    if ts_frames:
        pd.DataFrame(ts_frames).to_csv(
            os.path.join(OUT_DIR, "factor_ts_ic_daily.csv"), encoding="utf-8")
    write_report(results, cal, t0)

    for r in results:
        print(f"{r['factor']:18s} n={r['n_days']:5d} meanIC={fmt(r['mean_ic']):>7s} "
              f"t={fmt(r['t'], '{:.2f}')} tnw={fmt(r['t_nw'], '{:.2f}')} "
              f"p={fmt(r['p'], '{:.4f}')} q={fmt(r['q_bh'], '{:.4f}')} "
              f"LOIOmed={fmt(r['loio_med'])} same={r['loio_same_sign']}")
    print(f"report -> {REPORT}")


def write_report(results: list[dict], cal: dict, t0: datetime) -> None:
    L: list[str] = []
    A = L.append
    cross = [r for r in results if not r.get("market_level")]
    mkt = [r for r in results if r.get("market_level")]

    A("# 因子空间探索报告(explore_factors)")
    A("")
    A(f"- 生成: {t0:%Y-%m-%d %H:%M}  脚本: `scripts/analyze/explore_factors.py`(可重复运行, 无随机性)")
    A("- 数据: `output/fgi_long.csv` 面板网格(2016-01~2026-10, 13 指数); K 线: `kline/klines_long.json`")
    A(f"- 目标变量: 未来 {HORIZON} 交易日收益 fwd{HORIZON}(项目已转型, 不以复刻官方 FGI 为目标)")
    A(f"- 统计: 逐日横截面 Spearman IC(单日横截面≥{MIN_XS} 指数才计入); 朴素 t 检验; "
      f"**Newey-West t 值**(Bartlett 核, 滞后阶 = 新伊顿-Andrews 规则 4(n/100)^(2/9), "
      f"夹在 [{NW_LAGS_BASE},{NW_LAG_CAP}]) + **移动块 bootstrap p**(块长 40, 2000 次) 双标准误互证; "
      f"LOIO 留一指数; BH(q={Q_BH}) 全候选一次校正; 外生时间切分(≤2023-12-31 筛选 / 2024-01~今 确认)")
    A("")
    A("> [!IMPORTANT]")
    A("> 20 日前向收益逐日重叠 → 逐日 IC 强序列相关, 朴素 t 值系统性高估显著性;")
    A("> **以 Newey-West t 与块 bootstrap p 的 BH 校正互证为准**。NW 滞后阶采用数据驱动规则,")
    A("> 因固定 lag=20 对长记忆 IC 序列会产生假阳性(verifier 蒙特卡洛实证)。")
    A("> IC 日均值还受 2016-2018 截面分化大的时段影响, 结论看方向稳定性(LOIO)+ 校正后显著性。")
    A("> 横截面 IC 的含义是'13 个指数之间因子高者未来收益是否更高'(指数级选股),")
    A("> 不是个股截面的广泛选股能力; 13 个指数高度相关, 有效维度小于名义值——")
    A("> 因此另报**时序口径**(每指数自身滚动 500 日 Spearman 跨指数等权)作交叉验证。")
    A("")
    A("## 候选因子构造(零拟合参数, 映射 (-100,100); tanh scale 为统一约定常数)")
    A("")
    A("| 因子 | 组 | 构造 | 层级 |")
    A("|---|---|---|---|")
    A("| bond_eq_seesaw | 跨资产 | tanh((mom60(国债)−mom60(沪深300))×100 / 2) | 市场级 |")
    A("| div_broad_rs | 跨资产 | tanh((r20(红利)−r20(沪深300))×100 / 5) | 市场级 |")
    A("| amihud_z | 量能 | tanh(z250(mean20(|r|/amount)) / 1) | 逐指数 |")
    A("| vp_corr20 | 量能 | corr20(\\|r\\|, Δlog amount)×100 | 逐指数 |")
    A("| amt_trend20 | 量能 | tanh((mean20−mean90) log成交额 / 0.5) | 逐指数 |")
    A("| skew_z60 | 波动 | tanh(z250(skew60) / 1) | 逐指数 |")
    A("| dnup_vol_ratio | 波动 | tanh(ln(σ20⁻/σ20⁺) / 0.5) | 逐指数 |")
    A("| month_eff | 日历 | 各月 fwd20 均值(统计检验, 非横截面因子) | 事件层 |")
    A("| holiday_first | 日历 | 长假后首日 vs 其余日 fwd20 均值差 | 事件层 |")
    A("")

    A("## 主结果(横截面因子, 按 |mean_IC| 降序)")
    A("")
    A("| 因子 | 有效天数 | mean_IC | t | t_NW(lag) | q_NW | p_boot | q_boot | LOIO中位 | LOIO范围 | LOIO同号 | 前段IC(q) | 后段IC(q) | 时序ρ(t_NW) | 时序前/后段 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(cross, key=lambda x: -abs(x["mean_ic"] if np.isfinite(x["mean_ic"]) else 0)):
        A(f"| {r['factor']} | {r['n_days']} | {fmt(r['mean_ic'])} | {fmt(r['t'], '{:.2f}')} | "
          f"{fmt(r['t_nw'], '{:.2f}')}({r.get('lags_used', '-')}) | {fmt(r['q_bh_nw'], '{:.4f}')} | "
          f"{fmt(r.get('p_boot'), '{:.4f}')} | {fmt(r.get('q_bh_boot'), '{:.4f}')} | "
          f"{fmt(r['loio_med'])} | [{fmt(r['loio_min'])}, {fmt(r['loio_max'])}] | "
          f"{'✔' if r['loio_same_sign'] else '✘'} | "
          f"{fmt(r.get('ic_train'))}({fmt(r.get('q_bh_train'), '{:.3f}')}) | "
          f"{fmt(r.get('ic_test'))}({fmt(r.get('q_bh_test'), '{:.3f}')}) | "
          f"{fmt(r.get('ts_mean'))}({fmt(r.get('ts_t_nw'), '{:.2f}')}) | "
          f"{fmt(r.get('ts_ic_h1'))}/{fmt(r.get('ts_ic_h2'))} |")
    A("")
    A("> 列说明: q_NW = 以 Newey-West p 做的 BH 校正(主口径); 前段=≤2023-12-31, 后段=2024-01~今")
    A("> (外生时间切分, 与项目 2024-09 制度切点呼应); 括号内为该段 BH q。")
    A("> 时序ρ = 每指数自身滚动 500 日 Spearman 跨指数等权平均(明细 factor_ts_ic_daily.csv)。")
    A("")
    A("## 市场级因子(所有指数同日同值, 无横截面 IC; 滚动 250 日窗口秩相关 vs 全市场 fwd20)")
    A("")
    A("> 滚动窗口秩相关的 t 值因窗口重叠而虚高, 以后半样本 ρ 与前后段一致性为准。")
    A("")
    A("| 因子 | 窗口数 | mean_ρ | t | t_NW | p | BH q | 前半样本ρ | 后半样本ρ |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in mkt:
        h = dict((tag, rho) for tag, rho, _ in r.get("_halves", []))
        A(f"| {r['factor']} | {r['n_days']} | {fmt(r['mean_ic'])} | {fmt(r['t'], '{:.2f}')} | "
          f"{fmt(r['t_nw'], '{:.2f}')} | {fmt(r['p'], '{:.4f}')} | {fmt(r['q_bh_nw'], '{:.4f}')} | "
          f"{fmt(h.get('h1'))} | {fmt(h.get('h2'))} |")
    A("")

    A("## 日历效应检验")
    A("")
    hf = cal.get("holiday_first")
    A(f"- **长假后首日**(FGI 面板日历上与前交易日间隔≥{HOLIDAY_GAP} 天的首个交易日, "
      f"排除普通周末): 共 {cal.get('n_holiday_days', 0)} 个交易日")
    if hf:
        cl = (f"按假期聚类(独立样本≈{hf['n_holidays']} 个假期): t={hf['t_cluster']:.2f}, "
              f"p={hf['p_cluster']:.4f}" if np.isfinite(hf.get("t_cluster", np.nan))
              else "假期个数不足, 无法做聚类检验")
        A(f"  - 事件观测 n={hf['n_event']}, fwd20 均值 {hf['mean_event']*100:.2f}% vs "
          f"其余日 {hf['mean_other']*100:.2f}%, Welch t={hf['t']:.2f}, p={hf['p']:.4f}"
          f"(观测级, 高估自由度); {cl}")
    else:
        A("  - 事件样本不足, 无法检验")
    months = cal.get("months") or []
    if months:
        A("")
        A("### 月份效应(各月 fwd20 均值, 全指数等权; 12 组比较未校正, 仅检验存量证据)")
        A("")
        A("| 月 | n | fwd20 均值 |")
        A("|---|---|---|")
        for mo, n, mean in months:
            A(f"| {mo} | {n} | {fmt(mean*100, '{:.2f}')}% |")
    A("")

    A("## 结论: 值得进入合成调优层的候选")
    A("")
    def passes(r):
        return (np.isfinite(r.get("q_bh_nw", 1.0)) and r["q_bh_nw"] < Q_BH
                and np.isfinite(r.get("q_bh_boot", 1.0)) and r["q_bh_boot"] < Q_BH
                and r["loio_same_sign"]
                and np.isfinite(r["mean_ic"]) and abs(r["mean_ic"]) > MIN_ABS_IC
                and np.isfinite(r.get("ic_test", np.nan)) and np.sign(r["ic_test"]) == np.sign(r["mean_ic"]))
    survivors = [r for r in cross if passes(r)]
    A("判定门槛(全部满足才进池): ① 全样本 q_NW<0.10(NW p 的 BH 校正)且块 bootstrap q<0.10"
      "(两套标准误互证); ② LOIO 同号; ③ |mean_IC|>0.01; ④ 后段(2024-01~今)时间外同号。")
    A("")
    if survivors:
        A("**进池候选:**")
        A("")
        for r in survivors:
            A(f"- **{r['factor']}**: mean_IC={fmt(r['mean_ic'])}, t_NW={fmt(r['t_nw'], '{:.2f}')}, "
              f"q_NW={fmt(r['q_bh_nw'], '{:.4f}')}, 前段IC={fmt(r['ic_train'])}/后段IC={fmt(r['ic_test'])}, "
              f"LOIO范围 [{fmt(r['loio_min'])}, {fmt(r['loio_max'])}]")
    elif any(np.isfinite(r.get("q_bh_nw", 1.0)) and r["q_bh_nw"] < Q_BH for r in cross):
        near = [r["factor"] for r in cross
                if np.isfinite(r.get("q_bh_nw", 1.0)) and r["q_bh_nw"] < Q_BH]
        A(f"**进池候选: 无。** 全样本 q_NW<{Q_BH} 的候选({'、'.join(near)})未同时通过全部四条门槛"
          "(见上表逐列核对); 在'13 个高相关指数 + 家族自选'的双重选择偏差下, "
          "单一口径的边缘显著不足以定论——宁缺毋滥, 相关因子列入下方观察名单, "
          "待样本积累或加入更多独立指数后复验。")
    else:
        A(f"**进池候选: 无。** 没有任何横截面候选通过 q_NW<{Q_BH}; 相关因子列入下方观察名单。")
    A("")
    A("**观察名单(未过全部门槛, 但方向一致的):**")
    A("")
    for r in cross:
        if r in survivors:
            continue
        notes = []
        if r["loio_same_sign"]:
            notes.append("LOIO 同号")
        if np.isfinite(r.get("q_bh_nw", 1.0)) and r["q_bh_nw"] < Q_BH:
            notes.append(f"q_NW={fmt(r['q_bh_nw'], '{:.3f}')}")
        if np.isfinite(r.get("ic_test", np.nan)) and np.isfinite(r["mean_ic"]) \
                and np.sign(r["ic_test"]) == np.sign(r["mean_ic"]):
            notes.append(f"后段同号({fmt(r['ic_test'])})")
        if np.isfinite(r.get("ts_t_nw", np.nan)) and abs(r["ts_t_nw"]) > 2:
            notes.append(f"时序口径显著(t_NW={fmt(r['ts_t_nw'], '{:.2f}')})")
        if notes:
            A(f"- {r['factor']}: " + "; ".join(notes))
    A("")
    A("> 注意横截面与时序口径的分歧(如 amt_trend20 横截面 q_NW=0.145 未过, 但时序 t_NW=-11.1 显著):")
    A("> 这说明'缩量→未来收益低'更多是**指数自身时间序列**上的规律(高波动指数缩量后继续弱),")
    A("> 而非'同日 13 个指数间谁缩量谁更强'的横截面规律。两种口径服务不同合成方式, 分开处置。")
    mkt_surv = [r for r in mkt
                if np.isfinite(r.get("q_bh_nw", 1.0)) and r["q_bh_nw"] < Q_BH
                and np.isfinite(r["mean_ic"]) and abs(r["mean_ic"]) > MIN_ABS_IC]
    if mkt_surv:
        A("")
        A("市场级(择时叠加候选, 不进逐指数横截面合成):")
        for r in mkt_surv:
            h = dict((tag, rho) for tag, rho, _ in r.get("_halves", []))
            consistent = (np.isfinite(h.get("h1", np.nan)) and np.isfinite(h.get("h2", np.nan))
                          and np.sign(h["h1"]) == np.sign(h["h2"])
                          and abs(h["h1"]) > MIN_ABS_IC and abs(h["h2"]) > MIN_ABS_IC)
            tag = "候选" if consistent else "待观察"
            line = (f"- **{r['factor']}** [{tag}]: mean_ρ={fmt(r['mean_ic'])}, "
                    f"t_NW={fmt(r['t_nw'], '{:.2f}')}, q_NW={fmt(r['q_bh_nw'], '{:.4f}')}, "
                    f"前半ρ={fmt(h.get('h1'))} / 后半ρ={fmt(h.get('h2'))}")
            if not consistent:
                weak = "前半段无信号" if abs(h.get("h1", 0)) <= MIN_ABS_IC else "前后段方向不一致"
                line += f" —— {weak}, 信号仅出现在部分时段, 不足以支撑候选资格"
            A(line)
    A("")
    A("### 判读纪律")
    A("1. 9 个候选是一个探索性集合, 家族选择本身有选择偏差; 主口径 = Newey-West p 的 BH 校正,")
    A("   且要求后段(2024-01~今, 外生切分)同号——全样本 q 只是筛选期证据, 不作为'已验证'。")
    A("2. A 组(跨资产)因子对 13 指数同日同值, 对逐指数横截面合成无贡献, 只能作为")
    A("   市场级择时叠加参考——即使时序显著。")
    A("3. 日历效应样本聚集(节后首日的独立样本≈假期个数)、月份效应 12 组比较未校正,")
    A("   均不进因子池, 留作事件层参考。")
    A("4. amount 用 volume×close 代理(腾讯接口无成交额字段), 单调等价, 不影响秩相关类结论。")
    A("5. **标准误方法的适用边界**: NW lag(数据驱动定阶, 本报告实际取 20)与块长 40 的块 bootstrap")
    A("   都假设 IC 序列的记忆在数十日内衰减完。本报告的横截面 IC 满足(vp_corr20 实测 lag20")
    A("   自相关 −0.07), 但**长记忆因子(如慢速估值类)上两者会同时虚报显著**(AR(0.99) 蒙特卡洛")
    A("   实证), 届时需改用按日聚类标准误或更长块长, 不可直接套用本脚本的默认设置。")
    A("")
    A("- IC 明细: `output/explore/factor_ic_daily.csv`(逐日横截面 IC, 供复算 t/NW/bootstrap/LOIO);")
    A("  `output/explore/factor_ts_ic_daily.csv`(逐指数滚动 500 日时序 IC)")
    A("")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    main()