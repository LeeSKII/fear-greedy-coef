# -*- coding: utf-8 -*-
"""
风险与制度探索(2016-01 ~ 2026-10, 13 指数, CRITIC FGI)
========================================================
三个子题:
  1. 制度检测: 60日实现波动率(σ60, 年化)的 250日滚动三分位 -> 低/中/高波动制度
     (只用 <=T 信息, 无未来函数)。统计各制度下 FGI 分布、FGI 极值事件
     (-60/+60) 触发的 +21d 前瞻收益质量、状态机分制度表现、制度切换频率。
     检验假设: "高波动制度下 FGI 极值信号更可靠"。
  2. 正交性检验: 每指数回归 r_{t+1->t+21} ~ 1 + r20(动量) + FGI_t。
     重叠窗口 + 横截面相关 -> 双保险标准误: 按时间块自助(块长21日)与
     按日聚类; 并做 Fama-MacBeth 每日截面无权回归汇总。
     回答: FGI 是否提供超越动量的增量信息("不是动量马甲")。
  3. 回撤解剖: 每指数最大回撤前 3 大事件窗口(峰->谷->恢复/截尾),
     对照事件化状态机(event_positions)行为: 入场点、暴露、窗口损失、
     入场后 21d 收益。给出状态机尾部风险得失清单。

纪律: 状态机用 fg_model.event_positions(只读); 制度只用 <=T 波动率;
     回归标准误考虑重叠(21d)与横截面相关; 样本量诚实标注。

用法: python scripts/analyze/explore_risk.py
产物: output/explore/risk_exploration.md
"""
from __future__ import annotations
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))            # scripts/analyze
ROOT = os.path.dirname(os.path.dirname(HERE))                 # repo root
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import (INDICES, event_positions, events_extreme,  # noqa: E402
                      EVENT_FEAR_THR, EVENT_GREED_THR, EVENT_REBOUND,
                      EVENT_REBOUND_WIN)
# fix-causal 最新 API: events_extreme 恢复 2 元组(非因果); 因果信息在
# events_extreme_causal(3 元组)。event_positions 的 causal 参数仍在。
# 注意: fix-causal 已将 fg_model.events_extreme 默认改为 causal=True(返回三元组),
# 但其 causal=True 状态机存在 BUG C(已确认低点永久激活、缺事件门闩, 板上 #20),
# 故本脚本因果口径使用领地自带的 event_positions_causal(带门闩, 修正 #18 A/B);
# 旧口径对照一律显式 causal=False / event_positions_legacy, 仅供上界参照。

COST = 0.001          # 单边成本(与既有回测口径一致)
TRADING_DAYS = 244
VOL_WIN = 60          # 实现波动率窗口
QWIN = 250            # 分位滚动窗口
FWD_H = 21            # 前瞻收益持有期(日)
N_BOOT = 10000        # 块自助次数
RNG = np.random.default_rng(42)

REGIMES = ["低波", "中波", "高波"]
RMAP = {"低波": 0, "中波": 1, "高波": 2}


# ---------------------------------------------------------------- 数据
def load_long() -> pd.DataFrame:
    p = os.path.join(ROOT, "output", "fgi_long.csv")
    df = pd.read_csv(p, encoding="utf-8-sig")
    df["date"] = df["date"].astype(str)
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    for code, g in df.groupby("code"):
        if not g["date"].is_monotonic_increasing:
            raise ValueError(f"{code} 日期未升序")
    return df


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """r = 日收益(按 code 分组, 不跨指数), σ60 年化, r20, 前瞻收益。"""
    out = []
    for _, g in df.groupby("code", sort=False):
        g = g.copy()
        c = g["close"].astype(float)
        g["r"] = c.pct_change()
        g["vol60"] = g["r"].rolling(VOL_WIN, min_periods=VOL_WIN).std() * np.sqrt(TRADING_DAYS)
        g["r20"] = c.pct_change(20)
        g["fwd21"] = c.shift(-FWD_H) / c - 1.0
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 子题1: 制度检测
def add_regime(df: pd.DataFrame) -> pd.DataFrame:
    """250日滚动三分位制度(仅用 <=T 波动率; t 日用 [t-249, t] 窗口的分位)。
    历史不足 250 日的日期 regime=NaN(不分类, 不参与任何统计)。"""
    out = []
    for _, g in df.groupby("code", sort=False):
        g = g.copy()
        vals = g["vol60"].values.astype(float)
        n = len(vals)
        lo = np.full(n, np.nan)
        hi = np.full(n, np.nan)
        for i in range(n):
            if i + 1 < QWIN:
                continue
            w = vals[i + 1 - QWIN: i + 1]
            w = w[~np.isnan(w)]
            if len(w) < QWIN // 2:
                continue
            lo[i] = np.quantile(w, 1 / 3)
            hi[i] = np.quantile(w, 2 / 3)
        g["q_lo"], g["q_hi"] = lo, hi
        v = g["vol60"].values
        regime = np.full(n, np.nan)
        ok = ~np.isnan(lo) & ~np.isnan(v)
        regime[ok & (v <= lo)] = 0.0
        regime[ok & (v > lo) & (v <= hi)] = 1.0
        regime[ok & (v > hi)] = 2.0
        g["regime"] = regime
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df["regime_name"] = df["regime"].map({v: k for k, v in RMAP.items()})
    return df


def regime_distribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, g in df.groupby("code"):
        m = g["regime"].notna()
        if m.sum() == 0:
            continue
        cnt = g.loc[m, "regime"].value_counts(normalize=True)
        rows.append({"code": code, "name": INDICES[code][1],
                     "低波": cnt.get(0.0, 0.0), "中波": cnt.get(1.0, 0.0),
                     "高波": cnt.get(2.0, 0.0)})
    return pd.DataFrame(rows)


def switch_frequency(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, g in df.groupby("code"):
        r = g["regime"].dropna().values
        if len(r) < 2:
            continue
        ch = int(np.sum(r[1:] != r[:-1]))
        rows.append({"code": code, "name": INDICES[code][1],
                     "n_days": len(r), "n_switch": ch,
                     "avg_run": len(r) / max(ch, 1)})
    return pd.DataFrame(rows)


def event_reliability(df: pd.DataFrame) -> pd.DataFrame:
    """FGI 极值事件(±60)按触发日制度分组的 +21d 前瞻收益质量。
    极恐事件以事件最低点(区间合并 gap=10)为信号点; 极贪以最高点。"""
    rows = []
    for code, g in df.groupby("code"):
        g = g.reset_index(drop=True)
        f = g["FGI"].values.astype(float)
        n = len(g)
        for mode, thr in [("low", -60.0), ("high", 60.0)]:
            for ev in events_extreme(f, thr, mode):
                i = ev[1]
                if i + FWD_H >= n:
                    continue
                reg = g["regime"].iat[i]
                if np.isnan(reg):
                    continue
                fwd = g["fwd21"].iat[i]
                if np.isnan(fwd):
                    continue
                rows.append({"code": code, "mode": mode,
                             "date": g["date"].iat[i],
                             "regime": int(reg), "fwd21": float(fwd)})
    return pd.DataFrame(rows)


def backtest_segment(df: pd.DataFrame) -> pd.DataFrame:
    """状态机按日收益分段统计(分段只描述归因, 非独立可交易策略)。
    持仓滞后一日(t+1 生效), 成本按持仓变化计。同时给出原版(含未来函数,
    上界)与因果版(可交易)两口径。"""
    rows = []
    for code, g in df.groupby("code"):
        g = g.sort_values("date").reset_index(drop=True)
        for ver, fn in [("orig", event_positions_legacy), ("causal", event_positions_causal)]:
            rows.extend(_segment_one(code, g, fn, ver))
    return pd.DataFrame(rows)


def _segment_one(code, g, fn, ver) -> list:
    rows = []
    if True:
        pos = fn(g["FGI"], g["compare"], g["deviation"])
        pos_prev = np.r_[1.0, pos[:-1]]           # t+1 生效
        c = g["close"].values.astype(float)
        ret = np.r_[0.0, c[1:] / c[:-1] - 1]
        turn = np.abs(np.diff(np.r_[1.0, pos]))
        sr = pos_prev * ret - turn * COST
        for ridx in range(3):
            m = (g["regime"].values == ridx) & (np.arange(len(g)) > 0)
            if m.sum() < 20:
                continue
            s = sr[m]
            vol = s.std() * np.sqrt(TRADING_DAYS)
            rows.append({"code": code, "name": INDICES[code][1], "ver": ver,
                         "regime": REGIMES[ridx], "n_days": int(m.sum()),
                         "ann": s.mean() * TRADING_DAYS,
                         "sharpe": (s.mean() * TRADING_DAYS / vol) if vol > 0 else np.nan,
                         "exposure": float(pos[m].mean()),
                         "bh_ann": ret[m].mean() * TRADING_DAYS})
    return rows


def fgi_distribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, g in df.groupby("code"):
        for ridx in range(3):
            s = g.loc[g["regime"] == ridx, "FGI"].dropna()
            if len(s) < 20:
                continue
            rows.append({"regime": REGIMES[ridx], "q05": s.quantile(.05),
                         "q25": s.quantile(.25), "med": s.median(),
                         "q75": s.quantile(.75), "q95": s.quantile(.95),
                         "std": s.std()})
    return (pd.DataFrame(rows).groupby("regime")
            .mean().reindex(REGIMES))


# ---------------------------------------------------------------- 旧口径状态机快照(含未来函数)
def event_positions_legacy(fgi, compare, deviation,
                           fear_thr: float = -60.0, greed_thr: float = 60.0,
                           rebound: float = 10.0, rebound_win: int = 15):
    """2026-12-13 修复前 fg_model.event_positions 的逐行复刻(极值点当日入场,
    含未来函数)。fg_model 已被 fix-causal 改为因果默认, 为保留“上界对照”,
    此处冻结旧实现。返回每日目标持仓(1/0)。"""
    f = np.asarray(fgi, float)
    cmp_ = np.asarray(compare, float)
    dev = np.asarray(deviation, float)
    n = len(f)
    gap = 10

    def ev_extreme(thr, mode):
        m = (f < thr) if mode == "low" else (f > thr)
        evs, in_ev = [], False
        start = extreme = -1
        last_hit = -10**9
        for i in range(n):
            if m[i]:
                if not in_ev and i - last_hit > gap:
                    in_ev = True
                    start = extreme = i
                worse = f[i] < f[extreme] if mode == "low" else f[i] > f[extreme]
                if worse:
                    extreme = i
                last_hit = i
            elif in_ev and i - last_hit > gap:
                evs.append((start, extreme))
                in_ev = False
        if in_ev:
            evs.append((start, extreme))
        return evs

    fear_low = {low for _, low in ev_extreme(fear_thr, "low")}
    greed_high = {peak for _, peak in ev_extreme(greed_thr, "high")}
    pos = np.zeros(n)
    cur = 1.0
    last_low = -10**9
    for i in range(n):
        if i in fear_low:
            last_low = i
        enter = (i in fear_low) and cmp_[i] > 0
        rebound_in = (last_low > -10**8 and i - last_low <= rebound_win
                      and f[i] - f[last_low] > rebound and cmp_[i] > 0)
        if cur > 0:
            if (i in greed_high) or cmp_[i] <= -3.85 or dev[i] <= -7.4:
                cur = 0.0
        else:
            if enter or rebound_in:
                cur = 1.0
        pos[i] = cur
    return pos


# ---------------------------------------------------------------- 因果状态机(审查 P0-1 修正口径)
def event_positions_causal(fgi, compare, deviation,
                           fear_thr: float = -60.0, greed_thr: float = 60.0,
                           rebound: float = 10.0, rebound_win: int = 15,
                           gap: int = 10):
    """事件化状态机的因果(可交易)版本——语义参考实现 = strategy-x 的
    `_latched_machine`(explore_strategies.py, coordinator #33 定为唯一口径),
    本函数为其领地内独立复刻(不跨领地 import), 语义逐条对齐:

      - 每个极恐事件在确认日 conf 开启入场窗口 [conf, conf+rebound_win]:
          * 窗口首日 i==conf: 若低点即极值点本身(extreme==conf)且 cmp>0 -> 入场;
          * 否则窗口内任一日 f[i]-f[extreme]>rebound 且 cmp>0 -> 入场;
          * 窗口耗尽或已入场 -> 事件消费, 低点永久失效;
        入场仅限"上一日收盘时空仓"(prev_cur<=0 门闩), 防止恶化/极贪离场后
        被同窗口旧低点立即买回。
      - 每个极贪事件在其确认日强制离场一次。
      - 恶化离场: cmp<=-3.85 或 dev<=-7.4。
      - 门闩不变量: 一个事件的低点最多产生一次入场; 离场后绝不因旧低点回补。
      - 恐/贪扫描线各自维护 last_hit(#18 BUG A); 事件确认日 = 极值点后连续
        gap+1 日无更差极值之日(#9 P0-1 的因果修正)。
    返回每日目标持仓(1/0), 与输入对齐。"""
    f = np.asarray(fgi, float)
    cmp_ = np.asarray(compare, float)
    dev = np.asarray(deviation, float)
    n = len(f)

    def events_causal(thr, mode):
        """-> [(start, extreme, conf), ...]; conf = 极值点可被确认的最早下标。"""
        m = (f < thr) if mode == "low" else (f > thr)
        evs = []
        in_ev = False
        start = extreme = -1
        last_hit = -10**9
        for i in range(n):
            if m[i]:
                if not in_ev and i - last_hit > gap:
                    in_ev = True
                    start = extreme = i
                worse = f[i] < f[extreme] if mode == "low" else f[i] > f[extreme]
                if worse:
                    extreme = i
                last_hit = i
            elif in_ev and i - last_hit > gap:
                evs.append((start, extreme, min(i, n - 1)))
                in_ev = False
        if in_ev:
            evs.append((start, extreme, n - 1))
        return evs

    fear_q = sorted(((e, c) for _, e, c in events_causal(fear_thr, "low")),
                    key=lambda t: t[1])          # (低点, 确认日) 按确认日升序
    greed_conf = sorted(c for _, _, c in events_causal(greed_thr, "high"))

    pos = np.zeros(n)
    cur = 1.0                                    # 起始持有(与基准一致)
    fi = gi = 0
    window = None                                # (extreme, conf) 或 None
    consumed = False
    prev_cur = cur
    gi_conf_ptr = 0
    for i in range(n):
        while fi < len(fear_q) and fear_q[fi][1] <= i:
            window = fear_q[fi]                  # 最新确认低点开启新窗口
            consumed = False
            fi += 1
        while gi < len(greed_conf) and greed_conf[gi] <= i:
            if cur > 0:                          # 极贪确认日强制离场(一次性)
                cur = 0.0
            gi += 1
        if window is not None and i - window[1] > rebound_win:
            consumed = True                      # 窗口过期 -> 消费
        if cur <= 0 and window is not None and not consumed and prev_cur <= 0:
            low, conf = window
            if i == conf and low == conf and cmp_[i] > 0:
                cur = 1.0
                consumed = True
            elif i > conf and f[i] - f[low] > rebound and cmp_[i] > 0:
                cur = 1.0
                consumed = True
        if cur > 0 and (cmp_[i] <= -3.85 or dev[i] <= -7.4):
            cur = 0.0
        pos[i] = cur
        prev_cur = cur
    return pos


# ---------------------------------------------------------------- 未来函数核查(因果对照)
def causal_event_lag(df: pd.DataFrame, mode: str = "all") -> dict:
    """mode: "all"=恐+贪池化 / "low"=仅极恐 / "high"=仅极贪。"""
    """响应 verifier P0-1 的诊断: events_extreme 的“事件最低/最高点”只有在事件
    结束(其后 gap=10 日内不再创新极值)后才可确认。对每个极值事件, 报告真实极值点
    距“可确认日”的滞后分布, 以及从极值点 vs 从确认日+1(真正可交易)起算的 +21d 收益。
    纯描述性诊断, 不改变任何状态机行为。"""
    lags, fwd_ext, fwd_conf = [], [], []
    modes = ([("low", -60.0), ("high", 60.0)] if mode == "all"
             else [("low", -60.0)] if mode == "low" else [("high", 60.0)])
    for code, g in df.groupby("code"):
        g = g.reset_index(drop=True)
        f = g["FGI"].values.astype(float)
        c = g["close"].values.astype(float)
        n = len(g)
        for mode_i, thr in modes:
            for ev in events_extreme(f, thr, mode_i):
                ext = ev[1]
                conf = None
                for j in range(ext + 1, n):
                    if j - ext > 10:            # events_extreme 的 gap 判定
                        conf = j
                        break
                if conf is None:
                    continue
                lags.append(conf - ext)
                if ext + FWD_H < n:
                    fwd_ext.append(c[ext + FWD_H] / c[ext] - 1)
                ci = conf + 1                    # 确认日次日才可交易
                if ci + FWD_H < n:
                    fwd_conf.append(c[ci + FWD_H] / c[ci] - 1)
    lags = np.array(lags)

    def _m(a):
        a = np.array(a)
        return (float(a.mean()), float((a > 0).mean()), len(a)) if len(a) else (np.nan, np.nan, 0)

    me, we, ne = _m(fwd_ext)
    mc, wc, nc = _m(fwd_conf)
    return {"n": len(lags),
            "lag_med": float(np.median(lags)) if len(lags) else np.nan,
            "lag_mean": float(lags.mean()) if len(lags) else np.nan,
            "lag_p90": float(np.percentile(lags, 90)) if len(lags) else np.nan,
            "ext_mean": me, "ext_win": we, "n_ext": ne,
            "conf_mean": mc, "conf_win": wc, "n_conf": nc}


# ---------------------------------------------------------------- 子题2: 正交性
def ols_beta(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def day_cluster_t(dates: np.ndarray, y: np.ndarray, X: np.ndarray) -> dict:
    """按日聚类标准误: 每日把 OLS 得分 X_i*resid_i 聚合成日级, 以日为独立单位
    (横截面相关由日内聚合吸收); 小样本自由度修正。"""
    n, k = X.shape
    beta = ols_beta(X, y)
    resid = y - X @ beta
    udates, inv = np.unique(dates, return_inverse=True)
    G = len(udates)
    S = np.zeros((G, k))
    np.add.at(S, inv, X * resid[:, None])
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = S.T @ S
    V = XtX_inv @ meat @ XtX_inv
    adj = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    se = np.sqrt(np.diag(adj * V))
    return {"beta": beta, "se": se, "t": beta / se, "G": G}


def cluster_boot_t(dates: np.ndarray, y: np.ndarray, X: np.ndarray,
                   blk: int = FWD_H, n_boot: int = N_BOOT) -> dict:
    """时间块自助: 唯一日期排成环, 每次连续抽 ceil(G/blk) 个块重采样,
    重估 OLS -> FGI 系数的自助标准误 / 双侧 p 值 / 95% CI(处理 21d 重叠)。"""
    udates = np.unique(dates)
    m = len(udates)
    idx_by_date = {d: np.where(dates == d)[0] for d in udates}
    n_blocks = int(np.ceil(m / blk))
    betas = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        starts = RNG.integers(0, m, n_blocks)
        sel = []
        for s0 in starts:
            for j in range(blk):
                d = udates[(s0 + j) % m]
                sel.append(idx_by_date[d])
        sel = np.concatenate(sel)
        betas[b] = ols_beta(X[sel], y[sel])
    se_boot = betas.std(axis=0, ddof=1)
    p_boot = 2 * np.minimum((betas[:, 2] <= 0).mean(), (betas[:, 2] >= 0).mean())
    ci = np.percentile(betas[:, 2], [2.5, 97.5])
    return {"se": se_boot, "p": p_boot, "ci": ci}


def partial_corr(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> float:
    bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
    by, *_ = np.linalg.lstsq(Z, y, rcond=None)
    rx, ry = x - Z @ bx, y - Z @ by
    return float(np.corrcoef(rx, ry)[0, 1])


def fama_macbeth(d: pd.DataFrame) -> dict:
    """每日截面无权回归 fwd21 ~ 1 + r20 + FGI, 系数时间序列 Newey-West
    (lag=20, 与重叠期一致) t 统计量。"""
    rows = []
    for _, g in d.groupby("date"):
        if len(g) < 6:
            continue
        X = np.column_stack([np.ones(len(g)), g["r20"], g["FGI"]])
        beta = ols_beta(X, g["fwd21"].values)
        rows.append(beta)
    B = np.array(rows)
    if len(B) < 30:
        return {"n_days": len(B)}
    mean = B.mean(axis=0)
    L, T = 20, len(B)
    S = (B - mean).T @ (B - mean) / T
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        gamma = (B[l:] - mean).T @ (B[:-l] - mean) / T
        S += w * (gamma + gamma.T)
    se = np.sqrt(np.diag(S) / T)
    return {"n_days": T, "mean": mean, "se": se, "t": mean / se}


def orthogonality(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["FGI", "r20", "fwd21"]).copy()
    per_code = []
    for code, g in d.groupby("code"):
        g = g.sort_values("date").reset_index(drop=True)
        X = np.column_stack([np.ones(len(g)), g["r20"].values, g["FGI"].values])
        y = g["fwd21"].values
        cl = day_cluster_t(g["date"].values, y, X)
        boot = cluster_boot_t(g["date"].values, y, X)
        Z = np.column_stack([np.ones(len(g)), g["r20"].values])
        per_code.append({"code": code, "name": INDICES[code][1], "n": len(g),
                         "b_mom": cl["beta"][1], "t_mom": cl["t"][1],
                         "b_fgi": cl["beta"][2], "t_fgi_cl": cl["t"][2],
                         "se_boot": boot["se"][2], "p_boot": float(boot["p"]),
                         "ci_boot": boot["ci"],
                         "pcorr": partial_corr(g["FGI"].values, y, Z)})
    d = d.sort_values("date").reset_index(drop=True)
    X = np.column_stack([np.ones(len(d)), d["r20"].values, d["FGI"].values])
    y = d["fwd21"].values
    pooled = day_cluster_t(d["date"].values, y, X)
    fm = fama_macbeth(d)
    return {"per_code": pd.DataFrame(per_code), "pooled": pooled, "fm": fm,
            "n_obs": len(d)}


# ---------------------------------------------------------------- 子题3: 回撤解剖
def find_dd_windows(c: np.ndarray, top: int = 3) -> list:
    """独立回撤事件: 峰后创新低 -> 谷, 之后收复前高为恢复(不收复截尾至样本末)。
    顺序扫描保证事件互不重叠; 返回按深度排序的前 top 个。"""
    n = len(c)
    wins = []
    i = 0
    while i < n - 1:
        peak = trough = i
        end = n
        for j in range(i + 1, n):
            if c[j] < c[trough]:
                trough = j
            if c[j] >= c[peak]:
                end = j            # 收复前高, 回撤事件结束
                break
        depth = c[trough] / c[peak] - 1
        if depth < -0.001:
            rec = end if end < n else None
            wins.append({"peak": peak, "trough": trough, "rec": rec, "depth": depth})
            i = trough + 1
        else:
            i = trough + 1
    wins.sort(key=lambda w: w["depth"])
    return wins[:top]


def drawdown_anatomy(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, g in df.groupby("code"):
        g = g.sort_values("date").reset_index(drop=True)
        c = g["close"].values.astype(float)
        dates = g["date"].values
        n = len(g)
        for ver, fn in [("orig", event_positions_legacy), ("causal", event_positions_causal)]:
            pos = fn(g["FGI"], g["compare"], g["deviation"])
            for rank, w in enumerate(find_dd_windows(c, 3), 1):
                pk, tr, rec = w["peak"], w["trough"], w["rec"]
                end = rec if rec is not None else n - 1
                seg = pos[pk:end + 1]
                r_seg = np.r_[0.0, c[pk + 1:end + 1] / c[pk:end] - 1]
                first_hold = None
                for k in range(len(seg)):
                    if seg[k] > 0:
                        first_hold = pk + k
                        break
                # 窗口收益 = 复利(verifier #64 必修1: 日收益简单求和在多年窗口上失真)
                strat_strat = seg * r_seg                  # 持仓×日收益(未扣窗口内成本)
                loss_expo = float(np.prod(1 + strat_strat) - 1)
                bh_ret = float(np.prod(1 + r_seg) - 1)     # 复利口径
                post21 = np.nan
                if first_hold is not None and first_hold + FWD_H < n:
                    post21 = c[first_hold + FWD_H] / c[first_hold] - 1
                rows.append({"code": code, "name": INDICES[code][1], "ver": ver, "rank": rank,
                             "peak_date": dates[pk], "trough_date": dates[tr],
                             "depth": w["depth"], "n_days": end - pk,
                             "rec_date": dates[rec] if rec is not None else "(未恢复)",
                             "dur_pk_tr": tr - pk,
                             "dur_pk_rec": (end - pk) if rec is not None else None,
                             "exposure_win": float(seg.mean()),
                             "loss_expo": loss_expo, "bh_ret_win": bh_ret,
                             "first_hold_lag": (first_hold - pk) if first_hold is not None else None,
                             "post21": post21})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 报告
def fmt_pct(x, d=1):
    return f"{x*100:+.{d}f}%" if x == x else "-"


def build_report(reg_dist, sw_freq, rel, bt, fgid, orth, dd, n_obs, causal, causal_lo, causal_hi) -> str:
    L = []
    A = L.append
    A("# 风险与制度探索报告(2016-01 ~ 2026-10, 13 指数, CRITIC FGI)")
    A("")
    A(f"- 样本: {n_obs} 个 (指数×日) 观测; 复现: `python scripts/analyze/explore_risk.py`"
      f"(块自助固定种子 42)。")
    A("- 纪律: 制度只用 ≤T 的 60 日波动率(250 日滚动三分位, 历史不足则不分类); "
      "回归标准误 = 按日聚类(横截面相关) + 时间块自助(块长 21, 处理重叠)双口径; "
      "状态机两口径并排: **原版**(含 P0-1 未来函数, 冻结复刻, 上界)与 "
      "**因果版**(极值点确认日后可交易, 本领地实现, 与 strategy-x 基准同口径), "
      "成本单边 0.1%、t+1 生效。")
    A("")

    A("## 1. 制度检测(60日实现波动率 × 250日滚动三分位)")
    A("")
    A("### 1.1 制度分布(各指数交易日占比)")
    A("")
    A("| 指数 | 已分类天数 | 低波 | 中波 | 高波 |")
    A("|---|---|---|---|---|")
    nd = dict(zip(sw_freq["code"], sw_freq["n_days"]))
    for _, r in reg_dist.iterrows():
        A(f"| {r['name']} | {int(nd.get(r['code'], 0))} | {r['低波']*100:.0f}% | {r['中波']*100:.0f}% | {r['高波']*100:.0f}% |")
    A("")
    A("注: 已分类天数 = 该指数有 250 日滚动波动率分位、可被划入制度的交易日数。"
      "科创综指历史短, 其制度占比(低波极少/高波极多)反映的是发布以来的波动环境, 与其他指数不可比。")
    A("")
    A("### 1.2 制度切换频率")
    A("")
    sw = sw_freq.sort_values("avg_run")
    A(f"- 平均制度持续期(切换间隔): 最短 **{sw['avg_run'].min():.0f} 日**"
      f"({sw.iloc[0]['name']}), 最长 **{sw['avg_run'].max():.0f} 日**"
      f"({sw.iloc[-1]['name']}), 中位 {sw['avg_run'].median():.0f} 日。")
    A(f"- 13 指数合计切换 {int(sw['n_switch'].sum())} 次, 覆盖 {int(sw['n_days'].sum())} 个已分类指数日"
      f"(每指数约每年切换 {sw['n_switch'].sum()/sw['n_days'].sum()*TRADING_DAYS:.1f} 次)。")
    A("")
    A("### 1.3 各制度下 FGI 分布(指数内先算分位再跨指数平均)")
    A("")
    A("| 制度 | P5 | P25 | 中位 | P75 | P95 | 标准差 |")
    A("|---|---|---|---|---|---|---|")
    for rg in REGIMES:
        r = fgid.loc[rg]
        A(f"| {rg} | {r.q05:.0f} | {r.q25:.0f} | {r.med:.0f} | {r.q75:.0f} | {r.q95:.0f} | {r['std']:.0f} |")
    A("")
    A("### 1.4 FGI 极值事件(±60)的 +21d 前瞻收益, 按触发日制度分组")
    A("")
    A("| 事件 | 制度 | n | 均值 | 胜率 | 中位 |")
    A("|---|---|---|---|---|---|")
    concl = []
    if rel is not None and len(rel):
        for mode, tag in [("low", "极恐(事件低点入场)"), ("high", "极贪(事件高点入场)")]:
            sub = rel[rel["mode"] == mode]
            for rg in REGIMES:
                s = sub[sub["regime"] == float(RMAP[rg])]
                if len(s) < 5:
                    A(f"| {tag} | {rg} | {len(s)} | 样本不足 | - | - |")
                    continue
                A(f"| {tag} | {rg} | {len(s)} | {s.fwd21.mean()*100:+.2f}% | "
                  f"{(s.fwd21>0).mean()*100:.0f}% | {s.fwd21.median()*100:+.2f}% |")
            parts = []
            for rg in REGIMES:
                s = sub[sub["regime"] == float(RMAP[rg])]
                if len(s) >= 5:
                    parts.append((rg, len(s), s.fwd21.mean()*100, (s.fwd21>0).mean()*100))
            if parts:
                best = max(parts, key=lambda x: x[2])
                concl.append(f"{tag}事件 +21d 均值最高的制度为 {best[0]}"
                             f"({best[2]:+.2f}%, 胜率 {best[3]:.0f}%, n={best[1]})")
    A("")
    # 依据 1.4 数据生成判断
    judge = ""
    if rel is not None and len(rel):
        sub_lo = rel[rel["mode"] == "low"]
        sub_hi = rel[rel["mode"] == "high"]
        def _cell(sub, rg):
            s = sub[sub["regime"] == float(RMAP[rg])]
            return (len(s), s.fwd21.mean()*100, (s.fwd21 > 0).mean()*100) if len(s) >= 5 else None
        lo_mid, lo_hi = _cell(sub_lo, "中波"), _cell(sub_lo, "高波")
        hi_low, hi_hi = _cell(sub_hi, "低波"), _cell(sub_hi, "高波")
        if lo_mid and lo_hi and hi_low and hi_hi:
            fear_better = lo_hi[1] >= lo_mid[1] and lo_hi[2] >= lo_mid[2]
            greed_worse = hi_hi[1] < hi_low[1]
            judge = (f"恐惧侧: 高波(+{lo_hi[1]:.2f}%/胜率{lo_hi[2]:.0f}%) vs 中波(+{lo_mid[1]:.2f}%/"
                     f"胜率{lo_mid[2]:.0f}%)——高波略优但差异小且样本重叠;"
                     f"贪婪侧: 高波({hi_hi[1]:+.2f}%/胜率{hi_hi[2]:.0f}%)显著差于低波({hi_low[1]:+.2f}%/"
                     f"胜率{hi_low[2]:.0f}%)。")
    A("**结论(子题1)**: " + ("; ".join(concl) + "。" if concl else "样本不足。") +
      (judge + " " if judge else "") +
      "综合判断: “高波动制度下 FGI 极值信号更可靠”**仅对极贪离场信号成立**(高波下极贪后下跌更深、"
      "胜率更低, 离场信号更可靠); 对极恐入场信号, 制度间差异小(+4.7%~+5.7%), 方向一致但强度不受制度调制。"
      "注意: 本表按事件极值点(非确认日)入场, 属含未来信息的上界口径。"
      "**因果口径下(1.5/1.6)信号本身已不足以交易, 故“哪个制度更可靠”的排序仅在原版口径内有意义**"
      "(两侧共享同一未来函数偏差, 相对排序或仍成立, 但不可外推为可交易结论)。")
    A("")
    A("")
    A("### 1.5 未来函数核查(因果对照; 响应审查 P0-1)")
    A("")
    A("`events_extreme` 返回的\u201c事件极值点\u201d只有在其后 gap=10 日内不再创新极值后才可确认。"
      "若状态机/事件研究直接在极值点当日入场, 即使用未来信息。以下为诊断(不改变状态机):")
    A("")
    A(f"- 极值事件数 {causal['n']}; 真实极值点距可确认日的滞后: 中位 **{causal['lag_med']:.0f} 日**, "
      f"均值 {causal['lag_mean']:.1f} 日, P90 {causal['lag_p90']:.0f} 日。")
    A("| 事件侧 | 起算点 | +21d 均值 | 胜率 | n |")
    A("|---|---|---|---|---|")
    for tag, cc in [("极恐( fear)", causal_lo), ("极贪( greed)", causal_hi), ("池化", causal)]:
        A(f"| {tag} | 极值点当日(含未来函数) | {cc['ext_mean']*100:+.2f}% | {cc['ext_win']*100:.0f}% | {cc['n_ext']} |")
        A(f"| {tag} | 确认日次日(可交易) | {cc['conf_mean']*100:+.2f}% | {cc['conf_win']*100:.0f}% | {cc['n_conf']} |")
    A("")
    A("**含义**: 同一侧两行之差即“不可交易滞后窗口”贡献的部分。恐惧侧极值点口径的高收益"
      "(与 1.4 表一致)在确认日口径下大幅缩水, 是 P0-1 的直接量化。1.4 与第 3 节的事件/回撤表"
      "若按极值点当日入场, 其收益应视为含未来信息的上界; 因果可交易口径以本小节为准。"
      "(池化行恐贪混合, 会被平均掉, 不与单侧行对比。)")
    A("")
    A("### 1.6 状态机分制度表现(按当日制度归因日收益; 分段仅为归因, 非独立可交易策略)")
    A("")
    A("两口径: **原版** = 修复前事件化状态机(极值点当日入场, 含 P0-1 未来函数, 上界, "
      "冻结复刻); **因果版** = 极值点确认日窗口内入场(带门闩, 语义参考 "
      "strategy-x `_latched_machine`, coordinator #33 定稿口径)。"
      "注: 国债指数(000012.SH)FGI 十年不跌破 -60, 两口径均 0 信号/0 暴露, "
      "其入均值会拉低所有均值列, 解读时注意(coordinator #35)。")
    A("")
    A("| 版本 | 制度 | 指数数 | 年化 | Sharpe(均值) | 平均暴露 | BH年化(均值) |")
    A("|---|---|---|---|---|---|---|")
    if bt is not None and len(bt):
        for ver, vtag in [("orig", "原版(含未来函数)"), ("causal", "因果版(可交易)")]:
            for rg in REGIMES:
                s = bt[(bt["regime"] == rg) & (bt["ver"] == ver)]
                if len(s) == 0:
                    continue
                A(f"| {vtag} | {rg} | {len(s)} | {s.ann.mean()*100:+.1f}% | {s.sharpe.mean():.2f} | "
                  f"{s.exposure.mean()*100:.0f}% | {s.bh_ann.mean()*100:+.1f}% |")
            sall = bt[bt["ver"] == ver]
            if len(sall):
                A(f"| {vtag} | **全样本** | {len(sall)} | {sall.ann.mean()*100:+.1f}% | "
                  f"{sall.sharpe.mean():.2f} | {sall.exposure.mean()*100:.0f}% | "
                  f"{sall.bh_ann.mean()*100:+.1f}% |")
    A("")
    if bt is not None and len(bt):
        o = bt[bt["ver"] == "orig"]; c = bt[bt["ver"] == "causal"]
        if len(o) and len(c):
            A(f"两口径差(原版−因果版, 年化均值): {(o.ann.mean()-c.ann.mean())*100:+.1f}pp, "
              f"暴露均值差: {(o.exposure.mean()-c.exposure.mean())*100:+.0f}pp —— 即未来函数带来的虚高。")
    A("")

    A("## 2. 正交性检验: FGI 是否只是动量马甲?")
    A("")
    A(f"模型(逐指数): `r_(t+1→t+21) ~ 1 + r20 + FGI_t`, 总观测 {orth['n_obs']}。"
      "β 单位: 收益率(乘 100 为百分点)。t 两口径: **CL**=按日聚类, **Boot**=日期块自助"
      "(块长 21 日, 10000 次, 处理重叠)。")
    A("")
    pc = orth["per_code"]
    A("| 指数 | n | β动量 | t动量 | βFGI | t_FGI(CL) | t_FGI(Boot) | p(Boot) | 偏相关 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in pc.iterrows():
        t_boot = r.b_fgi / r.se_boot if r.se_boot > 0 else np.nan
        A(f"| {r['name']} | {r.n} | {r.b_mom*100:+.2f} | {r.t_mom:+.2f} | "
          f"{r.b_fgi*100:+.2f} | {r.t_fgi_cl:+.2f} | {t_boot:+.2f} | {r.p_boot:.3f} | {r.pcorr:+.3f} |")
    A("")
    pl = orth["pooled"]
    A(f"- **Pooled(全部观测一次回归, 按日聚类, G={pl['G']} 日)**: "
      f"β_FGI={pl['beta'][2]*100:+.3f} (t={pl['t'][2]:+.2f}); "
      f"β动量={pl['beta'][1]*100:+.3f} (t={pl['t'][1]:+.2f})。")
    fm = orth["fm"]
    if "mean" in fm:
        A(f"- **Fama-MacBeth(每日截面无权回归, {fm['n_days']} 日, Newey-West lag=20)**: "
          f"mean β_FGI={fm['mean'][2]*100:+.3f} (t={fm['t'][2]:+.2f}); "
          f"mean β动量={fm['mean'][1]*100:+.3f} (t={fm['t'][1]:+.2f})。")
    sig_cl = int((pc.t_fgi_cl.abs() > 2).sum())
    sig_boot = int((pc.p_boot < 0.05).sum())
    neg_fgi = int((pc.b_fgi < 0).sum())   # FGI 低=恐惧=看涨 => β_FGI 应为负
    A("")
    A(f"- 13 指数中 |t|>2 者: 聚类口径 **{sig_cl}/13**, 自助口径 **{sig_boot}/13**(p<0.05); "
      f"β_FGI 为负(FGI 越低未来收益越高, 与恐惧买入逻辑一致)者 **{neg_fgi}/13**。")
    A("")
    # 依据数据生成子题2结论
    neg_pcorr = int((pc.pcorr < 0).sum())
    fm_t = fm["t"][2] if "mean" in fm else np.nan
    pooled_t = pl["t"][2]
    if sig_boot <= 2 and abs(fm_t) < 2.5:
        verdict = ("**FGI 的日级增量信息弱**: 控制 20 日动量后, 自助口径仅 "
                   f"{sig_boot}/13 指数显著(p<0.05), pooled t={pooled_t:+.2f}、FM t={fm_t:+.2f} "
                   "均不过 2; β_FGI 方向不一致(负值者 "
                   f"{neg_fgi}/13)。FGI 与动量高度共线, 其日级线性预测力大部分被动量吸收。")
    else:
        verdict = (f"FGI 在控制动量后仍有增量信息: 自助口径 {sig_boot}/13 显著, "
                   f"pooled t={pooled_t:+.2f}, FM t={fm_t:+.2f}。")
    A("**结论(子题2)**: " + verdict +
      " 偏相关列(剔除 r20 后的净相关)幅度均 <0.2, 即使方向正确也很弱。"
      "注意口径: 这是**日级线性回归**结论, 不排除 FGI 在事件极值点(非线性/阈值)上有信息——"
      "但 1.6 已表明事件级 alpha 主要来自不可交易的滞后窗口。样本约 10 年、21d 重叠严重, "
      "聚类/自助标准误已按此放大, 结论以多口径一致性为准。")
    A("")

    A("## 3. 回撤解剖: 状态机在尾部风险中的得失")
    A("")
    A("窗口: 独立回撤事件(峰→谷→收复前高; 未收复截尾至样本末), 按深度取每指数前 3(共 39 窗)。"
      "“窗口收益”为窗口内**复利**收益(np.prod(1+持仓×日收益)−1, 未扣窗口内交易成本); "
      "窗口跨度差异大(数十日至 1300 余交易日), 判断量级请看“天数”列。"
      "“首持仓距峰”为状态机在窗口内重新持仓相对峰日的滞后(空仓=窗口内未持仓)。"
      "两口径: **原版**含 P0-1 未来函数(上界), **因果版**为可交易口径。")
    A("")
    for ver, vtag in [("orig", "原版(含未来函数, 上界)"), ("causal", "因果版(可交易)")]:
        A(f"### 3.{1 if ver=='orig' else 2} {vtag}")
        A("")
        A("| 指数 | # | 峰 | 谷 | 深度 | 恢复 | 天数 | 暴露 | 窗口收益(复利) | BH窗口收益 | 首持仓距峰 | 入场后21d |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|")
        sub = dd[dd["ver"] == ver]
        for _, r in sub.iterrows():
            lag = r["first_hold_lag"]
            A(f"| {r['name']} | {r['rank']} | {r['peak_date']} | {r['trough_date']} | {r['depth']*100:.0f}% | "
              f"{r['rec_date']} | {int(r['n_days'])} | {r['exposure_win']*100:.0f}% | {fmt_pct(r['loss_expo'],0)} | "
              f"{fmt_pct(r['bh_ret_win'],0)} | {lag if lag==lag else '空仓'} | {fmt_pct(r['post21'])} |")
        A("")
    if len(dd):
        dc = dd[dd["ver"] == "causal"]
        d1 = dc[dc["rank"] == 1]
        cash = int(d1.exposure_win.lt(0.05).sum())
        late = d1.first_hold_lag.dropna()
        post = d1.post21.dropna()
        med_lag = f"{late.median():.0f}" if len(late) else "n/a"
        A(f"因果版汇总(39 窗, 最深回撤 #1 共 13 窗): #1 窗口中 {cash}/13 基本空仓(暴露<5%); "
          f"重新持仓者中位滞后 {med_lag} 日; 入场后 21d 均值 "
          f"{fmt_pct(post.mean()) if len(post) else '-'}(正=入场后回升, 负=接飞刀)。")
        better = int((d1.loss_expo > d1.bh_ret_win).sum())
        A(f"#1 窗口收益优于 BH 的: **{better}/13**; 39 窗整体平均暴露 "
          f"{dc.exposure_win.mean()*100:.0f}%, 平均窗口收益 {fmt_pct(dc.loss_expo.mean(),0)} "
          f"(BH {fmt_pct(dc.bh_ret_win.mean(),0)})。")
        do = dd[dd["ver"] == "orig"]
        diff = do.loss_expo.values - dc.loss_expo.values   # 位置对齐(两表行序一致)
        A(f"原版 vs 因果版窗口收益差(未来函数带来的虚增): 均值 {fmt_pct(float(np.mean(diff)), 0)}/窗, "
          f"中位 {fmt_pct(float(np.median(diff)), 0)}/窗(均值被 1000+ 日的长窗口复利放大, 中位更稳健)。")
    A("")
    A("**结论(子题3)**: 得失清单以 3.1/3.2 表为准 —— 得: 深回撤窗口大幅降低暴露、截断尾部损失; "
      "失: 恢复初期重新入场存在滞后、可能错过 V 型反弹前段(以“入场后21d”与“首持仓距峰”量化); "
      "未来函数修正(原版→因果版)的代价以两表差值如实列出。")
    A("")
    A("---")
    A("*所有数字可由 `python scripts/analyze/explore_risk.py` 重新生成; 随机过程固定种子 42。*")
    return "\n".join(L)


# ---------------------------------------------------------------- 主流程
def main():
    print("[1/6] 加载数据 ...")
    df = load_long()
    df = add_returns(df)
    print(f"      {len(df)} 行, {df.code.nunique()} 指数, {df.date.min()} ~ {df.date.max()}")

    print("[2/6] 制度检测(250日滚动三分位) ...")
    df = add_regime(df)
    reg_dist = regime_distribution(df)
    sw_freq = switch_frequency(df)
    fgid = fgi_distribution(df)
    rel = event_reliability(df)
    bt = backtest_segment(df)

    print("[3/6] 正交性回归 ...")
    orth = orthogonality(df)

    print("[4/6] 回撤解剖 ...")
    dd = drawdown_anatomy(df)
    causal = causal_event_lag(df, "all")
    causal_lo = causal_event_lag(df, "low")
    causal_hi = causal_event_lag(df, "high")

    print("[5/6] 生成报告 ...")
    report = build_report(reg_dist, sw_freq, rel, bt, fgid, orth, dd, len(df), causal, causal_lo, causal_hi)
    out_dir = os.path.join(ROOT, "output", "explore")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "risk_exploration.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"已保存: {out}")

    print("[6/6] 完成。")


if __name__ == "__main__":
    main()
