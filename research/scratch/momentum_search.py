"""ETF rotation diagnostic. Historical periods have already been inspected.
Raw close returns clipped at 11%, no dividend or split adjustment.
"""
from __future__ import annotations
import os, glob, json, itertools
import numpy as np
import pandas as pd

COST = 0.0015          # 单边
WINSOR = 0.11          # 单日收益 winsorize 阈值(防除权跳变)
EXPLORE_END = "2024-06-30"
SEAL_START = "2024-07-01"

# ---------------- 数据加载 ----------------
def load_etf_pool(min_bars=2, start="2016-01-01"):
    """加载 ETF 池: 对齐到共同交易日轴。资格在每个信号日判断"""
    files = sorted(glob.glob("../etf-coef/data/kline/daily/*.json"))
    raw = {}
    for fp in files:
        code = os.path.splitext(os.path.basename(fp))[0]
        try:
            d = json.load(open(fp, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, list) or len(d) < min_bars:
            continue
        dates = [r[0] for r in d]
        closes = np.array([float(r[2]) for r in d])
        # 日收益(winsorize 防除权跳变); 跳过零价
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = np.diff(closes) / closes[:-1]
        ret = np.where(np.isfinite(ret) & (closes[:-1]>0) & (closes[1:]>0), ret, np.nan)
        ret = np.clip(ret, -WINSOR, WINSOR)
        raw[code] = (dates, ret)
    # 对齐到共同日期轴(取并集, 缺失不参与排名)
    all_dates = sorted(set().union(*[set(d) for d, _ in raw.values()]))
    all_dates = [d for d in all_dates if d >= start]
    date_idx = {d: i for i, d in enumerate(all_dates)}
    n, m = len(all_dates), len(raw)
    R = np.full((n, m), np.nan)          # 收益矩阵 [date, etf]
    codes = sorted(raw.keys())
    col = {c: j for j, c in enumerate(codes)}
    for c, (dates, ret) in raw.items():
        j = col[c]
        for k in range(len(ret)):
            d = dates[k + 1]       # ret[k] 是 dates[k]->dates[k+1]
            if d in date_idx:
                R[date_idx[d], j] = ret[k]
    return all_dates, codes, R

def stats(rets: np.ndarray, dates: list[str], t0: int, t1: int) -> dict:
    """[t0,t1) 区间绩效"""
    r = rets[t0:t1]
    if len(r) < 60:
        return None
    eq = np.cumprod(1 + r)
    yrs = len(r) / 244
    ann = eq[-1] ** (1 / yrs) - 1 if yrs > 0 and eq[-1] > 0 else np.nan
    vol = r.std() * np.sqrt(244)
    sharpe = (r.mean() * 244) / vol if vol > 0 else 0
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    return {"ann": ann * 100, "sharpe": sharpe, "dd": dd * 100,
            "total": (eq[-1] - 1) * 100, "n": len(r)}

# ---------------- 策略 A: 横截面动量轮动 ----------------
def momentum_rotation(R, dates, lookback, hold_n, rebal_days):
    # Rank through yesterday, execute at today's close, then let weights drift.
    net = np.zeros(len(R))
    w = np.zeros_like(R)
    cur = np.zeros(R.shape[1])
    for i, row in enumerate(R):
        growth = 1 + np.nan_to_num(row)
        gross = cur @ (growth - 1)
        cur = cur * growth / (1 + gross)
        fee = 0.
        if i >= lookback and (i-lookback) % rebal_days == 0:
            scores = R[i-lookback:i].sum(axis=0)
            ids = np.flatnonzero(np.isfinite(scores))
            top = ids[np.argsort(-scores[ids], kind='stable')[:hold_n]]
            target = np.zeros_like(cur)
            target[top] = 1 / hold_n
            # Freeze positions without a quote. Leave failed buys in cash.
            frozen = ~np.isfinite(row)
            target[frozen] = cur[frozen]
            if target.sum() > 1:
                target[~frozen] *= (1-cur[frozen].sum()) / target[~frozen].sum()
            fee = abs(target-cur).sum()*COST
            cur = target
        net[i] = (1+gross)*(1-fee)-1
        w[i] = cur
    return net, w

def main():
    dates, codes, R = load_etf_pool()
    print(f"ETF池: {len(codes)} 只, {len(dates)} 个交易日 {dates[0]}~{dates[-1]}")
    # 时间切分索引
    explore_idx = [i for i, d in enumerate(dates) if d <= EXPLORE_END]
    seal_idx = [i for i, d in enumerate(dates) if d >= SEAL_START]
    e0, e1 = explore_idx[0], explore_idx[-1] + 1
    s0, s1 = seal_idx[0], seal_idx[-1] + 1
    print(f"探索区 [{dates[e0]}~{dates[e1-1]}] {e1-e0}日 | 历史复核区 [{dates[s0]}~{dates[s1-1]}] {s1-s0}日")

    net, _ = momentum_rotation(R, dates, 120, 3, 21)
    for a,b in [(e0,e1),(s0,s1),(e0,s1)]:
        print(dates[a], dates[b-1], stats(net, dates, a,b))

if __name__ == '__main__':
    main()
