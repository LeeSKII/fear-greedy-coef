# -*- coding: utf-8 -*-
"""
事件化状态机 vs 原版 H/S/C/B 对比回测(2016-01 ~ 今, CRITIC FGI)
=============================================================
事件化改造三原则(来自长历史反身性实证):
  1. 入场 = 极恐事件确认: FGI 触及事件最低点(连续恐慌区间内最低)且出现企稳
     (compare>0), 而非日级 FGI<=-75 的滞后确认;
  2. 离场 = 极贪事件警示: FGI 触及事件最高点(连续贪婪区间内最高)即强制减仓,
     不再"FGI>=60 容忍持有";
  3. 滞回防抖: 卖出触发与买回触发用不同阈值, 减少来回磨损。

状态定义:
  HOLD  持有
  CASH  空仓
  事件入场: CASH 中, 当日为极恐事件最低点且 compare>0 -> 次日全仓
  事件离场: HOLD 中, 当日为极贪事件最高点 -> 次日清仓
  恶化离场: HOLD 中, compare<=-3.85 或 deviation<=-7.4 -> 次日清仓(同原版)
  回升入场: CASH 中, FGI 从事件低点回升超过 10 点且 compare>0 -> 次日全仓

成本: 单边 0.1%, t+1 生效。
产物: output/tuning/event_strategy_backtest.md
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import fetch_klines, compute_fgi, trend_signal, market_breadth, INDICES  # noqa: E402

COST = 0.001
GAP = 10  # 事件合并间隔(与 fgi_longhist 一致)


def events_extreme(f: np.ndarray, thr: float, mode: str = "low", gap: int = GAP):
    """把 FGI 极值区间(间隔<=gap日合并)返回 [(事件首日idx, 极值点idx), ...]"""
    m = (f < thr) if mode == "low" else (f > thr)
    n = len(m)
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


def build_event_signals(f: np.ndarray, cmp_: np.ndarray, dev: np.ndarray) -> np.ndarray:
    """返回每日目标持仓信号数组(1=持有, 0=空仓), 与价格对齐。"""
    n = len(f)
    # 预先标记极恐/极贪事件最低/最高点
    fear_low = set()
    for _, low in events_extreme(f, -60, "low"):
        fear_low.add(low)
    greed_high = set()
    for _, peak in events_extreme(f, 60, "high"):
        greed_high.add(peak)

    pos = np.zeros(n)
    cur = 1.0  # 起始持有(与原版一致)
    last_fear_low = -10**9
    for i in range(n):
        # 记录最近的极恐低点
        if i in fear_low:
            last_fear_low = i
        # 入场: 极恐事件最低点 + 企稳(compare>0)
        enter = (i in fear_low and cmp_[i] > 0)
        # 回升入场: 距极恐低点<=15日, FGI 回升>10点, compare>0
        rebound = (last_fear_low > -10**8 and i - last_fear_low <= 15
                   and f[i] - f[last_fear_low] > 10 and cmp_[i] > 0)
        # 离场: 极贪事件最高点 或 恶化
        exit_greed = (i in greed_high)
        exit_worse = (cmp_[i] <= -3.85 or dev[i] <= -7.4)

        if cur > 0:
            if exit_greed or exit_worse:
                cur = 0.0
        else:
            if enter or rebound:
                cur = 1.0
        pos[i] = cur
    return pos


def backtest_one(code: str, g: pd.DataFrame, strategy: str) -> dict:
    g = g.sort_values("date").reset_index(drop=True)
    f = g["FGI"].values.astype(float)
    cmp_ = g["compare"].values.astype(float)
    dev = g["deviation"].values.astype(float)
    c = g["close"].values.astype(float)
    n = len(g)

    if strategy == "event":
        pos = build_event_signals(f, cmp_, dev)
    else:
        # 原版 H/S/C/B
        sig = []
        prev = "H"
        for i in range(n):
            row = pd.Series({"FGI": f[i], "compare": cmp_[i], "deviation": dev[i]})
            s = trend_signal(row, prev)
            sig.append(s)
            prev = s
        sig = np.array(sig)
        pos = np.zeros(n)
        cur = 1.0
        for i in range(n):
            s = sig[i]
            cur = 1.0 if s in ("B", "H") else 0.0
            pos[i] = cur

    ret = np.zeros(n)
    ret[1:] = c[1:] / c[:-1] - 1
    strat_ret = np.zeros(n)
    for i in range(1, n):
        hold = pos[i - 1]
        turnover = abs(hold - pos[i - 2]) if i >= 2 else abs(hold - 1.0)
        strat_ret[i] = hold * ret[i] - turnover * COST
    bh_ret = ret.copy()

    def stats(r: np.ndarray) -> dict:
        eq = np.cumprod(1 + r)
        total = eq[-1] - 1
        yrs = n / 244
        ann = eq[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
        dd = (eq / np.maximum.accumulate(eq) - 1).min()
        vol = r.std() * np.sqrt(244)
        sharpe = (r.mean() * 244) / vol if vol > 0 else np.nan
        return {"total": total * 100, "ann": ann * 100, "dd": dd * 100,
                "sharpe": sharpe, "vol": vol * 100}

    exposed = (pos > 0).mean()
    n_switch = int(np.sum(np.abs(np.diff(np.r_[1.0, pos])) > 0))
    return {"code": code, "name": INDICES[code][1],
            "strat": stats(strat_ret[1:]), "bh": stats(bh_ret[1:]),
            "exposure": exposed * 100, "n_switch": n_switch}


def main():
    frames = fetch_klines(use_cache=True)
    long_cache = os.path.join(ROOT, "kline", "klines_long.json")
    if os.path.exists(long_cache):
        import json as _json
        cached = _json.load(open(long_cache, encoding="utf-8"))
        from fgi_longhist import _df_from_rows  # noqa: E402
        frames = {c: _df_from_rows(v) for c, v in cached.items()}
        print("[i] 使用长窗口 K 线缓存")
    L = compute_fgi(frames, "critic", market_breadth())
    L["date"] = L["date"].astype(str)
    close_long = pd.concat({c: df[["close"]] for c, df in frames.items()}).reset_index()
    close_long.columns = ["code", "date", "close"]
    L = L.merge(close_long, on=["code", "date"], how="left")
    L = L[L.date >= "2016-01-01"]

    rows_orig, rows_evt = [], []
    for code, g in L.groupby("code"):
        rows_orig.append(backtest_one(code, g, "orig"))
        rows_evt.append(backtest_one(code, g, "event"))

    lines = ["# 事件化状态机 vs 原版 H/S/C/B(2016-01 ~ 今, CRITIC FGI, t+1, 单边0.1%)", ""]
    lines.append("| 指数 | 原版年化 | 原版回撤 | 原版Sharpe | 事件化年化 | 事件化回撤 | 事件化Sharpe | 事件化暴露 | 事件化调仓 | BH年化 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for ro, re in zip(rows_orig, rows_evt):
        so, se, b = ro["strat"], re["strat"], ro["bh"]
        lines.append(f"| {ro['name']} | {so['ann']:+.1f}% | {so['dd']:.0f}% | {so['sharpe']:.2f} | "
                     f"{se['ann']:+.1f}% | {se['dd']:.0f}% | {se['sharpe']:.2f} | "
                     f"{re['exposure']:.0f}% | {re['n_switch']} | {b['ann']:+.1f}% |")
    agg = lambda rows, k: np.mean([r["strat"][k] for r in rows])
    lines.append(f"| **均值** | {agg(rows_orig,'ann'):+.1f}% | {agg(rows_orig,'dd'):.0f}% | "
                 f"{agg(rows_orig,'sharpe'):.2f} | {agg(rows_evt,'ann'):+.1f}% | "
                 f"{agg(rows_evt,'dd'):.0f}% | {agg(rows_evt,'sharpe'):.2f} | "
                 f"{np.mean([r['exposure'] for r in rows_evt]):.0f}% | - | "
                 f"{np.mean([r['bh']['ann'] for r in rows_orig]):+.1f}% |")
    report = "\n".join(lines)
    print(report)
    out_dir = os.path.join(ROOT, "output", "tuning")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "event_strategy_backtest.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()