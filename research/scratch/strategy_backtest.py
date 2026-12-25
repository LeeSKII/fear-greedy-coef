# -*- coding: utf-8 -*-
"""
策略级回测: H/S/C/B 信号状态机 vs 买入持有(2016-01 ~ 今,13指数)
=============================================================
规则复用 fg_model.trend_signal(与站点重建一致的状态机):
    H/B 持有态: FGI>=60 容忍持有; compare<=-3.85 或 deviation<=-7.4 -> S
    S/C 空仓态: FGI<=-75 且 compare>5 -> B(左侧); deviation>=20 且 compare>0 -> B(右侧)
持仓约定: 信号日收盘产生信号, 次日生效(t+1, 避免未来函数);
    B -> 次日全仓买入; S -> 次日清仓; H 维持; C 清仓观望。
成本: 单边 0.1%(指数 ETF 现实成本量级), 换手即扣。
对照: 同区间买入持有(起点全仓不动)。
产物: output/tuning/strategy_backtest.md + 控制台汇总
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import fetch_klines, compute_fgi, trend_signal, market_breadth, INDICES  # noqa: E402

COST = 0.001  # 单边


def backtest_one(code: str, g: pd.DataFrame) -> dict:
    g = g.sort_values("date").reset_index(drop=True)
    f = g["FGI"].values.astype(float)
    cmp_ = g["compare"].values.astype(float)
    dev = g["deviation"].values.astype(float)
    c = g.close.values.astype(float)
    n = len(g)

    # 状态机(与 fg_model.add_signals 一致, 起始 H)
    sig = []
    prev = "H"
    for i in range(n):
        row = pd.Series({"FGI": f[i], "compare": cmp_[i], "deviation": dev[i]})
        s = trend_signal(row, prev)
        sig.append(s)
        prev = s
    sig = np.array(sig)

    # 持仓: sig[i] 在 i+1 生效; position[i] = 第 i 日收盘后的持仓(0/1)
    pos = np.zeros(n)
    cur = 0.0  # 起始空仓? 状态机起始 H -> 起始持仓
    cur = 1.0
    for i in range(n):
        s = sig[i]
        if s in ("B", "H"):
            cur = 1.0
        else:  # S / C
            cur = 0.0
        pos[i] = cur
    # pos[i] 表示第 i 日收盘时的目标持仓; 第 i+1 日的收益按 pos[i] 持有
    ret = np.zeros(n)
    ret[1:] = c[1:] / c[:-1] - 1
    strat_ret = np.zeros(n)
    for i in range(1, n):
        hold = pos[i - 1]
        turnover = abs(hold - pos[i - 2]) if i >= 2 else abs(hold - 1.0)  # 起始持仓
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
    return {"code": code, "name": INDICES[code][1],
            "strat": stats(strat_ret[1:]), "bh": stats(bh_ret[1:]),
            "exposure": exposed * 100,
            "n_switch": int(np.sum(np.abs(np.diff(np.r_[1.0, pos])) > 0))}


def main():
    frames = fetch_klines(use_cache=True)
    # 用长缓存优先(与 fgi_longhist 同源), 无则 500 根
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

    rows = [backtest_one(code, g) for code, g in L.groupby("code")]
    rows = [r for r in rows if r]

    lines = ["# H/S/C/B 信号策略回测(2016-01 ~ 今, CRITIC FGI, t+1 生效, 单边成本0.1%)", ""]
    lines.append("| 指数 | 策略累计 | 策略年化 | 策略回撤 | 策略Sharpe | 买入持有累计 | BH年化 | BH回撤 | 仓位暴露 | 调仓次数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        s, b = r["strat"], r["bh"]
        lines.append(f"| {r['name']} | {s['total']:+.0f}% | {s['ann']:+.1f}% | {s['dd']:.0f}% | "
                     f"{s['sharpe']:.2f} | {b['total']:+.0f}% | {b['ann']:+.1f}% | {b['dd']:.0f}% | "
                     f"{r['exposure']:.0f}% | {r['n_switch']} |")
    # 合并均值
    agg_s = {k: np.mean([r["strat"][k] for r in rows]) for k in ["total", "ann", "dd", "sharpe"]}
    agg_b = {k: np.mean([r["bh"][k] for r in rows]) for k in ["total", "ann", "dd", "sharpe"]}
    lines.append(f"| **13指数均值** | {agg_s['total']:+.0f}% | {agg_s['ann']:+.1f}% | "
                 f"{agg_s['dd']:.0f}% | {agg_s['sharpe']:.2f} | {agg_b['total']:+.0f}% | "
                 f"{agg_b['ann']:+.1f}% | {agg_b['dd']:.0f}% | {agg_b['sharpe']:.2f} | - |")
    report = "\n".join(lines)
    print(report)
    out_dir = os.path.join(ROOT, "output", "tuning")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "strategy_backtest.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()