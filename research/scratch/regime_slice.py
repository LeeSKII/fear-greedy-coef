# -*- coding: utf-8 -*-
"""
制度期切片验证: 2024-09 后 vs 之前(事件化状态机, 2016-01 ~ 今)
=============================================================
背景: 长历史回测(2016~)含 2024-09-24 政策转向后的新制度期(高波动+快速轮动)。
检验事件化状态机的稳健性是否依赖旧制度:
  切片A: 2016-01-01 ~ 2024-09-23(旧制度, 含2016熔断/2018熊市/2020疫情/2022调整)
  切片B: 2024-09-24 ~ 今(新制度期)
两切片分别报告 13 指数均值(原版 H/S/C/B 与事件化)及买入持有对照。
产物: output/tuning/regime_slice.md
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import (fetch_klines, compute_fgi, trend_signal, market_breadth,  # noqa: E402
                      INDICES, event_positions)

COST = 0.001
SPLIT = "2024-09-24"


def stats(r: np.ndarray, n: int) -> dict:
    eq = np.cumprod(1 + r)
    yrs = n / 244
    ann = eq[-1] ** (1 / yrs) - 1 if yrs > 0 and eq[-1] > 0 else np.nan
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    vol = r.std() * np.sqrt(244)
    sharpe = (r.mean() * 244) / vol if vol > 0 else np.nan
    return {"ann": ann * 100, "dd": dd * 100, "sharpe": sharpe,
            "total": (eq[-1] - 1) * 100}


def run_slice(g: pd.DataFrame, strategy: str) -> dict:
    g = g.sort_values("date").reset_index(drop=True)
    f = g["FGI"].values.astype(float)
    cmp_ = g["compare"].values.astype(float)
    dev = g["deviation"].values.astype(float)
    c = g["close"].values.astype(float)
    n = len(g)
    if strategy == "event":
        pos = event_positions(f, cmp_, dev)
    else:
        sig, prev = [], "H"
        for i in range(n):
            row = pd.Series({"FGI": f[i], "compare": cmp_[i], "deviation": dev[i]})
            s = trend_signal(row, prev)
            sig.append(s); prev = s
        pos = np.zeros(n)
        cur = 1.0
        for i in range(n):
            cur = 1.0 if sig[i] in ("B", "H") else 0.0
            pos[i] = cur
    ret = np.zeros(n)
    ret[1:] = c[1:] / c[:-1] - 1
    r = np.zeros(n)
    for i in range(1, n):
        hold = pos[i - 1]
        turnover = abs(hold - pos[i - 2]) if i >= 2 else abs(hold - 1.0)
        r[i] = hold * ret[i] - turnover * COST
    return stats(r[1:], n - 1), (pos > 0).mean() * 100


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

    slices = {"A 旧制度(2016-01~2024-09-23)": L[L.date < SPLIT],
              "B 新制度(2024-09-24~今)": L[L.date >= SPLIT]}
    lines = ["# 制度期切片验证(事件化 vs 原版 H/S/C/B, 单边成本0.1%)", ""]
    for sname, df in slices.items():
        lines.append(f"## {sname}")
        lines.append("")
        lines.append("| 指数 | 原版年化 | 原版回撤 | 事件化年化 | 事件化回撤 | 事件化Sharpe | 事件化暴露 | BH年化 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        agg = {"orig": [], "evt": [], "bh": [], "exp": []}
        for code, g in df.groupby("code"):
            if len(g) < 60:
                continue
            so, eo = run_slice(g, "orig")
            se, ee = run_slice(g, "event")
            # BH
            gg = g.sort_values("date")
            c = gg["close"].values.astype(float)
            bh = stats((c[1:] / c[:-1] - 1)[1:], len(c) - 1)
            agg["orig"].append(so); agg["evt"].append(se); agg["bh"].append(bh); agg["exp"].append(ee)
            lines.append(f"| {INDICES[code][1]} | {so['ann']:+.1f}% | {so['dd']:.0f}% | "
                         f"{se['ann']:+.1f}% | {se['dd']:.0f}% | {se['sharpe']:.2f} | "
                         f"{ee:.0f}% | {bh['ann']:+.1f}% |")
        m = lambda k, d: np.mean([x[k] for x in d])
        lines.append(f"| **均值** | {m('ann', agg['orig']):+.1f}% | {m('dd', agg['orig']):.0f}% | "
                     f"{m('ann', agg['evt']):+.1f}% | {m('dd', agg['evt']):.0f}% | "
                     f"{m('sharpe', agg['evt']):.2f} | {np.mean(agg['exp']):.0f}% | "
                     f"{m('ann', agg['bh']):+.1f}% |")
        lines.append("")
    report = "\n".join(lines)
    print(report)
    out_dir = os.path.join(ROOT, "output", "tuning")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "regime_slice.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()