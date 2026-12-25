# -*- coding: utf-8 -*-
"""
事件化状态机参数敏感性测试(2016-01 ~ 今, CRITIC FGI, t+1, 单边0.1%)
=============================================================
扫描三个核心参数的稳健性:
  fear_thr  极恐事件阈值: -50 / -60 / -70
  greed_thr 极贪事件阈值: +50 / +60 / +70
  rebound   回升入场所需反弹幅度: 5 / 10 / 15 / 20 点
其余参数固定(gap=10, rebound_win=15, 恶化阈值同原版)。
产物: output/tuning/event_sensitivity.md
"""
from __future__ import annotations
import itertools, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import (fetch_klines, compute_fgi, market_breadth, INDICES,  # noqa: E402
                      event_positions, EVENT_GAP)

COST = 0.001


def stats_from_pos(pos: np.ndarray, c: np.ndarray) -> dict:
    n = len(pos)
    ret = np.zeros(n)
    ret[1:] = c[1:] / c[:-1] - 1
    r = np.zeros(n)
    for i in range(1, n):
        hold = pos[i - 1]
        turnover = abs(hold - pos[i - 2]) if i >= 2 else abs(hold - 1.0)
        r[i] = hold * ret[i] - turnover * COST
    eq = np.cumprod(1 + r[1:])
    yrs = (n - 1) / 244
    ann = eq[-1] ** (1 / yrs) - 1 if yrs > 0 and eq[-1] > 0 else np.nan
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    vol = r[1:].std() * np.sqrt(244)
    sharpe = (r[1:].mean() * 244) / vol if vol > 0 else np.nan
    return {"ann": ann * 100, "dd": dd * 100, "sharpe": sharpe,
            "exposure": (pos > 0).mean() * 100}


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

    # 预提取每个指数的 (FGI, compare, deviation, close)
    series = {}
    for code, g in L.groupby("code"):
        g = g.sort_values("date")
        series[code] = (g["FGI"].values.astype(float),
                        g["compare"].values.astype(float),
                        g["deviation"].values.astype(float),
                        g["close"].values.astype(float))

    grid = list(itertools.product([-50, -60, -70], [50, 60, 70], [5, 10, 15, 20]))
    rows = []
    for fear_thr, greed_thr, rebound in grid:
        anns, dds, sharpes, exps = [], [], [], []
        for code, (f, cmp_, dev, c) in series.items():
            pos = event_positions(f, cmp_, dev, fear_thr=fear_thr,
                                  greed_thr=greed_thr, rebound=rebound)
            s = stats_from_pos(pos, c)
            anns.append(s["ann"]); dds.append(s["dd"])
            sharpes.append(s["sharpe"]); exps.append(s["exposure"])
        rows.append({"fear_thr": fear_thr, "greed_thr": greed_thr, "rebound": rebound,
                     "ann": np.mean(anns), "dd": np.mean(dds),
                     "sharpe": np.mean(sharpes), "exposure": np.mean(exps),
                     "win_vs_bh": int(np.sum(np.array(anns) > 0))})

    df = pd.DataFrame(rows)
    lines = ["# 事件化状态机参数敏感性(2016-01~, 13指数均值)", ""]
    lines.append("| fear_thr | greed_thr | rebound | 年化 | 回撤 | Sharpe | 暴露 | 正收益指数数 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        mark = " **" if (r.fear_thr, r.greed_thr, r.rebound) == (-60, 60, 10) else ""
        lines.append(f"| {r.fear_thr}{mark} | {r.greed_thr}{mark} | {r.rebound}{mark} | "
                     f"{r['ann']:+.1f}% | {r['dd']:.0f}% | {r['sharpe']:.2f} | "
                     f"{r['exposure']:.0f}% | {r['win_vs_bh']}/13 |")
    lines.append("")
    lines.append(f"年化区间: {df['ann'].min():+.1f}% ~ {df['ann'].max():+.1f}% "
                 f"(中位数 {df['ann'].median():+.1f}%)")
    lines.append(f"回撤区间: {df['dd'].min():.0f}% ~ {df['dd'].max():.0f}%")
    lines.append(f"Sharpe区间: {df['sharpe'].min():.2f} ~ {df['sharpe'].max():.2f}")
    report = "\n".join(lines)
    print(report)
    out_dir = os.path.join(ROOT, "output", "tuning")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "event_sensitivity.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()