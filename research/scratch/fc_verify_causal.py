# -*- coding: utf-8 -*-
"""
因果修复验证脚本 (fix-causal)
=============================
对比 fg_model.event_positions 修复前(非因果, 低点当日入场)与修复后
(因果, 确认日次日入场)的关键数字:

1. 事件研究: 极恐事件, 低点入场 vs 确认日入场的 +20d alpha/胜率
2. 全指数回测: 事件化状态机 年化/回撤/Sharpe/暴露/换手 均值对比
3. 入场滞后统计: 低点 -> 确认日的延迟分布

用法: python3 output/scratch/fc_verify_causal.py [--baseline]
  --baseline: 只算旧(非因果)口径, 用于修复前存档
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import fg_model
from fg_model import EVENT_GAP

COST = 0.001
HORIZON = 20


def load_long() -> pd.DataFrame:
    p = os.path.join(ROOT, "output", "fgi_long.csv")
    df = pd.read_csv(p)
    df["date"] = df["date"].astype(str)
    return df


# ---------------- 旧版(非因果)事件扫描: 与修复前 fg_model 逐行一致 ----------------
def events_extreme_old(f, thr, mode="low", gap=EVENT_GAP):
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


# ---------------- 事件研究 ----------------
def fwd_ret(c: np.ndarray, i: int, h: int = HORIZON) -> float:
    """从第 i 日收盘到第 i+h 日收盘的收益; 数据不足返回 nan。"""
    if i + h < len(c):
        return float(c[i + h] / c[i] - 1)
    return np.nan


def event_study(df: pd.DataFrame):
    """对每个极恐事件: 低点入场 vs 确认日入场 的 +20d alpha 与胜率。"""
    rows = []
    for code, g in df.groupby("code"):
        g = g.sort_values("date")
        f = g["FGI"].values.astype(float)
        c = g["close"].values.astype(float)
        dates = g["date"].values
        old_evs = events_extreme_old(f, fg_model.EVENT_FEAR_THR, "low")
        new_evs = fg_model.events_extreme_causal(f, fg_model.EVENT_FEAR_THR, "low")
        assert len(old_evs) == len(new_evs), f"{code}: {len(old_evs)} vs {len(new_evs)}"
        for (s0, l0), (s1, l1, conf1) in zip(old_evs, new_evs):
            assert l0 == l1, f"{code}: low mismatch {l0} vs {l1}"
            rows.append({"code": code, "start": int(s0), "low": int(l0),
                         "conf": int(conf1), "lag": int(conf1 - l0),
                         "low_date": dates[l0],
                         "conf_date": dates[min(conf1, len(dates) - 1)],
                         "r_low20": fwd_ret(c, l0), "r_conf20": fwd_ret(c, conf1)})
    ev = pd.DataFrame(rows)
    return ev


def summarize_ev(ev: pd.DataFrame) -> dict:
    ok = ev.dropna(subset=["r_low20"])
    out = {
        "n_events": int(len(ev)),
        "n_low": int(len(ok)),
        "alpha_low_mean": float(ok["r_low20"].mean() * 100),
        "win_low": float((ok["r_low20"] > 0).mean() * 100),
    }
    if ev["conf"].notna().any():
        okc = ev.dropna(subset=["r_conf20"])
        lag = ev.dropna(subset=["lag"])["lag"]
        out.update({
            "lag_mean": float(lag.mean()), "lag_median": float(lag.median()),
            "lag_p90": float(lag.quantile(0.9)), "lag_max": int(lag.max()),
            "frac_lag_gt20": float((lag > 20).mean()),
            "n_conf": int(len(okc)),
            "alpha_conf_mean": float(okc["r_conf20"].mean() * 100),
            "win_conf": float((okc["r_conf20"] > 0).mean() * 100),
        })
    return out


# ---------------- 全指数回测 ----------------
def bt_stats(pos: np.ndarray, close: np.ndarray) -> dict:
    n = len(pos)
    ret = np.zeros(n)
    ret[1:] = close[1:] / close[:-1] - 1
    r = np.zeros(n)
    to = 0.0
    for i in range(1, n):
        hold = pos[i - 1]
        turn = abs(hold - pos[i - 2]) if i >= 2 else abs(hold - 1.0)
        to += turn
        r[i] = hold * ret[i] - turn * COST
    rr = r[1:]
    eq = np.cumprod(1 + rr)
    yrs = len(rr) / 244
    ann = eq[-1] ** (1 / yrs) - 1 if yrs > 0 and eq[-1] > 0 else np.nan
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    vol = rr.std() * np.sqrt(244)
    sharpe = (rr.mean() * 244) / vol if vol > 0 else 0.0
    return {"ann": ann * 100, "dd": dd * 100, "sharpe": sharpe,
            "exposure": float((pos > 0).mean() * 100),
            "turnover": to / yrs}


def _event_positions_legacy(f, cmp_, dev, fear_thr=None, greed_thr=None,
                            rebound=None, rebound_win=None):
    """修复前的 event_positions 复刻(低点当日入场, 非因果), 用于对照。"""
    fear_thr = fg_model.EVENT_FEAR_THR if fear_thr is None else fear_thr
    greed_thr = fg_model.EVENT_GREED_THR if greed_thr is None else greed_thr
    rebound = fg_model.EVENT_REBOUND if rebound is None else rebound
    rebound_win = fg_model.EVENT_REBOUND_WIN if rebound_win is None else rebound_win
    f = np.asarray(f, float); cmp_ = np.asarray(cmp_, float); dev = np.asarray(dev, float)
    n = len(f)
    fear_low = {low for _, low in events_extreme_old(f, fear_thr, "low")}
    greed_high = {peak for _, peak in events_extreme_old(f, greed_thr, "high")}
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


def backtest_all(df: pd.DataFrame, causal: bool) -> pd.DataFrame:
    rows = []
    for code, g in df.groupby("code"):
        g = g.sort_values("date")
        f = g["FGI"].values.astype(float)
        cmp_ = g["compare"].values.astype(float)
        dev = g["deviation"].values.astype(float)
        c = g["close"].values.astype(float)
        if causal:
            pos = fg_model.event_positions(f, cmp_, dev)
        else:
            pos = _event_positions_legacy(f, cmp_, dev)
        # 验收口径(#34): 0->1 建仓次数
        n_entries = int(np.sum((pos[1:] > 0) & (pos[:-1] <= 0)))
        rows.append({"code": code, "entries": n_entries, **bt_stats(pos, c)})
    return pd.DataFrame(rows)


def main():
    baseline = "--baseline" in sys.argv
    df = load_long()
    out = {}
    ev = event_study(df)
    out["event_study"] = summarize_ev(ev)
    print("=== 事件研究(极恐事件, +20d) ===")
    for k, v in out["event_study"].items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    ev.to_csv(os.path.join(HERE, "fc_event_study.csv"), index=False)

    old_bt = backtest_all(df, causal=False)
    out["backtest_legacy"] = old_bt.round(4).to_dict(orient="records")
    print("\n=== 旧口径(非因果)全指数回测 ===")
    print(old_bt.round(3).to_string(index=False))
    print(f"  均值: ann={old_bt.ann.mean():+.2f}% dd={old_bt.dd.mean():.1f}% "
          f"sharpe={old_bt.sharpe.mean():.2f} exp={old_bt.exposure.mean():.1f}% "
          f"建仓合计={int(old_bt.entries.sum())}")

    # 契约检查: causal=False 分支必须逐字节复现修复前行为(legacy 冻结复刻)
    mismatch = 0
    for code, g in df.groupby("code"):
        g = g.sort_values("date")
        f = g["FGI"].values.astype(float)
        cmp_ = g["compare"].values.astype(float)
        dev = g["deviation"].values.astype(float)
        a = fg_model.event_positions(f, cmp_, dev, causal=False)
        b = _event_positions_legacy(f, cmp_, dev)
        if not np.array_equal(a, b):
            mismatch += 1
    print(f"\n[契约] causal=False vs 修复前冻结复刻: {'一致' if mismatch == 0 else f'{mismatch} 个指数不一致!'}")
    assert mismatch == 0, "causal=False 分支与修复前行为不一致!"

    if not baseline:
        new_bt = backtest_all(df, causal=True)
        out["backtest_causal"] = new_bt.round(4).to_dict(orient="records")
        print("\n=== 新口径(因果)全指数回测 ===")
        print(new_bt.round(3).to_string(index=False))
        print(f"  均值: ann={new_bt.ann.mean():+.2f}% dd={new_bt.dd.mean():.1f}% "
              f"sharpe={new_bt.sharpe.mean():.2f} exp={new_bt.exposure.mean():.1f}% "
              f"建仓合计={int(new_bt.entries.sum())} (每指数 {new_bt.entries.mean():.1f})")
        out["mean_legacy"] = {k: float(old_bt[k].mean()) for k in
                              ["ann", "dd", "sharpe", "exposure", "turnover"]}
        out["mean_causal"] = {k: float(new_bt[k].mean()) for k in
                              ["ann", "dd", "sharpe", "exposure", "turnover"]}
        with open(os.path.join(HERE, "fc_verify_numbers.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
    else:
        with open(os.path.join(HERE, "fc_verify_baseline.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\nOK")


if __name__ == "__main__":
    main()