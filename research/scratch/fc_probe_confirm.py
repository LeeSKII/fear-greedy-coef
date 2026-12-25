# -*- coding: utf-8 -*-
"""Probe: which confirmation-day rule reproduces the verifier's lag stats?
Rule A (scanner-close): conf = first non-hit day with i - last_hit > gap
Rule B (rolling-from-low): conf = first T >= low+gap+1 with no worse low in (L, T]
Verifier targets (#9): mean 13.8, median 12, max 59, 7.4% > 20d  (n=391)
"""
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GAP = 10
THR = -60.0


def scan(f, thr=THR, gap=GAP):
    """Scanner semantics identical to old fg_model.events_extreme; also returns
    the scanner-close day (rule A confirmation)."""
    m = f < thr
    n = len(m)
    evs, in_ev = [], False
    start = extreme = -1
    last_hit = -10**9
    for i in range(n):
        if m[i]:
            if not in_ev and i - last_hit > gap:
                in_ev = True
                start = extreme = i
            if f[i] < f[extreme]:
                extreme = i
            last_hit = i
        elif in_ev and i - last_hit > gap:
            evs.append((start, extreme, i))
            in_ev = False
    if in_ev:
        evs.append((start, extreme, n - 1))
    return evs


def conf_rule_b(f, low, gap=GAP):
    """First T >= low+gap+1 such that no f < f[low] in (low, T]."""
    n = len(f)
    for T in range(low + gap + 1, n):
        if np.any(f[low + 1:T + 1] < f[low]):
            continue
        return T
    return n - 1


def main():
    df = pd.read_csv(os.path.join(ROOT, "output", "fgi_long.csv"))
    df["date"] = df["date"].astype(str)
    lagsA, lagsB = [], []
    for code, g in df.groupby("code"):
        g = g.sort_values("date")
        f = g["FGI"].values.astype(float)
        for (s, e, confA) in scan(f):
            lagsA.append(confA - e)
            lagsB.append(conf_rule_b(f, e) - e)
    for name, lags in [("A(scanner-close)", lagsA), ("B(rolling-from-low)", lagsB)]:
        a = np.array(lags)
        print(f"rule {name}: n={len(a)} mean={a.mean():.2f} median={np.median(a):.1f} "
              f"max={a.max()} frac>20={np.mean(a > 20)*100:.1f}%")
    print("target            : n=391 mean=13.8 median=12 max=59 frac>20=7.4%")


if __name__ == "__main__":
    main()