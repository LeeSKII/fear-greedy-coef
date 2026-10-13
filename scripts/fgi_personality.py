# -*- coding: utf-8 -*-
"""板块性格分类: 10年 FGI_t vs +20d 前向收益的 Spearman 相关性, 按指数分三类

  反向有效 (contrarian): rho 显著为负 → "别人恐慌我贪婪"成立, 恐慌是机会
  动量延续 (momentum):   rho 显著为正 → 恐慌是趋势起点, 极恐日躲开
  中性 (neutral):        不显著 → 无一致方向

显著性阈值: |rho| > 2/sqrt(n) (Spearman 标准误 ≈ 1/sqrt(n), 约 95% 区间)。
纯描述性统计, 供前端角标使用, 不构成交易指令。

输入:  output/fgi_long.csv  (fgi_longhist.py 产物, 2016-01~ 全窗口)
输出:  webapp/public/data/personality.json
用法:  python scripts/fgi_personality.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "output", "fgi_long.csv")
OUT = os.path.join(ROOT, "webapp", "public", "data", "personality.json")

LABELS = {
    "contrarian": ("反向有效", "#27ae60"),
    "momentum": ("动量延续", "#e74c3c"),
    "neutral": ("中性", "#8494a6"),
}

def _spearman_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman rho 与双尾 p 值(pandas 秩相关 + t 分布换算, 与 scipy.spearmanr 等价)"""
    rho = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
    n2 = len(x)
    if n2 < 3 or abs(rho) >= 1.0 or rho != rho:
        return rho, float("nan")
    tstat = rho * float(np.sqrt((n2 - 2) / (1 - rho * rho)))
    p = float(2 * tdist.sf(abs(tstat), n2 - 2))
    return rho, p

def classify(g: pd.DataFrame) -> dict:
    g = g.sort_values("date").reset_index(drop=True)
    if not g["date"].is_monotonic_increasing:
        raise ValueError("日期未升序")
    f = g["FGI"].values.astype(float)
    c = g["close"].values.astype(float)
    n = len(g)
    hz = 20
    if n <= hz + 50:
        return {"n": n, "rho": None, "p": None, "threshold": None, "class": "neutral"}
    fwd = (c[hz:] / c[:-hz] - 1) * 100
    rho, p = _spearman_p(f[:-hz], fwd)
    thr = 2.0 / float(np.sqrt(n))
    if np.isfinite(rho) and p < 0.05:
        cls = "contrarian" if rho < 0 else "momentum"
    else:
        cls = "neutral"
    return {"n": n, "rho": round(rho, 3), "p": p,
            "threshold": round(thr, 3), "class": cls}


def main():
    df = pd.read_csv(SRC)
    entries = {}
    print(f"{'指数':<8}{'n':>6}{'rho':>9}{'p':>12}{'阈值':>8}  分类")
    for code, g in df.groupby("code"):
        name = g["name"].iloc[0]
        r = classify(g)
        label, _ = LABELS[r["class"]]
        rho_s = f"{r['rho']:+.3f}" if r["rho"] is not None else "  n/a"
        p_s = f"{r['p']:.2e}" if r["p"] is not None else "   -"
        thr_s = f"{r['threshold']:.3f}" if r["threshold"] is not None else "-"
        print(f"{name:<8}{r['n']:>6}{rho_s:>9}{p_s:>12}{thr_s:>8}  {label}")
        entries[code] = {"name": name, **r}
    payload = {
        "generated_from": "output/fgi_long.csv (2016-01~ 全窗口, fgi_longhist.py)",
        "method": "Spearman(FGI_t, +20日收益); |rho|>2/sqrt(n) 且 p<0.05 → 反向有效/动量延续, 否则中性",
        "labels": {k: {"label": v[0], "color": v[1]} for k, v in LABELS.items()},
        "indices": entries,
    }
    try:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
    except OSError as e:
        raise SystemExit(f"无法创建输出目录: {e}") from e
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
    except OSError as e:
        raise SystemExit(f"写入失败 {OUT}: {e}") from e
    print(f"\n[输出] {OUT}  ({len(entries)} 个指数)")


if __name__ == "__main__":
    main()
