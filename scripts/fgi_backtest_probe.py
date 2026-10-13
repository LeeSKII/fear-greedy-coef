# -*- coding: utf-8 -*-
"""FGI 反身性检验:恐慌(FGI低)之后买,平均赚多少?贪婪之后买呢?"""
import json, os, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIST = os.path.join(ROOT, "webapp", "public", "data", "history")

BUCKETS = [
    ("极度恐慌 FGI<-60", lambda v: v < -60),
    ("恐慌 -60~-20",     lambda v: np.logical_and(v >= -60, v < -20)),
    ("中性 -20~20",      lambda v: np.logical_and(v >= -20, v < 20)),
    ("贪婪 20~60",       lambda v: np.logical_and(v >= 20, v < 60)),
    ("极度贪婪 FGI>60",  lambda v: v >= 60),
]
HORIZONS = [1, 5, 10, 20]

def analyze(name, dates, close, fgi):
    n = len(close)
    c = np.array(close, float); f = np.array(fgi, float)
    out = {}
    for hz in HORIZONS:
        fwd = (c[hz:] / c[:-hz] - 1) * 100  # 对齐: fwd[t] 对应 t 日的FGI
        ft = f[:-hz]
        rows = []
        for bname, cond in BUCKETS:
            m = cond(ft)
            if m.sum() < 5:
                rows.append((bname, int(m.sum()), np.nan, np.nan))
                continue
            r = fwd[m]
            rows.append((bname, int(m.sum()), r.mean(), 100 * (r > 0).mean()))
        out[hz] = rows
    return out

files = sorted(glob.glob(os.path.join(HIST, "*.json")))
print(f"{'指数':<10}" + "".join(f"{'| 5日后':>14}" for _ in range(0)))
header = f"{'指数':<12}"
for hz in HORIZONS:
    header += f"{hz:>2}日后: "
print("=" * 100)

results = {}
for fp in files:
    try:
        with open(fp, encoding="utf-8") as fh:
            d = json.load(fh)
    except (json.JSONDecodeError, OSError) as e:
        print(f"skip {fp}: {e}")
        continue
    if "fgi_critic" not in d or "close" not in d:
        print(f"skip {fp}: missing keys")
        continue
    name = d["name"][:8]
    res = analyze(name, d["dates"], d["close"], d["fgi_critic"])
    results[name] = res
    print(f"\n【{name}】({d['code']})")
    for hz in HORIZONS:
        line = f"  +{hz:>2}日: "
        for bname, cnt, mean, win in res[hz]:
            if np.isnan(mean):
                line += f"{bname[:4]}:n={cnt:<3}    "
            else:
                line += f"{bname[:4]}:{mean:+.1f}%(n={cnt:<3},胜{win:.0f}%) "
        print(line)

# 汇总: 全部13指数在"极度恐慌"日的5日后平均
print("\n" + "=" * 100)
print("汇总(13指数合并样本) —— 各FGI桶的 5日/10日 平均前向收益:")
agg = {}
for _name, res in results.items():
    for hz in [5, 10, 20]:
        for bname, cnt, mean, win in res[hz]:
            key = (hz, bname)
            a = agg.setdefault(key, [0.0, 0, 0.0])
            if not np.isnan(mean):
                # 近似: 用桶均值*桶样本数加权
                a[0] += mean * cnt
                a[1] += cnt
                a[2] += win * cnt
for hz in [5, 10, 20]:
    line = f"  +{hz:>2}日: "
    for bname, _ in BUCKETS:
        a = agg.get((hz, bname))
        if a and a[1] > 0:
            line += f"{bname[:4]}:{a[0]/a[1]:+.1f}%(n={a[1]:<4}) "
        else:
            line += f"{bname[:4]}: -        "
    print(line)
