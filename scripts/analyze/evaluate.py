# -*- coding: utf-8 -*-
"""
基线评估(调优方案阶段4的最小实现:evaluate.py)
========================================
在官方面板(data/official_panel.csv,由 collect_site.py 每日累积)上,
对现役模型(equal / critic)计算带置信区间的评估报告:

    - 总表: n / R2 / MAE / RMSE / compare-MAE(日变化还原误差)
    - 分区表: 恐惧 / 中性 / 贪婪 各分区的 MAE 与样本数
    - Bootstrap: 按交易日重采样(整日一起抽,保持横截面结构)的 MAE 95% CI
    - 逐指数残差: 哪些指数系统性偏离

样本日 < 30 时 CI 标注为"不可靠",仅报告点估计——这是设计内的诚实降级。

用法(仓库根目录运行):
    python3 scripts/analyze/evaluate.py                 # 默认 equal + critic
    python3 scripts/analyze/evaluate.py --model critic
    python3 scripts/analyze/evaluate.py --report out.md # 同时写 Markdown 报告
"""
from __future__ import annotations
import argparse, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/analyze/
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import (fetch_klines, compute_fgi, FACTORS,  # noqa: E402
                      INDICES, market_breadth)

PANEL_CSV = os.path.join(ROOT, "data", "official_panel.csv")
OUT_DIR = os.path.join(ROOT, "output", "tuning")


def zone_of(v: float) -> str:
    if v >= 60: return "极度贪婪"
    if v >= 20: return "贪婪"
    if v > -20: return "中性"
    if v > -60: return "恐惧"
    return "极度恐惧"


ZONE3 = {"极度贪婪": "贪婪", "贪婪": "贪婪", "中性": "中性",
         "恐惧": "恐惧", "极度恐惧": "恐惧"}


def load_official() -> pd.DataFrame:
    p = pd.read_csv(PANEL_CSV, encoding="utf-8-sig", dtype={"date": str})
    p["fgi"] = pd.to_numeric(p["fgi"], errors="coerce")
    p["compare"] = pd.to_numeric(p["compare"], errors="coerce")
    return p.dropna(subset=["fgi"])


def evaluate_model(model: str, official: pd.DataFrame) -> dict:
    frames = fetch_klines(use_cache=True)
    # 防御: 官方面板日期超出K线缓存末日时提示刷新,避免静默产出 n=0
    if not official.empty:
        cache_end = max(df.index.max() for df in frames.values())
        panel_end = official.date.max()
        if panel_end > str(cache_end):
            print(f"[warn] 官方面板({panel_end})超出K线缓存末日({cache_end});"
                  f"请先运行 update_data.py 或 evaluate.py --refresh")
    L = compute_fgi(frames, model, market_breadth())
    keep = ["code", "date", "FGI", "compare"]
    mg = official.merge(L[keep], on=["code", "date"], how="inner")
    mg["err"] = mg.FGI - mg.fgi
    mg["cmp_err"] = mg.compare_x - mg.compare_y   # 站点compare - 模型compare
    if mg.empty:
        return {"model": model, "n": 0}
    ok = mg.dropna(subset=["FGI"])
    err = ok.err.values
    r2 = 1 - (err ** 2).mean() / ok.fgi.var() if ok.fgi.var() > 0 else np.nan
    r = np.corrcoef(ok.FGI, ok.fgi)[0, 1] if len(ok) > 2 else np.nan

    # 分区
    ok = ok.assign(zone=ok.fgi.map(lambda v: ZONE3[zone_of(v)]))
    zones = {z: {"n": int(g.shape[0]), "mae": float(g.err.abs().mean())}
             for z, g in ok.groupby("zone")}

    # 逐指数残差
    per_code = (ok.groupby(["code", "name"]).err.agg(["count", "mean", lambda s: s.abs().mean()])
                .rename(columns={"<lambda_0>": "mae"}).round(2))

    # Bootstrap: 按交易日整日重采样
    rng = np.random.default_rng(42)
    dates = ok.date.unique()
    by_date = {d: g.err.values for d, g in ok.groupby("date")}
    boots = []
    n_boot = 2000 if len(dates) >= 30 else 0
    for _ in range(n_boot):
        pick = rng.choice(dates, size=len(dates), replace=True)
        sample = np.concatenate([by_date[d] for d in pick])
        boots.append(np.abs(sample).mean())
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else None

    return {
        "model": model, "n": int(len(ok)), "n_dates": int(len(dates)),
        "r2": float(r2), "pearson": float(r),
        "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
        "compare_mae": float(ok.cmp_err.abs().mean()),
        "zones": zones, "per_code": per_code,
        "mae_ci95": ci, "boot_ok": bool(n_boot),
    }


def render_report(results: list[dict], official: pd.DataFrame) -> str:
    lines = ["# 恐贪模型基线评估报告", ""]
    lines.append(f"- 官方对照面板: {official.date.nunique()} 个交易日 "
                 f"({official.date.min()} ~ {official.date.max()}), {len(official)} 行")
    lines.append(f"- 生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}")
    lines.append("")
    lines.append("| 模型 | n(样本日) | R² | Pearson | MAE | RMSE | compare-MAE | MAE 95%CI |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in results:
        if not r.get("n"):
            lines.append(f"| {r['model']} | 0 | - | - | - | - | - | 无可比对样本 |")
            continue
        ci = (f"[{r['mae_ci95'][0]:.1f}, {r['mae_ci95'][1]:.1f}]"
              if r["mae_ci95"] else "样本日<30,不计算")
        lines.append(f"| {r['model']} | {r['n']} ({r['n_dates']}日) | {r['r2']:.4f} | "
                     f"{r['pearson']:.4f} | {r['mae']:.2f} | {r['rmse']:.2f} | "
                     f"{r['compare_mae']:.2f} | {ci} |")
    lines.append("")
    for r in results:
        if not r.get("n"):
            continue
        lines.append(f"## {r['model']} 分区误差")
        lines.append("")
        lines.append("| 分区 | n | MAE |")
        lines.append("|---|---|---|")
        for z, v in r["zones"].items():
            lines.append(f"| {z} | {v['n']} | {v['mae']:.2f} |")
        lines.append("")
        lines.append(f"### {r['model']} 逐指数残差(按|MAE|降序)")
        lines.append("")
        pc = r["per_code"].sort_values("mae", ascending=False)
        lines.append("| 指数 | n | 平均残差 | MAE |")
        lines.append("|---|---|---|---|")
        for (code, name), row in pc.iterrows():
            lines.append(f"| {name} {code} | {int(row['count'])} | "
                         f"{row['mean']:+.2f} | {row['mae']:.2f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", choices=["equal", "critic"],
                    help="可多次指定;默认 equal+critic")
    ap.add_argument("--report", metavar="MD", help="Markdown 报告输出路径")
    ap.add_argument("--refresh", action="store_true",
                    help="强制在线刷新 K 线缓存(官方面板日期超出缓存末日的常见原因)")
    args = ap.parse_args()
    models = args.model or ["equal", "critic"]

    official = load_official()
    if official.empty:
        print("官方面板为空。先运行: python3 scripts/analyze/collect_site.py")
        sys.exit(1)

    if args.refresh:
        fetch_klines(use_cache=False)
        print("[i] K线缓存已在线刷新。")

    results = [evaluate_model(m, official) for m in models]
    report = render_report(results, official)
    print(report)

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d")
    out = args.report or os.path.join(OUT_DIR, f"baseline_{stamp}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n报告已保存: {out}")


if __name__ == "__main__":
    main()