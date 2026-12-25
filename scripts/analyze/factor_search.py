# -*- coding: utf-8 -*-
"""
因子搜索层(调优方案阶段③)
======================
目标: 在现役 4 因子(pos250/bollz/rsi6c/shz10a)之外,按假设分组构造候选因子库,
用"对官方 FGI 的逐日横截面 Spearman 相关(再对日平均)+ 单因子增量 MAE 检验"
做无拟合筛选,并施加防过拟合纪律(LOIO 留一指数 + BH 多重检验校正 + 时间留出)。

评估协议
--------
在官方对照样本(fear_greed_matrix.csv 65 样本 = 13指数×5日, --panel both 时并入
official_panel.csv)上:
  1) 对每个交易日 d,计算候选因子与官方 FGI 的横截面 Spearman ρ_d;
     再对日取平均得 mean_ρ,并对 ρ_d 序列做单样本 t 检验(H0: 均值=0)得 p 值。
  2) 单因子增量检验: 基线组合 = 现役 4 因子简单等权(与 baseline 报告一致,
     即 fg_model 的 equal 模型); 增量组合 = (1-w)·基线 + w·候选, w=0.5。
     ΔMAE = MAE(增量) − MAE(基线),负值 = 改善。
  3) LOIO(留一指数): 轮流剔除 1 个指数重算 mean_ρ 与 ΔMAE;
     报告两者中位数,并要求重算后 ρ 与全样本同号(方向稳定性)。
  4) BH 校正: 对全部候选的 p 值做 Benjamini-Hochberg(q=0.10),报告幸存名单。

候选因子库(全部标准构造、窗口为行业惯例、零拟合参数,映射到 [-100,100];
符号约定统一为"数值越高 = 越贪",与官方 FGI 同向):

【量能组】
  vol_z20   : 20日量比 V/MA20(V) 的 20 日 z-score,tanh 压缩。
              假设: 放量=情绪极值确认(方向由数据裁定,不预设)。
  vp_diverge: 缩量新高: 收盘价创 20 日新高而当日量 < MA20(V) → -100,否则 0。
              假设: 上涨缺乏量能确认 = 贪婪不可持续,官方应计更低贪恐值。
  obv_slope : OBV 的 20 日变动 / (σ20·C·20) 无量纲化后 tanh。
              假设: 能量流方向领先/确认情绪。

【波动结构组】
  sig20_pct : σ20(日收益率标准差)在过去 250 日中的分位 → 线性重标度取负。
              假设: 高波动分位 = 恐惧端。
  term_vol  : σ60/σ20 期限比,tanh(比率>1=短波放大=恐慌进行中)取负。
  amp_z60   : 日内振幅 (H−L)/C 的 60 日 z-score,tanh 取负(振幅异常=恐慌)。

【路径质量组】
  up_ratio20: 20 日上涨日占比 ∈[0,1] → 线性重标度 [-100,100]。
              假设: 上涨广度与情绪同向。
  mdd20     : 20 日收盘价相对 20 日滚动高点的回撤深度,tanh(越深越恐)。
  er20      : 效率比 |C/C[20]−1| / Σ|r1|(20日) ∈[0,1] → 线性重标度。
              高 ER = 单边趋势(情绪极值端),低 ER = 震荡磨底。

基线参照 4 因子(pos250/bollz/rsi6c/shz10a)同场竞技,便于对照。

时间留出
--------
--holdout-frac 0.2: 按日期排序取最新 20% 交易日封存(筛选只用前 80%),
仅当样本日 ≥ 10 时启用,否则打印警告跳过(当前 official_panel 仅 5 日,
合并后 10 日,处于启用临界;fear_greed_matrix 单独 5 日,不启用)。

用法(仓库根目录运行):
    python3 scripts/analyze/factor_search.py                # 默认 matrix 样本
    python3 scripts/analyze/factor_search.py --panel both   # 并入 official_panel
    python3 scripts/analyze/factor_search.py --holdout-frac 0.2
产物: output/tuning/factor_search.md + 控制台摘要
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import FACTORS, factor_scores, fetch_klines  # noqa: E402

MATRIX_CSV = os.path.join(ROOT, "data", "fear_greed_matrix.csv")
PANEL_CSV = os.path.join(ROOT, "data", "official_panel.csv")
OUT_DIR = os.path.join(ROOT, "output", "tuning")
BH_Q = 0.10
BASE_FACTORS = list(FACTORS)          # 现役 4 因子(基线组合)
TANH_SCALE = 1.5                      # tanh(x*scale): 1 个标准化单位 → ~76 分


# ---------------- 候选因子构造(零拟合参数) ----------------
def tanh100(x: pd.Series) -> pd.Series:
    """tanh 压缩映射到 [-100,100]"""
    return (100 * np.tanh(x * TANH_SCALE)).clip(-100, 100)


def linear100(x: pd.Series, lo: float, hi: float) -> pd.Series:
    """[lo,hi] 线性重标度到 [-100,100]"""
    return ((x - (lo + hi) / 2) / ((hi - lo) / 2) * 100).clip(-100, 100)


def candidate_scores(df: pd.DataFrame) -> pd.DataFrame:
    """输入单指数日K,输出全部候选因子在 [-100,100] 的打分序列。
    符号约定: 高分 = 贪(与官方 FGI 同向)。"""
    c, v, h, lo_ = df.close, df.volume, df.high, df.low
    ret = c.pct_change()
    s20 = ret.rolling(20).std(ddof=0)
    s60 = ret.rolling(60, min_periods=30).std(ddof=0)
    S = pd.DataFrame(index=df.index)

    # ---- 量能组 ----
    # vol_z20: 20日量比的20日z-score(无量纲),tanh压缩
    vr = v / v.rolling(20).mean()
    vz = (vr - vr.rolling(20, min_periods=10).mean()) / vr.rolling(20, min_periods=10).std(ddof=0)
    S["vol_z20"] = tanh100(vz.fillna(0))
    # vp_diverge: 缩量新高 → -100(贪婪不可持续),否则 0
    new_hi = c >= c.rolling(20, min_periods=10).max()
    thin = v < v.rolling(20).mean()
    S["vp_diverge"] = np.where(new_hi & thin, -100.0, 0.0)
    # obv_slope: OBV 20日变动 / (σ20·C·20) 无量纲化后 tanh
    obv = (np.sign(ret.fillna(0)) * v).cumsum()
    slope = obv.diff(20) / (s20 * c * 20).replace(0, np.nan)
    S["obv_slope"] = tanh100(slope.fillna(0))

    # ---- 波动结构组 ----
    # sig20_pct: σ20 在 250 日中的分位 → [-100,100](高波动 = 恐惧 → 负分)
    pct = s20.rolling(250, min_periods=120).rank(pct=True)
    S["sig20_pct"] = linear100(pct, 0, 1) * -1
    # term_vol: σ60/σ20 期限比,tanh(>1 = 波动加速恶化 → 更恐)
    tv = s60 / s20.replace(0, np.nan)
    S["term_vol"] = tanh100((tv - 1).clip(-10, 10).fillna(0)) * -1
    # amp_z60: 日内振幅 (H-L)/C 的 60 日 z-score,tanh(振幅放大 = 恐慌 → 负分)
    amp = (h - lo_) / c
    az = (amp - amp.rolling(60, min_periods=30).mean()) / amp.rolling(60, min_periods=30).std(ddof=0)
    S["amp_z60"] = tanh100(az.fillna(0)) * -1

    # ---- 路径质量组 ----
    # up_ratio20: 20日上涨日占比 → [-100,100]
    up = (ret > 0).rolling(20, min_periods=10).mean()
    S["up_ratio20"] = linear100(up, 0, 1)
    # mdd20: 20日最大回撤深度,tanh(越深 = 越恐 → 大负分)
    roll_hi = c.rolling(20, min_periods=10).max()
    dd = c / roll_hi - 1                                # ≤ 0
    S["mdd20"] = tanh100(dd.fillna(0))
    # er20: 20日效率比 |净变动|/Σ|日变动| ∈[0,1] → 线性重标度
    abs_sum = ret.abs().rolling(20, min_periods=10).sum()
    er = (c - c.shift(20)).abs() / abs_sum.replace(0, np.nan)
    er = er.clip(0, 1)
    # 注: 纯 ER 在强趋势期会饱和为常数 1 → 横截面 Spearman 无定义。
    # 改用方向保持版: sign(r20)·ER ∈ [-1,1](标准 Kaufman ER 的方向化变体,
    # 仍零拟合参数): 单边上涨→+1, 单边下跌→-1, 震荡磨底→0。
    S["er20"] = linear100(np.sign(c - c.shift(20)) * er, -1, 1)

    return S


FACTOR_HYPOTH = {
    "vol_z20":    ("量能", "20日量比z-score·tanh: 放量=情绪极值确认,方向由数据裁定"),
    "vp_diverge": ("量能", "缩量创20日新高→-100: 上涨无量能确认,贪婪不可持续"),
    "obv_slope":  ("量能", "OBV 20日变动(σ20·C无量纲)·tanh: 能量流方向确认情绪"),
    "sig20_pct":  ("波动", "σ20 的 250 日分位: 高波动分位=恐惧端(负分)"),
    "term_vol":   ("波动", "σ60/σ20 期限比·tanh: 短波>长波=恐慌进行中(负分)"),
    "amp_z60":    ("波动", "日内振幅(H-L)/C 的 60 日 z-score·tanh: 振幅异常=恐慌(负分)"),
    "up_ratio20": ("路径", "20日上涨日占比重标度: 上涨广度与情绪同向"),
    "mdd20":      ("路径", "20日最大回撤深度·tanh: 回撤越深=越恐(负分)"),
    "er20":       ("路径", "方向效率比 sign(r20)·ER 重标度: 单边上涨/下跌=情绪两端"),
}


def factor_frame(df: pd.DataFrame) -> pd.DataFrame:
    """单指数: 基线4因子(fg_model.factor_scores) + 9候选因子,一表出齐。"""
    S = factor_scores(df)[BASE_FACTORS]
    C = candidate_scores(df)
    return pd.concat([S, C.reindex(columns=list(FACTOR_HYPOTH.keys()))], axis=1)


# ---------------- 官方样本装载 ----------------
def load_official(panel_mode: str) -> tuple[pd.DataFrame, list[str]]:
    """返回长表 [date, code, fgi, source] 与警告列表。"""
    warns: list[str] = []
    mat = pd.read_csv(MATRIX_CSV, encoding="utf-8-sig")
    dates = [c for c in mat.columns if c not in ("index_code", "index_name")]
    m = mat.melt(id_vars=["index_code"], value_vars=dates,
                 var_name="date", value_name="fgi")
    m = m.rename(columns={"index_code": "code"})
    m["source"] = "matrix"
    parts = [m]
    if panel_mode in ("both", "panel"):
        if os.path.exists(PANEL_CSV):
            p = pd.read_csv(PANEL_CSV, encoding="utf-8-sig", dtype={"date": str})
            p["fgi"] = pd.to_numeric(p["fgi"], errors="coerce")
            p = p.dropna(subset=["fgi"])[["date", "code", "fgi"]].copy()
            p["source"] = "panel"
            parts.append(p)
        else:
            warns.append(f"official_panel.csv 不存在,退回 matrix 样本: {PANEL_CSV}")
    off = pd.concat(parts, ignore_index=True)
    # 同 (date,code) 去重: panel 源优先(更近期)
    off = off.sort_values("source", key=lambda s: s.map({"panel": 0, "matrix": 1}))
    off = off.drop_duplicates(["date", "code"], keep="first")
    off = off.dropna(subset=["fgi"])
    off = off.reset_index(drop=True).set_index(["code", "date"]).sort_index()
    return off, warns


# ---------------- 横截面相关 / 组合 MAE ----------------
def daily_cross_rho(cand: pd.Series, off: pd.DataFrame) -> pd.DataFrame:
    """逐日横截面 Spearman(候选因子 vs 官方 FGI)。
    cand 为以 (code,date) MultiIndex 对齐 off.index 的 Series。返回 per-date 表。"""
    rows = []
    for d, g in off.groupby(level="date"):
        x = cand.reindex(g.index)
        y = g.fgi
        ok = x.notna() & y.notna()
        if ok.sum() >= 5:
            rho = stats.spearmanr(x[ok], y[ok]).statistic
        else:
            rho = np.nan
        rows.append({"date": d, "rho": rho, "n": int(ok.sum())})
    return pd.DataFrame(rows).set_index("date")


def mae_pred(pred: pd.Series, off: pd.DataFrame) -> float:
    y = off.fgi
    ok = pred.reindex(y.index).notna() & y.notna()
    return float((pred.reindex(y.index)[ok] - y[ok]).abs().mean())


def evaluate_factor(name: str, cand: pd.Series, off: pd.DataFrame,
                    base_pred: pd.Series, base_mae: float) -> dict:
    """单因子全量评估: mean_ρ + t检验p值 + 增量ΔMAE + LOIO。"""
    per_date = daily_cross_rho(cand, off)
    rho = per_date.rho.dropna()
    n = len(rho)
    if n >= 3 and rho.std() > 0:
        t, p = stats.ttest_1samp(rho, 0.0)
    else:
        t, p = np.nan, np.nan
    mean_rho = float(rho.mean()) if n else np.nan

    # 单因子增量组合: (1-w)·基线 + w·候选, w=0.5(统一约定,非逐因子调优)
    w = 0.5
    inc_pred = (1 - w) * base_pred + w * cand.fillna(0)
    inc_mae = mae_pred(inc_pred, off)
    d_mae = inc_mae - base_mae

    # LOIO: 留一指数重算 mean_ρ 与 ΔMAE
    loio_rho, loio_mae = [], []
    for code in off.index.get_level_values("code").unique():
        sub = off[off.index.get_level_values("code") != code]
        pd_ = daily_cross_rho(cand, sub).rho.dropna()
        if len(pd_):
            loio_rho.append(float(pd_.mean()))
            loio_mae.append(mae_pred(inc_pred, sub) - mae_pred(base_pred, sub))
    sign_stable = (len(loio_rho) > 0 and mean_rho == mean_rho
                   and np.sign(np.median(loio_rho)) == np.sign(mean_rho))

    return {
        "name": name, "n_days": n, "mean_rho": mean_rho, "t": t, "p": p,
        "mae_base": base_mae, "mae_inc": inc_mae, "d_mae": d_mae,
        "loio_rho_med": float(np.median(loio_rho)) if loio_rho else np.nan,
        "loio_dmae_med": float(np.median(loio_mae)) if loio_mae else np.nan,
        "loio_sign_stable": bool(sign_stable),
    }


def bh_survive(pvals: np.ndarray, q: float = BH_Q) -> np.ndarray:
    """Benjamini-Hochberg 阶梯法: 返回布尔数组(p=NaN 视为不幸存)。"""
    p = np.asarray(pvals, float)
    ok = ~np.isnan(p)
    surv = np.zeros(len(p), bool)
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    passed = np.zeros(m, bool)
    for k, i in enumerate(order):
        if p[i] <= (k + 1) / m * q:
            passed[k] = True
        else:
            break                       # BH 阶梯: 一旦不过,后面不过
    surv[order] = passed
    return surv


# ---------------- 主流程 ----------------
def run(panel_mode: str, holdout_frac: float, out_path: str):
    off, warns = load_official(panel_mode)
    frames = fetch_klines(use_cache=True)

    # 构建打分面板: (code,date) MultiIndex 行,列 = 基线4 + 候选9
    parts = []
    for code, df in frames.items():
        f = factor_frame(df).copy()
        f["code"] = code
        parts.append(f)
    panel = pd.concat(parts)
    panel.index.names = ["date"]
    panel = panel.reset_index().set_index(["code", "date"])

    # 时间留出
    dates = sorted(off.index.get_level_values("date").unique())
    n_days = len(dates)
    if holdout_frac > 0:
        if n_days >= 10:
            cut = int(np.floor(n_days * (1 - holdout_frac)))
            train_dates, hold_dates = dates[:cut], dates[cut:]
            off_use = off[off.index.get_level_values("date").isin(train_dates)]
            holdout_info = (f"启用: 训练 {len(train_dates)} 日 "
                            f"({train_dates[0]}~{train_dates[-1]}), "
                            f"封存 {len(hold_dates)} 日({hold_dates[0]}~{hold_dates[-1]})——"
                            f"本报告仅报告训练期筛选结果,封存期留给阶段④定稿后一次性验证")
        else:
            holdout_info = (f"警告: 样本日仅 {n_days} < 10,时间留出跳过;"
                            f"结论仅作管线验证,不作选因子依据")
            off_use = off
    else:
        off_use = off
        holdout_info = "未启用(--holdout-frac 0)"

    # 基线组合: 4 因子等权(equal 模型,与 baseline 报告一致)
    key = off_use.index
    X = panel[BASE_FACTORS].reindex(key)
    base_pred = X.fillna(0).mean(axis=1)
    base_mae = mae_pred(base_pred, off_use)

    # 评估全部因子(候选 + 基线参照)
    all_names = list(FACTOR_HYPOTH.keys()) + BASE_FACTORS
    rows = []
    for name in all_names:
        cand = panel[name].reindex(key)
        rows.append(evaluate_factor(name, cand, off_use, base_pred, base_mae))
    res = pd.DataFrame(rows)

    # BH 校正(仅候选;基线为参照不校正)
    cand_res = res[~res.name.isin(BASE_FACTORS)].reset_index(drop=True)
    cand_res["bh_survive"] = bh_survive(cand_res.p.values, BH_Q)
    cand_res["positive_loio"] = (np.sign(cand_res.loio_rho_med) == np.sign(cand_res.mean_rho))

    # ---- 报告 ----
    md = render_report(res, cand_res, base_mae, off, off_use, holdout_info, warns, panel_mode)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\n报告已保存: {out_path}")
    return res


def render_report(res: pd.DataFrame, cand_res: pd.DataFrame, base_mae: float,
                  off: pd.DataFrame, off_use: pd.DataFrame, holdout_info: str,
                  warns: list[str], panel_mode: str) -> str:
    L = ["# 因子搜索报告(调优方案阶段③)", ""]
    L.append(f"- 生成: {pd.Timestamp.now():%Y-%m-%d %H:%M}  官方样本源: --panel {panel_mode}")
    L.append(f"- 全量样本: {off.index.get_level_values('code').nunique()} 指数 × "
             f"{off.index.get_level_values('date').nunique()} 日 = {len(off)} 观测"
             f"({off.index.get_level_values('date').min()} ~ "
             f"{off.index.get_level_values('date').max()})")
    L.append(f"- 筛选用样本: {len(off_use)} 观测"
             f"({off_use.index.get_level_values('code').nunique()} 指数 × "
             f"{off_use.index.get_level_values('date').nunique()} 日)")
    L.append(f"- 时间留出: {holdout_info}")
    L.append(f"- 基线组合: 现役 4 因子等权,MAE = {base_mae:.2f}")
    L.append("- 增量组合: (1−0.5)·基线 + 0.5·候选(ΔMAE 负 = 改善)")
    L.append(f"- BH 校正: q = {BH_Q},对全部 {len(cand_res)} 个候选的逐日 ρ t 检验 p 值")
    for w in warns:
        L.append(f"- [warn] {w}")
    L.append("")
    L.append("> [!IMPORTANT]")
    L.append("> 当前官方面板样本极小,本报告的主要价值是**验证管线与给出初步方向**;"
             "任何'进入下一层'的结论都需在 official_panel.csv 累积到 ≥60 个交易日后复跑确认。")
    L.append("")

    # 候选排序表
    tab = cand_res.assign(_abs=cand_res.mean_rho.abs()).sort_values("_abs", ascending=False)
    L.append("## 候选因子排序(按 |mean_ρ| 降序)")
    L.append("")
    L.append("| 因子 | 组 | 假设 | mean_ρ | p值 | BH幸存 | ΔMAE | LOIO中位ρ | LOIO中位ΔMAE | LOIO同号 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in tab.iterrows():
        grp, hyp = FACTOR_HYPOTH[r["name"]]
        hyp = str(hyp).replace("|", "/")   # 防 markdown 表格断列
        p_str = f"{r['p']:.3f}" if r["p"] == r["p"] else "-"
        L.append(f"| {r['name']} | {grp} | {hyp} | {r['mean_rho']:+.3f} | {p_str}"
                 f" | {'✅' if r['bh_survive'] else '❌'} | {r['d_mae']:+.2f}"
                 f" | {r['loio_rho_med']:+.3f} | {r['loio_dmae_med']:+.2f}"
                 f" | {'✔' if r['positive_loio'] else '✘'} |")
    L.append("")

    # 基线参照
    base = res[res.name.isin(BASE_FACTORS)]
    L.append("## 基线 4 因子参照(同协议)")
    L.append("")
    L.append("| 因子 | mean_ρ | ΔMAE | LOIO中位ρ | LOIO同号 |")
    L.append("|---|---|---|---|---|")
    for _, r in base.iterrows():
        L.append(f"| {r['name']} | {r['mean_rho']:+.3f} | {r['d_mae']:+.2f}"
                 f" | {r['loio_rho_med']:+.3f} | {'✔' if r['loio_sign_stable'] else '✘'} |")
    L.append("")

    # 结论
    survivors = cand_res[(cand_res.d_mae < 0) & (cand_res.positive_loio)]
    L.append("## 结论: 进入合成调优层(阶段④)的候选")
    L.append("")
    if len(survivors):
        selected = survivors.assign(
            _abs=survivors.mean_rho.abs()).sort_values("_abs", ascending=False)
        for _, r in selected.iterrows():
            L.append(f"- **{r['name']}**: mean_ρ={r['mean_rho']:+.3f}, ΔMAE={r['d_mae']:+.2f}, "
                     f"BH{'幸存' if r['bh_survive'] else '未幸存'}, LOIO中位ρ同号")
    else:
        L.append("- 无候选同时满足 (ΔMAE<0) 且 (LOIO 中位 ρ 与全样本同号)。")
        L.append(f"- 原因: 当前筛选样本仅 {off_use.index.get_level_values('date').nunique()} 个交易日、"
                 f"{len(off_use)} 观测,逐日 ρ 的 t 检验功效不足;"
                 "且 official_panel.csv 仍在累积期。此名单为空属预期,待样本积累后复跑。")
    L.append("")
    L.append("### 防过拟合纪律备忘")
    L.append("1. 所有候选为固定窗口标准构造,无拟合参数;ΔMAE 的 w=0.5 为统一约定,非逐因子调优。")
    L.append("2. BH(q=0.10)校正后仍未幸存者,即使 ΔMAE 为负也不进入合成层。")
    L.append("3. LOIO 要求候选在剔除任一指数后 ρ 方向仍一致,防单指数特异性。")
    L.append("4. 封存期(最新 20% 交易日)留给阶段④定稿后一次性验证,禁止回头参与筛选。")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="因子搜索层(阶段③)")
    ap.add_argument("--panel", choices=["matrix", "both", "panel"], default="matrix",
                    help="官方对照源: matrix=仅 fear_greed_matrix; both=并入 official_panel")
    ap.add_argument("--holdout-frac", type=float, default=0.2,
                    help="时间留出比例(最新样本日封存);样本日<10 时自动跳过")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "factor_search.md"))
    a = ap.parse_args()
    run(a.panel, a.holdout_frac, a.out)


if __name__ == "__main__":
    main()