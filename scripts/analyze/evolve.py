# -*- coding: utf-8 -*-
"""
walk-forward 自进化调优骨架(evolution-plan 第②层落地)
===============================================
目标函数 = tanh(Sharpe) + λ1·tanh(Calmar) − λ2·tanh(Turnover/10)(风险调整, 防脆弱;
有界压缩防止负收益区 Calmar 主导, 与 perf_one 实现一致)
验证协议 = 滚动训练窗调参 → 后续验证窗评估样本外绩效;最新20%交易日永久封存。

首个进化对象: 事件化状态机 4 参数(fear_thr/greed_thr/rebound/rebound_win)。
防自指校准: 目标变量是未来收益(价格), FGI 仅用 T 日及之前信息;
           参数只在训练窗内拟合, 验证窗只评估不调参。

用法(仓库根目录):
    python3 scripts/analyze/evolve.py                 # 完整 walk-forward
    python3 scripts/analyze/evolve.py --quick         # 快速验证(2个滚动窗)
    python3 scripts/analyze/evolve.py --grid coarse   # 粗网格(默认)
产物: output/tuning/evolve_report.md
"""
from __future__ import annotations
import argparse, itertools, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fg_model import event_positions, INDICES  # noqa: E402

COST = 0.001                 # 单边成本
TRAIN_YEARS = 3              # 训练窗(年)
STEP_MONTHS = 6              # 滚动步长(月)
HOLDOUT_FRAC = 0.20          # 永久封存比例
LAM1, LAM2 = 1.0, 0.5        # Calmar / Turnover 权重

# 事件化状态机参数搜索空间(粗网格)
GRID = {
    "fear_thr": [-70, -60, -50, -40],
    "greed_thr": [40, 50, 60, 70],
    "rebound": [5, 10, 15, 20],
    "rebound_win": [10, 15, 20, 25],
}
DEFAULTS = dict(fear_thr=-60, greed_thr=60, rebound=10, rebound_win=15)

# 扩边界网格(wide): 恐慌/贪婪阈值向两端扩展, 用于判别最优解是否坍缩到搜索空间边界
WIDE_GRID = {
    "fear_thr": [-80, -70, -60, -50, -40, -30],
    "greed_thr": [20, 30, 40, 50, 60, 70],
    "rebound": [5, 10, 15, 20],
    "rebound_win": [10, 15, 20, 25],
}

# 约束网格(constrained): 贪婪阈值钉在站点 ±60 分区口径(有金融含义, 非数据驱动),
# 只进化恐慌入场阈值与回升确认参数 —— 从根源杜绝贪婪阈值边界坍缩。
# 2026-12-13 边界判别实验证实: 自由贪婪阈值会无脑坍缩到搜索空间下界(过拟合)。
CONSTRAINED_GRID = {
    "fear_thr": [-70, -60, -50, -40],
    "greed_thr": [60],
    "rebound": [5, 10, 15, 20],
    "rebound_win": [10, 15, 20, 25],
}


# ---------------- 数据 ----------------
def load_long() -> pd.DataFrame:
    """加载长序列 FGI + close(优先 output/fgi_long.csv 缓存)"""
    p = os.path.join(ROOT, "output", "fgi_long.csv")
    if not os.path.exists(p):
        raise SystemExit("缺少 output/fgi_long.csv,先运行: python3 scripts/fgi_longhist.py")
    df = pd.read_csv(p)
    df["date"] = df["date"].astype(str)
    return df


def group_by_code(df: pd.DataFrame) -> dict:
    """预分组: code -> 按日期升序的 (dates, close, FGI, compare, deviation) 数组。
    避免每次评分都对全表做 df[df.code==code] 过滤(O(n²) 灾难)。
    dates 用于按日期切片(修复 P0-3: 并集下标直接当各指数下标会错位/越界)。"""
    out = {}
    for code, g in df.groupby("code"):
        g = g.sort_values("date")
        out[code] = {
            "dates": g["date"].values,
            "close": g["close"].values.astype(float),
            "FGI": g["FGI"].values.astype(float),
            "compare": g["compare"].values.astype(float),
            "deviation": g["deviation"].values.astype(float),
        }
    return out


# 被跳过的指数 -> 跳过原因计数(报告用, 避免静默吞掉, P0-3)
_skipped: dict = {}


def index_slices(dates: np.ndarray):
    """返回 (训练窗起点列表, 每个的验证区间)。dates 升序去重交易日。"""
    n = len(dates)
    holdout_start = int(n * (1 - HOLDOUT_FRAC))
    train_n = TRAIN_YEARS * 244
    step_n = int(STEP_MONTHS * 20.3)
    val_n = step_n
    windows = []
    t_end = holdout_start  # 验证不得进入封存集
    start = train_n
    while start + val_n <= t_end:
        v_end = min(start + val_n, t_end)
        windows.append((start - train_n, start, v_end))  # (train_start, val_start, val_end)
        start += step_n
    return windows, holdout_start


# ---------------- 单指数绩效 ----------------
def perf_one(close: np.ndarray, fgi: np.ndarray, cmp_: np.ndarray,
             dev: np.ndarray, params: dict) -> dict:
    """单个指数在给定参数下的风险调整绩效。持仓 pos[i] 在第 i+1 日生效(t+1)。"""
    pos = event_positions(fgi, cmp_, dev,
                          fear_thr=params["fear_thr"], greed_thr=params["greed_thr"],
                          rebound=params["rebound"], rebound_win=params["rebound_win"])
    n = len(pos)
    if n < 30:
        return None
    ret = np.zeros(n)
    ret[1:] = close[1:] / close[:-1] - 1
    # 语义与 strategy_backtest.py 一致: 目标持仓序列 pos, 第 i 日(从1起)收益
    # 用前一日目标持仓 pos[i-1] 捕获; 换手 = |pos[i-1]-pos[i-2]|, 首笔相对起始持仓1.0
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
    if yrs <= 0 or eq[-1] <= 0:
        return None
    ann = eq[-1] ** (1 / yrs) - 1
    vol = rr.std() * np.sqrt(244)
    sharpe = (rr.mean() * 244) / vol if vol > 0 else 0.0
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    # Calmar 设回撤下限(5%), 避免浅回撤时 Calmar→∞ 绑架目标函数
    calmar = ann / max(abs(dd), 0.05)
    turnover = to / yrs
    # 有界压缩: tanh 把各分项压到 (-1,1), 防止单一分项(尤其负收益区的 Calmar)主导
    s_sharpe = float(np.tanh(sharpe))
    s_calmar = float(np.tanh(calmar))
    s_turn = float(np.tanh(turnover / 10.0))   # 换手以 10 为尺度归一
    score = s_sharpe + LAM1 * s_calmar - LAM2 * s_turn
    return {"ann": ann, "sharpe": sharpe, "calmar": calmar,
            "turnover": turnover, "dd": dd,
            "s_sharpe": s_sharpe, "s_calmar": s_calmar, "s_turn": s_turn,
            "score": score}


def score_params(groups: dict, codes, d0, d1, params: dict, tag: str = "") -> dict | None:
    """在每指数的 [d0,d1) 日期窗上平均 Score。

    P0-3 修复: 窗口按**日期**定位(np.searchsorted 在每指数自己的日期轴上),
    不再用并集日期轴的下标直接 slice 各指数数组(13 个指数长度不同
    418~2617, 下标切片会越界被静默跳过或窗口错位)。被跳过的指数计入
    _skipped 并在调用方打印警告, 不再静默吞掉。

    d0/d1 为日期字符串(升序 ISO, 可直接字典序比较); 语义为 [d0, d1)。
    """
    scores = []
    for code in codes:
        d = groups[code]
        lo = int(np.searchsorted(d["dates"], d0, side="left"))
        hi = int(np.searchsorted(d["dates"], d1, side="left"))
        if hi - lo < 30:
            _skipped[code] = _skipped.get(code, 0) + 1
            continue
        sl = slice(lo, hi)
        r = perf_one(d["close"][sl], d["FGI"][sl], d["compare"][sl],
                     d["deviation"][sl], params)
        if r:
            scores.append(r)
    if not scores:
        print(f"[警告] {tag}窗口 [{d0},{d1}) 内所有指数均被跳过 "
              f"(样本<30日), 返回 None。累计跳过: {_skipped}")
        return None
    keys = ["ann", "sharpe", "calmar", "turnover", "dd", "score",
            "s_sharpe", "s_calmar", "s_turn"]
    return {k: float(np.mean([s[k] for s in scores])) for k in keys}


# ---------------- 进化: 粗网格 + 邻域细化 ----------------
def optimize(groups, codes, d0, d1, grid=GRID, refine=True):
    """在训练窗上搜索最优参数。返回 (best_params, best_score)"""
    keys = list(grid.keys())
    best, best_s = None, -1e9
    for combo in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, combo))
        r = score_params(groups, codes, d0, d1, p, tag="训练")
        if r and r["score"] > best_s:
            best_s, best = r["score"], p
    if not refine or best is None:
        return best, best_s
    # 邻域细化: 在最优值相邻格点内再搜一轮
    fine = {}
    for k in keys:
        idx = grid[k].index(best[k])
        lo = max(0, idx - 1); hi = min(len(grid[k]), idx + 2)
        fine[k] = grid[k][lo:hi]
    for combo in itertools.product(*[fine[k] for k in keys]):
        p = dict(zip(keys, combo))
        r = score_params(groups, codes, d0, d1, p, tag="训练细化")
        if r and r["score"] > best_s:
            best_s, best = r["score"], p
    return best, best_s


# 封存集加锁(coordinator #50/#52 裁定, verifier #9 P0-2): 本轮封存集已被 4 份报告
# 反复评估而作废, 不再用于任何验证。锁文件存在即拒绝重算; 用 --unlock-holdout
# 可显式解锁(仅限未来新封存集的正式晋升评审, 需人工确认)。
HOLDOUT_LOCK = os.path.join(ROOT, "output", "tuning", "holdout_consumed.lock")


def holdout_locked(unlock: bool = False) -> bool:
    """封存集是否已消耗(已锁)。unlock=True 时删除锁文件并解锁。"""
    if unlock:
        if os.path.exists(HOLDOUT_LOCK):
            os.remove(HOLDOUT_LOCK)
            print("[封存集] 锁已删除(--unlock-holdout), 本次运行将重新评估封存集。")
        return False
    return os.path.exists(HOLDOUT_LOCK)


def mark_holdout_consumed():
    """封存集评估完成后落锁, 后续运行拒绝重算。"""
    os.makedirs(os.path.dirname(HOLDOUT_LOCK), exist_ok=True)
    with open(HOLDOUT_LOCK, "w", encoding="utf-8") as f:
        f.write("封存集已被本次运行评估, 按 coordinator #50 裁定作废, 拒绝重算。\n"
                "解锁需 --unlock-holdout(仅限未来新封存集的正式晋升评审)。\n")


def _majority_vote(rows):
    """各窗最优参数的多数投票(无候选时回退默认参数)。"""
    from collections import Counter
    votes = [r["best"] for r in rows if r.get("best")]
    if not votes:
        return dict(DEFAULTS)
    (bk, _bv), = Counter(tuple(sorted(v.items())) for v in votes).most_common(1)
    return dict(bk)


# ---------------- walk-forward 主流程 ----------------
def walk_forward(df, grid=GRID, quick=False, unlock_holdout=False):
    dates = np.sort(df["date"].unique())
    codes = sorted(df["code"].unique())
    groups = group_by_code(df)
    windows, holdout_start = index_slices(dates)
    if quick:
        windows = windows[:2]
    print(f"交易日 {len(dates)} ({dates[0]}~{dates[-1]}), 封存起点 idx={holdout_start}")
    print(f"滚动窗 {len(windows)} 个, 指数 {len(codes)} 个\n")

    rows = []
    for wi, (t0, v0, v1) in enumerate(windows):
        # P0-3 修复: 窗口按日期传递(并集下标 -> 日期字符串), score_params
        # 在每指数自己的日期轴上 searchsorted 定位, 不再用并集下标 slice。
        tr_d0, tr_d1 = dates[t0], dates[v0]        # 训练窗 [t0, v0)
        val_d0, val_d1 = dates[v0], dates[min(v1, len(dates) - 1) + 1]  # 验证窗 [v0, v1)
        best, tr_s = optimize(groups, codes, tr_d0, tr_d1, grid=grid)
        # 验证: 用训练窗最优参数在验证窗评估(不调参)
        val = score_params(groups, codes, val_d0, val_d1, best, tag=f"窗{wi+1}验证")
        # 对照: 默认参数在验证窗
        val_def = score_params(groups, codes, val_d0, val_d1, DEFAULTS, tag=f"窗{wi+1}验证默认")
        rows.append({"window": wi + 1,
                     "train": f"{tr_d0}~{dates[v0-1]}",
                     "val": f"{val_d0}~{dates[min(v1, len(dates)-1)]}",
                     "best": best, "train_score": tr_s,
                     "val_score": val["score"] if val else None,
                     "val_sharpe": val["sharpe"] if val else None,
                     "val_calmar": val["calmar"] if val else None,
                     "val_turnover": val["turnover"] if val else None,
                     "def_val_score": val_def["score"] if val_def else None})
        if val and val_def:
            print(f"窗{wi+1}: 训练[{tr_d0}~{dates[v0-1]}] 最优{best} "
                  f"train={tr_s:.2f} | 验证[{val_d0}~{dates[min(v1, len(dates)-1)]}] "
                  f"val={val['score']:.2f} (默认={val_def['score']:.2f})")
        else:
            print(f"窗{wi+1}: 数据不足跳过")

    # 封存集终评: 已按 coordinator #50/#52 裁定作废(被 4 份报告反复评估, #9 P0-2)。
    # 默认拒绝重算; 仅 --unlock-holdout 显式解锁后才评估(并立即落锁)。
    if holdout_locked(unlock=unlock_holdout):
        print("\n=== 封存集终评: 已作废并加锁, 拒绝重算(coordinator #50) ===")
        print("    本轮模型选择一律用 walk-forward 验证窗; 封存集待新数据积累后"
              "由正式晋升评审一次性使用(--unlock-holdout)。")
        best_params = _majority_vote(rows)
        return rows, best_params, None, None
    print("\n=== 封存集终评(最新20%交易日, 仅评估, 评估后落锁) ===")
    ho_idx = [i for i, d in enumerate(dates) if d >= dates[holdout_start]]
    if ho_idx:
        ho_d0 = dates[ho_idx[0]]
        # 右开端点: 最后一个封存日 + 1 个"字典序大于所有日期"的哨兵, 保证
        # searchsorted(side='left') 把末日包含进窗口(日期为 ISO 字符串, '9'
        # 后缀 > 任何 'YYYY-MM-DD')。
        ho_d1 = dates[ho_idx[-1]] + "9"
        from collections import Counter
        vote = Counter(tuple(sorted(r["best"].items())) for r in rows if r["best"])
        (bk, bv), = vote.most_common(1)
        best_params = dict(bk)
        ho_opt = score_params(groups, codes, ho_d0, ho_d1, best_params, tag="封存集")
        ho_def = score_params(groups, codes, ho_d0, ho_d1, DEFAULTS, tag="封存集默认")
        mark_holdout_consumed()   # 评估完成立即落锁, 后续运行拒绝重算
        print(f"投票最优参数: {best_params}")
        if ho_opt and ho_def:
            print(f"  进化参数  封存集 Score={ho_opt['score']:.2f} "
                  f"(Sharpe={ho_opt['sharpe']:.2f} Calmar={ho_opt['calmar']:.2f} "
                  f"To={ho_opt['turnover']:.1f})")
            print(f"  默认参数  封存集 Score={ho_def['score']:.2f} "
                  f"(Sharpe={ho_def['sharpe']:.2f} Calmar={ho_def['calmar']:.2f} "
                  f"To={ho_def['turnover']:.1f})")
        else:
            ho_opt = ho_def = None
    else:
        best_params, ho_opt, ho_def = _majority_vote(rows), None, None

    return rows, best_params, ho_opt, ho_def


def render(rows, best_params, ho_opt, ho_def) -> str:
    L = ["# walk-forward 自进化调优报告", "",
         f"- 目标函数: tanh(Sharpe) + {LAM1}·tanh(Calmar) − {LAM2}·tanh(Turnover/10)",
         f"- 训练窗 {TRAIN_YEARS}年 / 步长 {STEP_MONTHS}月 / 封存 {HOLDOUT_FRAC:.0%}",
         f"- 进化对象: 事件化状态机 4 参数", "",
         "| 窗 | 训练区间 | 验证区间 | 训练最优参数 | 训练Score | 验证Score | 验证Sharpe | 验证Calmar | 默认验证Score |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["val_score"] is None:
            continue
        L.append(f"| {r['window']} | {r['train']} | {r['val']} | `{r['best']}` | "
                 f"{r['train_score']:.2f} | {r['val_score']:.2f} | "
                 f"{r['val_sharpe']:.2f} | {r['val_calmar']:.2f} | "
                 f"{r['def_val_score']:.2f} |")
    L += ["", "## 封存集终评(已作废,数字不可引用)", ""]
    if ho_opt and ho_def:
        win = "进化参数" if ho_opt["score"] > ho_def["score"] else "默认参数"
        L.append(f"- 投票最优参数: `{best_params}`")
        for tag, r in [("进化参数", ho_opt), ("默认参数", ho_def)]:
            L.append(f"- **{tag}** Score={r['score']:.3f} "
                     f"[Sharpe {r['sharpe']:.2f}→tanh {r['s_sharpe']:.2f} | "
                     f"Calmar {r['calmar']:.2f}→tanh {r['s_calmar']:.2f} | "
                     f"换手 {r['turnover']:.1f}→tanh {r['s_turn']:.2f}] "
                     f"年化 {r['ann']*100:+.1f}% 回撤 {r['dd']*100:.0f}%")
        L.append(f"- 结论: 封存集上 **{win}** 更优。"
                 + ("→ 满足晋升候选条件,待人工评审。" if win == "进化参数"
                    else "→ 默认参数稳健,进化未带来样本外改善,维持现状。"))
    else:
        L.append("- 封存集已按 coordinator #50 裁定作废并加锁(被 4 份报告反复评估,"
                 "#9 P0-2), 本轮不做终评; 模型选择以 walk-forward 验证窗为准。")
        L.append("")
        L.append("## 晋升门槛声明(P1-4, verifier #9/#51)")
        L.append("")
        L.append("evolution-plan.md:71-75 的四条晋升门槛(样本外均分优于现役 ≥1σ、"
                 "胜率 ≥60%、留一后仍优、非动量退化检验)**本脚本尚未实现**;"
                 "按方案自己的门槛, 本轮不构成晋升结论(均分差 0.63σ 未达 ≥1σ)。"
                 "门槛实现推至下一轮, 此前任何'满足晋升候选'的表述均无效。")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑2个滚动窗(验证管线)")
    ap.add_argument("--grid", choices=["coarse", "wide", "constrained"], default="coarse",
                    help="coarse=首轮网格; wide=扩边界判别; constrained=贪婪阈值钉在60只进化其余参数")
    ap.add_argument("--unlock-holdout", action="store_true",
                    help="显式解锁封存集评估(仅限未来新封存集的正式晋升评审)")
    args = ap.parse_args()

    grid = {"coarse": GRID, "wide": WIDE_GRID, "constrained": CONSTRAINED_GRID}[args.grid]
    df = load_long()
    rows, best_params, ho_opt, ho_def = walk_forward(df, grid=grid, quick=args.quick,
                                                     unlock_holdout=args.unlock_holdout)
    report = render(rows, best_params, ho_opt, ho_def)
    print("\n" + report)
    out_dir = os.path.join(ROOT, "output", "tuning")
    os.makedirs(out_dir, exist_ok=True)
    suffix = "_quick" if args.quick else ("" if args.grid == "coarse" else "_" + args.grid)
    out = os.path.join(out_dir, f"evolve_report{suffix}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()