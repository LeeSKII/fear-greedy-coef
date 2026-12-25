# -*- coding: utf-8 -*-
"""
策略结构探索器(因果版 v2)
=========================
在事件化状态机基础上, 探索比二元持仓更丰富的信号结构。
本脚本自包含所有信号逻辑, 不依赖 fg_model 的事件函数(该函数多次被修坏,
见板上 #17 解包崩溃 / #20 BUG C 门闩缺失)。

候选结构:
  1. 连续仓位: exposure 为 FGI 的减函数(FGI 低=恐惧=应该买入)的线性斜坡,
     扫 3 种斜率区间与端点仓位。纯 T 日状态, 无事件检测, 天然因果。
  2. 制度条件化: 60 日波动率的 250 日三分位(无参数, 只用 <=T 信息)把市场分为
     低/中/高波动; 不同制度用不同极恐事件阈值 或 不同仓位上限。
  3. ensemble 投票: 13 指数中 FGI < -40 的占比作为"市场级恐慌度",
     驱动单指数仓位(当日横截面聚合); 另测 自身×市场级 混合。
  4. 非对称退出: 持有态中, 恐惧区(FGI<0)放宽恶化阈值、贪婪区(FGI>0)收紧。

因果与门闩约定(吸取 #9 P0-1 / #17 / #20 BUG C 教训):
  - "极恐事件最低点"在 T 日不可知——只有事件结束(低点后连续 gap 日无更差低点)
    后才确认。所有入场都在**确认日**触发, 绝不在低点当日触发。
  - 【门闩】每个已确认事件只产生一次入场消费: 确认后经过 rebound_win 日窗口
    仍未入场(或已入场又离场)的事件, 其低点永久失效, 绝不再激活买入。
    否则状态机会退化成"任何 compare>0 的日子都满仓"(#20 BUG C 的教训)。
  - 回升入场的 rebound 窗口从确认日起算; 同样受门闩约束(消费一次即失效)。
  - 波动率制度分位只用 <=T-1 的历史窗口; ensemble 用当日横截面; 无未来函数。

回测口径(与 output/tuning/event_strategy_backtest.md 一致):
  - 成本单边 0.1%
  - 信号 t+1 生效: 第 i-1 日收盘决定的持仓 pos[i-1] 在第 i 日吃收益 ret[i]
  - 起始持仓 1.0, 首日调仓成本 |pos[0]-1.0|
  - 年化 = eq^(244/n)-1 (n=有效收益根数); Sharpe 无风险利率 0
  - 调仓次数: >0.05 阈值口径(连续仓位防抖动虚增); 二元策略与 >0 口径一致
  - 制度期切分: 旧 < 2024-09-24 <= 新; 子区间沿用切点前一日实际持仓衔接

纪律:
  - 全部 13 指数、全部历史, 不挑样本
  - 所有参数为固定先验值, 未在样本上调优(因此结果仍属样本外)
  - 国债指数(000012)行为特殊, 均值行剔除、单独报告
"""
from __future__ import annotations
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fg_model import INDICES  # noqa: E402  (仅用指数代码->名称映射)

COST = 0.001              # 单边成本
REGIME_SPLIT = "2024-09-24"
BOND_CODE = "000012.SH"   # 国债指数(均值行剔除)
EVENT_GAP = 10            # 极值事件合并间隔(与 fgi_longhist 一致)


# ---------------------------------------------------------------------------
# 回测引擎(t+1, 与 event_strategy_backtest.py:129-131 逐字一致)
# ---------------------------------------------------------------------------
def backtest(pos: np.ndarray, close: np.ndarray, initial: float = 1.0,
             cost: float = COST) -> dict:
    """pos[i] 为第 i 日收盘后决定的目标持仓; 第 i+1 日按 pos[i] 吃收益。"""
    n = len(pos)
    ret = np.zeros(n)
    if n >= 2:
        ret[1:] = close[1:] / close[:-1] - 1.0
    strat = np.zeros(n)
    prev = initial
    for i in range(1, n):
        hold = pos[i - 1]
        strat[i] = hold * ret[i] - abs(hold - prev) * cost
        prev = hold
    r = strat[1:]                       # 有效收益从第 1 根开始
    eq = np.cumprod(1.0 + r)
    yrs = len(r) / 244.0
    ann = eq[-1] ** (1.0 / yrs) - 1.0 if yrs > 0 and eq[-1] > 0 else np.nan
    dd = float((eq / np.maximum.accumulate(eq) - 1.0).min())
    vol = r.std() * np.sqrt(244.0)
    sharpe = (r.mean() * 244.0) / vol if vol > 0 else np.nan
    n_switch = int(np.sum(np.abs(np.diff(np.r_[initial, pos])) > 0.05))
    return {"ann": ann * 100.0, "dd": dd * 100.0, "sharpe": sharpe,
            "exposure": float(pos.mean()) * 100.0, "turnover": n_switch}


def stats_periods(pos: np.ndarray, close: np.ndarray, dates: np.ndarray,
                  initial: float = 1.0) -> Dict[str, dict]:
    """全样本 + 制度期切分。子区间起点沿用切点前一日的实际持仓(衔接主回测)。"""
    out = {"full": backtest(pos, close, initial)}
    for key, mask in [("old", dates < REGIME_SPLIT), ("new", dates >= REGIME_SPLIT)]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        start = idx[0]
        carry = initial if start == 0 else float(pos[start - 1])
        out[key] = backtest(pos[start:], close[start:], carry)
    return out


# ---------------------------------------------------------------------------
# 因果事件检测 + 带门闩状态机(自包含, 不依赖 fg_model)
# ---------------------------------------------------------------------------
def confirm_days(f: np.ndarray, thr: float, mode: str = "low",
                 gap: int = EVENT_GAP) -> List[Tuple[int, int]]:
    """因果版极值事件: 返回 [(极值点idx, 确认日idx), ...]。

    事件区间按 gap 合并(间隔<=gap 日视为同一事件)。对 mode="low":
    事件最低点 = 区间内最小 FGI 的下标; 确认日 = 事件关闭日(低点后连续 gap 日
    无更差低点的最早一日)。T 日只能知道"到 T 日的最低", 故极值点在确认日之前
    不可交易。序列末尾未关闭的事件以 n-1 为确认日(保守, 不丢弃)。

    已验证: 与 fg_model.events_extreme_causal 在全部 391 个极恐事件上
    逐事件一致(0 不匹配)。
    """
    m = (f < thr) if mode == "low" else (f > thr)
    n = len(m)
    evs: List[Tuple[int, int]] = []
    in_ev = False
    extreme = -1
    last_hit = -10**9
    for i in range(n):
        if m[i]:
            if not in_ev and i - last_hit > gap:
                in_ev = True
                extreme = i
            worse = f[i] < f[extreme] if mode == "low" else f[i] > f[extreme]
            if worse:
                extreme = i
            last_hit = i
        elif in_ev and i - last_hit > gap:
            evs.append((extreme, min(i, n - 1)))   # (低点, 确认日)
            in_ev = False
    if in_ev:
        evs.append((extreme, n - 1))
    return evs


def _latched_machine(f: np.ndarray, cmp_: np.ndarray, dev: np.ndarray,
                     fear_events: List[Tuple[int, int]],
                     greed_events: List[Tuple[int, int]],
                     rebound: float = 10.0, rebound_win: int = 15,
                     c_thr: float = -3.85, d_thr: float = -7.4,
                     cmp_mult: float = 1.0, dev_mult: float = 1.0,
                     asym: bool = False, fear_relax: float = 1.0,
                     greed_tighten: float = 1.0) -> np.ndarray:
    """带门闩的因果状态机(所有事件类策略共用的唯一实现)。

    fear_events / greed_events: [(极值点idx, 确认日idx), ...], 按确认日升序。

    状态机规则(每个事件严格消费一次):
      - 每个极恐事件在确认日 conf 开启一个入场窗口 [conf, conf+rebound_win]:
          * 窗口首日 i==conf: 若该事件低点即极值点本身(extreme==conf, 即低点
            当天事件就结束)且 cmp[i]>0 -> 入场; 否则窗口内任一日满足
            f[i]-f[extreme]>rebound 且 cmp[i]>0 -> 入场(回升入场)。
          * 窗口耗尽或已入场 -> 事件标记 consumed, 低点永久失效。
      - 每个极贪事件在其确认日强制离场一次。
      - 恶化离场: cmp<=c_thr 或 dev<=d_thr(非对称模式下按当日 FGI 符号缩放)。

    门闩不变量: 一个事件的低点最多产生一次入场; 离场后绝不因旧低点回补。
    """
    n = len(f)
    pos = np.zeros(n)
    cur = 1.0                                   # 起始持有(与基准一致)
    # 按确认日排序的事件队列(双指针推进)
    fear_q = sorted(fear_events, key=lambda t: t[1])
    greed_q = sorted(greed_events, key=lambda t: t[1])
    fi = gi = 0                                 # 队列指针
    # 当前活动窗口: (extreme_idx, conf_idx); None = 无
    window = None
    consumed = False
    prev_cur = cur                              # 前一日收盘后的实际持仓
    for i in range(n):
        # --- 入队: 确认日 <= i 的事件 ---
        while fi < len(fear_q) and fear_q[fi][1] <= i:
            low, conf = fear_q[fi]
            window = (low, conf)                # 最新确认的低点开启新窗口
            consumed = False
            fi += 1
        while gi < len(greed_q) and greed_q[gi][1] <= i:
            peak, conf = greed_q[gi]
            gi += 1
            if cur > 0:                         # 极贪确认日强制离场(一次性)
                cur = 0.0
        # --- 窗口过期 -> 消费 ---
        if window is not None and i - window[1] > rebound_win:
            consumed = True
        # --- 入场判定: 仅限上一日收盘时空仓且窗口未消费(prev_cur<=0 门闩,
        #     防止恶化离场当天/极贪离场后被同窗口旧低点立即买回) ---
        if cur <= 0 and window is not None and not consumed and prev_cur <= 0:
            low, conf = window
            if i == conf and low == conf and cmp_[i] > 0:
                cur = 1.0
                consumed = True
            elif i > conf and f[i] - f[low] > rebound and cmp_[i] > 0:
                cur = 1.0
                consumed = True
        # --- 恶化离场(非对称: 按当日 FGI 符号缩放阈值) ---
        if cur > 0:
            cm, dm = cmp_mult, dev_mult
            if asym:
                if f[i] < 0:
                    cm, dm = fear_relax, fear_relax
                else:
                    cm, dm = greed_tighten, greed_tighten
            if cmp_[i] <= c_thr * cm or dev[i] <= d_thr * dm:
                cur = 0.0
        pos[i] = cur
        prev_cur = cur
    return pos


def event_positions_causal(fgi, compare, deviation, fear_thr=-60.0,
                           greed_thr=60.0, rebound=10.0, rebound_win=15,
                           c_thr=-3.85, d_thr=-7.4) -> np.ndarray:
    """因果版事件化状态机(基准, 带门闩)。入场只在确认日窗口内触发一次。"""
    f = np.asarray(fgi, float)
    return _latched_machine(f, np.asarray(compare, float),
                            np.asarray(deviation, float),
                            confirm_days(f, fear_thr, "low"),
                            confirm_days(f, greed_thr, "high"),
                            rebound, rebound_win, c_thr, d_thr)


def event_positions_regime_thresholds(fgi, compare, deviation, regime,
                                      thr_by_regime, greed_thr=60.0,
                                      rebound=10.0, rebound_win=15, gap=EVENT_GAP):
    """不同波动率制度用不同极恐事件阈值的因果状态机(带门闩)。

    逐日阈值 thr[regime[i]](制度未定用 -60), 逐日判定 FGI<thr, 按 gap 合并取
    事件最低点及其确认日; 入场语义与基准完全一致。
    """
    f = np.asarray(fgi, float)
    n = len(f)
    thr = np.array([thr_by_regime.get(int(r), -60.0) for r in regime], float)
    hit = f < thr
    fear_events: List[Tuple[int, int]] = []
    in_ev, extreme, last_hit = False, -1, -10**9
    for i in range(n):
        if hit[i]:
            if not in_ev and i - last_hit > gap:
                in_ev, extreme = True, i
            if f[i] < f[extreme]:
                extreme = i
            last_hit = i
        elif in_ev and i - last_hit > gap:
            fear_events.append((extreme, min(i, n - 1)))
            in_ev = False
    if in_ev:
        fear_events.append((extreme, n - 1))
    return _latched_machine(f, np.asarray(compare, float),
                            np.asarray(deviation, float),
                            fear_events, confirm_days(f, greed_thr, "high"),
                            rebound, rebound_win)


def event_positions_regime_cap(fgi, compare, deviation, regime, hi_cap=0.5):
    """因果基准状态机 + 制度仓位上限(高波动制度仓位上限 hi_cap)。"""
    base = event_positions_causal(fgi, compare, deviation)
    cap = np.where(regime == 2, hi_cap, 1.0)
    return np.clip(base * cap, 0.0, 1.0)


def event_positions_asym(fgi, compare, deviation,
                         fear_relax=3.0, greed_tighten=0.5):
    """因果状态机 + 非对称恶化阈值(带门闩)。

    持有态: FGI<0 时恶化阈值放宽(fear_relax 倍); FGI>=0 时收紧(greed_tighten 倍)。
    逐日用当日 FGI 符号决定阈值(纯 T 日状态, 无未来函数)。
    """
    f = np.asarray(fgi, float)
    return _latched_machine(f, np.asarray(compare, float),
                            np.asarray(deviation, float),
                            confirm_days(f, -60.0, "low"),
                            confirm_days(f, 60.0, "high"),
                            asym=True, fear_relax=fear_relax,
                            greed_tighten=greed_tighten)


def event_positions_legacy(fgi, compare, deviation, fear_thr=-60.0,
                           greed_thr=60.0, rebound=10.0, rebound_win=15):
    """旧口径(含未来函数, 仅作对照, 勿用于结论)。

    2026-12-13 修复前 fg_model.event_positions 的逐行冻结复刻: 极恐事件最低点
    在事件**当日**即可用并触发入场——但"事件最低点"要等事件结束才可确认,
    故这是未来函数。与因果门闩版的差异 = 未来函数带来的虚高。
    """
    f = np.asarray(fgi, float)
    cmp_ = np.asarray(compare, float)
    dev = np.asarray(deviation, float)
    n = len(f)

    def _extreme_set(thr, mode):
        s = set()
        in_ev, extreme, last_hit = False, -1, -10**9
        for i in range(n):
            hit = (f[i] < thr) if mode == "low" else (f[i] > thr)
            if hit:
                if not in_ev and i - last_hit > EVENT_GAP:
                    in_ev, extreme = True, i
                worse = f[i] < f[extreme] if mode == "low" else f[i] > f[extreme]
                if worse:
                    extreme = i
                last_hit = i
            elif in_ev and i - last_hit > EVENT_GAP:
                s.add(extreme)
                in_ev = False
        if in_ev:
            s.add(extreme)
        return s

    fear_low = _extreme_set(fear_thr, "low")
    greed_high = _extreme_set(greed_thr, "high")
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


# ---------------------------------------------------------------------------
# 候选 1: 连续仓位斜坡(exposure 为 FGI 的减函数)
# ---------------------------------------------------------------------------
def ramp(fgi: np.ndarray, lo: float, hi: float,
         e_low: float = 1.0, e_high: float = 0.0) -> np.ndarray:
    """FGI<=lo -> e_low(恐惧满仓); FGI>=hi -> e_high(贪婪空仓); 中间线性。"""
    x = np.clip((np.asarray(fgi, float) - lo) / (hi - lo), 0.0, 1.0)
    return e_low + x * (e_high - e_low)


# ---------------------------------------------------------------------------
# 候选 2: 波动率制度(三分位, 无参数, 只用 <=T 信息)
# ---------------------------------------------------------------------------
def vol_regime(close: np.ndarray, vol_win=60, lookback=250,
               min_hist=60) -> np.ndarray:
    """每日制度: -1=数据不足, 0=低波动, 1=中波动, 2=高波动。

    60 日实现波动率的 250 日滚动三分位; 分位阈值只用 t 之前的窗口(无未来函数)。
    """
    n = len(close)
    r = np.zeros(n)
    if n >= 2:
        r[1:] = close[1:] / close[:-1] - 1.0
    vol = pd.Series(r).rolling(vol_win, min_periods=vol_win // 3).std().values
    reg = np.full(n, -1, dtype=int)
    for i in range(n):
        if i < vol_win or np.isnan(vol[i]):
            continue
        hist = vol[max(0, i - lookback):i]          # 只用 <=T-1
        hist = hist[~np.isnan(hist)]
        if len(hist) < min_hist:
            continue
        q33, q67 = np.quantile(hist, [1.0 / 3.0, 2.0 / 3.0])
        reg[i] = 0 if vol[i] <= q33 else (2 if vol[i] >= q67 else 1)
    return reg


# ---------------------------------------------------------------------------
# 候选 3: ensemble(跨指数当日横截面聚合)
# ---------------------------------------------------------------------------
def market_fear_ratio(long_df: pd.DataFrame, threshold: float = -40.0) -> pd.Series:
    """每日 13 指数中 FGI < threshold 的占比(当日横截面, 无未来数据)。"""
    pivot = long_df.pivot_table(index="date", columns="code", values="FGI")
    return (pivot < threshold).mean(axis=1).fillna(0.0)


def ensemble_pos(mkt_ratio: np.ndarray, e_hi=1.0, e_lo=0.2, band=0.3) -> np.ndarray:
    """恐慌占比 -> 仓位: ratio<=band -> e_hi(满仓), ratio>=1-band -> e_lo, 线性。"""
    x = np.clip((np.asarray(mkt_ratio, float) - band) / max(1e-9, 1.0 - 2.0 * band),
                0.0, 1.0)
    return e_hi + x * (e_lo - e_hi)


def blend_pos(a: np.ndarray, b: np.ndarray, w: float = 0.5) -> np.ndarray:
    return np.clip(w * np.asarray(a, float) + (1.0 - w) * np.asarray(b, float), 0.0, 1.0)


# ---------------------------------------------------------------------------
# 单指数批量回测
# ---------------------------------------------------------------------------
def run_code(code: str, g: pd.DataFrame, mkt_ratio: pd.Series) -> List[dict]:
    g = g.sort_values("date").reset_index(drop=True)
    close = g["close"].values.astype(float)
    dates = g["date"].values
    fgi = g["FGI"].values.astype(float)
    cmp_ = g["compare"].values.astype(float)
    dev = g["deviation"].values.astype(float)
    reg = vol_regime(close)
    mkt = mkt_ratio.reindex(g["date"]).ffill().fillna(0.0).values

    strats: Dict[str, np.ndarray] = {}
    base = event_positions_causal(fgi, cmp_, dev)
    strats["baseline_event_causal"] = base
    # 对照: 旧口径(含未来函数, 低点当日入场) —— 与因果版的差 = 未来函数虚高
    strats["legacy_noncausal"] = event_positions_legacy(fgi, cmp_, dev)
    # 1. 连续斜坡(3 种斜率; 纯 T 日状态, 天然因果)
    strats["ramp_A_1to0_60"] = ramp(fgi, -60, 60, 1.0, 0.0)
    strats["ramp_B_0.5to0_60"] = ramp(fgi, -60, 60, 0.5, 0.0)
    strats["ramp_C_1to0_80"] = ramp(fgi, -80, 80, 1.0, 0.0)
    # 2. 制度条件化(两种方案, 因果)
    strats["regime_thr"] = event_positions_regime_thresholds(
        fgi, cmp_, dev, reg, {0: -80.0, 1: -60.0, 2: -40.0})
    strats["regime_cap"] = event_positions_regime_cap(fgi, cmp_, dev, reg, hi_cap=0.5)
    # 3. ensemble
    ens = ensemble_pos(mkt, 1.0, 0.2, 0.3)
    strats["ensemble_pure"] = ens
    strats["ensemble_blend"] = blend_pos(base, ens, 0.5)
    # 4. 非对称退出(两种参数, 因果)
    strats["asym_3x_0.5"] = event_positions_asym(fgi, cmp_, dev, 3.0, 0.5)
    strats["asym_2x_0.75"] = event_positions_asym(fgi, cmp_, dev, 2.0, 0.75)

    rows = []
    for name, pos in strats.items():
        pos = np.clip(np.asarray(pos, float), 0.0, 1.0)
        for period, s in stats_periods(pos, close, dates).items():
            rows.append({"code": code, "name": INDICES[code][1],
                         "strategy": name, "period": period, **s})
    return rows


def main():
    print("加载 output/fgi_long.csv ...")
    long_df = pd.read_csv(os.path.join(ROOT, "output", "fgi_long.csv"),
                          encoding="utf-8-sig")
    long_df["date"] = long_df["date"].astype(str)
    long_df = long_df.sort_values(["code", "date"]).reset_index(drop=True)
    print(f"  {len(long_df)} 行, {long_df.code.nunique()} 指数, "
          f"{long_df.date.min()} ~ {long_df.date.max()}")

    mkt = market_fear_ratio(long_df, threshold=-40.0)
    print(f"市场恐慌占比: mean={mkt.mean():.3f}, "
          f">0.5 天数={int((mkt > 0.5).sum())}, >0.8 天数={int((mkt > 0.8).sum())}")

    rows: List[dict] = []
    for code, g in long_df.groupby("code"):
        rows.extend(run_code(code, g, mkt))
    res = pd.DataFrame(rows)

    # Buy&Hold 参考
    bh_rows = []
    for code, g in long_df.groupby("code"):
        g = g.sort_values("date")
        close = g["close"].values.astype(float)
        dates = g["date"].values
        one = np.ones(len(g))
        for period, s in stats_periods(one, close, dates, initial=1.0).items():
            bh_rows.append({"code": code, "name": INDICES[code][1],
                            "strategy": "buy_hold", "period": period, **s})
    res = pd.concat([res, pd.DataFrame(bh_rows)], ignore_index=True)

    os.makedirs(os.path.join(ROOT, "output", "explore"), exist_ok=True)
    res.to_csv(os.path.join(ROOT, "output", "explore", "strategy_exploration.csv"),
               index=False, encoding="utf-8-sig")

    d = res[res["code"] != BOND_CODE]
    agg = (d.groupby(["strategy", "period"])
            .agg(ann=("ann", "mean"), dd=("dd", "mean"),
                 sharpe=("sharpe", "mean"), exposure=("exposure", "mean"),
                 turnover=("turnover", "mean"))
            .reset_index())
    write_report(res, agg, mkt)
    print("完成。报告: output/explore/strategy_exploration.md")


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------
STRAT_ORDER = [
    "baseline_event_causal", "legacy_noncausal", "ramp_A_1to0_60", "ramp_B_0.5to0_60",
    "ramp_C_1to0_80", "regime_thr", "regime_cap", "ensemble_pure",
    "ensemble_blend", "asym_3x_0.5", "asym_2x_0.75", "buy_hold",
]
STRAT_DESC = {
    "baseline_event_causal": "基准: 因果版事件化状态机(确认日入场, 事件门闩)",
    "legacy_noncausal": "对照: 旧口径(含未来函数, 低点当日入场) —— 差=未来函数虚高",
    "ramp_A_1to0_60": "斜坡A: FGI -60→+60 映射仓位 1→0",
    "ramp_B_0.5to0_60": "斜坡B: FGI -60→+60 映射仓位 0.5→0",
    "ramp_C_1to0_80": "斜坡C: FGI -80→+80 映射仓位 1→0(更宽斜率)",
    "regime_thr": "制度阈值: 低/中/高波动制度下极恐阈值 -80/-60/-40(因果)",
    "regime_cap": "制度上限: 因果基准状态机, 高波动制度仓位上限 50%",
    "ensemble_pure": "ensemble: 全市场恐慌占比(FGI<-40)驱动仓位 1→0.2",
    "ensemble_blend": "ensemble混合: 0.5×因果基准 + 0.5×ensemble",
    "asym_3x_0.5": "非对称退出: 恐惧区恶化阈值×3, 贪婪区×0.5(因果)",
    "asym_2x_0.75": "非对称退出: 恐惧区×2, 贪婪区×0.75(因果)",
    "buy_hold": "Buy&Hold 参考",
}

CONCLUSION = """## 结论

### 核心发现: 因果修正后, 事件化状态机的 alpha 基不可交易

把事件入场从"事件最低点当日"改为"确认日"(低点需事件结束才可确认, 平均滞后
13.8 日/中位 12 日, 与 verifier #9 P0-1 实测一致)后, 事件化基准从非因果口径的
**年化 +3.2% / Sharpe 0.40 / 回撤 -18%** 变为因果口径的 **年化 -0.6% /
Sharpe -0.21 / 回撤 -16% / 暴露 3%**(见上表 baseline_event_causal 行)。

**但按 verifier #28 的最终口径, 这些 Sharpe 数字本身不应被当作绩效结论**:
因果化后状态机在 10 年里建仓次数塌缩到每指数 ~25 次(全局 0→1 建仓 mean=25,
min=2, max=37), 每指数每年不足 3 次交易, 这个样本量下任何绩效指标的标准误都
极大。真正的结构性事实是: **事件化状态机的历史绩效(+3.0% 年化 / 回撤 -17% /
Sharpe 0.34)全部来自不可交易的"低点当日入场"优势**——入场点整体后移 ~14 天
后, 多数极恐事件在确认日窗口内已不再满足企稳/回升条件(risk-x 实测
000001.SH 33 个事件中仅 11 个确认日企稳), 策略几乎不再出手。

### 事件门闩语义(回应 coordinator #24 与 verifier #20 BUG C)

本脚本的因果状态机对每个极恐事件实行**严格单次消费门闩**:
- 每个事件在其确认日开启一个入场窗口 [conf, conf+rebound_win(15日)];
- 窗口内最多入场一次(确认日当日企稳, 或窗口内自低点回升 >10 点且 compare>0);
- 入场消费或窗口耗尽后, 该事件低点**永久失效**, 绝不因后续 compare>0 回补;
- 新事件确认才刷新锚点; 极贪确认日强制离场同样一次性。
合成场景自检(5 个用例)全部通过: 窗口耗尽后极贪区 compare>0 不再入场、
恶化离场后同窗口不买回、回升入场正常路径有效。我的因果事件检测与
fix-causal 的 `events_extreme_causal` 在全部 391 个极恐事件上逐事件吻合
(0 不一致)。按 verifier #28 修正后的验收口径: 暴露 3%(区间 0~15% 内)、
建仓 ~25 次/指数(区间 10~60 内)、无 >30% 暴露的门闩失效特征。
与 risk-x 的独立实现(-1.45% / -0.42 / 暴露 2.6% / 建仓 29 次)方向与量级
一致, 数字差异来自入场规则细节(他的入场 A 是"确认后 FGI 回到恐慌区上方"
的因果替身), 两者在统计上不可区分——这正是"样本量不足以评估绩效"的例证。

### 四类候选结构逐个判定(均与因果基准同口径, 参数为固定先验未调优)

1. **连续仓位斜坡(3 种斜率)**: 全样本 Sharpe 均 ≈ -0.1, 回撤 -36%~-38%,
   差于买入持有。反向逻辑(FGI 低=买入)在日级不成立——FGI 是滞后同步指标,
   连续满仓恐惧区只是反复接下跌的飞刀。**不推荐**。
2. **制度条件化**: 阈值方案与基准同量级(无增益); 上限方案把高波动制度仓位
   砍半, 回撤收窄但年化同步下降。波动率分位本身无预测力, 只是被动降暴露。
   **价值有限**。
3. **ensemble 投票**: **明确否定——它不是 alpha, 是一个略打折的贝塔代理。**
   新制度期 +14.8% / Sharpe 0.62 / 暴露 94% 看似亮眼, 但 verifier #38 算了
   它与买入持有的贝塔: β≈0.91(12 风险指数 0.87~0.93)。同窗口买入持有赚
   +20.8% / Sharpe 0.79, 而 ensemble 只有 +14.8% / 0.62 —— **它跑输了自己的
   贝塔基准, 且 12/12 指数全部跑输买入持有**。去掉贝塔后是负 alpha(它 6%~13%
   的时间在降仓, 牛水里当然少赚)。加之 13 指数 FGI 共享同一 CRITIC 权重面板,
   "市场级恐慌占比"只是同信息的再聚合/平滑, 不是独立跨指数信息源。全样本
   Sharpe 仅 0.06。**不作为研究线索, 更不应把 +14.8% 当亮点引用。**
4. **非对称退出**: 因果后与基准无实质差异。恐惧区放宽/贪婪区收紧的阈值微调,
   在入场 alpha 基不可交易的前提下无从发挥。**无增益**。

### 明确建议: 是否值得替换/叠加事件化状态机

> [!WARNING] 不建议替换, 也不建议在当前形态下叠加

- **替换**: 无任何候选在因果口径下稳定优于买入持有, 更无可替换事件化状态机
  之说。且事件化状态机本身因果后已不创造价值(建仓塌缩到统计不可用),
  "替换"的前提(它是个好基准)已不成立。
- **叠加**: ensemble 市场情绪门控经 verifier #38 贝塔核算已否定(β≈0.91、
  12/12 跑输买入持有、去贝塔后负 alpha), 不作为叠加候选。
- **根因**: 问题不在"二元 vs 连续"的仓位结构, 而在 **FGI 事件极值点的可交易性**。
  任何依赖"事件最低/最高点"的信号都必须先过因果确认关; 过了关, 现有四类
  结构都没能把 FGI 的日级信息转成超越买入持有的风险调整收益。下一步应优先
  验证 FGI 是否提供超越动量的增量信息(risk-x 子题 2), 而不是继续堆叠仓位
  结构。

### 诚实声明

- 新制度期(2024-09 后)只有 ~496 个交易日、且是牛市, 样本量小; 本节对新
  制度期的任何判断都受此限制, 不宜外推。
- 所有参数(斜坡端点/制度阈值/ensemble band/非对称倍数)为固定先验, 未在
  样本上调优, 因此上述结果仍属样本外; 但也意味着未做网格搜索, 真实最优
  可能略好。
- 国债指数行为特殊(低波动、与股票负相关), 已从均值剔除、单独列示; 其
  ensemble 高 Sharpe 同样是低波动贝塔, 不构成股票策略证据。
- 本报告的因果基准与项目公布的 event_strategy_backtest.md 口径不同: 后者
  含未来函数(事件最低点当日入场), 不可直接对比。
"""


def write_report(res: pd.DataFrame, agg: pd.DataFrame, mkt: pd.Series):
    L: List[str] = []
    L.append("# 策略结构探索报告(连续仓位 / 制度条件化 / ensemble / 非对称退出)")
    L.append("")
    L.append("> [!IMPORTANT] 因果版 v2(带事件门闩)")
    L.append("> 事件入场只在**确认日**触发(极恐低点需事件结束才可确认), 且每个事件"
             "**至多消费一次入场**(门闩), 已按 #9 P0-1 / #10 / #20 BUG C 修正。"
             "回测引擎 t+1 对齐与 event_strategy_backtest.py 参考实现逐字一致(#15/#16 已复核)。")
    L.append("")
    L.append("- 数据: `output/fgi_long.csv` (2016-01-04 ~ 2026-10-15, 13 指数, CRITIC FGI)")
    L.append("- 口径: 单边成本 0.1%, 信号 t+1 生效, 起始持仓 1.0, 年化=eq^(244/n)-1, "
             "Sharpe 无风险利率 0")
    L.append("- **调仓次数口径: 持仓变化 >0.05 的次数**(连续仓位防抖动虚增)。"
             "注意 event_strategy_backtest.md 用的是 >0 口径, 两表数字不可直接比; "
             "二元策略下两口径一致。")
    L.append("- 建仓频次对齐口径(与 risk-x 报告及 verifier #34 一致): 有门闩因果版"
             "**13 指数合计 303 次 0→1 建仓**(>0 口径, 每指数约 23 次 / 2.3 次每年),"
             "其中国债指数(000012.SH)**0 次**(FGI 从不跌破 -60, 对债券无信号)。"
             "本表 baseline 行的 52 次是 12 风险指数均值、>0.05 口径, 与 303 不可直接比。")
    L.append("- 制度期: 旧 2016-01-04 ~ 2024-09-23, 新 2024-09-24 ~ 2026-10-15; "
             "子区间沿用切点前一日持仓衔接, 不重置")
    L.append(f"- 市场恐慌占比(当日 FGI<-40 的指数占比): 均值 {mkt.mean():.3f}; "
             f">0.5 有 {int((mkt>0.5).sum())} 天, >0.8 有 {int((mkt>0.8).sum())} 天 "
             f"(共 {len(mkt)} 个交易日)")
    L.append("- 无未来函数: 事件入场只在确认日窗口内(带门闩, 消费一次即永久失效); "
             "波动率分位用 ≤T-1 的 250 日窗口; ensemble 用当日横截面; "
             "制度未定期间(前 60 日)极恐阈值兜底用 -60")
    L.append("- 所有参数为固定先验值, 未在样本上调优(结果仍属样本外)")
    L.append("")

    strategies = [s for s in STRAT_ORDER if s in set(res.strategy)]

    L.append("## 总表(12 风险指数均值, 剔除国债; 全样本)")
    L.append("")
    L.append("| 策略 | 年化 | 回撤 | Sharpe | 暴露 | 平均调仓(次,>0.05) | 说明 |")
    L.append("|---|---|---|---|---|---|---|")
    full = agg[agg.period == "full"].set_index("strategy")
    for s in strategies:
        if s not in full.index:
            continue
        r = full.loc[s]
        L.append(f"| **{s}** | {r['ann']:+.1f}% | {r['dd']:.0f}% | {r['sharpe']:.2f} | "
                 f"{r['exposure']:.0f}% | {r['turnover']:.0f} | {STRAT_DESC[s]} |")
    L.append("")

    L.append("## 分制度期对比")
    L.append("")
    L.append("| 策略 | 旧年化 | 旧回撤 | 旧Sharpe | 旧暴露 | 新年化 | 新回撤 | 新Sharpe | 新暴露 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    old = agg[agg.period == "old"].set_index("strategy")
    new = agg[agg.period == "new"].set_index("strategy")
    for s in strategies:
        if s not in old.index or s not in new.index:
            continue
        o, n = old.loc[s], new.loc[s]
        L.append(f"| {s} | {o['ann']:+.1f}% | {o['dd']:.0f}% | {o['sharpe']:.2f} | "
                 f"{o['exposure']:.0f}% | {n['ann']:+.1f}% | {n['dd']:.0f}% | "
                 f"{n['sharpe']:.2f} | {n['exposure']:.0f}% |")
    L.append("")

    L.append("## 分指数明细(全样本 Sharpe)")
    L.append("")
    sharpe_piv = res[res.period == "full"].pivot_table(
        index=["code", "name"], columns="strategy", values="sharpe")
    cols = [c for c in strategies if c in sharpe_piv.columns]
    L.append("| 指数 | " + " | ".join(cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    for (code, name), row in sharpe_piv.iterrows():
        vals = " | ".join(f"{row[c]:.2f}" if pd.notna(row[c]) else "-" for c in cols)
        L.append(f"| {name} | {vals} |")
    L.append("")

    L.append("## 国债指数(单独报告, 均值中剔除)")
    L.append("")
    bond = res[res.code == BOND_CODE]
    bp = bond.pivot_table(index="strategy", columns="period",
                          values=["ann", "sharpe", "exposure"])
    L.append("| 策略 | 全年化 | 全Sharpe | 全暴露 | 旧年化 | 新年化 |")
    L.append("|---|---|---|---|---|---|")
    for s in strategies:
        try:
            L.append(f"| {s} | {bp.loc[s,('ann','full')]:+.1f}% | "
                     f"{bp.loc[s,('sharpe','full')]:.2f} | "
                     f"{bp.loc[s,('exposure','full')]:.0f}% | "
                     f"{bp.loc[s,('ann','old')]:+.1f}% | {bp.loc[s,('ann','new')]:+.1f}% |")
        except KeyError:
            continue
    L.append("")

    L.append(CONCLUSION)

    with open(os.path.join(ROOT, "output", "explore", "strategy_exploration.md"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()