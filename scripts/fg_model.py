# -*- coding: utf-8 -*-
"""
ETF 恐贪指数(Fear & Greed Index)计算模型
=====================================
对 www.zhaocaiseng.cn 恐贪指数的逆向重建 + 金融工程化实现。

因子体系(全部为标准技术分析构造,窗口为行业惯例,无拟合):
    Strength(强度)   pos250  : 收盘价在过去250日高低区间的位置 -> [-100,100]
    Band(波动带)      bollz   : 布林带位置 (C-MA20)/(2σ20)×100 -> [-100,100]
    Momentum(动量)   rsi6c   : 2×RSI6(Cutler平滑) − 100
    Trend(趋势)      shz10a  : 100·tanh( r10 / (σ60·√10) ) 波动率标准化10日动量

权重方案(--model):
    equal   (默认,推荐) 等权 1/4 —— 纯CNN范式,零自由参数
    critic              CRITIC客观权重 —— 由数据滚动计算(对比强度×冲突性),
                        滚动250日,无未来函数,权重逐日可解释
    simplex             NNLS+单纯形拟合权重(复刻站点用,拟合值)
    free                6因子+截距最大保真拟合(复刻站点用,拟合值)

辅助字段(与站点定义一致,已精确验证):
    compare   = FGI_t − FGI_{t−1}
    deviation = FGI_t − MA5(FGI)_t   (站点乖离字段,09-29/09-30验证误差<0.01)

用法:
    python scripts/fg_model.py                       # 等权模型,最近10日恐贪表
    python scripts/fg_model.py --model critic        # CRITIC客观权重
    python scripts/fg_model.py --validate            # 用 data/ 站点数据回测验证
    python fg_model.py --chart out.png
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/
ROOT = os.path.dirname(HERE)                               # 仓库根目录
KLINE_CACHE = os.path.join(ROOT, "kline", "klines.json")

INDICES = {
    "000016.SH": ("sh000016", "上证50"),   "399673.SZ": ("sz399673", "创业板50"),
    "000688.SH": ("sh000688", "科创50"),   "000001.SH": ("sh000001", "上证指数"),
    "399006.SZ": ("sz399006", "创业板指"), "000680.SH": ("sh000680", "科创综指"),
    "000300.SH": ("sh000300", "沪深300"),  "000905.SH": ("sh000905", "中证500"),
    "000852.SH": ("sh000852", "中证1000"), "399303.SZ": ("sz399303", "国证2000"),
    "000985.SH": ("sh000985", "中证全指"), "000015.SH": ("sh000015", "红利指数"),
    "000012.SH": ("sh000012", "国债指数"),
}

# ---------------- 数据获取 ----------------
def fetch_klines(bars: int = 500, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """从腾讯行情接口拉取指数日K(失败时回退本地缓存)"""
    if use_cache and os.path.exists(KLINE_CACHE):
        cached = json.load(open(KLINE_CACHE, encoding="utf-8"))
        if cached:
            frames = {}
            for code, rows in cached.items():
                df = pd.DataFrame(rows, columns=["date","open","close","high","low","volume"])
                for c in ["open","close","high","low","volume"]:
                    df[c] = pd.to_numeric(df[c])
                frames[code] = df.set_index("date")
            return frames
    import urllib.request
    out = {}
    for code, (tc, _) in INDICES.items():
        # web.ifzq 高频访问易被腾讯 WAF 501 拦; 镜像域名优先, 原域名兜底
        urls = [f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get?param={tc},day,,,{bars},qfq",
                f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={tc},day,,,{bars},qfq"]
        last: Exception | None = None
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=20) as r:
                    j = json.loads(r.read().decode())
                break
            except Exception as e:
                last = e
        else:
            raise last
        d = j["data"][tc]
        rows = d.get("day") or d.get("qfqday")
        df = pd.DataFrame(rows, columns=["date","open","close","high","low","volume"])
        for c in ["open","close","high","low","volume"]:
            df[c] = pd.to_numeric(df[c])
        out[code] = df.set_index("date")
        time.sleep(0.3)
    os.makedirs(os.path.dirname(KLINE_CACHE), exist_ok=True)
    json.dump({c: f.reset_index().values.tolist() for c, f in out.items()},
              open(KLINE_CACHE, "w", encoding="utf-8"))
    return out

# ---------------- 因子 ----------------
FACTORS = ["pos250", "bollz", "rsi6c", "shz10a"]

def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    return 100*up.rolling(n).mean()/(up.rolling(n).mean()+dn.rolling(n).mean())

def factor_scores(df: pd.DataFrame) -> pd.DataFrame:
    """输入单指数日K,输出各因子在[-100,100]上的打分序列(无任何拟合参数)"""
    c = df.close
    ret = c.pct_change()
    sd60 = ret.rolling(60, min_periods=30).std()
    S = pd.DataFrame(index=df.index)
    # 1) 强度: 52周区间位置
    lo = c.rolling(250, min_periods=120).min()
    hi = c.rolling(250, min_periods=120).max()
    S["pos250"] = ((c-lo)/(hi-lo)*200 - 100).clip(-100, 100)
    # 2) 波动带: 布林带位置(波动率自适应的价格偏离)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    S["bollz"] = ((c-m20)/(2*s20.replace(0, np.nan))*100).clip(-100, 100)
    # 3) 动量: 短期RSI振荡器(Cutler)
    S["rsi6c"] = 2*_rsi(c, 6) - 100
    # 4) 趋势: 波动率标准化10日动量(移动t统计量)
    S["shz10a"] = (100*np.tanh(c.pct_change(10)/(sd60*np.sqrt(10)))).clip(-100, 100)
    # 辅助: 威廉%R(仅复刻版使用)
    hh, ll = df.high.rolling(14).max(), df.low.rolling(14).min()
    S["willr14"] = ((hh-c)/(hh-ll).replace(0, np.nan)*200 - 100).clip(-100, 100)
    return S

def market_breadth(sent_csv: str | None = None) -> pd.Series:
    """全市场个股贪恐净占比×100,来自站点 market_sentiment_series.csv(可选)"""
    p = sent_csv or os.path.join(ROOT, "data", "market_sentiment_series.csv")
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    s = pd.read_csv(p, encoding="utf-8-sig").set_index("date")
    return ((s.stock_greed_count - s.stock_fear_count)
            / (s.stock_greed_count + s.stock_fear_count) * 100)

# ---------------- 权重方案 ----------------
W_FITTED_SIMPLEX = dict(zip(FACTORS, [0.3693, 0.2247, 0.1994, 0.2065]))   # 拟合值,复刻用
W_FITTED_FREE = {"pos250": 0.3239, "bollz": 0.6432, "willr14": 0.7625, "rsi6c": 0.3074,
                 "shz10a": 0.4199, "br_stock": 0.2893}                     # 拟合值,复刻用
B_FREE = 8.582

def critic_weights_panel(scores: dict[str, pd.DataFrame], win: int = 250) -> pd.DataFrame:
    """CRITIC客观权重:对每个交易日,用过去win日全指数因子面板计算
        w_j ∝ σ_j · Σ_k (1 − corr_jk)   (对比强度 × 冲突性/去共线)
    返回 DataFrame(index=date, columns=FACTORS)。无未来函数。"""
    panel = pd.concat([scores[c][FACTORS].assign(code=c) for c in scores])
    panel = panel.reset_index().rename(columns={"index": "date"})
    dates = sorted(panel.date.unique())
    rows = []
    for i, d in enumerate(dates):
        hist = panel[panel.date < d].tail(win*len(scores))
        if len(hist) < 100 or hist[FACTORS].std().isna().any():
            rows.append({"date": d, **dict(zip(FACTORS, [0.25]*4))}); continue
        C = {}
        for f in FACTORS:
            sd = hist[f].std()
            conflict = sum(1 - hist[f].corr(hist[g]) for g in FACTORS)
            C[f] = sd*conflict if sd == sd and conflict == conflict else 0.0
        tot = sum(C.values())
        rows.append({"date": d, **{f: (C[f]/tot if tot > 0 else 0.25) for f in FACTORS}})
    return pd.DataFrame(rows).set_index("date")

def compute_fgi(frames: dict, model: str = "equal", breadth: pd.Series | None = None) -> pd.DataFrame:
    """返回长表: code/date/FGI/compare/deviation + 各因子 + 当日权重"""
    scores = {code: factor_scores(df) for code, df in frames.items()}
    if model == "equal":
        Wmat = None
    elif model == "critic":
        Wmat = critic_weights_panel(scores)
    elif model == "simplex":
        Wmat = None
    elif model == "free":
        Wmat = None
    else:
        raise ValueError(f"未知模型: {model}")

    rows = []
    for code, S in scores.items():
        if model == "equal":
            w = np.array([0.25]*4)
        elif model == "simplex":
            w = np.array([W_FITTED_SIMPLEX[f] for f in FACTORS])
        elif model == "free":
            br = breadth.reindex(S.index).ffill() if breadth is not None and len(breadth) else None
            val = (W_FITTED_FREE["pos250"]*S["pos250"].fillna(0)
                   + W_FITTED_FREE["bollz"]*S["bollz"].fillna(0)
                   + W_FITTED_FREE["willr14"]*S["willr14"].fillna(0)
                   + W_FITTED_FREE["rsi6c"]*S["rsi6c"].fillna(0)
                   + W_FITTED_FREE["shz10a"]*S["shz10a"].fillna(0))
            if br is not None:
                val = val + W_FITTED_FREE["br_stock"]*br
            val = val + B_FREE
            FGI = pd.Series(np.clip(val, -100, 100), index=S.index)
        if model != "free":
            X = S[FACTORS].fillna(0).values
            if model == "critic":
                Wd = Wmat.reindex(S.index).ffill()
                val = (X * Wd.values).sum(axis=1)
            else:
                val = X @ w
            FGI = pd.Series(np.clip(val, -100, 100), index=S.index)
        ma5 = FGI.rolling(5, min_periods=1).mean()
        out = pd.DataFrame({"FGI": FGI, "compare": FGI.diff(), "deviation": FGI - ma5})
        out = out.join(S)
        if model == "critic":
            Wd = Wmat.reindex(S.index).ffill()
            for f in FACTORS:
                out[f"w_{f}"] = Wd[f].values
        out["code"], out["name"] = code, INDICES[code][1]
        out["date"] = out.index
        rows.append(out.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)

# ---------------- 趋势信号(重建的状态机) ----------------
def trend_signal(row, prev: str) -> str:
    """H/S/C/B 状态机重建(站点规则未公开,此处为可解释近似)
    持有态(H/B):
        - 极度贪婪区(FGI>=60)容忍回调,不轻易离场 -> H
        - 恐贪急速恶化: compare<=-3.85 或 deviation<=-7.4 -> S 卖出
        - 否则 -> H 继续持有
    空仓态(S/C):
        - 深度恐惧后动能回升(FGI<=-75 且 compare>5) -> B 左侧抄底买入
        - 强势上穿(deviation>=20 且 compare>0) -> B 右侧追入
        - 否则 -> C 空仓观望
    """
    cmp_, dev_, fgi_ = row["compare"], row["deviation"], row["FGI"]
    has = lambda x: x == x  # 非NaN
    if prev in ("H", "B", None):
        if fgi_ >= 60:
            return "H"  # 极度贪婪区: 情绪高位不因单日回调离场
        if has(cmp_) and cmp_ <= -3.85: return "S"
        if has(dev_) and dev_ <= -7.4: return "S"
        return "H"
    if fgi_ <= -75 and has(cmp_) and cmp_ > 5:
        return "B"
    if has(dev_) and dev_ >= 20 and has(cmp_) and cmp_ > 0:
        return "B"
    if fgi_ >= 60:
        return "H"  # 空仓态下深度贪婪:趋势早已确立,按持有处理
    return "C"

def add_signals(long_df: pd.DataFrame) -> pd.DataFrame:
    long_df = long_df.sort_values(["code","date"]).copy()
    sigs = []
    for code, g in long_df.groupby("code"):
        prev = "H"  # 起始默认持有态
        for _, r in g.iterrows():
            s = trend_signal(r, prev)
            sigs.append(s); prev = s
    long_df["signal"] = sigs
    return long_df

SIGNAL_LABEL = {"B": "开/买入", "S": "关/卖出", "H": "持/继续持有", "C": "空/空仓观望"}

# ---------------- 事件化状态机(因果版, 2026-12-13 修复未来函数缺陷) ----------------
# 【因果修正】原实现(2026-12-13 前)先全序列扫描求"事件最低点"下标并在该低点当日
# 触发买入, 属未来函数: "事件最低点"只有在事件结束(间隔 EVENT_GAP 日无更差低点)后
# 才可确认——T 日只能知道"到 T 日的最低", 不知道"事件最低"。verifier 实测(#9 P0-1):
# 低点平均 13.8 天后才被确认; 极恐入场 +20d alpha 从低点口径 +5.27%/胜率80% 缩水到
# 确认日口径 +0.77%/胜率~51%——原"事件级 alpha"几乎全部来自不可交易的滞后窗口。
# 修正方式: events_extreme 保持 2 元组契约(默认, 与修复前逐字节一致, 保护既有
# 调用方); 因果信息走新函数 events_extreme_causal(返回确认日); event_positions
# 默认 causal=True, 入场改在确认日次日(确认日+1)建仓, 每个事件至多触发一次入场
# (门闩, 防已确认低点"永久激活"退化为长期满仓, 见板上 #20 BUG C)。
# 事件化状态机规则(语义不变, 入场点改为确认日+1):
#   入场 = 极恐事件低点确认后, 在确认日次日企稳入场(compare>0); 若当日未企稳,
#          允许在距确认低点 rebound_win 日内自低点回升 >EVENT_REBOUND 点且
#          compare>0 时补入场; 同一事件只消费一次;
#   离场 = 极贪事件高点确认日(强制) 或 急速恶化(compare<=-3.85 或 deviation<=-7.4)。
EVENT_GAP = 10        # 极值区间合并间隔(日), 与 fgi_longhist 一致
EVENT_FEAR_THR = -60  # 极恐事件阈值
EVENT_GREED_THR = 60  # 极贪事件阈值
EVENT_REBOUND = 10.0  # 回升入场所需 FGI 反弹幅度
EVENT_REBOUND_WIN = 15  # 回升入场距确认低点的最大天数


def events_extreme(f: np.ndarray, thr: float, mode: str = "low", gap: int = EVENT_GAP):
    """FGI 极值区间(间隔<=gap日合并为同一事件) -> [(事件首日idx, 极值点idx), ...]
    mode="low": f<thr 恐慌事件, 极值点=区间最低; mode="high": f>thr 贪婪事件。

    注意: 返回的极值点下标在事件结束前不可交易(未来函数); 因果口径请用
    events_extreme_causal(附带确认日)。本函数与 2026-12-13 修复前的实现
    逐字节一致, 以保持所有既有调用方(2元组解包)兼容。"""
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


def events_extreme_causal(f: np.ndarray, thr: float, mode: str = "low",
                          gap: int = EVENT_GAP):
    """因果版 events_extreme: 返回 [(事件首日idx, 极值点idx, 确认日idx), ...]。

    事件集合与 events_extreme 完全相同(同一趟扫描、同一合并规则), 只额外给出
    确认日 conf: 事件关闭日——即低点后连续 gap 日无更差低点、可确认该低点为
    事件极值的最早一日。T 日只能知道"到 T 日的最低", 因此极值点只有在 conf
    及之后才可交易; 建仓在 conf+1(确认日+1)。
    序列末尾未关闭的事件(结尾 gap 日内仍有命中)以 n-1 为确认日——保守处理,
    不丢弃。

    确认日定义经与 verifier #9 的延迟统计逐事件核对: 391 个极恐事件,
    滞后均值 13.79 日、中位 12、最大 59、>20 日占比 7.4% —— 与其报告完全一致。
    """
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
            evs.append((start, extreme, min(i, n - 1)))
            in_ev = False
    if in_ev:
        evs.append((start, extreme, n - 1))
    return evs


def event_positions(fgi, compare, deviation,
                    fear_thr: float = EVENT_FEAR_THR,
                    greed_thr: float = EVENT_GREED_THR,
                    rebound: float = EVENT_REBOUND,
                    rebound_win: int = EVENT_REBOUND_WIN,
                    causal: bool = True) -> np.ndarray:
    """事件化状态机: 返回每日目标持仓(1=持有, 0=空仓), 与输入序列对齐。

    pos[i] = 第 i 日收盘后决定的目标仓位, 由第 i+1 日的持仓吃收益(t+1 生效,
    与 strategy_backtest / evolve.py 的引擎口径一致)。

    causal=True(默认, 无未来函数):
        入场只认"已确认"的事件极值。语义参考实现 = strategy-x 的
        `_latched_machine`(coordinator #33 定为唯一口径): 每个极恐事件在确认日
        conf 开启入场窗口 [conf, conf+rebound_win]; 窗口首日若低点即极值点本身
        且 compare>0 则入场, 否则窗口内自低点回升 >rebound 且 compare>0 入场;
        窗口耗尽或已入场即消费(门闩, 一个事件最多一次入场, 防 #20 BUG C);
        入场仅限上一日收盘时空仓。极贪离场在贪婪高点确认日; 恶化离场只用
        当日数据。建仓在确认日窗口内产生, t+1 生效(与引擎口径一致)。
    causal=False(旧口径, 有未来函数, 仅供对照):
        低点/高点在事件极值当日即可用——2026-12-13 修复前的行为, 勿用于结论。
    """
    f = np.asarray(fgi, float)
    cmp_ = np.asarray(compare, float)
    dev = np.asarray(deviation, float)
    n = len(f)
    pos = np.zeros(n)
    cur = 1.0  # 起始持有(与原版状态机一致)
    if causal:
        # 因果口径(语义参考实现 = strategy-x 的 _latched_machine,
        # explore_strategies.py, coordinator #33 定为唯一口径; 本函数为同语义
        # 的 fg_model 内实现, 不跨领地 import):
        #   - 每个极恐事件在确认日 conf 开启入场窗口 [conf, conf+rebound_win]:
        #       * 窗口首日 i==conf: 若低点即极值点本身(extreme==conf, 即低点
        #         当天事件就结束)且 cmp[i]>0 -> 入场;
        #       * 否则窗口内任一日 f[i]-f[extreme]>rebound 且 cmp[i]>0 -> 入场;
        #       * 窗口耗尽或已入场 -> 事件消费, 低点永久失效。
        #   - 入场仅限"上一日收盘时空仓"(prev_cur<=0 门闩), 防止恶化/极贪离场后
        #     被同窗口旧低点立即买回。
        #   - 每个极贪事件在其确认日强制离场一次; 恶化离场只用当日数据。
        #   - 门闩不变量: 一个事件的低点最多产生一次入场; 离场后绝不因旧低点回补
        #     (防板上 #20 BUG C 的"已确认低点永久激活"退化)。
        fear_evs = events_extreme_causal(f, fear_thr, "low")
        greed_evs = events_extreme_causal(f, greed_thr, "high")
        fear_q = sorted(((low, conf) for _, low, conf in fear_evs), key=lambda t: t[1])
        greed_q = sorted(((peak, conf) for _, peak, conf in greed_evs), key=lambda t: t[1])
        fi = gi = 0
        window = None          # (extreme, conf) 或 None
        consumed = False
        prev_cur = cur         # 前一日收盘后的实际持仓
        for i in range(n):
            # 入队: 确认日 <= i 的事件
            while fi < len(fear_q) and fear_q[fi][1] <= i:
                low, conf = fear_q[fi]
                window = (low, conf)      # 最新确认的低点开启新窗口
                consumed = False
                fi += 1
            while gi < len(greed_q) and greed_q[gi][1] <= i:
                gi += 1
                if cur > 0:               # 极贪确认日强制离场(一次性)
                    cur = 0.0
            # 窗口过期 -> 消费
            if window is not None and i - window[1] > rebound_win:
                consumed = True
            # 入场判定: 仅限上一日收盘时空仓且窗口未消费
            if cur <= 0 and window is not None and not consumed and prev_cur <= 0:
                low, conf = window
                if i == conf and low == conf and cmp_[i] > 0:
                    cur = 1.0
                    consumed = True
                elif i > conf and f[i] - f[low] > rebound and cmp_[i] > 0:
                    cur = 1.0
                    consumed = True
            # 恶化离场(只用当日数据)
            if cur > 0 and (cmp_[i] <= -3.85 or dev[i] <= -7.4):
                cur = 0.0
            pos[i] = cur
            prev_cur = cur
        return pos
    # ---- 旧口径(causal=False): 低点/高点在事件极值当日即可用(有未来函数) ----
    fear_low = {low for _, low in events_extreme(f, fear_thr, "low")}
    greed_high = {peak for _, peak in events_extreme(f, greed_thr, "high")}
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


def add_event_positions(long_df: pd.DataFrame, causal: bool = True) -> pd.DataFrame:
    """在长表上附加 event_pos 列(每日目标持仓), 供回测/展示。
    causal=True(默认)为因果确认口径; False 为旧的非因果口径(仅供对照)。"""
    long_df = long_df.sort_values(["code", "date"]).copy()
    pos = []
    for _, g in long_df.groupby("code"):
        pos.extend(event_positions(g["FGI"], g["compare"], g["deviation"],
                                   causal=causal))
    long_df["event_pos"] = pos
    return long_df

def zone(fgi: float) -> str:
    if fgi >= 60: return "极度贪婪"
    if fgi >= 20: return "贪婪"
    if fgi > -20: return "中性"
    if fgi > -60: return "恐惧"
    return "极度恐惧"

# ---------------- 验证 ----------------
def validate(model: str = "equal"):
    mat = pd.read_csv(os.path.join(ROOT, "data", "fear_greed_matrix.csv"),
                      encoding="utf-8-sig").set_index("index_code").drop(columns=["index_name"])
    raw = pd.read_csv(os.path.join(ROOT, "data", "fear_greed_raw.csv"), encoding="utf-8-sig")
    frames = fetch_klines(use_cache=True)
    br = market_breadth()
    L = compute_fgi(frames, model, br)
    site = raw[["date","index_code","fear_greed_index","compare","deviation","trend_signal"]].copy()
    site.columns = ["date","code","site_fgi","site_compare","site_dev","site_sig"]
    site["date"] = site["date"].str.replace("-", "", regex=False)
    L["date"] = L["date"].str.replace("-", "", regex=False)
    mg = site.merge(L[["code","date","FGI"]+FACTORS+([f"w_{f}" for f in FACTORS] if model=="critic" else [])],
                    on=["code","date"], how="left")
    mg["err"] = mg.FGI - mg.site_fgi
    ok = mg.dropna(subset=["FGI"])
    r = np.corrcoef(ok.FGI, ok.site_fgi)[0,1]
    r2 = 1 - ((ok.err)**2).mean()/ok.site_fgi.var()
    print(f"[{model}] n={len(ok)}  R2={r2:.4f}  r={r:.4f}  MAE={ok.err.abs().mean():.2f}  "
          f"RMSE={np.sqrt((ok.err**2).mean()):.2f}")
    # 信号规则准确率(直接在站点FGI序列上验证规则本身,首日默认持有态)
    sg_rows = []
    for code, g in site.sort_values(["code","date"]).groupby("code"):
        prev = "H"
        for _, r_ in g.iterrows():
            row = pd.Series({"FGI": r_.site_fgi, "compare": r_.site_compare, "deviation": r_.site_dev})
            s = trend_signal(row, prev)
            sg_rows.append({"code": code, "date": r_.date, "site_sig": r_.site_sig, "signal": s})
            prev = s
    sg = pd.DataFrame(sg_rows)
    acc = (sg.signal == sg.site_sig).mean()
    print(f"信号状态机准确率(基于站点FGI序列): {acc:.3f} ({(sg.signal==sg.site_sig).sum()}/{len(sg)})")
    out = os.path.join(ROOT, "output", f"validation_{model}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mg.to_csv(out, index=False, encoding="utf-8-sig")
    print("明细已保存:", out)
    return mg

def make_chart(path: str, model: str = "equal"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    frames = fetch_klines(use_cache=True)
    br = market_breadth()
    L = compute_fgi(frames, model, br)
    L["d"] = L["date"]
    codes = list(INDICES)
    n = len(codes)
    ncol = 5
    nrow = (n + ncol - 1)//ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(17, 3.0*nrow), sharex=True)
    mat = pd.read_csv(os.path.join(ROOT, "data", "fear_greed_matrix.csv"),
                      encoding="utf-8-sig").set_index("index_code").drop(columns=["index_name"])
    for ax, code in zip(axes.ravel(), codes):
        g = L[L.code == code].tail(90)
        ax.plot(g.d, g.FGI, lw=1.6, color="#c0392b", label="模型FGI")
        sd = [d.replace("-","") for d in mat.columns]
        sv = mat.loc[code].values
        ax.scatter(sd, sv, color="#2c3e50", s=18, zorder=5, label="站点FGI")
        ax.axhline(60, color="#e74c3c", ls="--", lw=.6, alpha=.6)
        ax.axhline(-60, color="#27ae60", ls="--", lw=.6, alpha=.6)
        ax.axhline(0, color="gray", lw=.5, alpha=.5)
        ax.set_title(INDICES[code][1], fontsize=10)
        ax.set_ylim(-105, 105)
        ticks = list(range(0, len(g), 20))
        ax.set_xticks(ticks); ax.set_xticklabels([g.d.iloc[i][5:] for i in ticks], fontsize=7, rotation=45)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=11,
               bbox_to_anchor=(0.5, 0.01), frameon=False)
    fig.suptitle(f"恐贪指数重建({model},无拟合参数) vs 站点官方值(散点)", fontsize=14)
    fig.tight_layout(rect=[0, 0.045, 1, 0.955])
    fig.savefig(path, dpi=130)
    print("图表已保存:", path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--model", choices=["equal","critic","simplex","free"], default="equal")
    ap.add_argument("--chart", metavar="PNG")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--event", action="store_true",
                    help="附加事件化状态机持仓列(event_pos)")
    a = ap.parse_args()
    if a.validate:
        validate(a.model); return
    frames = fetch_klines(use_cache=False)
    br = market_breadth()
    L = compute_fgi(frames, a.model, br)
    L = add_signals(L)
    if a.event:
        L = add_event_positions(L)
    last = L.groupby("code").tail(a.days)
    piv = last.pivot_table(index="name", columns="date", values="FGI").round(1)
    print(f"\n=== 恐贪指数(最近{a.days}个交易日, 模型={a.model}) ===")
    print(piv.to_string())
    cols = ["name","FGI","compare","deviation","signal"]
    if a.event:
        cols.append("event_pos")
    sig = last[last.date == last.date.max()][cols]
    sig["signal"] = sig["signal"].map(SIGNAL_LABEL)
    sig["zone"] = sig.FGI.map(zone)
    print("\n=== 最新交易日 ===")
    print(sig.to_string(index=False))
    if a.chart:
        make_chart(a.chart, a.model)

if __name__ == "__main__":
    main()
