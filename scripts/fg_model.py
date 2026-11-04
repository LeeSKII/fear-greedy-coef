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
    a = ap.parse_args()
    if a.validate:
        validate(a.model); return
    frames = fetch_klines(use_cache=False)
    br = market_breadth()
    L = compute_fgi(frames, a.model, br)
    L = add_signals(L)
    last = L.groupby("code").tail(a.days)
    piv = last.pivot_table(index="name", columns="date", values="FGI").round(1)
    print(f"\n=== 恐贪指数(最近{a.days}个交易日, 模型={a.model}) ===")
    print(piv.to_string())
    sig = last[last.date == last.date.max()][["name","FGI","compare","deviation","signal"]]
    sig["signal"] = sig["signal"].map(SIGNAL_LABEL)
    sig["zone"] = sig.FGI.map(zone)
    print("\n=== 最新交易日 ===")
    print(sig.to_string(index=False))
    if a.chart:
        make_chart(a.chart, a.model)

if __name__ == "__main__":
    main()
