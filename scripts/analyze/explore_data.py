# -*- coding: utf-8 -*-
"""
数据源探索员脚本(任务 #5)
==========================
三个子题:
  1. 腾讯接口深挖(仅 --probe):fqkline 周期/附加字段、公开估值端点、ETF 接口差异。
     严格低频:每次请求间隔 >=1.2s,总请求数硬上限 MAX_REQUESTS。
  2. 宽度数据增强(默认运行,纯本地):市场宽度(站点家数)与 FGI 的
     同期/领先-滞后互相关,判断宽度能否作为 FGI 的领先指标或独立因子。
  3. 数据缺口清单:输出到 stdout(供报告引用),按可得性分档。

用法(仓库根目录):
    python3 scripts/analyze/explore_data.py            # 本地分析(不发任何网络请求)
    python3 scripts/analyze/explore_data.py --probe    # 追加接口探测(约 25 个请求)

纪律:
  - 只访问公开无鉴权端点;任何失败如实记录,不绕过访问控制;
  - 探测请求间隔 >= 1.2s,总数受 MAX_REQUESTS 硬限制;
  - 本脚本只新建自己的输出文件(output/explore/ 下),不改动仓库其他文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/analyze/
ROOT = os.path.dirname(os.path.dirname(HERE))              # 仓库根目录
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fg_model import INDICES  # noqa: E402  (只读)

OUT_DIR = os.path.join(ROOT, "output", "explore")
# 探测日志带时间戳后缀:每轮独立落盘,保留审计链(不互相覆盖)
PROBE_LOG = os.path.join(OUT_DIR, f"probe_log_{time.strftime('%Y%m%d_%H%M%S')}.json")
CORR_CSV = os.path.join(OUT_DIR, "width_fgi_corr.csv")

UA = {"User-Agent": "Mozilla/5.0 (research; low-frequency data exploration)"}

# 探测纪律:请求间隔与总量硬上限
MIN_INTERVAL_S = 1.2
MAX_REQUESTS = 28
_last_request_ts = 0.0
_request_count = 0


# ----------------------------------------------------------------------------
# 低频 HTTP 探测
# ----------------------------------------------------------------------------
def low_get(url: str, timeout: int = 15, want_text: bool = False) -> dict:
    """发一次 GET,记录状态/耗时/响应摘要。返回结构化结果,不抛异常。"""
    global _last_request_ts, _request_count
    _request_count += 1
    assert _request_count <= MAX_REQUESTS, "超过请求总量硬上限,放弃探测"
    wait = MIN_INTERVAL_S - (time.time() - _last_request_ts)
    if wait > 0:
        time.sleep(wait)
    t0 = time.time()
    rec = {"url": url, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", errors="replace")
            rec.update(status=r.status, ms=int((time.time() - t0) * 1000),
                       bytes=len(body))
            if want_text:
                rec["text_head"] = body[:500]
            else:
                try:
                    rec["json"] = json.loads(body)
                except json.JSONDecodeError:
                    rec["text_head"] = body[:500]
            # 小响应(业务错误码等)把完整 body 记进日志,便于如实归因
            if len(body) < 400:
                rec["body"] = body
    except urllib.error.HTTPError as e:
        rec.update(status=e.code, ms=int((time.time() - t0) * 1000),
                   error=f"HTTP {e.code}: {e.reason}")
    except (OSError, ValueError) as e:
        rec.update(ms=int((time.time() - t0) * 1000), error=f"{type(e).__name__}: {e}")
    _last_request_ts = time.time()
    return rec


def _kline_summary(rec: dict, tc: str) -> dict:
    """从 fqkline 响应提取:数据条数、首尾日期、每根 bar 字段数。容错找键。"""
    out = {}
    data = (rec.get("json") or {}).get("data", {})
    d = data.get(tc) if isinstance(data, dict) else None
    if not isinstance(d, dict):
        out["structure"] = "no data[tc]"
        return out
    for key in ("qfqday", "day", "qfqweek", "week", "qfqmonth", "month"):
        rows = d.get(key)
        if isinstance(rows, list) and rows:
            out.update(data_key=key, n_bars=len(rows),
                       first_date=rows[0][0], last_date=rows[-1][0],
                       fields_per_bar=len(rows[0]), sample_last_bar=rows[-1])
            return out
    out["structure"] = "no kline list"
    out["available_keys"] = list(d.keys())
    return out


def probe_all() -> list[dict]:
    """接口探测(约 25 个请求,间隔 >=1.2s)。结果如实记录进 PROBE_LOG。"""
    probes: list[dict] = []

    def add(name: str, rec: dict, extra: dict | None = None):
        entry = {"probe": name,
                 **{k: v for k, v in rec.items() if k not in ("json",)}}
        if extra:
            entry.update(extra)
        probes.append(entry)
        status = entry.get("status") or entry.get("error", "?")
        print(f"  [{_request_count:02d}/{MAX_REQUESTS}] {name}: {status}")

    tc = INDICES["000001.SH"][0]  # sh000001

    # ---- A. fqkline 周期支持(4 请求)----
    for period in ["week", "month", "qfqweek", "qfqmonth"]:
        url = (f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get"
               f"?param={tc},{period},,30,")
        rec = low_get(url)
        add(f"fqkline period={period}", rec,
            _kline_summary(rec, tc) if "json" in rec else None)

    # ---- B. 实时行情接口:附加字段探查(1 请求,非 JSON 文本)----
    add("realtime quotes sh000001", low_get("https://qt.gtimg.cn/q=sh000001",
                                            want_text=True))

    # ---- C. 公开估值端点(3 请求)----
    add("tencent index pe (appstock mkt/get)",
        low_get("https://web.ifzq.gtimg.cn/appstock/app/mkt/get?param=SH000001,PE"))
    add("csindex perf api (000300)",
        low_get("https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000300"))
    add("legulegu index pe",
        low_get("https://legulegu.com/api/base-data/index-p/000300"))

    # ---- D. ETF 接口差异(3 请求)----
    rec = low_get("https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get"
                  "?param=sh510300,day,,,5,qfq")
    add("fqkline ETF sh510300", rec, _kline_summary(rec, "sh510300") if "json" in rec else None)
    add("realtime ETF sh510300", low_get("https://qt.gtimg.cn/q=sh510300", want_text=True))
    add("etf detail etfDetailInfo",
        low_get("https://web.ifzq.gtimg.cn/appstock/app/etf/etfDetailInfo?symbol=sh510300"))

    # ---- E. 站点宽度接口(1 请求)----
    add("site home api (width)", low_get("http://119.91.208.106:5000/api/data/home"))

    return probes


# ----------------------------------------------------------------------------
# 子题 2:宽度 × FGI 互相关(纯本地)
# ----------------------------------------------------------------------------
def load_fgi() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(ROOT, "output", "fgi_long.csv"))
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_width() -> pd.DataFrame:
    """宽度序列合并:
    ① data/market_sentiment_series.csv  每日 ETF/个股 贪恐家数
    ② data/official_raw/home_*.json     图表序列(贪婪/恐惧家数,最新到抓取日)
    输出: date, etf_greed, etf_fear, stock_greed, stock_fear(按日去重)
    """
    rows: dict[str, dict] = {}
    p1 = os.path.join(ROOT, "data", "market_sentiment_series.csv")
    if os.path.exists(p1):
        m = pd.read_csv(p1)
        for _, r in m.iterrows():
            d = str(r["date"])
            rows[d] = {"etf_greed": r.get("etf_greed_count"),
                       "etf_fear": r.get("etf_fear_count"),
                       "stock_greed": r.get("stock_greed_count"),
                       "stock_fear": r.get("stock_fear_count")}
    raw_dir = os.path.join(ROOT, "data", "official_raw")
    if os.path.isdir(raw_dir):
        for fn in sorted(os.listdir(raw_dir)):
            if not fn.endswith(".json"):
                continue
            try:
                j = json.load(open(os.path.join(raw_dir, fn), encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            for date_key, greed_key, fear_key, g_name, f_name in [
                ("etfChartDates", "etfGreedData", "etfFearData", "etf_greed", "etf_fear"),
                ("stockChartDates", "stockGreedData", "stockFearData", "stock_greed", "stock_fear"),
            ]:
                dates = j.get(date_key) or []
                greed = j.get(greed_key) or []
                fear = j.get(fear_key) or []
                for i, dt in enumerate(dates):
                    d = dt.replace("/", "-")
                    if i < len(greed) and greed[i] is not None:
                        rows.setdefault(d, {})[g_name] = greed[i]
                    if i < len(fear) and fear[i] is not None:
                        rows.setdefault(d, {})[f_name] = fear[i]
    if not rows:
        return pd.DataFrame()
    w = pd.DataFrame.from_dict(rows, orient="index")
    w.index.name = "date"
    w = w.reset_index()
    w["date"] = pd.to_datetime(w["date"])
    for c in w.columns[1:]:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    return w.sort_values("date").reset_index(drop=True)


def crosscorr(a: pd.Series, b: pd.Series, max_lag: int = 20):
    """corr(a[t], b[t-lag]),lag∈[-max_lag, max_lag]。
    lag>0 => b 提前 lag 天 => 'b 领先 a';lag<0 => 'a 领先 b'。
    a 为宽度,b 为 FGI 时:正 lag 表示宽度领先 FGI。
    返回 (r 序列, 各 lag 实际成对重叠天数)。"""
    a = a.dropna().sort_index()
    assert not a.index.has_duplicates, "宽度序列含重复日期索引,concat 会笛卡尔积放大样本"
    rs, ns = {}, {}
    for lag in range(-max_lag, max_lag + 1):
        y = b.shift(lag)  # y[t] = b[t-lag]
        pair = pd.concat([a, y], axis=1, keys=["a", "b"], sort=False).dropna()
        if len(pair) >= 30:
            rs[lag] = float(pair["a"].corr(pair["b"]))
            ns[lag] = len(pair)
    return pd.Series(rs, dtype=float).sort_index(), pd.Series(ns, dtype=int)


def breadth_analysis() -> pd.DataFrame:
    fgi = load_fgi()
    w = load_width()
    print(f"FGI: {len(fgi)} 行, {fgi['date'].min().date()} ~ {fgi['date'].max().date()}")
    if w.empty:
        print("[warn] 无宽度数据,跳过")
        return pd.DataFrame()
    print(f"宽度: {len(w)} 行, {w['date'].min().date()} ~ {w['date'].max().date()} "
          f"(列: {[c for c in w.columns if c != 'date']})")

    w = w.set_index("date").sort_index()
    w["etf_gr_ratio"] = np.log((w["etf_greed"] + 1) / (w["etf_fear"] + 1))
    w["stock_gr_ratio"] = np.log((w["stock_greed"] + 1) / (w["stock_fear"] + 1))

    fgi["d"] = fgi["date"]
    mkt = fgi.groupby("d")["FGI"].mean()                       # 13 指数等权
    mkt_nb = fgi[fgi["code"] != "000012.SH"].groupby("d")["FGI"].mean()  # 去国债

    width_cols = ["etf_gr_ratio", "stock_gr_ratio", "etf_greed", "stock_greed"]
    fgi_cols = {"FGI_mean13": mkt, "FGI_mean12_no_bond": mkt_nb}

    results = []
    for wname in width_cols:
        for fname, fseries in fgi_cols.items():
            cc, ncounts = crosscorr(w[wname], fseries, max_lag=20)
            if cc.empty:
                continue
            best = int(cc.abs().idxmax())
            n_pair = int(ncounts.get(0, 0))  # lag=0 的实际成对重叠天数
            # 2/√n 只适用于单个预设 lag 的检验;这里在 41 个 lag(-20~+20)上
            # 取最大值,属多重比较,需 Bonferroni 提阈(×√lags数)。
            n_lags = len(cc)
            sig_thr_single = 2.0 / np.sqrt(max(n_pair, 1))
            sig_thr_scan = sig_thr_single * np.sqrt(n_lags)  # lag 扫描校正阈
            results.append({
                "宽度序列": wname, "FGI序列": fname, "重叠天数": n_pair,
                "同期r(lag0)": round(float(cc.get(0, np.nan)), 3),
                "最大|r|的lag": best, "最大|r|": round(float(cc[best]), 3),
                "单lag阈2/√n": round(sig_thr_single, 3),
                "lag扫描校正阈": round(sig_thr_scan, 3),
                "lag0显著": "是" if abs(float(cc.get(0, np.nan))) > sig_thr_single else "否",
            })
    res = pd.DataFrame(results)
    print("\n=== 宽度 × FGI 互相关(正 lag = 宽度领先 FGI) ===")
    print(res.to_string(index=False))

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CORR_CSV, "w", encoding="utf-8") as fh:
        fh.write("# 宽度×FGI 互相关汇总(corr(宽度[t], FGI[t-lag]); 正lag=宽度领先)\n")
        res.to_csv(fh, index=False)
        fh.write("\n# 完整 lag 曲线\n")
        for wname in ["etf_gr_ratio", "stock_gr_ratio"]:
            cc, _ = crosscorr(w[wname], mkt, max_lag=20)
            fh.write(f"\n## {wname} vs FGI_mean13\nlag,r\n")
            for k, v in cc.items():
                fh.write(f"{k},{v:.4f}\n")
    print(f"\n互相关明细 -> {CORR_CSV}")

    # 事件研究:重叠窗口内 FGI 恐慌日,宽度随后怎么走
    print("\n=== 事件研究: FGI_mean13<-60 恐慌日的宽度后续变化 ===")
    m = pd.concat([mkt.rename("fgi"), w["stock_gr_ratio"].rename("stk"),
                   w["etf_gr_ratio"].rename("etf")], axis=1, sort=False).dropna()
    fear_days = m.index[m["fgi"] < -60]
    if len(fear_days):
        print(f"  恐慌日 {len(fear_days)} 个;注意 FGI 序列右端截止于 "
              f"{m.index[-1].date()},靠后的恐慌日 +5d/+10d 窗口被右删失,不可观察:")
        for d in fear_days[:10]:
            pos = m.index.get_loc(d)
            parts = [f"{d.date()} FGI={m['fgi'].iloc[pos]:+.1f} "
                     f"(序列位置 {pos+1}/{len(m)})"]
            for hz in (5, 10):
                if pos + hz < len(m):
                    parts.append(f"个股宽度Δ+{hz}d={m['stk'].iloc[pos+hz]-m['stk'].iloc[pos]:+.3f}")
                else:
                    parts.append(f"Δ+{hz}d=右删失不可观察")
            print("  " + "  ".join(parts))
        print("  [声明] 该窗口被 FGI 序列右端截断,无法观察事件后续;"
              "不对方向作任何判读。")
    else:
        print("  重叠窗口内无 FGI<-60 的日子(样本不足,不下结论)")
    return res


# ----------------------------------------------------------------------------
# 子题 3:数据缺口清单(静态整理,供报告引用)
# ----------------------------------------------------------------------------
GAP_TABLE = """
| 维度 | 进化框架用途 | 候选源 | 可得性 | 备注 |
|---|---|---|---|---|
| 指数日K量价(现有) | FGI 主因子 | 腾讯 fqkline | 公开免费 | 已在用;WAF 敏感需低频 |
| 量能因子(量比/OBV) | 候选因子(现缺) | fqkline volume 字段 | 公开免费 | 本地缓存已有 volume,零新依赖可直接算 |
| 市场宽度(贪恐家数) | 市场结构层正则 | 站点 home api | 公开免费 | 已在用;序列短(2026 起) |
| 指数估值 PE/PB | 估值锚/制度变量 | 中证官网/乐咕等 | 见 --probe 实测 | 可能需登录/反爬 |
| ETF 份额/申赎 | 站点口径残差归因 | 基金公司/交易所日报 | 公开但分散 | 需逐 ETF 聚合,工程量大 |
| 融资融券余额 | 杠杆情绪 | 交易所官网日报 | 公开免费 | T+1 披露,历史长 |
| 北向资金 | 外资情绪 | 交易所披露 | 部分收紧 | 实时额度 2024 后停止披露 |
| 涨跌停家数 | 极端情绪 | 公开行情站 | 公开免费 | 需全市场快照,抓取成本高 |
| 国债收益率曲线 | 避险/宏观制度 | 中债/交易所 | 公开免费 | 现仅有国债指数 K |
| 期权隐波 | 前瞻波动预期 | 交易所盘后文件 | 公开免费 | 需解析,历史有限 |
| 官方 FGI 面板 | 漂移锚 | 站点 api | 公开免费 | 已在用;接口曾 500/401 |
"""


def main():
    ap = argparse.ArgumentParser(description="数据源探索(默认纯本地;--probe 低频探测)")
    ap.add_argument("--probe", action="store_true",
                    help="执行网络接口探测(约13请求,间隔>=1.2s)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=== 子题2:宽度 × FGI 互相关(本地) ===")
    breadth_analysis()

    if args.probe:
        print(f"\n=== 子题1:接口探测(低频,硬上限 {MAX_REQUESTS} 请求) ===")
        probes = probe_all()
        with open(PROBE_LOG, "w", encoding="utf-8") as fh:
            json.dump(probes, fh, ensure_ascii=False, indent=1, default=str)
        print(f"探测完成: {_request_count} 请求,日志 -> {PROBE_LOG}")
    else:
        print("\n(未加 --probe,跳过网络探测;本地分析完成)")

    print("\n=== 子题3:数据缺口清单 ===")
    print(GAP_TABLE)


if __name__ == "__main__":
    main()