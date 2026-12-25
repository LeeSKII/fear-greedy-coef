# -*- coding: utf-8 -*-
"""
恐贪指数 WebApp 数据管道
========================
抽取数据 -> 用最佳公式(CRITIC客观权重)/等权两套模型计算 -> 输出前端 JSON。

用法:
    python scripts/pipeline.py                 # 默认最近15日概览
    python scripts/pipeline.py --days 30

输出(webapp/public/data/):
    overview.json          两套模型的 13指数×N日 FGI矩阵 + 最新信号/分区
    breadth.json           全市场 ETF/个股 贪恐家数序列(2026以来)
    history/{code}.json    各指数全历史: OHLC/MA20/FGI/因子/权重/信号
"""
from __future__ import annotations
import argparse, json, os, datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/
ROOT = os.path.dirname(HERE)                               # 仓库根目录
from fg_model import (fetch_klines, compute_fgi, add_signals, zone, SIGNAL_LABEL,
                      INDICES, market_breadth, FACTORS,
                      add_event_positions)  # noqa: E402

OUT = os.path.join(ROOT, "webapp", "public", "data")

# ---------------- 宽度数据:站点公开API优先,本地CSV回退 ----------------
def fetch_breadth_online(timeout=15) -> pd.DataFrame | None:
    """招财小站 /api/data/home 公开接口:ETF/个股贪恐家数(2026以来日频)"""
    import urllib.request
    try:
        with urllib.request.urlopen("http://www.zhaocaiseng.cn/api/data/home", timeout=timeout) as r:
            j = json.loads(r.read().decode())
        dates = [d.replace("/", "-") for d in j["etfChartDates"]]
        df = pd.DataFrame({
            "date": dates,
            "etf_greed": j["etfGreedData"], "etf_fear": j["etfFearData"],
            "stock_greed": j["stockGreedData"], "stock_fear": j["stockFearData"],
        }).set_index("date")
        return df if len(df) else None
    except Exception as e:
        print("[宽度] 在线接口失败,回退本地CSV:", e)
        return None

def merge_breadth(csv_df: pd.DataFrame, online_df: pd.DataFrame | None) -> pd.DataFrame:
    if online_df is None:
        return csv_df
    if csv_df is None or len(csv_df) == 0:
        return online_df
    return (pd.concat([csv_df, online_df]).groupby(level=0).last().sort_index())

def breadth_series(df: pd.DataFrame) -> pd.Series:
    return (df.stock_greed - df.stock_fear)/(df.stock_greed + df.stock_fear)*100

# ---------------- 主流程 ----------------
def main(days: int = 15):
    os.makedirs(os.path.join(OUT, "history"), exist_ok=True)
    gen_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1) 行情:在线优先,失败回退缓存
    try:
        frames = fetch_klines(use_cache=False)
        kline_source = "online"
    except Exception as e:
        print("[行情] 在线拉取失败,回退缓存:", e)
        frames = fetch_klines(use_cache=True)
        kline_source = "cache"
    kline_last = max(df.index[-1] for df in frames.values())
    print(f"[行情] {kline_source}, 截止 {kline_last}, {len(frames)} 个指数")

    # 2) 宽度
    csv_df = None
    try:
        csv_df = market_breadth_source_df()
    except Exception:
        pass
    online_df = fetch_breadth_online()
    br_df = merge_breadth(csv_df, online_df)
    breadth_src = "online+csv" if (online_df is not None and csv_df is not None) else \
                  ("online" if online_df is not None else "csv")
    br = breadth_series(br_df)
    print(f"[宽度] 来源={breadth_src}, {len(br_df)} 日")

    # 3) 两套模型计算
    models = {}
    hist_ctx = {}
    for m in ["critic", "equal"]:
        L = compute_fgi(frames, m, br if len(br) else None)
        L = add_signals(L)
        L = add_event_positions(L)  # 事件化状态机持仓列 event_pos(1=持有 0=空仓)
        models[m] = L
    # 4) overview.json
    overview = {
        "generated_at": gen_at,
        "kline_last_date": kline_last,
        "kline_source": kline_source,
        "breadth_source": breadth_src,
        "breadth_last_date": br_df.index[-1] if len(br_df) else None,
        "factor_def": {
            "pos250": "强度:52周区间位置", "bollz": "波动带:布林带位置",
            "rsi6c": "动量:2×RSI6−100", "shz10a": "趋势:波动率标准化10日动量",
        },
        "models": {},
    }
    for m, L in models.items():
        lastN = L.groupby("code").tail(days)
        rows = []
        for code in INDICES:
            g = lastN[lastN.code == code].sort_values("date")
            lastrow = L[L.code == code].iloc[-1]
            rows.append({
                "code": code, "name": INDICES[code][1],
                "fgi": [round(float(v), 2) for v in g.FGI],
                "zone": zone(float(lastrow.FGI)),
                "signal": str(lastrow.signal), "signal_label": SIGNAL_LABEL[str(lastrow.signal)],
                "compare": round(float(lastrow["compare"]), 2),
                "deviation": round(float(lastrow.deviation), 2),
                "weights": {f: (round(float(lastrow[f"w_{f}"]), 4) if f"w_{f}" in lastrow and lastrow[f"w_{f}"] == lastrow[f"w_{f}"] else None) for f in FACTORS} if m == "critic" else None,
                "event_pos": int(lastrow.event_pos) if "event_pos" in lastrow else None,
            })
        overview["models"][m] = {"dates": list(lastN.date.unique()), "rows": rows}
    json.dump(overview, open(os.path.join(OUT, "overview.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[输出] overview.json")

    # 5) breadth.json
    bjson = {
        "source": breadth_src, "last_date": br_df.index[-1] if len(br_df) else None,
        "dates": list(br_df.index),
        "etf_greed": [int(v) for v in br_df.etf_greed], "etf_fear": [int(v) for v in br_df.etf_fear],
        "stock_greed": [int(v) for v in br_df.stock_greed], "stock_fear": [int(v) for v in br_df.stock_fear],
    }
    json.dump(bjson, open(os.path.join(OUT, "breadth.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[输出] breadth.json")

    # 6) history/{code}.json(全历史,两套模型FGI + 因子 + critic权重 + 信号)
    for code, df in frames.items():
        S = models["critic"][models["critic"].code == code].sort_values("date").set_index("date")
        Se = models["equal"][models["equal"].code == code].sort_values("date").set_index("date")
        idx = S.index
        ma20 = df.close.rolling(20).mean().reindex(idx)
        hist = {
            "code": code, "name": INDICES[code][1],
            "dates": list(idx),
            "open": r6(df.open.reindex(idx)), "high": r6(df.high.reindex(idx)),
            "low": r6(df.low.reindex(idx)), "close": r6(df.close.reindex(idx)),
            "ma20": [None if v != v else round(float(v), 3) for v in ma20],
            "fgi_critic": [round(float(v), 2) for v in S.FGI],
            "fgi_equal": [round(float(v), 2) for v in Se.reindex(idx).FGI],
            "signals_critic": list(S.signal.astype(str)),
            "event_pos": [int(v) for v in S.event_pos],
            "event_pos_equal": [int(v) for v in Se.reindex(idx).event_pos],
            "factors": {f: r6(S[f]) for f in FACTORS},
            "weights": {f: (r6(S[f"w_{f}"]) if f"w_{f}" in S.columns else [None]*len(idx)) for f in FACTORS},
        }
        json.dump(hist, open(os.path.join(OUT, "history", f"{code.replace('.','_')}.json"), "w",
                             encoding="utf-8"), ensure_ascii=False)
    print(f"[输出] history/*.json × {len(frames)}")
    print("完成:", OUT)

def r6(s: pd.Series) -> list:
    return [None if v != v else round(float(v), 4) for v in s]

def market_breadth_source_df() -> pd.DataFrame | None:
    p = os.path.join(ROOT, "data", "market_sentiment_series.csv")
    if not os.path.exists(p):
        return None
    s = pd.read_csv(p, encoding="utf-8-sig").set_index("date")
    s = s.rename(columns={"etf_greed_count": "etf_greed", "etf_fear_count": "etf_fear",
                          "stock_greed_count": "stock_greed", "stock_fear_count": "stock_fear"})
    return s[["etf_greed", "etf_fear", "stock_greed", "stock_fear"]]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=15)
    main(ap.parse_args().days)
