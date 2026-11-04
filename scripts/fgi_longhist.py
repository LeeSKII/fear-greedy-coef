# -*- coding: utf-8 -*-
"""长窗口 FGI 反身性检验(2016-01 ~ 今,腾讯接口分页拉取)

回答的问题: "别人恐慌时我贪婪" 的优势是否只是 2024-09 后制度期的假象?
13 指数 × ~2600 根日K,重建 CRITIC 滚动权重 FGI(无未来函数),
然后做: 事件级极恐/极贪分桶 + 年度分解 + 分位数单调性 + 关键危机窗口对照。

用法: python scripts/fgi_longhist.py
产物: kline/klines_long.json (缓存), output/fgi_long.csv, output/fgi_long_backtest.json
"""
from __future__ import annotations
import json, os, time, datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from fg_model import INDICES, compute_fgi  # noqa: E402

LONG_CACHE = os.path.join(ROOT, "kline", "klines_long.json")
OUT = os.path.join(ROOT, "output")
START = "2015-01-01"      # 多取一年做因子/权重 warmup
ANALYZE_FROM = "2016-01-01"
PAGE = 1600               # 接口单次上限


def _req(tc: str, start: str | None, end: str | None, count: int) -> list:
    import urllib.request
    s = start or ""
    e = end or ""
    # tc 来自硬编码 INDICES, 非用户输入
    # web.ifzq 高频访问易被腾讯 WAF 501 拦; 镜像域名优先, 原域名兜底
    urls = [f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get?param={tc},day,{s},{e},{count},qfq",
            f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={tc},day,{s},{e},{count},qfq"]
    body = None
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                body = r.read().decode()
            break
        except (OSError, ValueError) as e2:
            print(f"  [WARN] {tc} 请求失败({url.split('/')[2]}): {e2}")
    if body is None:
        return []
    try:
        j = json.loads(body)
    except json.JSONDecodeError as e2:
        print(f"  [WARN] {tc} 响应非法 JSON: {e2}")
        return []
    d = j.get("data", {}).get(tc, {}) if isinstance(j.get("data"), dict) else {}
    if not isinstance(d, dict):
        return []
    return d.get("day") or d.get("qfqday") or []


COLS = ["date", "open", "close", "high", "low", "volume"]

def _df_from_rows(rows: list) -> pd.DataFrame:
    rec = {col: [row[i] for row in rows] for i, col in enumerate(COLS)}
    df = pd.DataFrame(rec)
    for c in ["open", "close", "high", "low", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("date")


def fetch_long(use_cache: bool = True) -> dict[str, pd.DataFrame]:
    if use_cache and os.path.exists(LONG_CACHE):
        try:
            with open(LONG_CACHE, encoding="utf-8") as fh:
                cached = json.load(fh)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [WARN] 长窗口缓存读取失败({e}), 重新拉取")
            cached = None
        if cached and min(v[0][0] for v in cached.values()) <= "2015-03-01":
            return {c: _df_from_rows(v) for c, v in cached.items()}
    out = {}
    for code, (tc, name) in INDICES.items():
        rows: dict[str, list] = {}
        end = None
        guard = 0
        while guard < 6:
            guard += 1
            batch = _req(tc, None, end, PAGE)
            if not batch:
                break
            for row in batch:
                rows.setdefault(row[0], row)
            first = batch[0][0]
            if first <= START or len(batch) < 10:
                break
            # 下翻一页: end = first 的前一天
            d0 = datetime.date.fromisoformat(first)
            end = (d0 - datetime.timedelta(days=1)).isoformat()
            time.sleep(0.3)
        series = [rows[k] for k in sorted(rows) if k >= START]
        df = _df_from_rows(series)
        # 剔除今日未收盘 bar(盘中运行时最后一根是实时数据)
        today = datetime.date.today().isoformat()
        if len(df) and df.index[-1] == today and datetime.datetime.now().hour < 15:
            df = df.iloc[:-1]
        if not len(df):
            print(f"  [FAIL] {code} {name}: 无数据")
            continue
        out[code] = df
        print(f"  {name:<6} {len(df):>5} bars  {df.index[0]} ~ {df.index[-1]}")
    try:
        os.makedirs(os.path.dirname(LONG_CACHE), exist_ok=True)
    except OSError as e:
        print(f"  [WARN] 无法创建缓存目录: {e}")
    payload = {c: f.reset_index().values.tolist() for c, f in out.items()}
    try:
        with open(LONG_CACHE, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    except OSError as e:
        print(f"  [WARN] 缓存写入失败: {e}")
    return out


def build_fgi(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    long_df = compute_fgi(frames, model="critic")
    long_df["date"] = long_df["date"].astype(str)
    # 合并收盘价(analyze 需要 close 算前向收益); 两边 date 均为 ISO 字符串
    close_long = pd.concat({c: df[["close"]] for c, df in frames.items()}).reset_index()
    close_long.columns = ["code", "date", "close"]
    long_df = long_df.merge(close_long, on=["code", "date"], how="left")
    # 顺序说明: compute_fgi 按 code 拼接、每个 code 块内日期已升序,
    # merge/布尔过滤均保序 → 输出已是 (code 分组, 组内 date 升序), 无需再 sort
    # (sort_values 默认 quicksort 不稳定, 会打乱组内日期序, 曾导致前向收益错位)
    df2: pd.DataFrame = long_df.query("date >= @ANALYZE_FROM").copy()
    return df2


def events_extreme(f: np.ndarray, thr: float, mode: str = "low", gap: int = 10):
    """把 FGI 极值区间(间隔<=gap日合并为同一事件)返回 [(事件首日idx, 极值点idx), ...]
    mode="low":  f<thr 恐慌事件, 极值点=区间最低值
    mode="high": f>thr 贪婪事件, 极值点=区间最高值"""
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


def analyze(long_df: pd.DataFrame):
    res = {}
    for code, g in long_df.groupby("code"):
        g = g.reset_index(drop=True)
        if not g["date"].is_monotonic_increasing:
            raise ValueError(f"{code} 日期未升序, 前向收益会错位")
        f = g["FGI"].values.astype(float)
        c = g["close"].values.astype(float)
        dt = g["date"].values
        n = len(g)
        name = INDICES[str(code)][1]

        def fwd_ret(i, hz, _c=c, _n=n):
            return (_c[i+hz]/_c[i]-1)*100 if i+hz < _n else np.nan

        # ---- 事件级: 极恐(<-60) 以事件最低点入场; 极贪(>60) 以事件最高点入场 ----
        fear_rows, greed_rows = [], []
        for _, low in events_extreme(f, -60, "low"):
            r = {"enter_date": dt[low], "fgi_extreme": round(float(f[low]),1)}
            for hz in [1,5,10,20]:
                v = fwd_ret(low, hz)
                r[f"+{hz}d"] = round(float(v),2) if v==v else None
            fear_rows.append(r)
        for _, peak in events_extreme(f, 60, "high"):
            r = {"enter_date": dt[peak], "fgi_extreme": round(float(f[peak]),1)}
            for hz in [1,5,10,20]:
                v = fwd_ret(peak, hz)
                r[f"+{hz}d"] = round(float(v),2) if v==v else None
            greed_rows.append(r)

        # ---- 日级分桶(所有交易日, FGI_t -> +20d) ----
        buckets = {}
        for bname, lo, hi in [("fear<-60", -10**9, -60), ("fear-60--20", -60, -20),
                              ("neutral", -20, 20), ("greed20-60", 20, 60),
                              ("greed>60", 60, 10**9)]:
            ms = [(lo <= f[i] < hi) or (hi == 10**9 and f[i] >= hi) for i in range(n-20)]
            ms = np.array(ms)
            idx = np.arange(n-20)[ms]
            if len(idx) >= 10:
                r = (c[idx+20]/c[idx]-1)*100
                buckets[bname] = {"n": int(len(idx)), "mean20": round(float(r.mean()),2),
                                  "win20": round(float((r>0).mean())*100,0)}
            else:
                buckets[bname] = {"n": int(len(idx))}

        # ---- 年度分解: 每年 FGI<-60 日的 +20d ----
        yearly = {}
        for y in sorted({t[:4] for t in dt}):
            mi = np.array([dt[i][:4] == y for i in range(n-20)])
            idx = np.where(mi & (f[: n-20] < -60))[0]
            if len(idx) >= 3:
                r = (c[idx+20]/c[idx]-1)*100
                yearly[y] = {"n": int(len(idx)), "mean20": round(float(r.mean()),2)}
            else:
                yearly[y] = {"n": int(len(idx))}

        res[name] = {"fear_events": fear_rows, "greed_events": greed_rows,
                     "day_buckets": buckets, "yearly_fear20": yearly}
    return res


def main():
    t0 = time.time()
    print(f"=== 拉取长窗口K线 ({START} ~) ===")
    frames = fetch_long()
    print(f"\n=== 计算 CRITIC FGI ({time.time()-t0:.0f}s) ===")
    long_df = build_fgi(frames)
    try:
        os.makedirs(OUT, exist_ok=True)
    except OSError as e:
        print(f"  [WARN] 无法创建输出目录: {e}")
        return
    try:
        long_df.to_csv(os.path.join(OUT, "fgi_long.csv"), index=False, encoding="utf-8-sig")
    except OSError as e:
        print(f"  [WARN] CSV 写入失败: {e}")
    print(f"fgi_long.csv: {len(long_df)} rows  {long_df['code'].nunique()} indices")
    print(f"日期范围: {long_df['date'].min()} ~ {long_df['date'].max()}")

    print(f"\n=== 反身性检验 ({time.time()-t0:.0f}s) ===")
    res = analyze(long_df)

    # ---- 汇总打印 ----
    for tag, key in [("极度恐慌事件(FGI<-60, 以事件最低点入场)", "fear_events"),
                     ("极度贪婪事件(FGI>60, 以事件最高点入场)", "greed_events")]:
        allrows = [r for v in res.values() for r in v[key]]
        print(f"\n【{tag}】 合计 {len(allrows)} 个事件(13指数)")
        for hz in [1,5,10,20]:
            ks = [r[f"+{hz}d"] for r in allrows if r.get(f"+{hz}d") is not None]
            if ks:
                a = np.array(ks)
                print(f"  +{hz:>2}d: mean={a.mean():+.2f}%  win={(a>0).mean()*100:.0f}%  median={np.median(a):+.2f}%  (n={len(a)})")

    print("\n【日级分桶合并: FGI_t -> +20d (全样本 2016-01~)】")
    agg = {}
    for v in res.values():
        for b, row in v["day_buckets"].items():
            if "mean20" in row:
                a = agg.setdefault(b, [0.0, 0])
                a[0] += row["mean20"]*row["n"]
                a[1] += row["n"]
    for b in ["fear<-60","fear-60--20","neutral","greed20-60","greed>60"]:
        if b in agg:
            print(f"  {b:<12} +20d mean={agg[b][0]/agg[b][1]:+.2f}%  (n={agg[b][1]})")

    print("\n【年度分解: 每年 FGI<-60 日的 +20d 平均】")
    years = sorted({y for v in res.values() for y in v["yearly_fear20"]})
    print("  年份  n合计  各指数明细(n>=3)")
    for y in years:
        tot_n = sum(v["yearly_fear20"].get(y, {}).get("n", 0) for v in res.values())
        detail = []
        for name, v in res.items():
            r = v["yearly_fear20"].get(y, {})
            if r.get("n", 0) >= 3:
                detail.append(f"{name}:{r.get('mean20','?')}%(n{r['n']})")
        print(f"  {y}  n={tot_n:<4} " + "  ".join(detail))

    # 存 JSON 供后续细看
    try:
        with open(os.path.join(OUT, "fgi_long_backtest.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except OSError as e:
        print(f"  [WARN] JSON 写入失败: {e}")
    print(f"\n完成, 耗时 {time.time()-t0:.0f}s -> output/fgi_long_backtest.json")


if __name__ == "__main__":
    main()
