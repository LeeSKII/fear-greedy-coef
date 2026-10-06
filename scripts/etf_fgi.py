# -*- coding: utf-8 -*-
"""
ETF 标的贪恐指数统计
====================
读取同级 etf-coef 项目的交易标的与其日线母本(腾讯qfq日线,由 etf-coef 的
analysis/update_kline.py 维护),套用本项目的恐贪模型——同一套四因子
(pos250/bollz/rsi6c/shz10a) + 13指数面板 CRITIC 滚动权重 + H/S/C/B 信号状态机——
统计每只 ETF 的贪恐数值,并按主题标签(红利/半导体/医药/...)聚合。
与13指数同基准的重复ETF(510300/510050/510880等9只)在源头剔除(记入排除清单,
其日线帧保留仅供 --check 对照),产物为去重后的 88 只。

「同一公式,新标的」:权重仍取 13 指数面板的 CRITIC 滚动权重(与主模型完全一致),
保证 ETF 贪恐值与指数贪贪值可直接对比(如 510300 ↔ 沪深300指数);等权版本同时输出。
ETF 日线早于指数权重面板起点的部分回退等权(仅影响信号状态机预热,不影响近期数值)。
US10Y 为收益率序列、上市不足150日的ETF 因子窗口不足,均排除并在结果中注明。

用法(仓库根目录运行):
    python scripts/etf_fgi.py             # 控制台标签统计 + webapp/public/data/etf_fgi.json
    python scripts/etf_fgi.py --check     # 附带 与13指数对照的合理性校验(同标的ETF vs 指数)

数据依赖(只读,不修改 etf-coef 任何文件):
    ../etf-coef/data/kline/daily_full.json            日线母本 [date,o,c,h,l,v]
    ../etf-coef/webapp/public/data/etfs.json          标的名称
"""
from __future__ import annotations
import argparse, json, os, datetime
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/
ROOT = os.path.dirname(HERE)                               # 仓库根目录
from fg_model import (fetch_klines, factor_scores, critic_weights_panel,   # noqa: E402
                      trend_signal, zone, SIGNAL_LABEL, FACTORS, INDICES)

ETF_COEF = os.path.normpath(os.path.join(os.path.dirname(ROOT), "etf-coef"))
DAILY = os.path.join(ETF_COEF, "data", "kline", "daily_full.json")
NAMES = os.path.join(ETF_COEF, "webapp", "public", "data", "etfs.json")
OUT_JSON = os.path.join(ROOT, "webapp", "public", "data", "etf_fgi.json")

MIN_BARS = 150          # pos250 因子 min_periods=120,再留余量
HIST_DAYS = 21          # JSON 内保留的近端日数(热力/走势)

# ---------------- 主题标签(显式映射,新标的走 KEYWORDS 兜底) ----------------
TAG_MAP = {
    # 宽基
    "510050": "宽基", "510210": "宽基", "510300": "宽基", "510500": "宽基", "512100": "宽基",
    "563300": "宽基", "159915": "宽基", "159949": "宽基", "159814": "宽基", "588000": "宽基",
    "588220": "宽基", "588230": "宽基", "159781": "宽基", "159593": "宽基", "563360": "宽基",
    # 风格(价值/成长/现金流/ESG)
    "512040": "风格", "159967": "风格", "159201": "风格", "159259": "风格", "560810": "风格",
    # 红利(含港股红利)
    "510880": "红利", "515180": "红利", "515450": "红利", "515100": "红利", "159758": "红利",
    "561580": "红利", "510720": "红利", "563700": "红利", "159207": "红利", "513630": "红利",
    "513910": "红利", "159569": "红利", "562060": "红利",
    # 金融
    "512880": "金融", "512000": "金融", "512070": "金融", "512800": "金融", "159851": "金融",
    # 半导体
    "512480": "半导体", "159995": "半导体", "588200": "半导体", "159516": "半导体", "588710": "半导体",
    # TMT
    "515980": "人工智能", "159819": "人工智能", "159363": "人工智能",
    "512720": "计算机", "159852": "计算机", "516510": "计算机", "515400": "计算机",
    "515320": "电子", "515580": "科技", "513180": "科技", "515880": "通信", "562500": "机器人",
    "512980": "传媒", "159869": "传媒",
    # 医药
    "512010": "医药", "159992": "医药", "513060": "医药", "513120": "医药", "513290": "医药",
    # 消费/农业
    "159928": "消费", "512690": "消费", "159766": "消费", "513070": "消费", "513970": "消费",
    "159825": "农业", "159865": "农业", "159698": "农业",
    # 军工
    "512660": "军工", "159227": "军工", "560710": "军工", "159206": "军工",
    # 资源/材料
    "518880": "黄金", "517520": "黄金", "510170": "大宗商品",
    "512400": "有色", "516150": "有色", "515220": "煤炭", "515210": "钢铁", "159870": "化工",
    "159745": "建材", "562850": "能源",
    # 制造/新能源
    "562910": "高端制造", "159663": "高端制造", "560280": "高端制造",
    "515790": "新能源", "159796": "新能源", "159076": "新能源",
    "159625": "电力", "159326": "电力", "515250": "智能汽车", "515110": "一带一路",
    # 港股/海外宽基
    "159920": "港股宽基", "159941": "海外宽基", "159687": "海外宽基", "513050": "中概互联",
}

# 关键词兜底(顺序即优先级;主题优先于市场,市场宽基垫底)
KEYWORDS = [
    ("红利", "红利"), ("高股息", "红利"),
    ("证券保险", "金融"), ("金融科技", "金融"), ("证券", "金融"), ("券商", "金融"), ("银行", "金融"),
    ("半导体", "半导体"), ("芯片", "半导体"),
    ("人工智能", "人工智能"), ("机器人", "机器人"), ("智能汽车", "智能汽车"),
    ("软件", "计算机"), ("云计算", "计算机"), ("大数据", "计算机"), ("计算机", "计算机"),
    ("创新药", "医药"), ("生物科技", "医药"), ("医疗", "医药"), ("医药", "医药"),
    ("黄金", "黄金"), ("军工", "军工"), ("航空航天", "军工"), ("卫星", "军工"), ("船舶", "军工"),
    ("煤炭", "煤炭"), ("钢铁", "钢铁"), ("有色", "有色"), ("稀土", "有色"), ("化工", "化工"),
    ("建材", "建材"), ("能源", "能源"),
    ("新能源", "新能源"), ("光伏", "新能源"), ("电池", "新能源"),
    ("电网", "电力"), ("电力", "电力"), ("工程机械", "高端制造"), ("机床", "高端制造"),
    ("高端制造", "高端制造"),
    ("农业", "农业"), ("养殖", "农业"), ("粮食", "农业"),
    ("消费", "消费"), ("酒", "消费"), ("旅游", "消费"),
    ("传媒", "传媒"), ("游戏", "传媒"), ("通信", "通信"), ("电子", "电子"),
    ("ESG", "风格"), ("价值", "风格"), ("成长", "风格"), ("自由现金流", "风格"),
    ("一带一路", "一带一路"), ("大宗商品", "大宗商品"),
    ("恒生科技", "科技"), ("中概互联", "中概互联"), ("纳指", "海外宽基"), ("亚太", "海外宽基"),
    ("恒生", "港股宽基"), ("科技", "科技"),
    ("上证50", "宽基"), ("上证指数", "宽基"), ("沪深300", "宽基"), ("中证500", "宽基"),
    ("中证1000", "宽基"), ("中证2000", "宽基"), ("创业板", "宽基"), ("科创创业", "宽基"),
    ("科创", "宽基"), ("A500", "宽基"), ("A50", "宽基"),
]

def tag_of(code: str, name: str) -> str:
    if code in TAG_MAP:
        return TAG_MAP[code]
    for kw, tag in KEYWORDS:
        if kw in name:
            return tag
    return "其他"

# 与13指数同基准的ETF:直接剔除(webapp合并矩阵以指数行展示同基准贪贪值)
INDEX_DUP = {
    "510050": ("000016.SH", "上证50"),   "510300": ("000300.SH", "沪深300"),
    "510500": ("000905.SH", "中证500"),  "512100": ("000852.SH", "中证1000"),
    "588000": ("000688.SH", "科创50"),   "159915": ("399006.SZ", "创业板指"),
    "159949": ("399673.SZ", "创业板50"), "510210": ("000001.SH", "上证指数"),
    "510880": ("000015.SH", "红利指数"),
}

# ---------------- 数据加载 ----------------
def load_etf_universe() -> tuple[dict[str, pd.DataFrame], dict[str, str], list[dict], dict[str, pd.DataFrame]]:
    """返回 (K线帧, 名称表, 排除清单, 同基准重复帧仅供--check对照)"""
    bars = json.load(open(DAILY, encoding="utf-8"))
    names = {e["code"]: e["name"] for e in json.load(open(NAMES, encoding="utf-8"))}
    frames, excluded, dup_frames = {}, [], {}
    for code, rows in bars.items():
        if code == "US10Y":
            excluded.append({"code": code, "name": names.get(code, "美国10年期国债收益率"),
                             "reason": "收益率序列,非价格,恐贪因子不适用"})
            continue
        if len(rows) < MIN_BARS:
            excluded.append({"code": code, "name": names.get(code, code),
                             "reason": f"历史不足({len(rows)}日<{MIN_BARS}日,pos250因子窗口不够)"})
            continue
        df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
        for c in ["open", "close", "high", "low", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = (df.dropna(subset=["close"])
                .drop_duplicates(subset="date", keep="last")
                .sort_values("date").set_index("date"))
        if code in INDEX_DUP:
            excluded.append({"code": code, "name": names.get(code, code),
                             "reason": f"与13指数同基准({INDEX_DUP[code][1]}),指数侧已展示"})
            dup_frames[code] = df          # 不入产物,仅 --check 对照用
            continue
        frames[code] = df
    return frames, names, excluded, dup_frames

# ---------------- 计算 ----------------
def compute_etf_fgi(frames: dict[str, pd.DataFrame], Wmat: pd.DataFrame) -> pd.DataFrame:
    """每只ETF: 双模型FGI + compare/deviation + 信号状态机,返回长表"""
    rows = []
    for code, df in frames.items():
        S = factor_scores(df)
        X = S[FACTORS].fillna(0.0)
        Wd = Wmat.reindex(S.index).ffill().fillna(0.25)   # 早于指数权重面板:回退等权
        fc = pd.Series(np.clip((X.values * Wd[FACTORS].values).sum(axis=1), -100, 100), index=S.index)
        fe = pd.Series(np.clip(X[FACTORS].mean(axis=1).values, -100, 100), index=S.index)
        out = pd.DataFrame({"FGI": fc, "FGI_eq": fe})
        out["compare"] = out.FGI.diff()
        out["deviation"] = out.FGI - out.FGI.rolling(5, min_periods=1).mean()
        sig, prev = [], "H"
        for _, r in out.iterrows():
            prev = trend_signal(r, prev)
            sig.append(prev)
        out["signal"] = sig
        out = out.join(S)                                # 因子明细(详情页用)
        for f in FACTORS:
            out[f"w_{f}"] = Wd[f].values
        out["code"] = code
        out["date"] = out.index
        rows.append(out.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)

# ---------------- 校验:同标的 ETF vs 指数(用剔除的重复帧即时计算) ----------------
PAIRS = [("510300", "000300.SH"), ("510050", "000016.SH"), ("510500", "000905.SH"),
         ("512100", "000852.SH"), ("588000", "000688.SH"), ("159915", "399006.SZ"),
         ("159949", "399673.SZ"), ("510210", "000001.SH"), ("510880", "000015.SH")]

def _last_fgi(S: pd.DataFrame, Wmat: pd.DataFrame) -> float:
    Wd = Wmat.reindex(S.index).ffill().fillna(0.25)
    return float(np.clip((S[FACTORS].fillna(0).values * Wd[FACTORS].values).sum(axis=1)[-1], -100, 100))

def cross_check(dup_frames: dict, idx_frames: dict, Wmat: pd.DataFrame):
    print("\n=== 合理性校验: 同标的 ETF vs 指数(CRITIC模型最新值) ===")
    iscores = {c: factor_scores(df) for c, df in idx_frames.items()}
    print(f"{'ETF':<8}{'指数':<12}{'ETF FGI':>9}{'指数FGI':>9}{'差':>7}")
    for etf, idx in PAIRS:
        if etf not in dup_frames:
            continue
        efgi = _last_fgi(factor_scores(dup_frames[etf]), Wmat)
        ifgi = _last_fgi(iscores[idx], Wmat)
        print(f"{etf:<8}{INDICES[idx][1]:<12}{efgi:>9.1f}{ifgi:>9.1f}{efgi-ifgi:>7.1f}")

# ---------------- 输出 ----------------
def build_json(L: pd.DataFrame, names: dict, excluded: list, kline_last: str,
               weights_last: dict) -> dict:
    gen = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    last = L.groupby("code").tail(1).set_index("code")
    etfs = []
    for code in sorted(L.code.unique()):
        g = L[L.code == code].sort_values("date")
        r = last.loc[code]
        h = g.tail(HIST_DAYS)
        name = names.get(code, code)
        etfs.append({
            "code": code, "name": name, "tag": tag_of(code, name),
            "fgi": round(float(r.FGI), 2), "fgi_equal": round(float(r.FGI_eq), 2),
            "compare": round(float(r["compare"]), 2) if r["compare"] == r["compare"] else None,
            "deviation": round(float(r.deviation), 2),
            "zone": zone(float(r.FGI)), "signal": str(r.signal),
            "signal_label": SIGNAL_LABEL[str(r.signal)], "last_date": str(r.date),
            "dates": list(h.date), "fgi_hist": [round(float(v), 2) for v in h.FGI],
            "fgi_equal_hist": [round(float(v), 2) for v in h.FGI_eq],
            "signals": list(h.signal.astype(str)),
        })
    etfs.sort(key=lambda e: e["fgi"])          # 最恐慌在前
    tagdf = pd.DataFrame([{**{k: e[k] for k in ("tag", "fgi", "zone")}} for e in etfs])
    tags = []
    for tag, g in tagdf.groupby("tag"):
        tags.append({"tag": tag, "count": len(g), "avg_fgi": round(g.fgi.mean(), 1),
                     "min_fgi": round(g.fgi.min(), 1), "max_fgi": round(g.fgi.max(), 1),
                     "extreme_fear": int((g.fgi <= -60).sum()),
                     "extreme_greed": int((g.fgi >= 60).sum())})
    tags.sort(key=lambda t: t["avg_fgi"])
    zc = tagdf.zone.value_counts().to_dict()
    return {
        "generated_at": gen, "kline_last_date": kline_last,
        "source": "etf-coef/data/kline/daily_full.json(腾讯qfq日线,由etf-coef项目维护)",
        "weights_last": weights_last,
        "stats": {"etf_count": len(etfs),
                  "avg_fgi": round(tagdf.fgi.mean(), 1), "zones": zc, "excluded": excluded},
        "tags": tags, "etfs": etfs,
    }

def _r6(s: pd.Series) -> list:
    return [None if v != v else round(float(v), 4) for v in s]

def main(check: bool = False):
    frames, names, excluded, dup_frames = load_etf_universe()
    print(f"[标的] {len(frames)} 只ETF纳入;剔除 {len(excluded)} 项: "
          + "; ".join(f"{e['code']}({e['reason']})" for e in excluded))
    idx_frames = fetch_klines(use_cache=True)
    Wmat = critic_weights_panel({c: factor_scores(df) for c, df in idx_frames.items()})
    kline_last = max(df.index[-1] for df in frames.values())
    weights_last = {f: round(float(Wmat[f].iloc[-1]), 4) for f in FACTORS}
    print(f"[权重] 13指数CRITIC最新权重: " + ", ".join(f"{f}={weights_last[f]}" for f in FACTORS))

    L = compute_etf_fgi(frames, Wmat)
    if check:
        cross_check(dup_frames, idx_frames, Wmat)

    j = build_json(L, names, excluded, kline_last, weights_last)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(j, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[输出] {OUT_JSON}")

    # 详情历史(与指数 history JSON 同schema,近750根≈3年,控制体积)
    hist_dir = os.path.join(ROOT, "webapp", "public", "data", "etf_history")
    os.makedirs(hist_dir, exist_ok=True)
    for code in sorted(L.code.unique()):
        g = L[L.code == code].sort_values("date").set_index("date").tail(750)
        df = frames[code]
        ma20 = df.close.rolling(20).mean().reindex(g.index)
        hist = {
            "code": code, "name": names.get(code, code), "tag": tag_of(code, names.get(code, code)),
            "dates": list(g.index),
            "open": _r6(df.open.reindex(g.index)), "high": _r6(df.high.reindex(g.index)),
            "low": _r6(df.low.reindex(g.index)), "close": _r6(df.close.reindex(g.index)),
            "ma20": [None if v != v else round(float(v), 3) for v in ma20],
            "fgi_critic": [round(float(v), 2) for v in g.FGI],
            "fgi_equal": [round(float(v), 2) for v in g.FGI_eq],
            "signals_critic": list(g.signal.astype(str)),
            "factors": {f: _r6(g[f]) for f in FACTORS},
            "weights": {f: _r6(g[f"w_{f}"]) for f in FACTORS},
        }
        json.dump(hist, open(os.path.join(hist_dir, f"{code}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
    print(f"[输出] etf_history/*.json × {len(L.code.unique())}")

    # 控制台:标签聚合
    print(f"\n=== 主题标签统计(截止 {kline_last},CRITIC模型,共{j['stats']['etf_count']}只) ===")
    tdf = pd.DataFrame(j["tags"])
    print(tdf.to_string(index=False))
    st = j["stats"]
    print(f"\n全景: 平均FGI={st['avg_fgi']}  分区={st['zones']}")
    print(f"\n=== 最恐慌 TOP10 ===")
    for e in j["etfs"][:10]:
        print(f"  {e['code']} {e['name']:<14} [{e['tag']}] FGI={e['fgi']:>7.1f} "
              f"{e['zone']} {e['signal']}")
    print("=== 最贪婪 TOP5 ===")
    for e in j["etfs"][-5:][::-1]:
        print(f"  {e['code']} {e['name']:<14} [{e['tag']}] FGI={e['fgi']:>7.1f} "
              f"{e['zone']} {e['signal']}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="附带 ETF vs 指数 对照校验")
    main(ap.parse_args().check)
