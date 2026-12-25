# -*- coding: utf-8 -*-
"""
站点官方面板采集(调优方案阶段1:数据积累层)
=====================================
数据源: www.zhaocaiseng.cn 公开首页接口 GET /api/data/home(无需登录),
其中 tableData 含 12 指数最近 5 个交易日的官方恐贪值
(fear_greed_index / compare / deviation / trend_signal)。

产物:
    data/official_panel.csv        长表 date,code,name,fgi,compare,deviation,signal,source
                                   source=api(接口直取) | derived(compare 反推缺失日)
    data/official_raw/home_*.json  每次抓取的原始响应存档(按抓取时刻命名,可追溯)

说明:
    - 接口只回看 5 个交易日,必须**每日累积**;缺勤日用 compare 字段反推补录。
    - compare 定义已验证:fear_greed_index(t) - fear_greed_index(t-1);
      反推时以本次窗口内已知值为锚,标记 source=derived,api 直取值优先覆盖。
    - 站点指数名 -> 仓库代码映射见 NAME2CODE;接口出现新名称时告警并跳过。
    - 低频抓取(每日 1 次),仅取公开首页数据,不做任何登录/鉴权访问。

用法(仓库根目录运行):
    python3 scripts/analyze/collect_site.py           # 抓取并增量合并
    python3 scripts/analyze/collect_site.py --status  # 只看面板现状,不抓取
"""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/analyze/
# 仓库根目录; 独立部署(服务器采集端)可用环境变量 FGI_ROOT 覆盖
ROOT = os.environ.get("FGI_ROOT") or os.path.dirname(os.path.dirname(HERE))
DATA_DIR = os.path.join(ROOT, "data")
PANEL_CSV = os.path.join(DATA_DIR, "official_panel.csv")
RAW_DIR = os.path.join(DATA_DIR, "official_raw")
HOME_API = "http://119.91.208.106:5000/api/data/home"
HDRS = {"User-Agent": "Mozilla/5.0 (research; low-frequency daily collect)",
        "Accept": "application/json"}

# 站点指数名 -> 仓库代码(与 fg_model.INDICES 对齐;站点无国债指数)
NAME2CODE = {
    "上证50": "000016.SH", "创业板50": "399673.SZ", "创业50": "399673.SZ",
    "科创50": "000688.SH", "上证指数": "000001.SH", "创业板指": "399006.SZ",
    "科创综指": "000680.SH", "沪深300": "000300.SH", "中证500": "000905.SH",
    "中证1000": "000852.SH", "国证2000": "399303.SZ", "中证全指": "000985.SH",
    "红利指数": "000015.SH",
    # "全A等权" 与仓库 13 指数无严格对应,不并档,出现时告警跳过
}

CSV_COLS = ["date", "code", "name", "fgi", "compare", "deviation", "signal", "source"]


def fetch_home(timeout: int = 20) -> dict:
    req = urllib.request.Request(HOME_API, headers=HDRS)
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def parse_table(home: dict) -> list[dict]:
    """接口 tableData -> 长表行(date 归一为 YYYY-MM-DD)"""
    rows, unknown = [], set()
    for name, per_date in (home.get("tableData") or {}).items():
        code = NAME2CODE.get(name)
        if code is None:
            unknown.add(name)
            continue
        for d, v in per_date.items():
            rows.append({
                "date": d.replace("/", "-"), "code": code, "name": name,
                "fgi": v.get("fear_greed_index"), "compare": v.get("compare"),
                "deviation": v.get("deviation"), "signal": v.get("trend_signal"),
                "source": "api",
            })
    if unknown:
        print(f"[warn] 站点出现未映射指数名,已跳过: {sorted(unknown)}")
    return rows


def derive_missing(rows: list[dict], panel) -> list[dict]:
    """本次抓取的相邻两日之间,若前一日在面板中缺失且 compare 已知,
    由 fgi(t) - compare(t) 反推补录。返回面板中尚不存在的新行。"""
    if panel is None or panel.empty:
        return []
    have = set(zip(panel["date"], panel["code"]))
    by_code: dict[str, list[dict]] = {}
    for r in rows:
        by_code.setdefault(r["code"], []).append(r)
    out = []
    for code, rs in by_code.items():
        rs.sort(key=lambda r: r["date"])
        for i in range(1, len(rs)):
            prev_d, cur = rs[i - 1]["date"], rs[i]
            cmp_ = cur.get("compare")
            if cmp_ in (None, "") or (prev_d, code) in have:
                continue
            try:
                v_prev = float(cur["fgi"]) - float(cmp_)
            except (TypeError, ValueError):
                continue
            out.append({"date": prev_d, "code": code, "name": cur["name"],
                        "fgi": round(v_prev, 4), "compare": rs[i - 1].get("compare"),
                        "deviation": None, "signal": None, "source": "derived"})
    return [r for r in out if (r["date"], r["code"]) not in have]


def load_panel():
    import pandas as pd
    if os.path.exists(PANEL_CSV):
        return pd.read_csv(PANEL_CSV, encoding="utf-8-sig", dtype={"date": str})
    return pd.DataFrame(columns=CSV_COLS)


def merge_and_save(panel, new_rows: list[dict]) -> tuple[int, int]:
    import pandas as pd
    if not new_rows:
        return len(panel), 0
    add = pd.DataFrame(new_rows)[CSV_COLS]
    if panel.empty:
        merged = add
    else:
        key = ["date", "code"]
        # api 行优先覆盖 derived 行(直取优先)
        both = pd.concat([panel, add], ignore_index=True)
        both["_pri"] = (both["source"] == "api").astype(int)
        merged = (both.sort_values(["date", "code", "_pri"])
                      .drop_duplicates(key, keep="last").drop(columns="_pri")
                      .sort_values(["date", "code"]).reset_index(drop=True))
    os.makedirs(DATA_DIR, exist_ok=True)
    merged.to_csv(PANEL_CSV, index=False, encoding="utf-8-sig")
    return len(merged), len(add)


def status():
    panel = load_panel()
    if panel.empty:
        print("面板为空,尚未采集。")
        return
    print(f"官方面板: {len(panel)} 行 | {panel['date'].nunique()} 个交易日 "
          f"({panel['date'].min()} ~ {panel['date'].max()}) | "
          f"来源: {panel['source'].value_counts().to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="只查看面板现状")
    args = ap.parse_args()
    if args.status:
        status()
        return

    panel_before = load_panel()
    home = fetch_home()
    os.makedirs(RAW_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(RAW_DIR, f"home_{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump(home, f, ensure_ascii=False)

    rows = parse_table(home)
    if not rows:
        print("[error] 接口未返回 tableData,放弃本次合并。")
        sys.exit(1)
    derived = derive_missing(rows, panel_before)
    n_total, n_added = merge_and_save(panel_before, rows + derived)
    dates = sorted({r["date"] for r in rows})
    print(f"抓取 {len(dates)} 个交易日 {dates[0]}~{dates[-1]} | "
          f"api 行 {len(rows)} + derived 行 {len(derived)} | "
          f"面板累计 {n_total} 行(本次新增 {n_added})")
    status()


if __name__ == "__main__":
    main()