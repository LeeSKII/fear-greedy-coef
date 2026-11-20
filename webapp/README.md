# 恐贪指数 WebApp

纯静态数据看板:**Vite + Vue 3 + TypeScript + ECharts**。数据由 Python 管道抽取计算,前端零后端依赖。

## 快速开始

```bash
# 1. 生成/更新数据(行情+宽度 -> JSON;在仓库根目录运行)
python scripts/pipeline.py

# 2. 开发模式
cd webapp && npm install && npm run dev     # http://localhost:5173

# 3. 生产构建 + 本地预览
npm run build                                # 产物 dist/
npm run preview                              # http://localhost:4173
```

`dist/` 是纯静态目录,可部署到 GitHub Pages / nginx / 任意静态服务器;更新数据只需重跑 pipeline 替换 `public/data/*.json`,无需重新构建。

## 页面功能

| 区块 | 内容 |
|---|---|
| 快照条 | 最新交易日、13指数平均恐贪、极端分区家数、ETF/个股宽度净值、B信号数、数据源状态 |
| 贪恐矩阵 | 13指数 + ETF 标的合并一张表(标的数随上游 etf-coef 池变动,当前约百行):近13日 FGI 热力(红=贪婪 绿=恐惧)、环比/分区/信号徽章、最恐慌在前排序;标签chips筛选(指数/32个主题标签,点击后详情自动切到该组第一个标的,行内标签单元格同样可点);**点击任意行**查看 K线+贪恐曲线+因子权重 详情(ETF详情历史 `etf_history/*.json`,与 etf_fgi.json 标的数一致,近750根)。与13指数同基准的重复ETF(510300/510050等9只)已在数据源头剔除 |
| 指数详情 | K线+MA20 蜡烛图 / FGI 曲线(±60/±20 阈值线)/ 当期因子值与 CRITIC 权重 |
| 市场宽度 | 全市场 ETF / 个股 贪恐家数堆叠面积图(2026以来) |
| 模型切换 | CRITIC 客观权重(默认)/ 等权 |
| 指标说明 | 页头「指标说明」按钮展开:纯实战指南——B/S/H/C 买卖触发条件、五分区仓位参考框架、宽度净值做仓位总闸、操作纪律 |

### 移动端适配

- 视口 <768px:快照卡 2 列栅格、详情因子侧栏堆叠至图表下方、图表高度收紧;
- 视口 <480px:贪恐矩阵仅显示最近 6 个交易日热力(<768px 10列、<1100px 11列),名称列粘性,其余列保留在表内横向滚动区;
- 横竖屏旋转:`useViewport.ts` 同时监听 resize / orientationchange / visualViewport 并延迟一帧读取新宽度(旋转瞬间 innerWidth 常为旧值),矩阵列数与 ECharts 尺寸在转屏后自动重算;横屏矮屏(<520px 高)图表收紧至 300px;
- 桌面端(≥768px)布局不变;图表随窗口缩放自动 resize。

## 数据管道

`scripts/pipeline.py` 复用同目录 `scripts/fg_model.py` 的全部计算逻辑:

- **行情**:腾讯公开接口(13指数日K,500根),失败回退 `kline/klines.json` 缓存;
- **宽度**:招财小站公开接口 `/api/data/home`(ETF/个股贪恐家数),与本地 `data/market_sentiment_series.csv` 合并;
- **计算**:CRITIC 客观权重版(最佳公式)+ 等权版,含 compare/deviation/分区/H-S-C-B 信号;
- **产物**:`public/data/overview.json`(矩阵+信号)、`breadth.json`(宽度序列)、`history/{code}.json`×13(指数全历史);`etf_fgi.py` 另产出 `etf_fgi.json` + `etf_history/{code}.json`(与 etf_fgi.json 标的数一致,ETF近750根历史,同schema;已退池标的的旧文件会被自动清理)。

### ETF 标的统计(`etf_fgi.py`,读取同级 etf-coef 项目)

```bash
python scripts/etf_fgi.py            # ETF贪恐统计(标的数随 etf-coef 池变动) -> webapp/public/data/etf_fgi.json
python etf_fgi.py --check    # 附带 同标的ETF vs 13指数 对照校验
```

- **数据源(只读)**:`../etf-coef/data/kline/daily_full.json`(腾讯 qfq 日线,由 etf-coef 的 `pipeline/core/update_kline.py` 维护)+ 名称表;US10Y(收益率)与上市不足150日的 ETF 自动排除并注明;
- **同一公式,新标的**:四因子不变,CRITIC 权重仍取 13 指数面板滚动权重,ETF 与指数 FGI 可直接对比;等权版同步输出,近 21 日历史写入 JSON(前端按视口裁剪显示);
- **主题标签**:显式映射(红利/半导体/医药/军工/…32标签,见 `TAG_MAP`),新标的走关键词兜底;
- **同基准去重**:与13指数同基准的 9 只ETF(510300/510050/510880等)在源头剔除(记入排除清单),webapp 合并矩阵以指数行展示;`--check` 仍用其日线帧做 ETF vs 指数对照校验;
- **更新顺序**:先在 etf-coef 跑 `python pipeline/core/update_kline.py daily`(需 cd 到 etf-coef 根目录),再跑本脚本(ETF 部分独立于 `pipeline.py`,缺失时主视图不受影响)。

### 定时更新(Windows 计划任务,每交易日 16:30)

```bat
schtasks /create /tn "FGI-Pipeline" /tr "python C:\self\projects\fear-greedy-coef\scripts\pipeline.py" /sc weekly /d MON,TUE,WED,THU,FRI /st 16:30
```

删除:`schtasks /delete /tn "FGI-Pipeline" /f`(ETF 统计如需同跑,把命令换成 `cmd /c "python …pipeline.py && python …etf_fgi.py"`)

## 目录结构

```
webapp/                  # 纯前端(数据管道在仓库 scripts/ 目录)
├── public/data/         # JSON 产物(根目录管道脚本生成)
├── src/                 # Vue3+TS 源码
│   ├── App.vue          # 布局与状态(模型切换/选中指数)
│   ├── api.ts / types.ts
│   └── components/      # MarketSnapshot / HeatMatrix / IndexDetail / BreadthChart / EtfPanel
├── dist/                # 构建产物(纯静态)
```

## 已知边界

- 数据无后端刷新按钮(纯静态架构):更新 = 重跑 pipeline;
- 信号(H/S/C/B)为对站点规则的重建近似(93.8% 样本一致),详情图信号标注基于 CRITIC 序列;
- ECharts 全量引入,chunk ~1.1MB(gzip 375KB),本地工具可接受;
- 仅供研究,不构成投资建议。
