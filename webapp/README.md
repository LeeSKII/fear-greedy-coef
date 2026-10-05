# 恐贪指数 WebApp

纯静态数据看板:**Vite + Vue 3 + TypeScript + ECharts**。数据由 Python 管道抽取计算,前端零后端依赖。

## 快速开始

```bash
# 1. 生成/更新数据(行情+宽度 -> JSON)
python webapp/pipeline.py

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
| 恐贪矩阵 | 13指数×15日 FGI 热力(红=贪婪 绿=恐惧),环比/乖离/分区/信号徽章,点击行联动详情 |
| 指数详情 | K线+MA20 蜡烛图 / FGI 曲线(±60/±20 阈值线 + B/S 信号三角)/ 当期因子值与 CRITIC 权重 |
| 市场宽度 | 全市场 ETF / 个股 贪恐家数堆叠面积图(2026以来) |
| 模型切换 | CRITIC 客观权重(默认)/ 等权 |

### 移动端适配

- 视口 <768px:快照卡 2 列栅格、详情因子侧栏堆叠至图表下方、图表高度收紧;
- 视口 <480px:热力矩阵仅显示最近 6 个交易日(环比/乖离等列保留在表内横向滚动区,粘性指数列不透明背景遮挡);
- 桌面端(≥768px)布局不变;图表随窗口缩放自动 resize。

## 数据管道

`pipeline.py` 复用根目录 `fg_model.py` 的全部计算逻辑:

- **行情**:腾讯公开接口(13指数日K,500根),失败回退 `kline/klines.json` 缓存;
- **宽度**:招财小站公开接口 `/api/data/home`(ETF/个股贪恐家数),与本地 `data/market_sentiment_series.csv` 合并;
- **计算**:CRITIC 客观权重版(最佳公式)+ 等权版,含 compare/deviation/分区/H-S-C-B 信号;
- **产物**:`public/data/overview.json`(矩阵+信号)、`breadth.json`(宽度序列)、`history/{code}.json`×13(全历史OHLC/FGI/因子/权重/信号)。

### 定时更新(Windows 计划任务,每交易日 16:30)

```bat
schtasks /create /tn "FGI-Pipeline" /tr "python E:\PersonCode\fear-greedy-coef\webapp\pipeline.py" /sc weekly /d MON,TUE,WED,THU,FRI /st 16:30
```

删除:`schtasks /delete /tn "FGI-Pipeline" /f`

## 目录结构

```
webapp/
├── pipeline.py          # 数据管道(可独立运行)
├── public/data/         # JSON 产物(pipeline 生成)
├── src/                 # Vue3+TS 源码
│   ├── App.vue          # 布局与状态(模型切换/选中指数)
│   ├── api.ts / types.ts
│   └── components/      # MarketSnapshot / HeatMatrix / IndexDetail / BreadthChart
├── dist/                # 构建产物(纯静态)
└── shots/               # 验收截图
```

## 已知边界

- 数据无后端刷新按钮(纯静态架构):更新 = 重跑 pipeline;
- 信号(H/S/C/B)为对站点规则的重建近似(93.8% 样本一致),详情图信号标注基于 CRITIC 序列;
- ECharts 全量引入,chunk ~1.1MB(gzip 375KB),本地工具可接受;
- 仅供研究,不构成投资建议。
