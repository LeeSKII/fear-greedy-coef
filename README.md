# fear-greedy-coef

对 [招财小站](http://www.zhaocaiseng.cn/intro) **ETF 恐贪指数**的逆向重建:一套科学、可复现、符合金融工程惯例的恐贪系数计算方法。

## 推荐公式(零拟合参数)

四个标准技术分析因子,等权平均(CNN 恐贪指数范式):

```
FGI = clip( [ 强度(52周区间位置) + 波动带(布林带位置)
            + 动量(RSI6振荡器) + 趋势(波动率标准化10日动量) ] / 4 , -100, +100 )
```

自适应版(`--model critic`):权重由 **CRITIC 客观赋权法**逐日计算——w ∝ 因子波动 σ × 与其他因子的非冗余度 Σ(1−corr),滚动 250 日面板,无未来函数。

## 精度(65 个站点官方样本)

| 模型 | 权重来源 | R² | MAE |
|---|---|---|---|
| **等权** | **零参数** | 0.922 | 11.31 |
| **CRITIC 客观** | **数据计算** | **0.925** | **10.96** |
| NNLS 拟合(复刻对照) | 回归拟合 | 0.925 | 10.99 |
| 6因子+截距(复刻对照) | 回归拟合 | 0.945 | 9.62 |

计算式权重与拟合权重精度相当(CRITIC 甚至略优),且 CRITIC 独立算出的权重 (0.31/0.21/0.23/0.25) 与回归拟合值 (0.37/0.22/0.20/0.21) 高度一致——证明权重结构是数据固有属性,不依赖拟合。

另破解站点机制:`deviation = FGI − MA5(FGI)`(精确验证);`compare = FGI 日环比`;情绪分区阈值 ±60(前端 JS);H/S/C/B 信号状态机重建准确率 93.8%。

## 快速开始

```bash
pip install numpy pandas scipy scikit-learn matplotlib

python fg_model.py --validate               # 等权模型对照站点验证
python fg_model.py --validate --model critic
python fg_model.py --days 10                # 计算最近10日恐贪+信号
python fg_model.py --chart output/fig.png   # 出对比图
```

## 文档

- **[METHODOLOGY.md](METHODOLOGY.md)** —— 完整方法学:数据、因子数学定义、计算式权重(等权/CRITIC)与拟合复刻权重的设计依据、交叉验证、信号状态机、残差分析与局限。
- **[etf_fgi.py](etf_fgi.py)** —— ETF 标的贪恐统计:读取同级 etf-coef 项目的 97 只交易标的(腾讯qfq日线),同一套因子+13指数CRITIC权重计算每只 ETF 的 FGI,按 32 个主题标签聚合,输出 `webapp/public/data/etf_fgi.json`;同标的 ETF 与指数对照差<2(如 510300↔沪深300)。
- **[webapp/](webapp/)** —— 纯静态数据看板(Vite + Vue 3 + TypeScript + ECharts):热力矩阵/指数详情/ETF标的(标签筛选)/市场宽度,`python webapp/pipeline.py` + `python etf_fgi.py` 抽数,详见 [webapp/README.md](webapp/README.md)。
- `work/` —— 研究全流程脚本(相关性探索 → 285 打分假设空间搜索 → 权重方案对比 → 锁定公式)。
- `output/validation_*.csv` —— 各模型逐样本(站点 vs 模型)对照明细。

## 免责声明

仅用于量化研究与情绪监控方法论还原,不构成任何投资建议。
