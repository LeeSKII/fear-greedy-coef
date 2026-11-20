# fear-greedy-coef

对 [招财小站](http://www.zhaocaiseng.cn/intro) ETF 恐贪指数的逆向重建:零拟合参数、可复现的恐贪系数计算方法。

## 方法原理

### 四因子(标准技术分析构造,取值 [-100, +100])

| 因子 | 定义 | 金融含义 |
|---|---|---|
| 强度 pos250 | `(C−LLV₂₅₀)/(HHV₂₅₀−LLV₂₅₀)×200−100` | 收盘价在过去52周高低区间中的位置 |
| 波动带 bollz | `(C−MA₂₀)/(2σ₂₀)×100` | 布林带位置:波动率自适应的价格偏离 |
| 动量 rsi6c | `2×RSI6−100`(Cutler 平滑) | 短期涨跌动能振荡器 |
| 趋势 shz10a | `100·tanh( r₁₀ / (σ₆₀·√10) )` | 波动率标准化的10日动量(移动 t 统计量) |

### 合成权重(全部由数据计算,非拟合)

```
FGI = clip( Σ wₖ·Sₖ , −100, +100 )
```

- **等权** `w=1/4`:零自由参数,CNN 恐贪指数范式,R²=0.922;
- **CRITIC 客观权重**(默认):`w ∝ σₖ × Σⱼ(1−corrₖⱼ)`(对比强度×冲突性),滚动 250 日面板逐日计算,无未来函数,R²=0.925。

CRITIC 独立算出的权重(≈0.30/0.22/0.24/0.25)与回归拟合值高度一致——权重结构是数据固有属性,不依赖拟合(65 个站点官方样本,MAE≈11)。

### 辅助字段与信号(逆向破解的站点机制)

- `compare = FGI(t) − FGI(t−1)`;`deviation = FGI − MA5(FGI)`(精确验证);
- 情绪分区阈值 ±20/±60:中性 / 贪婪·恐惧 / 极端贪婪·极端恐惧;
- H/S/C/B 信号状态机(重建准确率 93.8%):持有态急速恶化(`compare≤−3.85` 或 `deviation≤−7.4`)→ 卖出;空仓态深度恐惧+动能回升(`FGI≤−75 且 compare>5`)或强势上穿(`deviation≥20 且 compare>0`)→ 买入。

## 使用

```bash
python scripts/fg_model.py --validate --model critic   # 对照站点官方样本验证
python scripts/fg_model.py --days 10                   # 计算最近10日恐贪+信号
python scripts/update_data.py                          # 一键更新:13指数 + ETF -> webapp/public/data/*.json
python scripts/pipeline.py                             # 仅 13指数
python scripts/etf_fgi.py                              # 仅 etf-coef ETF 贪恐统计(标签聚合;标的数随上游池变动)
```

完整方法学与验证细节见 [METHODOLOGY.md](METHODOLOGY.md);前端看板(Vue3 纯静态)见 [webapp/](webapp/)。

## 免责声明

仅用于量化研究与情绪监控方法论还原,不构成任何投资建议。
