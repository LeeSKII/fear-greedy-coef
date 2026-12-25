# 因果修正报告:事件化状态机未来函数缺陷(P0-1)与 evolve.py 窗口错位(P0-3)

- 修复人: fix-causal(swarm)
- 日期: 2026-12-13
- 领地: `scripts/fg_model.py`(事件化状态机)、`scripts/analyze/evolve.py`(窗口切片与封存集锁)、`output/scratch/`(验证脚本与本报告)
- 数据: `output/fgi_long.csv`(2016-01-04 ~ 2026-10-15,13 指数,30658 行,CRITIC FGI)
- 验证脚本: `output/scratch/fc_verify_causal.py`(可复现本报告全部数字);机器可读结果: `output/scratch/fc_verify_numbers.json`、逐事件明细 `output/scratch/fc_event_study.csv`

---

## 1. 结论摘要

**事件化状态机的历史绩效(+3.0% 年化 / 回撤 −17% / Sharpe 0.34)全部来自"低点当日入场"这一不可交易优势。** 修复前,`events_extreme` 先全序列扫描求出"事件最低点"下标,`event_positions` 在**该低点当日**触发买入;但"事件最低点"只有在事件结束(间隔 EVENT_GAP=10 日无更差低点)后才可确认,T 日只能知道"到 T 日的最低"。这是未来函数(verifier #9 P0-1)。

修复后(默认因果、带门闩),入场点后移(低点平均 13.79 天后才被确认),事件级 alpha 从 +5.27% 缩水到 +0.77%,全指数回测从 +3.0%/Sharpe 0.34 转为 −0.54%/Sharpe −0.22,10 年仅 303 次建仓(每指数约 23 次、2.3 次/年),样本量不足以评估任何绩效指标。

| 口径 | 年化 | 回撤 | Sharpe | 暴露 | 建仓次数(13指数) |
|---|---|---|---|---|---|
| legacy(causal=False,含未来函数,**仅供对照**) | +3.00% | −17.0% | +0.34 | 12.4% | 1329 |
| **因果门闩版(causal=True,默认)** | **−0.54%** | **−14.6%** | **−0.22** | **2.4%** | **303** |
| 买入持有(参考) | +2.8% | −47% | +0.21 | 100% | 0 |

> [!IMPORTANT] 指数口径
> 上表均值为 **13 指数(含国债 000012.SH)**。strategy-x 报告的 legacy +3.2%/Sharpe 0.40 是**剔除国债的 12 风险指数**口径。两个数字都没错,并列对比时必须同口径。国债指数在两种口径下都是 **0 次建仓、0% 暴露**(见第 4 节)。

> [!WARNING] causal=False 仅供对照,勿用于结论
> `event_positions(..., causal=False)` 与 `events_extreme(...)` 的 2 元组返回保留为修复前的逐字节复刻,唯一用途是"legacy vs 因果"对照实验(差值 = 未来函数带来的虚高)。任何研究结论不得引用 causal=False 的数字。

---

## 2. 事件研究:两个独立实现收敛到同一组数字

对全部 391 个极恐事件(FGI<−60,间隔 10 日合并),比较"低点入场"与"确认日入场"的 +20 日收益:

| 指标 | verifier #9(独立实现) | 本修复(fc_verify) | 判定 |
|---|---|---|---|
| 极恐低点 +20d alpha | +5.27% | **+5.27%** | 一致 |
| 低点口径胜率 | 77% | **79.7%**(分母 380 个非空事件) | 一致 |
| 确认延迟 均值/中位/P90/最大 | 13.8 / 12 / — / 59 | **13.79 / 12 / 19 / 59** | 一致 |
| 延迟 >20 天占比 | 7.4% | **7.42%** | 一致 |
| 确认日口径 +20d alpha | +0.77% | **+0.77%** | 一致 |
| 确认日口径胜率 | 51% | **52.4%**(分母 380) | 一致 |

胜率分母说明:本表胜率用"+20d 收益非空"的 380 个事件作分母(391 个事件中 11 个因序列右端不足 20 日被剔除);verifier 的 77%/51% 来自含 NaN 剔除前后的不同分母口径。两者都对,结论不变。

**核心事实:原"事件级 alpha"几乎全部是那段不可交易的滞后窗口(平均 13.8 天)。** 从真正可交易的确认日起算,alpha 只剩 +0.77%、胜率 52%——与抛硬币无异。

确认日定义(`events_extreme_causal` 返回的第三个元素):事件关闭日,即低点后连续 gap 日无更差低点、可确认该低点为事件极值的最早一日。序列末尾未关闭的事件以 n−1 为确认日(保守处理,不丢弃)。该定义与 verifier 的延迟统计逐事件核对一致(上表)。

---

## 3. 与参考实现的一致性证明(最强验收证据)

按 coordinator #33 裁定,因果状态机语义以 strategy-x 的 `_latched_machine`(`scripts/analyze/explore_strategies.py:140-208`)为唯一参考实现。verifier #40 用全量数据逐日比对:

| 变体 | 年化 | 回撤 | Sharpe | 暴露 | 建仓次数 |
|---|---|---|---|---|---|
| `fg_model.event_positions(causal=True)`(本修复) | −0.54% | −14.6% | −0.22 | 2.4% | 303 |
| strategy-x `_latched_machine`(参考) | −0.54% | −14.6% | −0.22 | 2.4% | 303 |

**30658 个(指数×日)持仓序列:0 天不一致。** 这不是"数字接近",是语义等价。

门闩不变量(防 verifier #20 BUG C 的"已确认低点永久激活"退化):
- 每个极恐事件在确认日 conf 开启入场窗口 [conf, conf+rebound_win];窗口首日若低点即极值点本身且 compare>0 则入场,否则窗口内自低点回升 >rebound 且 compare>0 入场;
- 窗口耗尽或已入场即消费,该低点**永久失效**;入场仅限"上一日收盘时空仓",恶化/极贪离场后绝不被同窗口旧低点立即买回;
- 一个事件的低点最多产生一次入场。

验收判据核对(verifier #20 修正后口径):暴露 2.4%(≤15% ✅)、每指数建仓 23.3 次(10~60 ✅)、总建仓 303(远离无门闩的 1145 ✅)、回撤 −14.6%(不深于 BH 的 −47% ✅)。

契约检查:`causal=False` 分支与修复前行为的逐字节复刻在全部 13 个指数上 **array_equal 一致**(`fc_verify_causal.py` 每次运行自动断言)。

---

## 4. 国债指数 0 建仓的说明

`000012.SH`(国债指数)在 legacy 与因果两种口径下都是 **0 次建仓、0% 暴露**:国债指数 FGI 从不跌破 −60,事件化状态机对它**从未产生入场信号**。

这不是 bug,也不是"策略正确避开了债券",而是**该策略对债券类资产根本没有信号**。实质影响:13 指数均值里混进了一个恒为 0 暴露的标的,会系统性拉低所有均值;`regime_slice.md` 里国债那行"+0.0% 年化 / 0% 暴露"应重新解读为"无信号"。后续报告引用均值时应注明剔除国债(12 风险指数)或单独列示。

---

## 5. fg_model.py 的改动清单

| 函数 | 改动 |
|---|---|
| `events_extreme` | 恢复 2 元组契约 `(start, extreme)`,与修复前逐字节一致(verifier #17:保护全部 2 元组解包调用方) |
| `events_extreme_causal`(新增) | 返回 `(start, extreme, conf)`,conf = 确认日;事件集合与 `events_extreme` 完全相同 |
| `event_positions` | 新增 `causal: bool = True` 参数(默认因果)。因果分支 = `_latched_machine` 同语义实现(窗口/门闩/prev_cur 门闩);`causal=False` 分支为修复前复刻 |
| `add_event_positions` | 新增 `causal: bool = True` 参数,透传给 `event_positions`;`pipeline.py` 无需改动即可用 |

下游兼容:`pipeline.py:92` 的 `add_event_positions(L)` 调用不变,默认走因果口径;`evolve.py`、`regime_slice.py`、`event_sensitivity.py` 等以位置参数调用 `event_positions` 的脚本不受影响(新参数在末尾带默认值)。

---

## 6. evolve.py 的改动清单(P0-3 + 封存集锁 + P1-4)

| 项 | 改动 |
|---|---|
| P0-3 窗口错位 | `score_params` 改为按**日期**切片:`np.searchsorted(d["dates"], d0/d1)` 在每指数自己的日期轴上定位;`walk_forward` 把并集下标转成日期字符串再传递。13 个指数长度不同(418~2617),旧实现用并集下标 slice 会越界静默跳过或窗口错位(000985.SH 曾被截短近 6 个月) |
| P0-3 静默跳过 | 被跳过的指数计入模块级 `_skipped` 计数;整窗全部跳过时打印明确警告,不再无声 `return None` |
| P0-2 封存集锁 | 新增 `holdout_consumed.lock`:锁存在即拒绝重算封存集终评(coordinator #50/#52 裁定:本轮封存集已作废)。评估完成后自动落锁;`--unlock-holdout` 显式解锁仅限未来新封存集的正式晋升评审。`--quick` 验证不触发封存集评估 |
| P1-4 目标函数文档 | 文档字符串与报告表头改为与实现一致的 `tanh(Sharpe) + λ1·tanh(Calmar) − λ2·tanh(Turnover/10)` |
| P1-4 晋升门槛声明 | 报告新增"晋升门槛声明"节:evolution-plan.md 的四条门槛(≥1σ/胜率60%/留一/非动量)**本脚本尚未实现**,本轮不构成晋升结论 |

验证:`python3 scripts/analyze/evolve.py --quick` 跑通(exit 0,日志 `output/scratch/fc_evolve_quick.log`):
- walk-forward 主循环正常(2 个滚动窗,验证区间按日期正确切分,无错位);
- 封存集锁生效:首次运行后落盘 `holdout_consumed.lock`,第二次运行打印"已作废并加锁,拒绝重算"并跳过终评;
- 报告含"晋升门槛声明"节(P1-4);目标函数表头已改为 tanh 口径。

> [!WARNING] 封存集第 5 次消耗(已向 coordinator 如实报告,板上 #57)
> 锁代码完成前启动的一次 `--quick` 运行(task-231)评估了封存集一次(作废封存集上的第 5 次,#9 P0-2 已记录 4 次)。因果口径下该次 Score(进化 -0.17 / 默认 -0.15)与旧 4 份报告(0.83~1.0)不可比,且两者几乎无差异,不构成对任何模型的有利证据。后续运行已被锁拒绝,本次消耗不会再扩大。

---

## 7. pipeline.py 实跑确认

`python3 scripts/pipeline.py` 实跑通过(exit 0,日志 `output/scratch/fc_pipeline_run.log`):

```
[行情] online, 截止 2026-12-11, 13 个指数
[宽度] 来源=online+csv, 228 日
[输出] overview.json / breadth.json / history/*.json × 13
完成: webapp/public/data
```

webapp 数据链路(含 `event_pos` 四处消费点)未受因果修复影响;`overview.json` 的 `event_pos` 字段正常产出。

---

## 8. 复现方式

```
python3 output/scratch/fc_verify_causal.py            # 全量对比(legacy vs causal),含契约断言
python3 output/scratch/fc_probe_confirm.py           # 确认日定义与 verifier 延迟统计核对
python3 scripts/analyze/evolve.py --quick            # evolve 管线(封存集已锁)
python3 scripts/pipeline.py                          # webapp 数据链路
```

数字产物:`fc_verify_numbers.json`(均值/逐指数)、`fc_event_study.csv`(391 事件逐条:低点/确认日/滞后/+20d 收益)。