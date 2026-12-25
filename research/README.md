# research/ — 2026-12-13/14 多智能体研究交付物入库索引

> **来源**:主 checkout `C:/self/projects/fear-greedy-coef` 的 `output/`(gitignored)中 12-13/14 swarm 研究交付物的**复制**入库;原 `output/` 未动,原路径映射见 §5。
> **编制**:2026-12-25(入库整理 worker),基于只读台账 `C:/Users/11798/.orca/bots/bot-3/patrol/fgi-wip-ledger-report.md` 精炼,**每份文档已逐条对原文核对**。
> **状态口径**:**有效** = 结论可引用;**已作废** = 被裁定/被修正推翻,数字不可引用(副本顶部已加 WARNING 头,正文未改);**待复核** = 方向可参考但样本/数据不足,须复跑;**未实现** = 方案中的承诺尚未落地。

---

## 0. 一页结论(引用任何数字前先看这里)

1. **事件化状态机的历史绩效(+3.0% 年化 / 回撤 −17% / Sharpe 0.34)全部来自"低点当日入场"这一不可交易优势**(P0-1 未来函数)。因果修正后(默认 `causal=True` 带门闩):年化 **−0.54% / Sharpe −0.22 / 暴露 2.4%**,10 年仅 303 次建仓(每指数约 23 次)——**样本量不足以评估任何绩效指标**。修正已实装于 `scripts/fg_model.py`(本次入库的代码 WIP),与 strategy-x 参考实现 `_latched_machine` 在 30658 个(指数×日)持仓序列上 **0 天不一致**。详见 `scratch/causal_fix_report.md`。
2. **旧封存集已作废并加锁**(`tuning/holdout_consumed.lock`,coordinator #50/#59 裁定):3 份旧 evolve 报告的"满足晋升候选"结论全部无效;模型选择一律以 walk-forward 验证窗为准。
3. **数据底座滞后**:12-13 全部研究基于 `output/fgi_long.csv`,止于 **2026-10-15**(未入库、可再生)。官方面板已于 **2026-12-25** 自服务器存档同步至 **12-24**(12-07 起,154 行,11 指数;服务器 cron 经 2026-12-25 审计核实正常);采集接口只回看 5 个交易日,今后断采超窗将不可逆丢失。详见 §4。
4. **口径分裂真实存在**:三套制度切点、三套面板切分、两个目标变量、13 vs 12 指数、胜率分母差异等,引用前必查 §3。

---

## 1. 文档台账

### 1.1 `scratch/` — 因果修正(核心交付)与验证工件

| 文件 | 状态 | 一句话结论 | 引用注意 |
|---|---|---|---|
| `causal_fix_report.md` | **有效** | 事件机历史 alpha 全部来自不可交易的"低点当日入场";因果修正后 −0.54%/−0.22/暴露 2.4%,确认日口径 +20d alpha 从 +5.27%/胜率 80% 缩水到 +0.77%/胜率 ~52%("与抛硬币无异");与参考实现 0 天不一致 | 13 指数均值含国债(恒 0 信号 0 暴露,系统性拉低均值);与 strategy-x 的 legacy +3.2%/0.40 并列须同口径(12 风险指数);数据底座止于 10-15 |
| `fc_verify_causal.py` | 有效(验收证据) | 可复现 causal_fix_report 全部数字;每次运行自动断言 `causal=False` 分支与修复前逐字节一致 | 复现需 `output/fgi_long.csv` 与 `kline/klines_long.json`(均未入库) |
| `fc_probe_confirm.py` | 有效(验收证据) | 核对确认日定义与 verifier 延迟统计(均值 13.79/中位 12/最大 59) | 同上 |
| `fc_verify_numbers.json` | 有效(机器可读数字) | 因果修正均值/逐指数结果 | — |
| `fc_verify_baseline.json` | 有效(机器可读数字) | legacy 基线对照数字 | 属"legacy 对照",勿作结论引用 |
| `fc_event_study.csv` | 有效(机器可读数字) | 391 个极恐事件逐条:低点/确认日/滞后/+20d 收益 | — |
| `event_strategy_backtest.py` | 生成脚本(对应**已作废**报告) | 产出 `tuning/event_strategy_backtest.md` 的非因果回测 | 重跑得到的数字仍是未来函数上界,不可引用 |
| `regime_slice.py` | 生成脚本(对应**已作废**报告) | 产出 `tuning/regime_slice.md` 的制度期切片 | 同上 |
| `event_sensitivity.py` | 生成脚本(对应**已作废**报告) | 产出 `tuning/event_sensitivity.md` 的 4 参数网格扫描 | 同上 |
| `strategy_backtest.py` | 生成脚本(对应**有效但数据旧**报告) | 产出 `tuning/strategy_backtest.md` 的 H/S/C/B 信号策略回测(日级信号,不受 P0-1 影响) | 数据止于 10-15 |
| `feasibility.py` | **未实现/待复核**(ETF 线) | "可行性校准:13 指数 + ETF 池的因果 buy&hold 年化分布(2016~今)";读 fgi_long.csv + etf-coef daily_full.json | **无配套报告、无结果落盘**,只有 print |
| `feasibility_etf.py` | **未实现/待复核**(ETF 线 v2) | 同上,改用 etf-coef `data/kline/daily/` 167 只池(≥500 根且末日 ≥2025-06) | 同上;依赖 etf-coef 母本(只读,新鲜度未查) |
| `momentum_search.py` | **未实现/待复核**(ETF 线,**最后一个工件** 12-14 09:50) | ETF 横截面动量轮动诊断(lookback=120/hold=3/rebal=21,成本单边 0.15%,日收益 winsorize ±11%) | 自注 "Historical periods have already been inspected"(历史段已被人工看过,选择偏差风险);**EXPLORE_END=2024-06-30 / SEAL_START=2024-07-01 切分与指数线(2024-09-23/24)不同且无裁定记录**;只有 print,无结果文件 |
| `fgi_collect_cron.sh` | 有效(运维工件) | 服务器 cron 入口(`/home/ubuntu/fgi-tuning`,flock 防重入,日志 logs/collect.log,复用 `/opt/etf-coef-server/.venv`) | **已核实仍在运行**(2026-12-25 审计:ubuntu cron 每日 09:30 正常、13/13 次 ok、服务器面板 154 行无缺口) |

### 1.2 `explore/` — 四份探索报告 + 数据产物

| 文件 | 状态 | 一句话结论 | 引用注意 |
|---|---|---|---|
| `data_exploration.md` | **有效**(探索性);其中采集建议**未实现** | 免登录公开 PE/PB 历史序列当前不可得(腾讯 mkt/get 与 etf/etfDetailInfo 控制器下线、csindex 400、乐咕 404);**宽度与 FGI 高度同步而非领先**(互相关峰全部 lag=0,ETF r=0.878,n=187);量能数据零成本可得,"优先级最高的可落地项" | 纪律声明(原文自带):n=187 天、单一制度期(2026);lag 扫描显著性需 Bonferroni 校正(阈 ≈0.93),不能用 2/√n;"恐慌日 n=3 且被序列右端截断,不构成证据" |
| `factor_exploration.md` | **有效**(探索性);进池因子**待复核** | 目标变量是**未来 20 日收益 fwd20**(不是复刻官方 FGI);9 个候选过全部门槛的**只有 vp_corr20**(量价相关 20 日,mean_IC=0.048,q_NW=0.0216,后段 IC=0.101);观察名单 amihud_z/amt_trend20/skew_z60/dnup_vol_ratio | 原文自带:"9 个候选是一个探索性集合,家族选择本身有选择偏差……全样本 q 只是筛选期证据,不作为'已验证'";数据底座止于 10-15,须复跑;横截面与时序口径有分歧(amt_trend20) |
| `strategy_exploration.md` | **有效**(因果版 v2) | 四类候选结构(连续仓位斜坡/制度条件化/ensemble/非对称退出)逐个否定;**ensemble 明确否定**:"它不是 alpha,是一个略打折的贝塔代理"(β≈0.91,12/12 指数全部跑输买入持有);建议不替换也不叠加事件机,优先验证 FGI 是否提供超越动量的增量信息 | 原文自带:"本报告的因果基准与项目公布的 event_strategy_backtest.md 口径不同:后者含未来函数……不可直接对比";新制度期只有 ~496 个交易日且是牛市,不宜外推;调仓次数口径 >0.05(与 event_strategy_backtest 的 >0 不可直接比) |
| `risk_exploration.md` | **有效** | **FGI 日级增量信息弱**:控制 20 日动量后自助口径仅 1/13 指数显著,pooled t=+0.14、FM t=+1.91 均不过 2,"FGI 与动量高度共线";制度检测:平均制度持续期中位 23 日,极贪离场信号在高波制度下更可靠(−5.19%/胜率 18%),极恐入场不受制度调制;回撤解剖(39 窗):因果版 #1 深回撤窗 13/13 基本空仓、窗口收益优于 BH 12/13 | 原文自带:"这是日级线性回归结论,不排除 FGI 在事件极值点上有信息——但 1.6 已表明事件级 alpha 主要来自不可交易的滞后窗口";1.4 表是含未来信息的上界口径 |
| `factor_ic_daily.csv` | 数据产物 | 逐日横截面 IC 明细(供复算 t/NW/bootstrap/LOIO),对应 factor_exploration | 复算需 fgi_long.csv 底座 |
| `factor_ts_ic_daily.csv` | 数据产物 | 逐指数滚动 500 日时序 IC 明细 | 同上 |
| `strategy_exploration.csv` | 数据产物 | 策略结构探索的逐日持仓/收益明细 | 同上 |
| `width_fgi_corr.csv` | 数据产物 | 宽度×FGI 互相关完整 lag 曲线(−20~+20),以 0 为峰、两侧对称衰减 | — |
| `probe_log.json` | 数据产物 | data_exploration 的 12 请求接口探测日志(审计链) | — |

### 1.3 `tuning/` — 调优/自进化方案与报告

| 文件 | 状态 | 一句话结论 | 引用注意 |
|---|---|---|---|
| `tuning-plan.md` | **有效**(方案文档);阶段④⑤**未实现** | 四阶段流水线 collect_site → factor_search → **weights_search(未实现,scripts/analyze/ 无此文件)** → evaluate+晋升;三条铁律(无未来函数/留出制/常数来源登记);晋升纪律(封存集 MAE 优 ≥1.0 点且 bootstrap 区间不重叠等);实施状态:①②③ ✅、④ **未实现**、⑤ 待(需封存集 ≥60 日) | 面板切分约定"≤P80 分位日期为探索集"**与实际执行不一致**(factor_search 用 8 日/2 日,见 §3.2) |
| `evolution-plan.md` | **有效**(方案文档);门槛与路线**未实现** | 目标转型:"从'复刻官方值'转向'用交易数据自证进化'";唯一陷阱是自指校准;三层架构(交易目标层/市场结构层正则/官方锚只报警);Score=Sharpe+Calmar−Turnover 风险调整复合;落地状态:①② ✅、③④⑤ 待 | **四条晋升门槛(≥1σ/胜率 60%/留一仍优/非动量检验)在 evolve.py 中尚未实现**(evolve_report_quick 自认,P1-4) |
| `factor_search.md` | **待复核**(样本仅 8 训练日,名单为空属预期) | 对官方 FGI 的 9 个候选:**进合成层名单为空**(无候选同时满足 ΔMAE<0 且 LOIO 同号);er20/vp_diverge/mdd20/obv_slope 的 ΔMAE 全为正 | 原话:"任何'进入下一层'的结论都需在 official_panel.csv 累积到 ≥60 个交易日后复跑确认";切分(训练 8 日/封存 2 日)与 tuning-plan 约定不一致;目标=官方 FGI,与 factor_exploration(目标=fwd20)结论不同,**引用须注明目标变量**(§3.4) |
| `baseline_20261213.md` | **有效**(样本极小,会被后续复评覆盖) | 新官方面板(12-07~12-11,55 行)基线:equal MAE=13.27 / critic MAE=11.44;critic 上证 50 平均残差 −13.94 为最大;equal 在中小盘系统性低估(中证1000 +19.05、创业50 +14.81) | 原文:"样本日<30,不计算"(95%CI)——置信区间尚不可用;与 METHODOLOGY §6"残差来自 ETF 份额/申赎"的已知局限一致 |
| `evolve_report.md` | **已作废**(副本顶部有 WARNING) | 旧封存集终评"进化参数更优 → 满足晋升候选",Score 0.825 | 封存集被反复消耗(裁定前共 4 次)+ 旧目标函数口径(非 tanh)+ 非因果事件机;数字不可引用 |
| `evolve_report_constrained.md` | **已作废**(副本顶部有 WARNING) | 同上,Score 0.831 | 同上 |
| `evolve_report_wide.md` | **已作废**(副本顶部有 WARNING) | 同上,Score 0.831 | 同上 |
| `evolve_report_quick.md` | **有效** | 含作废 WARNING 与晋升门槛声明:"此前任何'满足晋升候选'的表述均无效";因果口径下 Score(进化 −0.17/默认 −0.15)与旧报告(0.83~1.0)不可比;均分差 0.63σ 未达 ≥1σ,"本轮不构成晋升结论" | 其中 walk-forward 表(2 窗)可引用;封存集终评节已作废 |
| `holdout_consumed.lock` | **有效**(治理工件) | "封存集已被本次运行评估,按 coordinator #50 裁定作废,拒绝重算。解锁需 --unlock-holdout(仅限未来新封存集的正式晋升评审)" | 晋升评审前不得解锁 |
| `event_strategy_backtest.md` | **已作废**(副本顶部有 WARNING) | 事件化状态机**非因果**(低点当日入场):均值 +3.0%/回撤 −17%/Sharpe 0.34/暴露 12% | 仅 legacy 对照;与因果结论并存于同目录(§3.3) |
| `regime_slice.md` | **已作废**(副本顶部有 WARNING) | 制度期切片(旧 2016-01-04~2024-09-23 / 新 2024-09-24~今),事件化列同为非因果 | 国债行"+0.0%/0% 暴露"应重读为"无信号" |
| `event_sensitivity.md` | **已作废**(副本顶部有 WARNING) | 事件机 4 参数网格扫描(非因果):年化 +1.7%~+5.1% | 全部数字是未来函数上界 |
| `strategy_backtest.md` | **有效但数据旧**(止于 10-15) | H/S/C/B **信号**策略回测(非事件机,日级信号,不受 P0-1 影响):13 指数均值年化 +2.4%/Sharpe 0.24 | 其暴露/调仓与因果事件机报告不可混比 |

---

## 2. 未入库的原 `output/` 内容与取舍说明

以下 `output/` 内容**未**复制到 `research/`(原样留在主 checkout 的 gitignored `output/` 下):

| 内容 | 不入库理由 |
|---|---|
| `fgi_long.csv`(30658 行,2016-01-04~2026-10-15)、`fgi_long_backtest.json`、`validation_equal.csv`、`validation_critic.csv` | 数据底座/可再生评估产物(跑 `fgi_longhist.py`/`evaluate.py` 可重建),体积大且止于 10-15 已过期;入库的是引用它们的报告与明细 CSV |
| `data/official_raw/`(3 个 home_*.json) | 站点原始响应存档,本次 `.gitignore` 改动已明确忽略(保持 gitignore) |
| `kline/klines.json`、`klines_long.json` | 行情缓存(gitignore;缓存内数据同样止于 10-15) |
| `output/scratch/` 其余 ~30 个过程工件:`bugc_selfcheck*.py`、`latch_selfcheck*.py`、`patch_*.py`(5 个)、`probe_*.py`(5 个)、`s1_debug_*`、`debug_engine_*`、`diag_causal_*`、`crosscheck_confirm_*`、`summary_numbers_*`、`test_causal_events_*`、`fc_check_callers.py`、`fc_scan_usages.py`、`fc_show_usages.py`、`summarize_long.py` | 调试/用法扫描/一次性补丁脚本,无独立结论价值(台账 §2.13 同判) |
| 全部 `*.log`(evolve_run/fc_baseline_run/fc_causal_run/fc_evolve_quick/fc_pipeline_run/full/q/wide/wide_full) | 运行日志,非交付物 |
| `__pycache__/`、`output/shots/`(空目录) | 编译缓存/空 |

**入库的研究脚本取舍原则**:只收"产结果/验收证据/运维入口"类(fc_verify 家族 5 件、4 份 tuning 报告的生成脚本、ETF 线 3 件、cron 脚本),不收调试与日志。ETF 线 3 件(feasibility*.py、momentum_search.py)虽无报告,但是 12-13/14 研究的最后进展、且切分口径争议需要原始代码追溯,故入库并在上表标注"未实现/待复核"。

---

## 3. 口径分裂点清单(引用前必读)

### 3.1 制度/时间切分:三套并存

| 切分 | 用在哪 | 出处 |
|---|---|---|
| **2024-09-23 / 2024-09-24**(旧 2016-01-04~2024-09-23 / 新 2024-09-24~2026-10-15) | 指数研究线:strategy_exploration、regime_slice、risk_exploration | "制度期: 旧 2016-01-04 ~ 2024-09-23, 新 2024-09-24 ~ 2026-10-15" |
| **2023-12-31**(前段筛选 / 2024-01~今确认) | factor_exploration 的外生时间切分 | "外生时间切分(≤2023-12-31 筛选 / 2024-01~今 确认)" |
| **2024-06-30 / 2024-07-01**(EXPLORE_END/SEAL_START) | momentum_search.py(ETF 线,最新工件) | `EXPLORE_END = "2024-06-30"; SEAL_START = "2024-07-01"` |

**引用注意**:跨线比较(指数线 vs ETF 线)时三者不可互换;ETF 线切分无任何裁定记录,继续该线前必须先定口径。

### 3.2 官方面板切分:三套并存

| 切分 | 出处 | 状态 |
|---|---|---|
| "≤ P80 分位日期为探索集,其余封存" + "最新 20% 交易日永远封存" | tuning-plan §2 | 方案约定 |
| 训练 8 日(09-23~12-09)/ 封存 2 日(12-10~12-11) | factor_search 实际执行 | 与约定不一致(样本太少只能如此);2 日"封存期"尚未被消耗,但无统计意义 |
| 最新 20% 交易日封存 | evolve.py | **已作废加锁**(coordinator #50/#59,holdout_consumed.lock) |

**引用注意**:凡引用"封存集"数字,先确认是否属于作废封存集(旧 3 份 evolve 报告的全部终评数字作废)。

### 3.3 旧非因果报告 vs 因果修正:同目录并存

- `tuning/event_strategy_backtest.md`(+3.0%/Sharpe 0.34)与因果修正结论(−0.54%/−0.22)并存;regime_slice、event_sensitivity 同为非因果口径。
- strategy_exploration 自己声明:"本报告的因果基准与项目公布的 event_strategy_backtest.md 口径不同:后者含未来函数……**不可直接对比**"。
- **引用注意**:任何 +1.7%~+5.1%(敏感性扫描)、+3.0%~+3.2%(legacy)数字都只能以"legacy 对照/上界"名义引用;`causal=False` 分支"仅供对照,勿用于结论"(causal_fix_report 原文 WARNING)。

### 3.4 两个目标变量:官方 FGI vs fwd20 收益,因子结论相反

| 目标 | 报告 | 结论 |
|---|---|---|
| 复刻官方 FGI(ΔMAE/ρ) | factor_search(阶段③) | 进合成层名单**为空**(9 候选全不达标) |
| 未来 20 日收益 fwd20 | factor_exploration | **vp_corr20 唯一进池**(q_NW=0.0216);amihud_z 等 4 个观察名单 |

**引用注意**:"量能因子无增量"(对官方 FGI)与"vp_corr20 进池"(对前瞻收益)不矛盾但**目标口径不同**,引用时必须注明;tuning-plan 阶段④⑤若启动,须先决定以哪个目标为准(项目已书面转型为交易绩效,evolution-plan §0)。

### 3.5 其他引用陷阱

1. **13 指数 vs 12 风险指数**:国债 000012.SH 对事件机恒 0 信号 0 暴露,混入均值会系统性拉低;regime_slice 国债行应读作"无信号"(causal_fix_report §4)。
2. **调仓次数口径**:>0.05(strategy_exploration)vs >0(event_strategy_backtest),二元策略下才一致。
3. **胜率分母**:391 事件中 11 个因右端不足 20 日被剔除(380 分母)→ 79.7%/52.4%;verifier 的 77%/51% 是含 NaN 剔除前后不同分母,"两者都对,结论不变"。
4. **宽度显著性阈**:lag 扫描用 Bonferroni 校正阈 ≈0.93,不能用 2/√n=0.146 判多 lag 最大值。
5. **横截面 IC vs 时序 IC**:amt_trend20 等两口径结论分歧,"两种口径服务不同合成方式,分开处置"。
6. **event_pos 字段**:工作区看板数据(12-13 生成)已含 event_pos,但**线上部署版本未更新**(部署信息在 gitignore 的 DEPLOY.md,未核实线上现状)。

---

## 4. 数据新鲜度(截至 2026-12-25)

| 数据 | 末日期 | 状态 | 哪些结论受影响 |
|---|---|---|---|
| `output/fgi_long.csv`(研究底座,**未入库**) | **2026-10-15**(2016-01-04 起,30658 行) | gitignore,10-15 生成后未更新 | **12-13 的全部研究**(四份探索、evolve、因果修正数字)都基于它;2026-10-15 以来行情未进入——含 2026-06-30 起科创综指/科创50 −37%/−38% 回撤段的**后续**(risk_exploration 3.1 表中该回撤在 10-15 仍"未恢复") |
| `kline/klines_long.json`(行情缓存,gitignore) | **2026-10-15** | 同上 | 因子构造的原料 |
| 工作区看板数据(overview/breadth/history ×13,本次入库) | **2026-12-11**(generated 12-13 18:14) | 本次随 WIP 入库 | 前端展示与 event_pos;12-12 以来未更新 |
| 已提交看板数据(HEAD `2dea981`) | **2026-12-04** | 已提交 | 线上若按 HEAD 部署则更旧 |
| ETF 侧 etf_fgi.json / etf_history(87 只) | **2026-12-04**(generated 12-05) | 工作区也未刷新 | ETF 线可行性校准(12-13/14 脚本读 etf-coef 母本,母本新鲜度未查) |
| `data/official_panel.csv`(随 WIP 入库,12-25 已更新) | **2026-12-24**(12-07 起,154 行,11 指数;2026-12-25 自服务器存档同步) | 来源:`/home/ubuntu/fgi-tuning/data/official_panel.csv`(scp 只读同步;cron 已核实:ubuntu 每日 09:30、13/13 次 ok、154 行无缺口) | 基线评估/factor_search/信号对照全依赖它;**接口只回看 5 个交易日**,今后断采超窗即不可逆缺口(漏跑 ≤1 周可用 compare 反推部分补录) |
| 宽度序列 | 2026-12-11(站点 api) | 日采集中 | data_exploration 的 187 天重叠窗 |

**重启研究前需先刷新(按紧急度)**:① 官方面板采集连续性——**已处置(2026-12-25)**:cron 核实正常(ubuntu 每日 09:30、13/13 次 ok),面板已自服务器同步至 12-24(154 行无缺口);今后仅需防断采超 5 交易日回看窗的不可逆缺口(漏跑 ≤1 周可用 compare 反推部分补录);② 重建 fgi_long.csv(跑 fgi_longhist.py,当前落后 ~40 个交易日);③ 刷新看板与 ETF 侧数据(update_data.py 第 0 步会 subprocess 调 etf-coef 的 update_kline,属写 etf-coef 母本的操作,需另行授权);④ official_panel 缺 000985.SH 中证全指(映射在、数据无)与 000012.SH 国债(站点无此指数,结构性缺失)——评估口径时要说明面板覆盖 11/13 指数。

---

## 5. 原路径映射(主 checkout `output/` → 本目录)

| 原路径(gitignored) | 入库路径 |
|---|---|
| `output/scratch/causal_fix_report.md` 及 fc_verify 家族、feasibility*/momentum_search/fgi_collect_cron.sh、4 份 tuning 报告生成脚本 | `research/scratch/`(同名) |
| `output/explore/*`(4 报告 + 5 数据产物,全收) | `research/explore/`(同名) |
| `output/tuning/*`(13 件,全收;6 件已作废副本加 WARNING 头) | `research/tuning/`(同名) |
| `output/fgi_long.csv` 等数据底座、~30 个调试脚本、全部日志、`data/official_raw/` | **未入库**(见 §2) |

**已作废文档的 WARNING 头**(6 份,均为副本顶部追加、正文未改):`evolve_report.md`、`evolve_report_constrained.md`、`evolve_report_wide.md`、`event_strategy_backtest.md`、`regime_slice.md`、`event_sensitivity.md`。

---

## 6. 复现入口(需要未入库的数据底座:fgi_long.csv 止于 10-15;官方面板已同步至 12-24)

```bash
python3 output/scratch/fc_verify_causal.py     # 因果修正全量对比(legacy vs causal),含契约断言
python3 output/scratch/fc_probe_confirm.py     # 确认日定义与延迟统计核对
python3 scripts/analyze/evolve.py --quick      # evolve 管线(封存集已锁,不触发终评)
python3 scripts/pipeline.py                    # webapp 数据链路(event_pos)
python3 scripts/analyze/run_tuning.py          # 调优流水线(collect→evaluate 两步)
```

swarm 编号体系(coordinator #50/#59、verifier #9 等)的载体(任务板)未在仓库内找到,裁定全文不可追溯;本索引只引用报告内可见的原文与台账复核结论。