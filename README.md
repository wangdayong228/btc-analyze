# btc-analyze

每日 BTC 行情分析。分析框架见 [docs/analysis-framework.md](docs/analysis-framework.md)。

当前进度：P1 数据采集与入库、P2 指标计算、P3 结构识别、P4 打分与每日报告、P5 回测与校准均已完成。

> 日常使用请看 **[操作手册](docs/操作手册.md)**：每天看什么、名词解释、常用命令、故障排查。本文件是开发与维护说明。

## 一键启动（make）

```bash
make start                                   # 安装依赖（首次）+ 定时采集与日报 + 常驻网页服务
make start REPORTS_DIR=~/btc-reports LAN=1   # 日报写到指定目录；网页允许局域网访问
```

- 定时任务每天 11:30、23:30 运行 采集 → 计算 → 日报，网页服务在 http://localhost:8686/ 常驻，都是 launchd 任务，登录后自动生效。
- 其他命令：`make status`（状态）、`make run`（立即后台跑一次）、`make logs`（看今天的日志）、`make report`（只重新生成日报）、`make restart`（重启网页）、`make stop`（全部停止，数据保留）、`make open`。运行 `make` 查看全部说明。
- `REPORTS_DIR` 只改日报 Markdown 的位置（环境变量 `BTC_REPORTS_DIR`），数据库、网页数据仍在 `data/`。每次 `make start` 都按本次参数重新安装，不带 `REPORTS_DIR` 会恢复默认的 `data/reports/`；`LAN=1` 同理。

## 安装

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

（`make install` 等价；`make start` 会在缺少虚拟环境时自动执行。）

## 使用

```bash
# 采集全部数据源：库为空时自动回补全部历史，之后只做增量
.venv/bin/python -m btc_analyze collect

# 只采集指定数据源
.venv/bin/python -m btc_analyze collect binance_spot coinmetrics

# 查看每项数据的条数和时间范围，以及最近 20 条采集日志
.venv/bin/python -m btc_analyze status --runs 20

# 列出所有数据源
.venv/bin/python -m btc_analyze sources

# 计算全部指标并存库，输出最新值和 MVRV 减半叠加
.venv/bin/python -m btc_analyze compute

# 查看已算好的指标（可指定历史日期）
.venv/bin/python -m btc_analyze show
.venv/bin/python -m btc_analyze show --date 2022-11-21

# 自算指标与其他来源对照（例如 LookNode 导出的 CSV），中位偏差超过 3% 时返回非 0
.venv/bin/python -m btc_analyze compare chip_density_5pct looknode:chipPriceDis5Per.<列名>

# 结构识别：周线/日线/4 小时/1 小时缠论、道氏结构、RSI 背离、波浪计数、关键位，存库并输出
.venv/bin/python -m btc_analyze structure
.venv/bin/python -m btc_analyze structure --level 1w --level 1d   # 只看指定级别
.venv/bin/python -m btc_analyze structure --saved                 # 不重算，看最近一次存档

# 每日报告：结构识别 + 打分 + 报告，写入 data/reports/<日期>.md 并存档，同时导出网页数据
.venv/bin/python -m btc_analyze report
.venv/bin/python -m btc_analyze report --saved                    # 不重新生成，看最近一次报告

# 缠论买卖点策略回测（见下文「缠论买卖点策略回测」）
.venv/bin/python -m btc_analyze chan-backtest

# 网页（见下文「网页服务」）
.venv/bin/python -m btc_analyze serve                             # 前台启动，http://localhost:8686/
.venv/bin/python -m btc_analyze export                            # 只重新导出网页数据
```

## 指标

共 93 个，定义见 `src/btc_analyze/indicators/`，中文名和分组见 `indicators/meta.py`，分为周期估值、持有者与链上、均线趋势、技术指标、衍生品、资金情绪、宏观 7 组。

- **不用未来数据**：所有指标只用截至当天的数据计算。例如 MVRV Z-Score 的标准差取截至当日，周线均线在周中按当天价格作为本周收盘。
- **存储**：
  - 结果全量写入 `indicators` 表；
  - 每天的最新值另存到 `indicator_snapshots`，记录当天能看到的数据；
  - MVRV 减半叠加写入 `halving_overlay` 表，v1 按天，v2 按月，月均值和月末值两种口径都保留。
- **数据来源说明**：
  - bitcoin-data.com 的 `cvdd` 字段实为 Transferred Price。CVDD 由它换算（× 流通量 / 600 万）。换算后与 Glassnode、CoinGlass 公布值相差不到 1%。
  - Balanced 价格 = 已实现价格 − Transferred Price，与 Glassnode 相差约 2%。
- **筹码集中度**：用 bitcoin-data.com 的 URPD（每 2000 美元一个桶）按区间重叠比例近似计算，只有从 2026-12-09 开始的数据。
- **核对结果**：已与历史节点核对，结果一致：
  - Pi Cycle 触发日：2013-04、2013-12、2017-12、2021-04；
  - 各轮 MVRV 峰值和谷值；
  - 2022-06 的 200 周均线；
  - 历次底部的 AHR999；
  - Hash Ribbons 买入信号。

## 结构识别

代码在 `src/btc_analyze/structure/`，规则写在各文件开头的说明里。数据用 Binance 现货 1w / 1d / 4h / 1h K 线。

- **缠论**（`chan.py`，自己实现，不依赖 czsc）：
  - 依次做 K 线包含处理、分型、笔（"新笔"标准）、笔中枢 [ZD, ZG]、走势类型（≥ 2 个同向不重叠中枢为趋势）。
  - 背驰比较的是进入段和离开段的 MACD 柱面积。
  - 三类买卖点都记录确认时间。
- **道氏结构**：最近两个笔高点、两个笔低点是否同时抬高或降低。
- **RSI 背离**：最近两个笔顶（或笔底）对应的 RSI 14。
- **波浪计数**（`waves.py`）：
  - 在笔端点上枚举计数，先用三条铁律过滤，再用斐波那契比例打分，比例按对数刻度计算。
  - 给出主计数和备选计数，附失效价、警戒价和目标位。
  - 最后一笔之后还没成笔的走势，用来剔除已经失效的计数。
  - 找不到合适计数时直接说明。
- **关键位**（`levels.py`）：
  - 候选价位来自中枢 ZG/ZD、摆动高低点、成交量分布 POC/价值区（90 天、365 天）、斐波那契回撤、链上与均线成本线、整数关口。
  - 相距 1.5% 以内的合并成一个区域，按来源权重打分。
- **存储**：
  - `chan_bis`、`chan_zs`、`chan_signals` 每次整表替换；
  - 当天的完整结构以 JSON 存入 `structure_snapshots`，每天一条。
- **核对结果**：
  - 与 czsc 1.0.2 对照（日线、4 小时）：czsc 的笔端点有 97% 出现在这里；czsc 里幅度超过 15% 的笔，日线和 4 小时各只漏 5 个。这里另有约 25% 的小幅次级笔（中位幅度约 7%），czsc 把它们合并掉了。
  - 逐 K 线前推（每根 K 线只用当时已有的数据重算）：
    - 买卖点平均在极值出现后 1～4 根 K 线确认，之后有 20%～35% 会因为笔的延伸而消失（重绘）。
    - 按确认时入场，5～30 天胜率基本在随机基准（约 52%）附近，只有二买略好，样本也少。
    - **缠论买卖点不能单独作为方向依据**，P4 打分时只给低权重。
  - 历史顶底：
    - 2022-11 底、2025-10 顶时，周线离开段都出现了强背驰：价格创新极值，MACD 柱却始终没回到同侧。
    - 2021-04 顶附近日线出现一卖，2018-12 底和 2021-07 底附近日线出现一买、二买。
    - 2021-11 顶和 2024-03 顶附近日线给出的是三买，判断错误。

## 打分与每日报告

代码在 `src/btc_analyze/scoring/`（规则）和 `src/btc_analyze/report.py`（报告），按框架文档第 4、5 节实现。

- **子项**：共 37 个，分属四层，每项映射到 -2 ～ +2，正数代表偏多或低估。规则和权重都写在 `scoring/components.py` 的 `COMPONENTS` 表里，报告里逐项列出原始值和分数。
  - 其中 11 个回测无效的子项不计分（`scoring/weights.json` 的 `component_weights`，由 `backtest --write-weights` 生成），报告里标为「不计分（回测无效）」，仍作参考展示。
  - 估值类按最近 4 年（约一轮减半周期）的分位数打分，只用截至当天的数据。
  - 有公认阈值的指标直接用阈值，例如 AHR999、Pi Cycle、资金费率、恐惧贪婪。
  - 结构类子项来自 P3 的结构识别。
- **合成**：
  - 层得分 = 该层已有子项的加权平均，缺数据的子项不参与，同时记录覆盖率。
  - 综合分 = 四层加权：C 60% + T 20% + S 10% + F 10%（P5 校准，见 `scoring/weights.json`，删掉该文件即恢复框架初始的 30/30/20/20），再映射为偏多 / 略偏多 / 中性 / 略偏空 / 偏空。
  - 报告会附上历史上同类结论之后 30 / 90 天的表现。
  - 置信度、高级别优先、市场阶段按框架 4.3、4.4 节的规则判断。
- **报告**（重点是周期定位和风险，不是短线方向）：
  - **周期状态**：周期层 × 趋势层分成 7 种状态（熊市底部区域、底部复苏、牛市中段、震荡过渡、下跌趋势、牛市后期、见顶回落风险），附历史上同一状态之后 180 / 365 天的表现和段数，以及状态如何变化。规则在 `scoring/regime.py`。
  - **风险与波动**：按周期层分档的未来 90 天最大回撤（中位数、跌超 30% 的比例）；DVOL 换算的 7 / 30 天 ±1σ、±2σ 价格区间和区间内的关键位。
  - **短期倾向（参考）**：综合分、结论、置信度和历史同类结论的表现。7 天内基本无效，只作参考。
  - 明细：四层子项、结构识别、关键位、情景（由趋势方向和关键位按规则生成，没有经过概率校准）。
  - 判断复盘：对比上次报告，并回看 1、7、30、90、180、365 天前的周期状态与分数。
  - 数据滞后提示。
  - 暂未接入：ETF 流向、经济日历。
- **不用未来数据**：
  - 历史上每一天的分数都只用当天能看到的数据。
  - 结构子项逐日前推重算，周线只用已收盘的周 K。这部分计算结果缓存在 `score_struct_history`，首次约 25 秒，之后每天增量计算。周线、日线在 2017-08 之前用 Coinbase 日线补齐。
- **存储**：
  - `scores`：全历史子项、层得分与综合分；
  - `daily_reports`：每天的结论、各层得分和报告全文。
- 回测与权重校准见下一节。

## 网页服务

常驻服务已安装为 launchd 任务（局域网模式），登录后自动启动：本机打开 **http://localhost:8686/**，同一局域网的手机、平板用 `http://<本机局域网 IP>:8686/`（`ipconfig getifaddr en0` 查看；IP 由路由器分配，可能变化，可在路由器里给本机固定 IP）。

```bash
scripts/web_service.sh install          # 安装并启动（默认只限本机访问）
scripts/web_service.sh install --lan    # 允许同一局域网的手机、平板访问（无登录验证，只在可信网络使用）
scripts/web_service.sh status           # 查看状态
scripts/web_service.sh restart          # 改了网页代码后重启
scripts/web_service.sh uninstall        # 停止并删除
```

- **架构**：`report` 结束时把历史分数和存档日报导出为 JSON（`data/site/`，原子替换）。服务（`src/btc_analyze/web/`）只提供静态页面和这些文件，不连接 DuckDB，不会和定时任务抢数据库锁。
- **选日期**：日期框、前一天 / 后一天、键盘 ← / →、点击图表，或「存档日报」下拉框；网址 `#2021-11-10` 可直接分享到某一天。
- **任意历史日期**（2015-07 起）：
  - 周期状态、回撤风险、波动区间，在浏览器里按 `scoring/regime.py` 的规则重算，统计只用所选日期之前已经走完的行情，与 Python 报告在最新日期上结果一致；
  - 四层得分和各子项分数（逐日只用当时数据计算，权重用当前版本）；
  - 「事后回看」：之后 30 / 90 / 180 / 365 天的实际涨跌、90 天最大回撤、30 天后价格是否落在当时的波动区间内。
- **存档日报的日期**另外显示：子项原始值、各层要点、关键位、情景、数据滞后提示和 Markdown 原文。只有运行过 `report` 的日子才有存档，历史日期无法补出关键位和情景（结构识别需要按当时的 K 线重算）。
- 图表：对数坐标价格 + 每日周期状态色带 + 周期层 / 趋势层，可选全部 / 4 年 / 1 年 / 180 天；支持深浅色主题。

## 回测与校准（P5）

```bash
.venv/bin/python -m btc_analyze backtest                  # 基于 report 存下的历史分数，写入 data/backtest/<日期>.md
.venv/bin/python -m btc_analyze backtest --write-weights  # 按全部历史重新决定哪些子项不计分，写入 weights.json（之后需重新运行 report）
```

代码在 `src/btc_analyze/backtest.py`。样本从 2015-07 开始：周线、日线 K 线在 Binance 之前用 Coinbase 补齐，覆盖了 2017、2021、2025 三轮顶部。收益用未来 30 / 90 / 180 天，主要看 90 天。BTC 只有约 3 轮周期，样本少且高度自相关，因此：
- 秩相关（IC）的置信区间用块自助法（块长 90 天）；
- 分三段检验方向是否一致：2015–2018、2019–2022、2023 至今。

**主要结论**（2026-12-10）：

- **逐条规则**：
  - 有效（90% 区间在 0 以上、各段方向一致）：减半周期位置（IC +0.39）、MVRV 减半叠加（+0.27）、价格 / 200 周均线（+0.21）、AHR999（+0.19）、日线道氏结构（+0.11）、美元指数变化（+0.09）。
  - 弱（各段方向一致但区间含 0）：成本线、Pi Cycle、盈利供应占比、周线买卖点、周线背驰。
  - 其余不显著：MVRV Z / NUPL / Puell 在 2015–2018 段为负；梅耶倍数整体为负，高梅耶倍数往往意味着牛市延续；恐惧贪婪的逆向打分为负；缠论走势、日线买卖点、RSI 背离、波浪位置都接近 0。
- **阈值敏感性**：
  - 减半周期位置换成相邻阈值，IC 在 0.23～0.51 之间，方向稳定。但阈值本身取自同样这几轮周期，未来可能失效。
  - 估值分位改用最近 4 年窗口后，6 项中 5 项变好，已采用。
- **冲突处理**：
  - 周期层偏低估、趋势向下时，90 天上涨占比 65%（全部日子 60%）；周期层偏低估、趋势中性时为 87%。
  - "等待结构确认"：5 次中 4 次，等到趋势层转正时价格已高出 8%～57%，但避开了期间最多 −33% 的回撤。这是用入场价换确定性。
- **权重**：
  - 层权重：按训练期 IC 分配的方法在逐年滚动样本外比初始权重差（三轮周期不足以拟合），因此只比较几组按理论事先设定的方案。C60/T20/S10/F10 最稳，已采用。这是看过数据后从 4 组里挑的，有一定选择偏差。
  - 子项精简：在旧口径下剔除低 IC 子项反而更差；改用 4 年分位和新层权重后重新做逐年滚动检验，剔除训练期 90 天 IC < 0.02 的子项后，周期层样本外 IC 90 天从 0.29 升到 0.39、365 天从 0.60 升到 0.72，已采用（剔除 11 项）。
- **预测期限**：综合分与未来涨跌的 IC 随期限上升，7 天约 0.05，30 天 0.14，90 天 0.3～0.4，180 天 0.5，365 天约 0.6。所以日报以周期定位为主，短期倾向只作参考。
- **周期状态**（相隔 60 天以上算新的一段）：
  - 熊市底部区域 365 天后上涨占比约 100%（6 段），底部复苏 100%（4 段），牛市中段 77%（8 段）；
  - 下跌趋势 90 天后上涨只有 38%，牛市后期 365 天后只有 40%（5 段），全部日子为 70%；
  - 见顶回落风险只有 1 段，样本不足。
- **回撤风险**：周期层"很低估"一档之后 90 天跌超 30% 的比例约 1%～3%，"很贵"一档约 45%；周期层与未来 90 天最大回撤的秩相关 +0.31。
- **波动区间**：DVOL 换算的 30 天区间，历史上 72% 落在 ±1σ 内、92% 落在 ±2σ 内，校准良好；用实现波动算的区间偏窄。
- **结论命中率**（当前权重）：
  - "略偏多"的日子 90 天后上涨占比约 80%（全部日子 60%）。
  - 偏空结论在 90 天上接近随机，但"下跌趋势""牛市后期"两种状态在对应期限上有区分度。

## 缠论买卖点策略回测

```bash
.venv/bin/python -m btc_analyze chan-backtest              # 周线、日线、4 小时，写入 data/backtest/chan-strategy-<日期>.md，约 1.5 分钟
.venv/bin/python -m btc_analyze chan-backtest --level 1d   # 只测指定级别
```

P5 只看买卖点的方向命中率，这里把它当交易策略来测盈亏比和期望。代码在 `src/btc_analyze/chan_backtest.py`，规则写在文件开头：

- 信号逐 K 线前推（每根已收盘 K 线只用当时数据重算），第一次出现后下一根开盘入场，会交易到之后被重绘掉的信号；
- 止损：一买、二买 = 一买低点，三买 = 中枢上沿 ZG，卖点对称做空；每边成本 0.1%；
- 出场 A：同级别反向信号；出场 B：固定 2R；
- 两种随机基准：随机入场 + 同持有期 / 同止盈止损；随机入场 + 同样的缠论反向信号出场（区分功劳在入场还是出场）。

**主要结论**（2026-12-10，周线 22 个、日线 153 个、4 小时 764 个信号）：

- **做空（卖点）在所有级别、两种出场下期望都为负**，也不比随机做空好。
- **做多（买点）+ 反向信号出场**期望为正：日线 +0.69R，4 小时 +0.84R。胜率 34%～41%，盈亏比 3.6～4.6，是典型的趋势跟踪形态。但：
  - 利润集中在少数几笔：去掉最好的 5 笔后，日线只剩 +0.05R，4 小时 +0.25R；
  - 和"随机入场 + 同样的缠论出场"比：日线买点（+0.69R）反而不如随机入场（+1.23R）；4 小时略好（+0.84R 对 +0.47R，p = 0.07），没有达到显著；
  - 所以正期望主要来自"止损 + 让利润奔跑"的出场结构和 BTC 的长期上涨，而不是买卖点选对了入场时机。
- **固定 2R 出场**：日线、4 小时都和随机入场没有显著差别；4 小时期望约为 0。
- 周线买点 13 笔，2R 出场期望 +1.56R（随机 +0.35R），但其中 11 笔在 2023 年以后的同一轮牛市，样本太少，不能下结论。

## 数据源

| 名称 | 内容 | 历史 | 限制与说明 |
|---|---|---|---|
| `binance_spot` | BTCUSDT K 线 1w/1d/4h/1h | 2017-08 起 | `api.binance.com` 不通时自动改用 `data-api.binance.vision` |
| `binance_futures` | 资金费率、溢价指数、持仓量、多空比、主动买卖比、季度基差 | 资金费率 2019-09 起；**持仓量/多空比/基差只有最近 30 天** | 每次重取 30 天窗口，**必须每天运行才能积累历史** |
| `coinbase` | BTC-USD K 线 1d/1h | 1d 2015-07 起，1h 2024-01 起 | 用于计算 Coinbase 溢价 |
| `deribit` | DVOL 隐含波动率 | 2021-03 起 | |
| `coinmetrics` | 价格、市值、MVRV、流通量、算力、活跃地址、交易所流量、发行量 | 2009/2010 起 | 社区版没有已实现市值，用 市值 / MVRV 推算（与 bitcoin-data.com 相差 < 0.1%） |
| `bgeometrics` | 已实现价格（全网/STH/LTH）、盈利供应占比、CVDD、Transferred Price、SOPR 系列、Reserve Risk、LTH 供应、URPD | 最近 4 年 | 免费版每小时 10 次、每天 15 次；部分指标最近 7 天需付费。按各接口的刷新间隔轮流采集，首次回补需要 2～3 天 |
| `mempool` | 算力、难度 | 2009 起 | |
| `fear_greed` | 恐惧贪婪指数 | 2018-02 起 | |
| `defillama` | 稳定币流通量（总量/USDT/USDC） | 2017-11 起 | |
| `fred` | 美债 10Y、实际利率、美元指数、联邦基金利率、纳指 100、标普 500、美联储总资产、M2 | 2010 起 | |
| `looknode` | 手动导出的 LookNode CSV | — | 见下文 |

### LookNode CSV

在 LookNode 指标页点「导出 → CSV」，把文件放进 `data/manual/looknode/`，**文件名用页面 URL 里的英文名**，例如：

- `https://www.looknode.com/zh/chart/chipPriceDis5Per/` → `chipPriceDis5Per.csv`
- `https://www.looknode.com/zh/chart/halvingMVRV2/` → `halvingMVRV2.csv`

然后运行 `collect looknode`。每个数值列会存为指标 `<文件名>.<列名>`，重复导入同一文件不会产生重复数据。

## 数据存储

- `data/btc.duckdb`：DuckDB 数据库。
  - `ohlcv`：K 线。
  - `series`：其他时间序列，按 source / metric / interval / ts 存储。
  - `urpd`：筹码分布。
  - `collect_log`：采集日志。
  - `indicators`、`indicator_snapshots`、`halving_overlay`：指标结果（见上文）。
  - `chan_bis`、`chan_zs`、`chan_signals`、`structure_snapshots`：结构识别结果。
  - `score_struct_history`、`scores`、`daily_reports`：打分与报告。
- `data/reports/<日期>.md`：每日报告。
- `data/site/`：网页数据（`index.json`、`history.json`、`reports/<日期>.json`），由 `report` / `export` 生成，可随时删除重建。
- `data/raw/<UTC 日期>/`：会被数据商回补修订的数据源，每天的原始响应都在这里存档，回测时以当日快照为准。

所有时间均为 UTC，日线以 UTC 00:00 为界，只存已收盘的 K 线。

## 定时运行（macOS launchd）

已配置为每天本地时间 **11:30** 和 **23:30** 各运行一次，每次先运行 `collect` 采集，再运行 `compute` 计算指标：

- 11:30 是主采集，对应 UTC 03:30，在 bitcoin-data.com 每天 UTC 03:00 更新之后。
- 23:30 是补跑：11:30 那次如果没跑成，由这次补上。重复运行不会产生重复数据。

```bash
scripts/schedule.sh install     # 安装/更新
scripts/schedule.sh install --reports-dir ~/btc-reports   # 日报写到指定目录
scripts/schedule.sh status      # 查看状态和上次退出码
scripts/schedule.sh run         # 立即触发一次
scripts/schedule.sh uninstall   # 卸载
```

- 每次运行的日志写在 `data/logs/collect-YYYY-MM-DD.log`，保留 60 天。也可以用 `status --runs 20` 查看采集记录。
- Mac 休眠时错过的运行，唤醒后会补跑一次；**关机期间错过的不会补跑**。衍生品数据有 30 天窗口，偶尔漏一两天不会丢数据。
- 网络使用 macOS 系统代理设置。如果关掉代理软件，Binance 等数据源可能无法访问。
- 移动项目目录后，需要重新运行 `scripts/schedule.sh install`。
