# A股可转债高弹性「三低 + 反转/动量」量化轮动策略

面向个人小资金、兼顾 **高弹性与防暴雷** 的可转债规则化轮动工程，包含 **无幸存者偏差历史回测**（含历史上已退市/强赎/违约债）与 **实盘每日/每周选债调仓助手**。

> **核心实证结论 (2021-01 ~ 2026-12，910 只公募转债含 600 只已退市/强赎债)**：
> 在 A 股可转债截面中，5~60 日**正向追涨动量**在样本内/外均呈显著负 Rank IC，而**短期反转低吸（`mom_direction=-1`）**在严格 `lag=2` 成交下于样本内/外均稳定为正。因此默认 `aggressive` 预设已升级为 **「高弹性三低 + 20日反转低吸」（每 10 个交易日双周频调仓）**，同时保留 `momentum` 预设（`--mom-dir 1`）供正向动量对照。

## 目录结构

```text
cb_rotation/
├── config.py        # 策略参数、排雷阈值、因子权重与 4 套预设风格
├── data.py          # 历史面板数据(含退市/强赎/违约债)与实盘截面拉取 + 本地缓存
├── strategy.py      # PIT 排雷、截面排名打分、缓冲区回测引擎与整手调仓生成
├── backtest.py      # 历史回测、4策略对比、压力测试、参数高原 & ETF组合回测 CLI
├── screener.py      # 每日/每周实盘选债、市场温度仪表盘、强赎预警 & 调仓指令 CLI
└── README.md
```

## 常用命令（在 `d:\.quant-trading` 根目录执行）

### 1. 历史回测与验证
```powershell
# 默认：高弹性「三低 + 反转低吸」单策略回测 (2021-2026，双周频 10 日调仓)
python -m cb_rotation.backtest

# 4 种策略横向对比 (高弹性三低+反转 / 高弹性纯三低 / 三低+正动量对照 / 传统双低) + 压力测试
python -m cb_rotation.backtest --compare

# 剔除科创板(118) / 创业板(123) 转债（按账户权限过滤）
python -m cb_rotation.backtest --exclude-kcb --tranche

# 叠加等权指数 MA50 均线风控（跌破切国债 ETF 511010，回撤显著下降）
python -m cb_rotation.backtest --ma-filter 50 --tranche

# 参数高原（敏感性）检验：反转(-0.35) ~ 纯三低(0) ~ 追涨(+0.35) × 窗口
python -m cb_rotation.backtest --grid

# 与工作区现有 ETF 动量策略做 65% 转债 + 35% ETF 季度再平衡组合回测
python -m cb_rotation.backtest --combo-etf --cb-weight 0.65

# 如需测试正向追涨动量对照
python -m cb_rotation.backtest --preset momentum

# 模拟 5 万元“不免五”（最低 5 元佣金/笔）的真实磨损
python -m cb_rotation.backtest --min-comm 5 --capital 50000

# 强制刷新本地历史缓存
python -m cb_rotation.backtest --refresh
```

### 2. 实盘每周选债与调仓（建议每周固定一天 14:45~14:52 运行）
```powershell
# 首次建仓（设定总资金 10 万元，无科创板50万权限可加 --exclude-kcb）
python -m cb_rotation.screener --capital 100000 --exclude-kcb

# 带现有持仓运行，自动按缓冲区生成【强制卖出/轮出卖出/继续持有/新晋买入】
python -m cb_rotation.screener --capital 100000 --exclude-kcb --holdings cb_rotation/my_holdings.csv

# 或直接命令行传入持仓（格式：代码:张数）
python -m cb_rotation.screener --capital 100000 --exclude-kcb --held 123151:80,113616:50
```

`my_holdings.csv` 格式：
```csv
code,zhang
123001,80
113605,70
```

## 关键数据与风控提醒
1. **无幸存者偏差**：历史回测数据通过东财公开数据中心拉取，包含历史上已强赎、到期、退市/违约的公募可转债（如搜特、广汇等）。
2. **杜绝未来函数**：强赎剔除严格按历史公告日 `NOTICE_DATE_SH` 生效；正股低价排雷使用当日隐含股价 `转股价值 × 当日转股价 / 100`；回测**默认关闭**静态信用评级过滤（实盘筛选默认开启）。
3. **历史规模口径差异**：东财历史接口中深市（`12xxxx`）含逐日剩余份额 `SYFE`，沪市（`11xxxx`）无该字段故回测回退至发行规模（可用 `--scale-source issue_only` 做统一口径对照）。**实盘 `screener.py` 融合集思录数据，沪深均使用精确剩余规模**。
4. **实盘前置检查**：确认券商可转债是否免 5 元最低佣金；每次调仓前人工复核是否有新发强赎公告、评级下调或立案调查公告。
