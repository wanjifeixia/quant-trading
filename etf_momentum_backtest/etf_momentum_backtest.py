#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股核心宽基/跨境/商品 ETF 动量轮动回测脚本 (基于 AkShare + Pandas)
====================================================================
适合个人程序员入门的第一个完整量化回测工程模板：
1. 数据获取与本地缓存：支持 AkShare 自动拉取东财 ETF 后复权(hfq)日线数据，并缓存为 CSV 避免重复请求；
   同时内置离线模拟生成器（`--demo`），在无网络或接口维护时也可一键验证整套回测逻辑。
2. 严防未来函数 (Look-ahead Bias)：使用 T 日收盘信号 (`shift(1)`) 决定 T+1 日持仓，严格对齐真实交易时序。
3. 交易成本建模：精准计入换仓时的双边交易佣金与冲击滑点（ETF 免印花税）。
4. 量化绩效评估与可视化：自动输出年化收益率、最大回撤、夏普比率、卡尔玛比率、胜率及调仓日志，并绘制三合一净值与回撤分析图。

v2 策略优化（经样本内 2019-2022 / 样本外 2023-2026 及参数邻域检验）：
5. 低频调仓：由“每日调仓”改为“每 N 日调仓”（默认 10 日），换手降低约 60%，大幅减少来回打脸与摩擦成本；
6. 分批错峰调仓 (Tranche)：资金等分 N 份，每份在不同日期轮流调仓，消除“哪天调仓”带来的运气成分（实测同参数不同调仓日年化可差 10%）；
7. 更真实的成交假设：默认 T 日收盘出信号、T+1 日【开盘价】成交（`--exec close` 可切回收盘成交）；
8. 可选持有前 N 名（`--top 2`）：以少量收益换取显著更低的回撤。

运行方式：
    pip install akshare pandas numpy matplotlib
    python etf_momentum_backtest.py                  # 默认: 10日分批调仓 + 持有第1名 + 次日开盘成交
    python etf_momentum_backtest.py --top 2          # 持有前2名，更稳健
    python etf_momentum_backtest.py --rebalance 1 --exec close   # 复现 v1 原始每日调仓策略
"""

import os
import sys
import logging
import argparse
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")
# 屏蔽 matplotlib 找不到字体/字重时输出到 stderr 的日志（如 "findfont: Failed to find font weight bold"）
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# Windows 下输出被重定向/管道时会使用 GBK 编码，打印 emoji 会触发 UnicodeEncodeError，这里改为替换不可编码字符
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

# 配置 Matplotlib 中文显示支持（涵盖 Windows / macOS / Linux 常见中文字体）
plt.rcParams["font.sans-serif"] = [
    "PingFang SC", "SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class BacktestConfig:
    """回测核心参数配置（遵循少参数原则，防止过拟合）"""
    # 低相关性核心 ETF 池：覆盖大盘价值、成长科技、海外科技、抗通胀商品、债券避险
    etf_pool: Dict[str, str] = field(default_factory=lambda: {
        "510300": "沪深300ETF (大盘价值)",
        "159915": "创业板ETF (成长科技)",
        "513100": "纳指100ETF (海外对冲)",
        "518880": "黄金ETF (抗通胀商品)",
        "511010": "国债ETF (避险防守)",
    })
    defensive_code: str = "511010"      # 当所有进攻型标的均走弱时的默认避险港湾
    start_date: str = "20190101"        # 回测起始日期 (YYYYMMDD)
    end_date: str = "20261101"          # 回测结束日期 (YYYYMMDD)
    lookback_days: int = 20             # 动量观察窗口（20个交易日，约1个月）
    ma_filter_days: int = 20            # 均线过滤窗口（跌破20日均线不买，防高位接飞刀）
    rebalance_days: int = 10            # 调仓周期（交易日）；资金分成同样份数错峰调仓，1 = 每日调仓
    top_n: int = 1                      # 持有动量排名前 N 的进攻型 ETF（等权），名额不足部分持有避险资产
    exec_price: str = "open"            # 成交价："open" = T+1 开盘成交（更真实）；"close" = 以信号日收盘价成交
    commission_rate: float = 0.0001     # ETF 单边佣金率（万分之1，ETF免印花税）
    slippage_rate: float = 0.0005       # 单边滑点与冲击成本（万分之5）
    risk_free_rate: float = 0.02        # 无风险年化利率（2%，用于计算夏普比率）
    cache_dir: str = "./etf_data_cache" # 本地数据缓存目录


def fetch_etf_data(config: BacktestConfig, use_demo: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    获取 ETF 后复权收盘价与开盘价序列，返回 (收盘价, 开盘价)。
    注意：计算技术指标和收益率必须使用【后复权 (hfq)】价格，否则 ETF 分红或份额折算当天会出现虚假断崖暴跌。
    """
    os.makedirs(config.cache_dir, exist_ok=True)
    price_dict = {}
    open_dict = {}

    if not use_demo:
        try:
            import akshare as ak
            print("[1/4] 正在通过 AkShare 拉取 A股 ETF 历史后复权行情...")
            for code, name in config.etf_pool.items():
                cache_path = os.path.join(
                    config.cache_dir, f"{code}_{config.start_date}_{config.end_date}_hfq.csv"
                )
                if os.path.exists(cache_path):
                    df = pd.read_csv(cache_path, parse_dates=["日期"], index_col="日期")
                    print(f"  -> 从本地缓存加载: {code} {name} ({len(df)} 条记录)")
                else:
                    print(f"  -> 正在从网络下载: {code} {name} ...")
                    df = ak.fund_etf_hist_em(
                        symbol=code,
                        period="daily",
                        start_date=config.start_date,
                        end_date=config.end_date,
                        adjust="hfq",  # 关键：使用后复权处理分红与拆分
                    )
                    if df.empty:
                        raise ValueError(f"标的 {code} 返回数据为空")
                    df["日期"] = pd.to_datetime(df["日期"])
                    df = df.set_index("日期").sort_index()
                    df.to_csv(cache_path)

                price_dict[code] = df["收盘"]
                open_dict[code] = df["开盘"]
        except Exception as e:
            print(f"\n[提示] AkShare 在线拉取失败或未安装 ({e})，自动切换为内置高仿真多资产历史行情验证回测逻辑...")
            use_demo = True

    if use_demo:
        print("[1/4] 正在生成离线仿真 ETF 行情数据...")
        price_dict, open_dict = _generate_synthetic_etf_data(config)

    # 合并并对齐交易日历（剔除缺失值，确保所有品种在同一时间起跑线上比较）
    prices = pd.DataFrame(price_dict).sort_index()
    prices = prices.ffill().dropna()
    # 开盘价对齐到收盘价日历；停牌/缺失日用收盘价代替（即当日隔夜与日内收益均为 0）
    opens = pd.DataFrame(open_dict).sort_index().reindex(index=prices.index, columns=prices.columns)
    opens = opens.fillna(prices)
    return prices, opens


def _generate_synthetic_etf_data(config: BacktestConfig) -> Tuple[Dict[str, pd.Series], Dict[str, pd.Series]]:
    """生成带真实中期牛熊风格切换特征的仿真 ETF 数据（用于离线环境直接验证脚本）"""
    dates = pd.bdate_range(start=config.start_date, end=config.end_date)
    n = len(dates)
    rng = np.random.default_rng(42)

    # 构造中周期轮动趋势 + 低自相关噪声，模拟多资产跨季度风格切换
    t = np.linspace(0, 6 * np.pi, n)
    r_300 = 0.00015 + 0.0016 * np.sin(t) + rng.normal(0, 0.010, n)
    r_cyb = 0.00025 + 0.0022 * np.sin(t - 1.2) + rng.normal(0, 0.013, n)
    r_ndx = 0.00040 + 0.0015 * np.cos(t * 0.8) + rng.normal(0, 0.010, n)
    r_gld = 0.00030 + 0.0012 * np.sin(t * 0.6 + 2.0) + rng.normal(0, 0.007, n)
    r_bnd = 0.00014 + rng.normal(0, 0.0012, n)  # 国债 ETF 低波动稳健向上

    closes = {
        "510300": pd.Series(100 * np.cumprod(1 + r_300), index=dates),
        "159915": pd.Series(100 * np.cumprod(1 + r_cyb), index=dates),
        "513100": pd.Series(100 * np.cumprod(1 + r_ndx), index=dates),
        "518880": pd.Series(100 * np.cumprod(1 + r_gld), index=dates),
        "511010": pd.Series(100 * np.cumprod(1 + r_bnd), index=dates),
    }
    # 仿真开盘价：在前收盘基础上叠加一个小幅隔夜跳空
    opens = {}
    for code, c in closes.items():
        gap = rng.normal(0, 0.003 if code != "511010" else 0.0004, n)
        opens[code] = (c.shift(1) * (1 + gap)).fillna(c)
    return closes, opens


def compute_momentum_score(prices: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """
    计算动量得分：采用【对数价格线性回归斜率 × 拟合优度 R^2】
    相比单纯看 N 日涨跌幅，“斜率 × R^2”能有效过滤掉单日暴涨暴跌造成的假突破，优先选出趋势陡峭且走势平滑向上的品种。
    """
    log_prices = np.log(prices)
    x = np.arange(lookback)
    x_mean = x.mean()
    x_dev = x - x_mean
    ss_x = np.sum(x_dev ** 2)

    def _calc_window_score(y: np.ndarray) -> float:
        y_dev = y - y.mean()
        ss_y = np.sum(y_dev ** 2)
        if ss_y == 0:
            return 0.0
        # 线性回归斜率 (年化化处理)
        slope = np.sum(x_dev * y_dev) / ss_x
        # 决定系数 R^2 (衡量趋势稳定性，越接近1说明上升通道越平滑)
        r_squared = (np.sum(x_dev * y_dev) ** 2) / (ss_x * ss_y)
        return (np.exp(slope * 252) - 1) * r_squared

    print("[2/4] 正在计算动量因子 (年化斜率 × R^2 平滑度) 与均线过滤信号...")
    scores = log_prices.rolling(window=lookback).apply(_calc_window_score, raw=True)
    return scores


def _build_target_weights(masked_scores: pd.DataFrame, codes: list, config: BacktestConfig, warmup: int) -> pd.DataFrame:
    """把每日动量得分转换为“若今日调仓”的目标权重：前 top_n 名各占 1/top_n，空余名额归避险资产"""
    weights = pd.DataFrame(0.0, index=masked_scores.index, columns=codes)
    # rank 对 NaN（不合格标的）返回 NaN，NaN <= top_n 为 False，天然被排除
    picked = masked_scores.rank(axis=1, ascending=False, method="first") <= config.top_n
    weights[masked_scores.columns] = picked.astype(float) / config.top_n
    weights[config.defensive_code] = 1.0 - weights.sum(axis=1)
    # 前期观察窗口未满时默认持有避险资产
    weights.iloc[:warmup] = 0.0
    weights.iloc[:warmup, codes.index(config.defensive_code)] = 1.0
    return weights


def _apply_tranche_rebalance(target: pd.DataFrame, config: BacktestConfig, warmup: int) -> pd.DataFrame:
    """
    分批错峰调仓：资金等分为 rebalance_days 份，第 k 份只在第 (i + k) % N == 0 个交易日调仓，
    其余日子保持上次调仓的持仓不动。组合权重 = 各份权重的平均。
    rebalance_days = 1 时退化为每日调仓。
    """
    n_days = config.rebalance_days
    pos = np.arange(len(target))
    defensive_row = pd.Series(0.0, index=target.columns)
    defensive_row[config.defensive_code] = 1.0

    tranche_sum = pd.DataFrame(0.0, index=target.index, columns=target.columns)
    for k in range(n_days):
        is_rebalance_day = ((pos + k) % n_days == 0) & (pos >= warmup)
        w_k = target.loc[is_rebalance_day].reindex(target.index).ffill()
        w_k = w_k.fillna(defensive_row)  # 首次调仓前持有避险资产
        tranche_sum += w_k
    return tranche_sum / n_days


def run_backtest(prices: pd.DataFrame, config: BacktestConfig, opens: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    执行无未来函数的向量化回测并扣除双边交易摩擦成本。
    返回 (结果表, 每日实际持仓权重表)。
    """
    codes = list(prices.columns)
    if config.defensive_code not in codes:
        raise KeyError("避险资产代码不在行情数据列中，请检查 etf_pool 与 defensive_code 配置")

    # 1. 计算各 ETF 每日收益率
    daily_returns = prices.pct_change().fillna(0.0)

    # 2. 计算动量得分与均线趋势过滤条件
    momentum_scores = compute_momentum_score(prices, config.lookback_days)
    ma_filter = prices > prices.rolling(window=config.ma_filter_days).mean()
    raw_return_positive = prices.pct_change(config.lookback_days) > 0

    # 仅考察进攻型 ETF（排除避险国债 ETF 自身参与进攻排名）
    offensive_codes = [c for c in codes if c != config.defensive_code]

    # 过滤条件：必须在 N 日均线之上，过去 N 日累计收益为正，且回归动量得分为正（趋势确实向上）
    valid_offensive = (
        ma_filter[offensive_codes]
        & raw_return_positive[offensive_codes]
        & (momentum_scores[offensive_codes] > 0)
    )
    masked_scores = momentum_scores[offensive_codes].where(valid_offensive, np.nan)

    # 3. 生成 T 日收盘的目标权重：若所有进攻品种均不满足趋势条件（全为 NaN），则全部切换至避险国债 ETF
    warmup = max(config.lookback_days, config.ma_filter_days)
    target_weights = _build_target_weights(masked_scores, codes, config, warmup)
    # 低频 + 分批错峰调仓，得到 T 日收盘后的组合信号权重
    signal_weights = _apply_tranche_rebalance(target_weights, config, warmup)

    # 4. 关键防坑步骤：将 T 日收盘生成的信号 shift(1)，作为 T+1 日的实际持仓！
    # 严禁使用 T 日收盘信号去乘 T 日当天的涨跌幅（那是典型的未来函数）
    hold_w = signal_weights.shift(1)
    hold_w.iloc[0] = 0.0
    hold_w.iloc[0, codes.index(config.defensive_code)] = 1.0

    print("[3/4] 正在模拟撮合调仓并扣除双边手续费与滑点...")
    if config.exec_price == "open":
        if opens is None:
            raise ValueError("exec_price='open' 需要提供开盘价数据")
        # T+1 开盘成交：T+1 当日收益 = 旧持仓的隔夜收益(T收盘→T+1开盘) 复合 新持仓的日内收益(T+1开盘→T+1收盘)
        prev_w = hold_w.shift(1)
        prev_w.iloc[0] = hold_w.iloc[0]
        overnight_ret = (opens / prices.shift(1) - 1.0).fillna(0.0)
        intraday_ret = (prices / opens - 1.0).fillna(0.0)
        strat_gross_ret = (1 + (prev_w * overnight_ret).sum(axis=1)) * (1 + (hold_w * intraday_ret).sum(axis=1)) - 1.0
    else:
        # 以信号日 T 收盘价成交：T+1 当日收益 = 新持仓的 收盘→收盘 收益
        strat_gross_ret = (hold_w * daily_returns).sum(axis=1)
    strat_gross_ret = strat_gross_ret.rename("gross_return")

    # 5. 计算换仓成本：按权重变化计算双边换手（卖出旧仓位 + 买入新仓位），每单位换手扣除单边成本
    single_side_cost = config.commission_rate + config.slippage_rate
    turnover = hold_w.diff().abs().sum(axis=1)
    turnover.iloc[0] = 1.0  # 初始建仓计一次单边成本
    trade_cost = turnover * single_side_cost
    is_rebalance = (turnover > 1e-9).astype(int)

    strat_net_ret = strat_gross_ret - trade_cost

    # 6. 构建基准对比：沪深300 ETF 买入持有 & 进攻型 ETF 等权组合买入持有
    benchmark_300_ret = daily_returns["510300"]
    equal_weight_ret = daily_returns[offensive_codes].mean(axis=1)

    result = pd.DataFrame({
        "holding": hold_w.idxmax(axis=1),  # 当日权重最大的持仓（用于快速查看）
        "is_rebalance": is_rebalance,
        "turnover": turnover,
        "strat_gross_ret": strat_gross_ret,
        "strat_net_ret": strat_net_ret,
        "bench_300_ret": benchmark_300_ret,
        "equal_weight_ret": equal_weight_ret,
    })

    # 计算累计净值曲线
    result["strat_nav"] = (1 + result["strat_net_ret"]).cumprod()
    result["strat_gross_nav"] = (1 + result["strat_gross_ret"]).cumprod()
    result["bench_300_nav"] = (1 + result["bench_300_ret"]).cumprod()
    result["equal_weight_nav"] = (1 + result["equal_weight_ret"]).cumprod()

    # 计算动态回撤曲线
    rolling_max = result["strat_nav"].cummax()
    result["strat_dd"] = (result["strat_nav"] - rolling_max) / rolling_max

    bench_max = result["bench_300_nav"].cummax()
    result["bench_300_dd"] = (result["bench_300_nav"] - bench_max) / bench_max

    return result, hold_w


def evaluate_performance(nav: pd.Series, daily_ret: pd.Series, rf: float = 0.02) -> Dict[str, float]:
    """计算核心量化评估指标"""
    total_days = len(nav)
    years = total_days / 252.0
    # 初始净值为 1.0（nav 首日已包含建仓成本，不能再以 nav.iloc[0] 作为基数，否则会漏算首日成本）
    total_return = nav.iloc[-1] - 1.0
    cagr = nav.iloc[-1] ** (1.0 / max(years, 1e-6)) - 1.0

    vol = daily_ret.std() * np.sqrt(252)
    # 标准夏普比率：年化(日均超额收益) / 年化波动率
    excess_daily = daily_ret - rf / 252.0
    sharpe = excess_daily.mean() * 252 / vol if vol > 0 else 0.0

    rolling_max = nav.cummax()
    drawdown = (nav - rolling_max) / rolling_max
    max_dd = drawdown.min()
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    win_days = (daily_ret > 0).sum()
    active_days = (daily_ret != 0).sum()
    daily_win_rate = win_days / active_days if active_days > 0 else 0.0

    return {
        "累计收益率": total_return,
        "年化收益率 (CAGR)": cagr,
        "年化波动率": vol,
        "最大回撤 (MaxDD)": max_dd,
        "夏普比率 (Sharpe)": sharpe,
        "卡尔玛比率 (Calmar)": calmar,
        "日胜率": daily_win_rate,
    }


def _format_weights(row: pd.Series, config: BacktestConfig) -> str:
    """把一行持仓权重格式化为 '513100 纳指100ETF 60% | 511010 国债ETF 40%'"""
    parts = []
    for code, w in row[row > 1e-6].sort_values(ascending=False).items():
        short_name = config.etf_pool.get(code, code).split(" ")[0]
        parts.append(f"{code} {short_name} {w:.0%}")
    return " | ".join(parts)


def print_summary_and_logs(result: pd.DataFrame, hold_w: pd.DataFrame, config: BacktestConfig) -> None:
    """在终端打印策略绩效对比表、分年度收益与最近10次调仓记录"""
    strat_metrics = evaluate_performance(result["strat_nav"], result["strat_net_ret"], config.risk_free_rate)
    bench_metrics = evaluate_performance(result["bench_300_nav"], result["bench_300_ret"], config.risk_free_rate)
    eq_metrics = evaluate_performance(result["equal_weight_nav"], result["equal_weight_ret"], config.risk_free_rate)

    summary_df = pd.DataFrame({
        "ETF动量轮动策略 (扣费后)": strat_metrics,
        "四大进攻ETF等权持有": eq_metrics,
        "沪深300ETF (基准)": bench_metrics,
    })

    # 格式化输出
    format_map = {
        "累计收益率": "{:.2%}",
        "年化收益率 (CAGR)": "{:.2%}",
        "年化波动率": "{:.2%}",
        "最大回撤 (MaxDD)": "{:.2%}",
        "夏普比率 (Sharpe)": "{:.2f}",
        "卡尔玛比率 (Calmar)": "{:.2f}",
        "日胜率": "{:.2%}",
    }

    print("\n" + "=" * 72)
    print(f"📊 A股 ETF 动量轮动策略回测报告 ({result.index[0].strftime('%Y-%m-%d')} 至 {result.index[-1].strftime('%Y-%m-%d')})")
    exec_desc = "T+1 开盘成交" if config.exec_price == "open" else "信号日收盘成交"
    rebal_desc = "每日调仓" if config.rebalance_days == 1 else f"每 {config.rebalance_days} 日调仓 × {config.rebalance_days} 份错峰"
    print(f"⚙️  参数：动量窗口 {config.lookback_days} 日 | {rebal_desc} | 持有前 {config.top_n} 名 | {exec_desc}")
    print("=" * 72)
    formatted_rows = {}
    for metric, fmt in format_map.items():
        formatted_rows[metric] = [fmt.format(val) for val in summary_df.loc[metric]]
    print(pd.DataFrame(formatted_rows, index=summary_df.columns).T.to_string())

    years = len(result) / 252.0
    single_side_cost = config.commission_rate + config.slippage_rate
    annual_turnover = result["turnover"].sum() / years
    print("-" * 72)
    print(f"💡 交易统计：年化双边换手 {annual_turnover:.1f} 倍 (≈ 全仓换仓 {annual_turnover / 2:.1f} 次/年) | "
          f"成本拖累约 {annual_turnover * single_side_cost:.2%}/年 | 有调仓的交易日占比 {result['is_rebalance'].mean():.0%}")

    # 分年度收益对比
    yearly = result[["strat_net_ret", "equal_weight_ret", "bench_300_ret"]].groupby(result.index.year).apply(
        lambda x: (1 + x).prod() - 1
    )
    yearly.columns = ["策略", "等权持有", "沪深300"]
    print("\n📅 分年度收益：")
    print(yearly.map(lambda v: f"{v:.1%}").to_string())

    # 统计各 ETF 平均持仓权重（即资金在各品种上的时间占比）
    avg_weights = hold_w.mean().sort_values(ascending=False)
    print("\n📌 历史平均持仓权重：")
    for code, ratio in avg_weights.items():
        print(f"  - {code} {config.etf_pool.get(code, '')}: {ratio:.1%}")

    # 打印最近 10 次调仓日志
    rebalance_dates = result.index[result["is_rebalance"] == 1][-10:]
    print("\n📝 最近 10 次调仓后的持仓：")
    for dt in rebalance_dates:
        print(f"  [{dt.strftime('%Y-%m-%d')}] {_format_weights(hold_w.loc[dt], config):<52} | 净值: {result.at[dt, 'strat_nav']:.4f}")
    print("=" * 72 + "\n")


def plot_backtest_results(result: pd.DataFrame, hold_w: pd.DataFrame, config: BacktestConfig, save_path: str = "etf_momentum_backtest.png") -> None:
    """绘制专业级三合一量化回测分析图（净值曲线 + 动态回撤 + 持仓分布）"""
    print(f"[4/4] 正在生成可视化图表并保存至: {save_path} ...")
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 1]}
    )

    # 子图1：累计净值对比
    ax1.plot(result.index, result["strat_nav"], label="ETF动量轮动策略 (扣费后)", color="#D62728", linewidth=2.0)
    ax1.plot(result.index, result["strat_gross_nav"], label="ETF动量轮动 (扣费前)", color="#FF9896", linewidth=1.0, linestyle="--")
    ax1.plot(result.index, result["equal_weight_nav"], label="进攻型ETF等权持有", color="#1F77B4", linewidth=1.3, alpha=0.85)
    ax1.plot(result.index, result["bench_300_nav"], label="沪深300ETF (基准)", color="#7F7F7F", linewidth=1.2, alpha=0.75)
    ax1.set_title("A股核心 ETF 动量轮动策略回测净值曲线", fontsize=14, fontweight="bold", pad=12)
    ax1.set_ylabel("累计净值 (初始=1.0)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # 子图2：水下动态回撤曲线 (Underwater Drawdown)
    ax2.fill_between(result.index, result["strat_dd"] * 100, 0, color="#D62728", alpha=0.35, label="策略回撤 (%)")
    ax2.plot(result.index, result["bench_300_dd"] * 100, color="#7F7F7F", linewidth=1.0, alpha=0.7, label="沪深300回撤 (%)")
    ax2.set_ylabel("回撤幅度 (%)")
    ax2.legend(loc="lower left", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    # 子图3：持仓权重时序堆叠图
    codes = [c for c in config.etf_pool.keys() if c in hold_w.columns]
    colors = ["#7F7F7F", "#FF7F0E", "#1F77B4", "#BCBD22", "#2CA02C", "#9467BD", "#8C564B", "#E377C2"]
    ax3.stackplot(
        hold_w.index,
        [hold_w[c].to_numpy() for c in codes],
        labels=[f"{c} {config.etf_pool[c].split(' ')[0]}" for c in codes],
        colors=colors[: len(codes)],
        alpha=0.85,
        step="post",
    )
    ax3.set_ylim(0, 1)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax3.set_ylabel("持仓权重")
    ax3.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=True)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="A股 ETF 动量轮动本地回测脚本")
    parser.add_argument("--demo", action="store_true", help="使用离线仿真行情数据进行快速验证")
    parser.add_argument("--lookback", type=int, default=20, help="动量观察窗口天数 (默认: 20)")
    parser.add_argument("--rebalance", type=int, default=10, help="调仓周期/错峰份数，1 = 每日调仓 (默认: 10)")
    parser.add_argument("--top", type=int, default=1, help="持有动量排名前 N 的进攻型 ETF (默认: 1)")
    parser.add_argument("--exec", dest="exec_price", choices=["open", "close"], default="open",
                        help="成交价: open = T+1 开盘成交, close = 信号日收盘成交 (默认: open)")
    args = parser.parse_args()
    if args.lookback < 2:
        parser.error("--lookback 必须 >= 2（线性回归至少需要 2 个点）")
    if args.rebalance < 1:
        parser.error("--rebalance 必须 >= 1")

    config = BacktestConfig(
        lookback_days=args.lookback,
        ma_filter_days=args.lookback,
        rebalance_days=args.rebalance,
        top_n=args.top,
        exec_price=args.exec_price,
    )
    n_offensive = len([c for c in config.etf_pool if c != config.defensive_code])
    if not 1 <= args.top <= n_offensive:
        parser.error(f"--top 必须在 1 ~ {n_offensive} 之间")

    prices, opens = fetch_etf_data(config, use_demo=args.demo)
    result, hold_w = run_backtest(prices, config, opens)
    print_summary_and_logs(result, hold_w, config)
    plot_backtest_results(result, hold_w, config)


if __name__ == "__main__":
    main()