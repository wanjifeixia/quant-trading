#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
A股可转债高弹性「三低 + 动量」量化回测主程序
===========================================
运行示例（在项目根目录 d:\.quant-trading 下执行）：
    python -m cb_rotation.backtest                         # 默认: 高弹性三低+动量
    python -m cb_rotation.backtest --compare               # 4种转债策略横向对比 + 稳健性检验
    python -m cb_rotation.backtest --grid                  # 参数高原（敏感性）检验
    python -m cb_rotation.backtest --combo-etf             # 与现有 ETF 动量策略做 70/30 组合回测
    python -m cb_rotation.backtest --ma-filter 20          # 开启等权指数 20 日均线风控切国债ETF
    python -m cb_rotation.backtest --min-comm 5 --capital 50000  # 模拟5万元“不免五”佣金损耗
    python -m cb_rotation.backtest --demo                  # 离线高仿真快速验证
"""

import argparse
import importlib.util
import logging
import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CBStrategyConfig, make_preset
from .data import fetch_cb_history, load_defensive_etf_returns
from .strategy import PreparedPanels, evaluate_metrics, prepare_panels, run_cb_backtest

warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _format_metrics_table(named_series: Dict[str, Tuple[pd.Series, pd.Series]], rf: float) -> pd.DataFrame:
    rows = {}
    labels = [
        ("total_ret", "累计收益率", "{:.2%}"),
        ("cagr", "年化收益率 (CAGR)", "{:.2%}"),
        ("vol", "年化波动率", "{:.2%}"),
        ("max_dd", "最大回撤 (MaxDD)", "{:.2%}"),
        ("sharpe", "夏普比率 (Sharpe)", "{:.2f}"),
        ("sortino", "索提诺比率 (Sortino)", "{:.2f}"),
        ("calmar", "卡尔玛比率 (Calmar)", "{:.2f}"),
        ("daily_win", "日胜率", "{:.2%}"),
        ("weekly_win", "周胜率", "{:.2%}"),
    ]
    raw_map = {name: evaluate_metrics(nav, ret, rf) for name, (nav, ret) in named_series.items()}
    for key, label, fmt in labels:
        rows[label] = {name: fmt.format(raw_map[name][key]) for name in named_series}
    return pd.DataFrame(rows).T


def _split_is_oos(res: pd.DataFrame, split_date: str, rf: float) -> Optional[pd.DataFrame]:
    """按切分日计算样本内 (IS) / 样本外 (OOS) 绩效对比。"""
    ts = pd.Timestamp(split_date)
    is_df = res[res.index < ts]
    oos_df = res[res.index >= ts]
    if len(is_df) < 60 or len(oos_df) < 60:
        return None
    segments = {
        f"样本内 (<{split_date[:4]}) 策略": ((1 + is_df["strat_net_ret"]).cumprod(), is_df["strat_net_ret"]),
        f"样本内 (<{split_date[:4]}) 等权": ((1 + is_df["bench_eq_ret"]).cumprod(), is_df["bench_eq_ret"]),
        f"样本外 (>={split_date[:4]}) 策略": ((1 + oos_df["strat_net_ret"]).cumprod(), oos_df["strat_net_ret"]),
        f"样本外 (>={split_date[:4]}) 等权": ((1 + oos_df["bench_eq_ret"]).cumprod(), oos_df["bench_eq_ret"]),
    }
    return _format_metrics_table(segments, rf)


def print_single_report(res: pd.DataFrame, logs: pd.DataFrame, config: CBStrategyConfig, split_date: str) -> None:
    print("\n" + "=" * 80)
    print(f"📊 A股可转债量化轮动回测报告: 【{config.name}】")
    print(f"   区间: {res.index[0].strftime('%Y-%m-%d')} 至 {res.index[-1].strftime('%Y-%m-%d')} ({len(res)} 个交易日)")
    exec_desc = "T日尾盘14:55调仓 (lag=1)" if config.exec_lag == 1 else "T日收盘信号 -> T+1收盘成交 (lag=2)"
    tr_desc = "错峰分批" if config.use_tranche else "单批定期"
    ma_desc = f"关闭" if config.market_ma_days <= 0 else f"等权MA{config.market_ma_days} (弱势仓位{config.risk_off_ratio:.0%})"
    dir_desc = "反转低吸(-)" if config.mom_direction < 0 else "正向追涨(+)"
    board_tags = []
    if config.exclude_kcb:
        board_tags.append("不含科创118")
    if config.exclude_cyb:
        board_tags.append("不含创业123")
    board_desc = (" | " + ",".join(board_tags)) if board_tags else ""
    print(
        f"   权重: 价{config.w_price:.3f} | 溢{config.w_premium:.3f} | 规{config.w_scale:.3f} | "
        f"动量{config.w_momentum:.3f} [{dir_desc} {config.mom_mode}/{config.mom_target}/{config.mom_window}d, skip={config.mom_skip_days}]"
    )
    print(
        f"   规则: 持仓 {config.top_n} 只 | 缓冲区 {config.buffer_rank} | 每 {config.rebalance_days} 日{tr_desc} | "
        f"价格[{config.min_price:.0f},{config.max_price:.0f}] | 溢价≤{config.max_premium_pct:.0f}%{board_desc} | {exec_desc}"
    )
    print(
        f"   成本: 佣金 {config.commission_rate*1e4:.1f}万 (最低{config.min_commission:.1f}元) + "
        f"单边滑点 {config.slippage_rate*100:.2f}% | 择时: {ma_desc}"
    )
    print("=" * 80)

    tbl = _format_metrics_table({
        f"{config.name} (扣费)": (res["strat_nav"], res["strat_net_ret"]),
        f"{config.name} (扣费前)": (res["strat_gross_nav"], res["strat_gross_ret"]),
        "全市场转债等权 (基准)": (res["bench_eq_nav"], res["bench_eq_ret"]),
    }, config.risk_free_rate)
    print(tbl.to_string())

    years = len(res) / 252.0
    ann_turn = float(res["turnover"].sum() / years)
    gross_cagr = evaluate_metrics(res["strat_gross_nav"], res["strat_gross_ret"], config.risk_free_rate)["cagr"]
    net_cagr = evaluate_metrics(res["strat_nav"], res["strat_net_ret"], config.risk_free_rate)["cagr"]
    avg_exp = float(res["cb_exposure"].mean())
    avg_elig = float(res["eligible_count"].mean())
    avg_sh = float(res["sh_share"].mean()) if res["sh_share"].notna().any() else np.nan
    print("-" * 80)
    print(
        f"💡 统计: 年化双边换手 {ann_turn:.1f}x (≈全仓换 {ann_turn/2:.1f} 次/年) | "
        f"年化费用拖累 {gross_cagr - net_cagr:.2%} | 平均转债仓位 {avg_exp:.1%} | "
        f"日均合格池 {avg_elig:.0f} 只 | 沪市权重均值 {avg_sh:.1%}"
    )

    # 样本内/外验证
    isoos = _split_is_oos(res, split_date, config.risk_free_rate)
    if isoos is not None:
        print(f"\n🧪 样本内 / 样本外切分检验 (切分日: {split_date})：")
        print(isoos.loc[["年化收益率 (CAGR)", "最大回撤 (MaxDD)", "夏普比率 (Sharpe)", "卡尔玛比率 (Calmar)"]].to_string())

    # 分年度收益与最大回撤
    yr_strat = res["strat_net_ret"].groupby(res.index.year).apply(lambda s: (1 + s).prod() - 1)
    yr_bench = res["bench_eq_ret"].groupby(res.index.year).apply(lambda s: (1 + s).prod() - 1)
    yr_dd = res["strat_net_ret"].groupby(res.index.year).apply(
        lambda s: ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()
    )
    yr_df = pd.DataFrame({
        "策略收益": yr_strat.map(lambda v: f"{v:+.1%}"),
        "等权基准": yr_bench.map(lambda v: f"{v:+.1%}"),
        "超额收益": (yr_strat - yr_bench).map(lambda v: f"{v:+.1%}"),
        "当年最大回撤": yr_dd.map(lambda v: f"{v:.1%}"),
    })
    print("\n📅 分年度绩效对比：")
    print(yr_df.to_string())

    # 最近 6 次调仓记录
    if not logs.empty:
        print("\n📝 最近 6 次调仓记录：")
        for _, row in logs.tail(6).iterrows():
            dt_s = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            b_str = row["bought"] if row["bought"] else "无"
            s_str = row["sold"] if row["sold"] else "无"
            print(
                f"  [{dt_s}] 持{int(row['n_holdings']):2d}只 | 仓位{row['cb_exposure']:.0%} | "
                f"换手{row['turnover']:.2f} | 净值{row['nav']:.3f} | 买:[{b_str}] 卖:[{s_str}]"
            )

    print(
        "\n⚠️  数据口径提醒: 东财历史接口中深市(12xxxx)含逐日剩余份额 SYFE，沪市(11xxxx)无 SYFE 故回测回退至发行规模；\n"
        "   实盘选债脚本 (screener.py) 会融合集思录数据，沪深均使用精确【剩余规模】、实时评级与强赎计数。"
    )
    print("=" * 80 + "\n")


def plot_single_report(res: pd.DataFrame, config: CBStrategyConfig, save_path: str) -> None:
    print(f"[4/4] 正在绘制四合一量化分析图 -> {save_path}")
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        4, 1, figsize=(13.5, 11.5),
        gridspec_kw={"height_ratios": [3.0, 1.3, 1.2, 1.4]},
    )

    ax1.plot(res.index, res["strat_nav"], label=f"{config.name} (扣费后)", color="#D62728", linewidth=2.0)
    ax1.plot(res.index, res["strat_gross_nav"], label=f"{config.name} (扣费前)", color="#FF9896", linewidth=1.0, linestyle="--")
    ax1.plot(res.index, res["bench_eq_nav"], label="全市场公募转债等权基准 (含退市债)", color="#1F77B4", linewidth=1.35, alpha=0.85)
    ax1.set_title(f"A股可转债量化轮动回测: {config.name}", fontsize=14, fontweight="bold", pad=10)
    ax1.set_ylabel("累计净值 (初始=1.0)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax2.fill_between(res.index, res["strat_dd"] * 100, 0, color="#D62728", alpha=0.35, label="策略回撤 (%)")
    ax2.plot(res.index, res["bench_eq_dd"] * 100, color="#1F77B4", linewidth=1.0, alpha=0.75, label="等权基准回撤 (%)")
    ax2.set_ylabel("回撤 (%)")
    ax2.legend(loc="lower left", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax3_r = ax3.twinx()
    ax3.fill_between(res.index, res["cb_exposure"] * 100, 0, color="#2CA02C", alpha=0.22, step="post", label="转债仓位 (%)")
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("转债仓位 (%)")
    ax3_r.plot(res.index, res["median_price"], color="#FF7F0E", linewidth=1.2, label="全市场转债中位数价格")
    ax3_r.set_ylabel("中位数价格 (元)")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=8.5)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # 子图4：分年度收益率柱状对比
    yr_s = res["strat_net_ret"].groupby(res.index.year).apply(lambda s: (1 + s).prod() - 1) * 100
    yr_b = res["bench_eq_ret"].groupby(res.index.year).apply(lambda s: (1 + s).prod() - 1) * 100
    x = np.arange(len(yr_s))
    w = 0.38
    b1 = ax4.bar(x - w / 2, yr_s.values, width=w, color="#D62728", alpha=0.85, label="策略年度收益 (%)")
    b2 = ax4.bar(x + w / 2, yr_b.values, width=w, color="#1F77B4", alpha=0.75, label="等权基准年度收益 (%)")
    ax4.axhline(0, color="#333333", linewidth=0.8)
    ax4.set_xticks(x)
    ax4.set_xticklabels([str(y) for y in yr_s.index])
    ax4.set_ylabel("年度收益 (%)")
    ax4.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax4.grid(True, axis="y", linestyle=":", alpha=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            ax4.text(bar.get_x() + bar.get_width() / 2, h, f"{h:+.1f}%", ha="center", va=va, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def run_comparison(panels: PreparedPanels, base_overrides: dict, def_ret: pd.Series, save_path: str) -> None:
    """横向对比 4 种转债预设策略 + 关键稳健性压力测试。"""
    print("\n[对比模式] 正在运行 4 种预设可转债策略横向对比...")
    presets = ["aggressive", "balanced", "momentum", "double_low"]
    results: Dict[str, Tuple[CBStrategyConfig, pd.DataFrame]] = {}
    named = {}
    for p in presets:
        cfg = make_preset(p, **base_overrides)
        res, _ = run_cb_backtest(panels, cfg, def_ret)
        results[p] = (cfg, res)
        named[cfg.name] = (res["strat_nav"], res["strat_net_ret"])

    ref_res = results["aggressive"][1]
    named["全市场等权基准"] = (ref_res["bench_eq_nav"], ref_res["bench_eq_ret"])

    print("\n" + "=" * 86)
    print(f"🏆 可转债 4 大策略横向对比 ({ref_res.index[0].strftime('%Y-%m-%d')} ~ {ref_res.index[-1].strftime('%Y-%m-%d')})")
    print("=" * 86)
    print(_format_metrics_table(named, results["aggressive"][0].risk_free_rate).to_string())

    # 稳健性压力测试（以默认 aggressive 策略为基准）
    print(f"\n🔬 【{results['aggressive'][0].name}】稳健性压力测试：")
    stress_specs = [
        ("基准 (lag=1, 错峰关, 免五)", {}),
        ("保守成交 (lag=2 次日收盘)", {"exec_lag": 2}),
        ("错峰分批 (消除调仓日运气)", {"use_tranche": True}),
        ("周频调仓 (每5日, 错峰)", {"rebalance_days": 5, "use_tranche": True}),
        ("不含科创板118 (无50万权限)", {"exclude_kcb": True, "use_tranche": True}),
        ("仅主板 (不含科创118/创业123)", {"exclude_kcb": True, "exclude_cyb": True, "use_tranche": True}),
        ("高滑点压力 (单边0.20%)", {"slippage_rate": 0.0020}),
        ("不免五 5万元 (最低5元/笔)", {"min_commission": 5.0, "capital": 50000.0}),
        ("不免五 10万元 (最低5元/笔)", {"min_commission": 5.0, "capital": 100000.0}),
        ("叠加等权MA50择时切国债(错峰)", {"market_ma_days": 50, "risk_off_ratio": 0.0, "use_tranche": True}),
    ]
    stress_rows = []
    for label, ov in stress_specs:
        merged = dict(base_overrides)
        merged.update(ov)
        cfg_s = make_preset("aggressive", **merged)
        rs, _ = run_cb_backtest(panels, cfg_s, def_ret)
        m = evaluate_metrics(rs["strat_nav"], rs["strat_net_ret"], cfg_s.risk_free_rate)
        ann_t = rs["turnover"].sum() / (len(rs) / 252.0)
        stress_rows.append({
            "测试情景": label,
            "年化收益": f"{m['cagr']:.2%}",
            "最大回撤": f"{m['max_dd']:.2%}",
            "夏普": f"{m['sharpe']:.2f}",
            "卡尔玛": f"{m['calmar']:.2f}",
            "年化换手": f"{ann_t:.1f}x",
        })
    print(pd.DataFrame(stress_rows).set_index("测试情景").to_string())
    print("=" * 86 + "\n")

    # 绘图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.2]})
    palette = {
        "aggressive": ("#D62728", 2.1),
        "momentum": ("#FF7F0E", 1.6),
        "balanced": ("#2CA02C", 1.6),
        "double_low": ("#9467BD", 1.4),
    }
    for p in presets:
        cfg, res = results[p]
        c, lw = palette[p]
        ax1.plot(res.index, res["strat_nav"], label=cfg.name, color=c, linewidth=lw)
        ax2.plot(res.index, res["strat_dd"] * 100, label=cfg.name, color=c, linewidth=1.1, alpha=0.85)
    ax1.plot(ref_res.index, ref_res["bench_eq_nav"], label="全市场等权基准", color="#7F7F7F", linestyle="--", linewidth=1.2)
    ax2.plot(ref_res.index, ref_res["bench_eq_dd"] * 100, label="等权基准", color="#7F7F7F", linestyle="--", linewidth=1.0)
    ax1.set_title("A股可转债 4 大轮动策略净值与回撤对比 (含已退市/强赎债)", fontsize=13.5, fontweight="bold")
    ax1.set_ylabel("累计净值")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax2.set_ylabel("动态回撤 (%)")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f"已保存策略对比图 -> {save_path}")


def run_param_grid(panels: PreparedPanels, base_overrides: dict, def_ret: pd.Series) -> None:
    """参数高原检验：负值=反转低吸，0=纯三低，正值=正向动量追涨（全错峰分批）。"""
    print("\n[参数高原检验] 正在扫描 动量/反转权重 (-0.35 反转 ~ +0.35 追涨) × 回看窗口 (全错峰)...")
    signed_ws = [-0.35, -0.25, -0.15, 0.0, 0.15, 0.25, 0.35]
    windows = [5, 10, 15, 20, 30]
    row_labels = [f"{'反转' if w < 0 else ('纯三低' if w == 0 else '追涨')}({w:+.2f})" for w in signed_ws]
    cagr_mat = pd.DataFrame(index=row_labels, columns=[f"{d}d" for d in windows])
    sharpe_mat = cagr_mat.copy()

    for w_s, rlbl in zip(signed_ws, row_labels):
        wm = abs(w_s)
        rem = 1.0 - wm
        wp, wpr, wsc = rem * 0.30, rem * 0.40, rem * 0.30
        for d in windows:
            ov = dict(base_overrides)
            ov.update(dict(
                w_price=wp, w_premium=wpr, w_scale=wsc, w_momentum=wm,
                mom_direction=(-1 if w_s <= 0 else 1),
                mom_mode="raw",
                mom_window=d, mom_skip_days=0,
                use_tranche=True,
            ))
            cfg = make_preset("aggressive", **ov)
            rs, _ = run_cb_backtest(panels, cfg, def_ret)
            m = evaluate_metrics(rs["strat_nav"], rs["strat_net_ret"], cfg.risk_free_rate)
            cagr_mat.loc[rlbl, f"{d}d"] = f"{m['cagr']:.1%}"
            sharpe_mat.loc[rlbl, f"{d}d"] = f"{m['sharpe']:.2f}"

    print("\n📈 年化收益率 (CAGR) 参数高原 (-=反转低吸, 0=纯三低, +=追涨动量):")
    print(cagr_mat.to_string())
    print("\n⚖️  夏普比率 (Sharpe) 参数高原:")
    print(sharpe_mat.to_string())

    print("\n🔄 调仓周期 × 持仓只数检验 (高弹性三低+20日反转, 错峰分批):")
    r_days = [3, 5, 10, 15, 20]
    tops = [5, 8, 10, 15, 20]
    rows = []
    for n in tops:
        row = {}
        for rd in r_days:
            ov = dict(base_overrides)
            ov.update(dict(top_n=n, buffer_rank=int(round(n * 1.8)), rebalance_days=rd, use_tranche=True))
            cfg = make_preset("aggressive", **ov)
            rs, _ = run_cb_backtest(panels, cfg, def_ret)
            m = evaluate_metrics(rs["strat_nav"], rs["strat_net_ret"], cfg.risk_free_rate)
            row[f"每{rd}日"] = f"{m['cagr']:.1%}/{m['max_dd']:.0%}({m['sharpe']:.2f})"
        rows.append((f"Top{n}", row))
    print(pd.DataFrame.from_dict(dict(rows), orient="index").to_string())
    print()


def run_combo_with_etf(cb_res: pd.DataFrame, cb_cfg: CBStrategyConfig, cb_weight: float, save_path: str) -> None:
    """将可转债策略与工作区现有 ETF 动量策略做季度再平衡组合回测。"""
    etf_script = os.path.normpath(os.path.join(PKG_DIR, "..", "etf_momentum_backtest", "etf_momentum_backtest.py"))
    if not os.path.exists(etf_script):
        print(f"[提示] 未找到 ETF 策略脚本 ({etf_script})，跳过组合回测。")
        return

    spec = importlib.util.spec_from_file_location("etf_mod", etf_script)
    etf_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(etf_mod)

    etf_cfg = etf_mod.BacktestConfig(
        cache_dir=os.path.normpath(os.path.join(PKG_DIR, "..", "etf_momentum_backtest", "etf_data_cache")),
    )
    prices, opens = etf_mod.fetch_etf_data(etf_cfg, use_demo=False)
    etf_res, _ = etf_mod.run_backtest(prices, etf_cfg, opens)

    common_idx = cb_res.index.intersection(etf_res.index)
    if len(common_idx) < 100:
        print("[提示] 与 ETF 回测重叠交易日不足，跳过组合测试。")
        return

    r_cb = cb_res.loc[common_idx, "strat_net_ret"]
    r_etf = etf_res.loc[common_idx, "strat_net_ret"]
    corr = float(r_cb.corr(r_etf))

    # 季度末再平衡组合模拟（含 0.05% 再平衡成本）
    w_cb_t = cb_weight
    w_etf_t = 1.0 - cb_weight
    wc, we = w_cb_t, w_etf_t
    combo_rets = np.zeros(len(common_idx))
    quarters = common_idx.to_period("Q")
    for i in range(len(common_idx)):
        day_r = wc * r_cb.iloc[i] + we * r_etf.iloc[i]
        denom = 1.0 + day_r
        wc = wc * (1.0 + r_cb.iloc[i]) / denom
        we = we * (1.0 + r_etf.iloc[i]) / denom
        cost = 0.0
        if i + 1 < len(common_idx) and quarters[i + 1] != quarters[i]:
            turn = abs(wc - w_cb_t) + abs(we - w_etf_t)
            cost = turn * 0.0005
            wc, we = w_cb_t, w_etf_t
        combo_rets[i] = denom * (1.0 - cost) - 1.0

    r_combo = pd.Series(combo_rets, index=common_idx)
    nav_cb = (1 + r_cb).cumprod()
    nav_etf = (1 + r_etf).cumprod()
    nav_combo = (1 + r_combo).cumprod()

    print("\n" + "=" * 80)
    print(
        f"🧩 跨资产组合回测 ({common_idx[0].strftime('%Y-%m-%d')} ~ {common_idx[-1].strftime('%Y-%m-%d')}) | "
        f"日收益相关系数: {corr:.3f}"
    )
    print("=" * 80)
    tbl = _format_metrics_table({
        f"纯{cb_cfg.name}": (nav_cb, r_cb),
        "纯大类ETF动量": (nav_etf, r_etf),
        f"组合({cb_weight:.0%}转债+{1-cb_weight:.0%}ETF)": (nav_combo, r_combo),
    }, cb_cfg.risk_free_rate)
    print(tbl.to_string())
    print("=" * 80 + "\n")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.2]})
    ax1.plot(common_idx, nav_combo, label=f"组合 ({cb_weight:.0%}转债 + {1-cb_weight:.0%}ETF, 季再平衡)", color="#D62728", linewidth=2.2)
    ax1.plot(common_idx, nav_cb, label=f"纯{cb_cfg.name}", color="#FF7F0E", linewidth=1.35, alpha=0.85)
    ax1.plot(common_idx, nav_etf, label="纯大类ETF动量", color="#1F77B4", linewidth=1.35, alpha=0.85)
    ax1.set_title(f"可转债 × 大类ETF 组合净值对比 (日收益相关性 = {corr:.3f})", fontsize=13.5, fontweight="bold")
    ax1.set_ylabel("累计净值")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    for nav, lbl, col in [
        (nav_combo, "组合回撤 (%)", "#D62728"),
        (nav_cb, "纯转债回撤 (%)", "#FF7F0E"),
        (nav_etf, "纯ETF回撤 (%)", "#1F77B4"),
    ]:
        dd = (nav / nav.cummax() - 1.0) * 100
        ax2.plot(common_idx, dd, label=lbl, color=col, linewidth=1.2)
    ax2.set_ylabel("回撤 (%)")
    ax2.legend(loc="lower left", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f"已保存组合对比图 -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="A股可转债高弹性「三低 + 动量」量化回测")
    parser.add_argument("--preset", choices=["aggressive", "balanced", "momentum", "double_low"],
                        default="aggressive", help="策略预设 (默认: aggressive 高弹性三低+动量)")
    parser.add_argument("--start", default="2021-01-01", help="回测起始日 YYYY-MM-DD (默认: 2021-01-01)")
    parser.add_argument("--end", default="2026-12-04", help="回测结束日 YYYY-MM-DD (默认: 2026-12-04)")
    parser.add_argument("--split", default="2024-01-01", help="样本内/外切分日 (默认: 2024-01-01)")
    parser.add_argument("--top", type=int, default=None, help="持仓只数 (默认: 10)")
    parser.add_argument("--buffer", type=int, default=None, help="缓冲区排名 (默认: 18)")
    parser.add_argument("--rebalance", type=int, default=None, help="调仓周期/交易日 (默认: 10)")
    parser.add_argument("--mom-window", type=int, default=None, help="动量/反转回看天数 (默认: 20)")
    parser.add_argument("--mom-dir", type=int, choices=[-1, 1], default=None, help="-1=反转低吸(默认), 1=正向追涨")
    parser.add_argument("--mom-mode", choices=["sharpe", "raw", "slope"], default=None, help="动量计算方式")
    parser.add_argument("--mom-target", choices=["bond", "stock", "blend"], default=None, help="动量标的")
    parser.add_argument("--max-price", type=float, default=None, help="转债价格上限")
    parser.add_argument("--min-price", type=float, default=None, help="转债价格下限")
    parser.add_argument("--exclude-kcb", action="store_true", help="剔除 118xxx 科创板转债（无50万权限时开启）")
    parser.add_argument("--exclude-cyb", action="store_true", help="剔除 123xxx 创业板转债（无创业板权限时开启）")
    parser.add_argument("--scale-source", choices=["pit_or_issue", "issue_only"], default="pit_or_issue",
                        help="规模口径: pit_or_issue(深市剩余/沪市发行) 或 issue_only(统一发行规模)")
    parser.add_argument("--lag", type=int, choices=[1, 2], default=1, help="1=尾盘14:55调仓, 2=次日收盘成交")
    parser.add_argument("--tranche", action="store_true", help="开启错峰分批调仓（消除调仓日运气）")
    parser.add_argument("--ma-filter", type=int, default=0, help="等权指数均线风控天数 (0=关闭)")
    parser.add_argument("--risk-off-ratio", type=float, default=0.0, help="触发均线风控后保留仓位 (默认: 0)")
    parser.add_argument("--slippage", type=float, default=0.001, help="单边滑点率 (默认: 0.001 = 千1)")
    parser.add_argument("--min-comm", type=float, default=0.0, help="单笔最低佣金元 (默认: 0; 设5模拟不免五)")
    parser.add_argument("--capital", type=float, default=100000.0, help="模拟总资金元 (用于不免五计算)")
    parser.add_argument("--compare", action="store_true", help="横向对比 4 种预设策略与压力测试")
    parser.add_argument("--grid", action="store_true", help="运行参数高原敏感性检验")
    parser.add_argument("--combo-etf", action="store_true", help="与现有 ETF 动量策略做组合回测")
    parser.add_argument("--cb-weight", type=float, default=0.70, help="组合中转债权重 (默认: 0.70)")
    parser.add_argument("--refresh", action="store_true", help="强制重新下载历史数据")
    parser.add_argument("--demo", action="store_true", help="使用离线高仿真数据运行")
    parser.add_argument("--no-plot", action="store_true", help="不生成图片")
    args = parser.parse_args()

    cache_dir = os.path.join(PKG_DIR, "cb_data_cache")
    overrides = dict(
        start_date=args.start,
        end_date=args.end,
        top_n=args.top,
        buffer_rank=args.buffer,
        rebalance_days=args.rebalance,
        mom_window=args.mom_window,
        mom_direction=args.mom_dir,
        mom_mode=args.mom_mode,
        mom_target=args.mom_target,
        max_price=args.max_price,
        min_price=args.min_price,
        exclude_kcb=args.exclude_kcb if args.exclude_kcb else None,
        exclude_cyb=args.exclude_cyb if args.exclude_cyb else None,
        scale_source=args.scale_source,
        exec_lag=args.lag,
        use_tranche=args.tranche,
        market_ma_days=args.ma_filter,
        risk_off_ratio=args.risk_off_ratio,
        slippage_rate=args.slippage,
        min_commission=args.min_comm,
        capital=args.capital,
        cache_dir=cache_dir,
    )
    # 剔除 None，让预设默认值生效
    clean_ov = {k: v for k, v in overrides.items() if v is not None}
    config = make_preset(args.preset, **clean_ov)

    daily_df, meta_df = fetch_cb_history(config, force_refresh=args.refresh, use_demo=args.demo)
    print("[2/4] 正在对齐历史面板矩阵与构建全市场等权基准...")
    panels = prepare_panels(daily_df, meta_df)
    def_ret = load_defensive_etf_returns(config, panels.dates)

    print(f"[3/4] 正在运行【{config.name}】回测与绩效评估...")
    res, logs = run_cb_backtest(panels, config, def_ret)
    print_single_report(res, logs, config, args.split)

    out_log = os.path.join(PKG_DIR, "cb_rebalance_logs.csv")
    if not logs.empty:
        logs.to_csv(out_log, index=False, encoding="utf-8-sig")
        print(f"已导出调仓日志 -> {out_log}")

    if not args.no_plot:
        plot_single_report(res, config, os.path.join(PKG_DIR, "cb_backtest_result.png"))

    if args.compare:
        run_comparison(panels, clean_ov, def_ret, os.path.join(PKG_DIR, "cb_compare_result.png"))

    if args.grid:
        run_param_grid(panels, clean_ov, def_ret)

    if args.combo_etf:
        run_combo_with_etf(res, config, args.cb_weight, os.path.join(PKG_DIR, "cb_etf_combo.png"))


if __name__ == "__main__":
    main()
