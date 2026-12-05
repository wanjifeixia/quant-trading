#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
A股可转债「三低 + 动量」每日/每周实盘选债与调仓助手
===================================================
建议用法：每周固定一天（如周五或周一）14:45~14:52 运行，核对强赎与突发公告后尾盘下单。

运行示例（在项目根目录 d:\.quant-trading 下执行）：
    python -m cb_rotation.screener --capital 100000
    python -m cb_rotation.screener --capital 100000 --holdings cb_rotation/my_holdings.csv
    python -m cb_rotation.screener --capital 50000 --held 123001:80,113615:30
    python -m cb_rotation.screener --preset balanced --capital 100000
    python -m cb_rotation.screener --cookie "你的集思录Cookie"

持仓 CSV 格式示例（my_holdings.csv）：
    code,zhang
    123001,80
    113605,70
    （注意：zhang 为持有【张数】，A股可转债 1手 = 10张）
"""

import argparse
import os
import sys
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import make_preset
from .data import fetch_live_cb_snapshot, fetch_recent_history_for_screener
from .strategy import build_rebalance_orders, score_live_snapshot

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_holdings(csv_path: Optional[str], held_str: Optional[str]) -> Dict[str, int]:
    holdings: Dict[str, int] = {}
    if csv_path:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到持仓文件: {csv_path}")
        df = pd.read_csv(csv_path, dtype={"code": str})
        code_col = "code" if "code" in df.columns else df.columns[0]
        qty_col = "zhang" if "zhang" in df.columns else df.columns[1]
        for _, row in df.iterrows():
            c = str(row[code_col]).strip().zfill(6)
            q = int(float(row[qty_col]))
            if q > 0:
                holdings[c] = holdings.get(c, 0) + q
    if held_str:
        for item in held_str.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" not in item:
                raise ValueError(f"--held 格式应为 代码:张数，收到 '{item}'")
            c, q = item.split(":", 1)
            c = c.strip().zfill(6)
            qi = int(float(q.strip()))
            if qi > 0:
                holdings[c] = holdings.get(c, 0) + qi
    return holdings


def _print_market_dashboard(index_df: Optional[pd.DataFrame], ma_days: int) -> float:
    """打印全市场转债温度仪表盘，并返回建议仓位比例。"""
    rec_exp = 1.0
    print("\n" + "=" * 96)
    print(f"🌡️  A股可转债市场温度仪表盘 (运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    print("=" * 96)
    if index_df is None or index_df.empty:
        print("  [提示] 暂未获取到集思录等权指数，默认建议仓位 100%。")
        return rec_exp

    idx = index_df.copy()
    idx["price"] = pd.to_numeric(idx["price"], errors="coerce")
    latest = idx.iloc[-1]
    dt_s = latest.get("price_dt", "-")
    p_val = float(latest.get("price", np.nan))
    chg = float(latest.get("increase_rt", np.nan))
    mid_p = float(latest.get("mid_price", np.nan))
    mid_pr = float(latest.get("mid_premium_rt", np.nan))
    temp = float(latest.get("temperature", np.nan))
    cnt = int(latest.get("count", 0))
    lt100 = int(latest.get("price_90", 0)) + int(latest.get("price_90_100", 0))

    ma20 = float(idx["price"].tail(20).mean()) if len(idx) >= 20 else np.nan
    ma60 = float(idx["price"].tail(60).mean()) if len(idx) >= 60 else np.nan
    s20 = "站上▲" if pd.notna(ma20) and p_val >= ma20 else "跌破▼"
    s60 = "站上▲" if pd.notna(ma60) and p_val >= ma60 else "跌破▼"

    print(
        f"  数据日期: {dt_s} | 在市数量: {cnt} 只 | 破面债(<100元): {lt100} 只\n"
        f"  等权指数: {p_val:.2f} ({chg:+.2f}%) | MA20: {ma20:.2f} ({s20}) | MA60: {ma60:.2f} ({s60})\n"
        f"  价格中位数: {mid_p:.2f} 元 | 溢价率中位数: {mid_pr:.2f}% | 集思录温度: {temp:.1f}%"
    )
    if ma_days > 0 and len(idx) >= ma_days:
        ma_k = float(idx["price"].tail(ma_days).mean())
        if p_val < ma_k:
            rec_exp = 0.0
            print(f"  ⚠️  均线风控触发: 等权指数 {p_val:.2f} < MA{ma_days} ({ma_k:.2f}) -> 建议转债仓位 0%（切国债/短融/大类ETF）")
        else:
            print(f"  ✅  均线风控通过: 等权指数 {p_val:.2f} >= MA{ma_days} ({ma_k:.2f}) -> 建议转债仓位 100%")
    return rec_exp


def main() -> None:
    parser = argparse.ArgumentParser(description="A股可转债「三低 + 动量」每日/每周实盘选债助手")
    parser.add_argument("--preset", choices=["aggressive", "balanced", "momentum", "double_low"],
                        default="aggressive", help="策略预设 (默认: aggressive)")
    parser.add_argument("--capital", type=float, default=100000.0, help="拟投入转债总资金/元 (默认: 100000)")
    parser.add_argument("--top", type=int, default=None, help="目标持仓只数 (默认: 10)")
    parser.add_argument("--buffer", type=int, default=None, help="缓冲区排名 (默认: 18)")
    parser.add_argument("--mom-window", type=int, default=None, help="动量/反转回看交易日 (默认: 20)")
    parser.add_argument("--mom-dir", type=int, choices=[-1, 1], default=None, help="-1=反转低吸(默认), 1=正向追涨")
    parser.add_argument("--min-amount", type=float, default=500.0, help="当日最低成交额/万元 (默认: 500)")
    parser.add_argument("--max-price", type=float, default=None, help="价格上限/元")
    parser.add_argument("--min-price", type=float, default=None, help="价格下限/元")
    parser.add_argument("--exclude-kcb", action="store_true", help="剔除 118xxx 科创板转债（无50万权限时开启）")
    parser.add_argument("--exclude-cyb", action="store_true", help="剔除 123xxx 创业板转债（无创业板权限时开启）")
    parser.add_argument("--ma-filter", type=int, default=0, help="开启等权指数均线风控天数 (0=关闭)")
    parser.add_argument("--holdings", default=None, help="当前持仓 CSV 路径 (列: code,zhang)")
    parser.add_argument("--held", default=None, help="命令行指定当前持仓，如 123001:80,113605:70")
    parser.add_argument("--cookie", default=None, help="可选：集思录登录 Cookie（补充YTM/PB）")
    parser.add_argument("--refresh-meta", action="store_true", help="刷新东财元数据（评级/上市日）")
    parser.add_argument("--show-excluded", type=int, default=0, help="额外打印前 K 条被排雷剔除的明细")
    parser.add_argument("--out-dir", default=None, help="导出 CSV 目录 (默认: cb_rotation/screen_outputs)")
    args = parser.parse_args()

    cache_dir = os.path.join(PKG_DIR, "cb_data_cache")
    ov = {k: v for k, v in dict(
        capital=args.capital,
        top_n=args.top,
        buffer_rank=args.buffer,
        mom_window=args.mom_window,
        mom_direction=args.mom_dir,
        min_amount_wan=args.min_amount,
        max_price=args.max_price,
        min_price=args.min_price,
        exclude_kcb=args.exclude_kcb if args.exclude_kcb else None,
        exclude_cyb=args.exclude_cyb if args.exclude_cyb else None,
        market_ma_days=args.ma_filter,
        cache_dir=cache_dir,
    ).items() if v is not None}
    config = make_preset(args.preset, **ov)

    snap_df, index_df = fetch_live_cb_snapshot(cache_dir, jsl_cookie=args.cookie, refresh_meta=args.refresh_meta)
    print("[2/3] 正在拉取近期全市场转债日线以计算真实动量...")
    recent_daily = fetch_recent_history_for_screener(lookback_cal_days=max(75, config.mom_window * 3))
    print("[3/3] 正在执行排雷过滤与截面打分...")
    scored = score_live_snapshot(snap_df, recent_daily, config)

    rec_exp = _print_market_dashboard(index_df, config.market_ma_days)

    # 强赎预警汇总
    redeem_announced = scored[scored["redeem_status"].str.contains("已公告强赎|公告实施强赎", na=False)]
    redeem_near = scored[
        (~scored["redeem_status"].str.contains("已公告强赎|公告实施强赎|不强赎", na=False))
        & (scored["redeem_days_cur"] >= config.max_redeem_count_warn)
    ]
    print(f"\n🚨 强赎扫描: 已公告强赎 {len(redeem_announced)} 只 | 临近触发(≥{config.max_redeem_count_warn}天) {len(redeem_near)} 只")
    if not redeem_announced.empty:
        sample_ra = [
            f"{r['code']}{r['name']}(最后交易:{str(r['last_trade_date'])[:10]})"
            for _, r in redeem_announced.head(8).iterrows()
        ]
        print("   已公告示例: " + ", ".join(sample_ra) + (" ..." if len(redeem_announced) > 8 else ""))

    elig_df = scored[scored["eligible"]].copy()
    dir_lbl = "反转低吸" if config.mom_direction < 0 else "正向追涨"
    print(
        f"\n🏆 【{config.name}】选债结果 "
        f"(全市场 {len(scored)} 只 -> 排雷后合格 {len(elig_df)} 只 | "
        f"权重 价{config.w_price:.3f}/溢{config.w_premium:.3f}/规{config.w_scale:.3f}/{dir_lbl}{config.w_momentum:.3f})"
    )
    print(f"   ★ 前 {config.top_n} 名 = 目标买入区 | 第 {config.top_n+1}~{config.buffer_rank} 名 = 持仓保留缓冲区")

    show_n = max(config.buffer_rank + 2, config.top_n + 8)
    disp = elig_df.head(show_n).copy()
    disp["区域"] = np.where(
        disp["rank"] <= config.top_n,
        "★买入",
        np.where(disp["rank"] <= config.buffer_rank, "○缓冲", "·观察"),
    )
    disp_tbl = pd.DataFrame({
        "名次": disp["rank"].astype(int),
        "区域": disp["区域"],
        "代码": disp["code"],
        "名称": disp["name"],
        "现价": disp["price"].map(lambda v: f"{v:.2f}"),
        "涨跌%": disp["pct_chg"].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "-"),
        "溢价%": disp["premium_pct"].map(lambda v: f"{v:.1f}"),
        "规模亿": disp["eff_scale"].map(lambda v: f"{v:.2f}"),
        "评级": disp["rating"].replace("", "-"),
        "剩余年": disp["remain_years"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-"),
        "成交万": disp["amount_wan"].map(lambda v: f"{v:,.0f}"),
        f"{config.mom_window}日%": disp["ret_window_pct"].map(lambda v: f"{v:+.1f}" if pd.notna(v) else "-"),
        "动量": disp["momentum"].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "-"),
        "强赎计数": disp["redeem_count_str"].replace("", "-"),
        "综合分": disp["score"].map(lambda v: f"{v:.3f}"),
    })
    print(disp_tbl.to_string(index=False))

    # 生成调仓清单（支持有无旧持仓）
    cur_holdings = _load_holdings(args.holdings, args.held)
    orders = build_rebalance_orders(scored, config, cur_holdings, exposure_ratio=rec_exp)
    mode_lbl = "增量调仓指令 (含缓冲区)" if cur_holdings else f"首次建仓建议 (总资金 {config.capital:,.0f} 元, 1手=10张)"
    print(f"\n📋 {mode_lbl}:")
    if orders.empty:
        print("  当前无待执行调仓指令（可能处于风控空仓状态）。")
    else:
        ord_disp = pd.DataFrame({
            "动作": orders["action"],
            "代码": orders["code"],
            "名称": orders["name"],
            "名次": orders["rank"].map(lambda v: f"{int(v)}" if pd.notna(v) else "-"),
            "参考价": orders["price"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-"),
            "现持(张)": orders["cur_zhang"],
            "目标(张)": orders["target_zhang"],
            "变动(张)": orders["delta_zhang"].map(lambda v: f"{v:+d}"),
            "变动(手)": (orders["delta_zhang"] // 10).map(lambda v: f"{v:+d}"),
            "预估金额": orders["est_amount"].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "-"),
            "说明": orders["note"],
        })
        print(ord_disp.to_string(index=False))
        total_target = orders[orders["target_zhang"] > 0]["est_amount"].sum()
        print(f"  -> 目标转债总市值约 {total_target:,.0f} 元 (占设定资金 {total_target / max(config.capital, 1):.1%}，剩余为整手零头现金)")
        target_codes = orders[orders["target_zhang"] > 0]["code"].tolist()
        kcb_cnt = sum(1 for c in target_codes if str(c).startswith("118"))
        cyb_cnt = sum(1 for c in target_codes if str(c).startswith("123"))
        if kcb_cnt or cyb_cnt:
            print(
                f"  ℹ️  权限提示: 目标持仓含科创板(118) {kcb_cnt} 只、创业板(123) {cyb_cnt} 只；"
                "若无对应权限，可加 --exclude-kcb / --exclude-cyb 重跑。"
            )

    if args.show_excluded > 0:
        ex_df = scored[~scored["eligible"]].head(args.show_excluded)
        print(f"\n🚫 被排雷剔除明细 (前 {len(ex_df)} 条):")
        print(ex_df[["code", "name", "price", "premium_pct", "eff_scale", "rating", "exclude_reason"]].to_string(index=False))

    out_dir = args.out_dir or os.path.join(PKG_DIR, "screen_outputs")
    os.makedirs(out_dir, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d")
    full_path = os.path.join(out_dir, f"cb_screen_{args.preset}_{tag}.csv")
    ord_path = os.path.join(out_dir, f"cb_orders_{args.preset}_{tag}.csv")
    scored.to_csv(full_path, index=False, encoding="utf-8-sig")
    orders.to_csv(ord_path, index=False, encoding="utf-8-sig")
    print(f"\n💾 已导出完整打分表 -> {full_path}")
    print(f"💾 已导出调仓指令表 -> {ord_path}")
    print("⚠️  下单前务必人工复核：昨日/当日是否新发【强赎公告】【评级下调】【立案/退市警示】公告。")
    print("=" * 96 + "\n")


if __name__ == "__main__":
    main()
