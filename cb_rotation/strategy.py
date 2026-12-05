#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可转债高弹性「三低 + 动量」核心策略与回测引擎
=============================================
核心设计原则：
1. 严格无未来函数 (Point-in-Time)：
   - 历史强赎剔除严格按公告日 `redeem_notice_date` 生效；
   - 隐含正股股价用当日 `convert_value * convert_price / 100` 实时推算；
   - 回测默认不启用静态信用评级过滤，防止用违约后的最新评级反推历史；
   - 支持 `exec_lag=1` (T日尾盘14:55调仓) 与 `exec_lag=2` (T日收盘信号、T+1收盘成交)。
2. 真实撮合约束：
   - 组合权重在两次调仓之间随真实涨跌幅自然漂移（不假设免费的每日再平衡）；
   - 停牌期间不可买卖；2022-08-01 新规后触发 ±19.5% 涨跌停时限制买入/卖出；
   - 持仓债到达退市/摘牌前最后交易日时按当日真实收盘价强制平仓（不凭空消失）；
   - 单只仓位硬上限 `target_exposure / top_n`，合格标的不够时余仓自动切防守资产；
   - 支持模拟券商“不免五”（最低 5 元佣金）对小资金的真实磨损。
3. 回测与实盘共享同一套排雷与排名打分逻辑，消除研究/实盘口径偏差。
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CBStrategyConfig, normalize_rating


@dataclass
class PreparedPanels:
    """对齐后的历史面板矩阵 (index=交易日, columns=转债代码)。"""
    dates: pd.DatetimeIndex
    codes: List[str]
    close: pd.DataFrame
    convert_value: pd.DataFrame
    premium: pd.DataFrame
    eff_scale: pd.DataFrame
    implied_stock_price: pd.DataFrame
    traded: pd.DataFrame
    ret: pd.DataFrame
    listed_tdays: pd.DataFrame
    last_valid_pos: np.ndarray
    meta: pd.DataFrame
    market_index: pd.DataFrame


def prepare_panels(daily_df: pd.DataFrame, meta_df: pd.DataFrame) -> PreparedPanels:
    """将长表历史日线转换为对齐的二维矩阵，并构建全市场等权转债基准指数。"""
    df = daily_df.sort_values(["date", "code"]).drop_duplicates(subset=["date", "code"], keep="last")
    close = df.pivot(index="date", columns="code", values="close").sort_index()
    dates = close.index
    codes = list(close.columns)

    convert_value = df.pivot(index="date", columns="code", values="convert_value").reindex(index=dates, columns=codes)
    premium = df.pivot(index="date", columns="code", values="premium_pct").reindex(index=dates, columns=codes)
    eff_scale = df.pivot(index="date", columns="code", values="eff_scale").reindex(index=dates, columns=codes)
    implied_stock = df.pivot(index="date", columns="code", values="implied_stock_price").reindex(index=dates, columns=codes)

    traded = close.notna() & (close > 0)
    # 累计有效交易天数（用于剔除上市前 N 日新债畸形波动）
    listed_tdays = traded.astype(np.int32).cumsum()

    # 每只转债在样本内的最后有效交易日索引位置
    traded_arr = traded.to_numpy()
    rev_idx = np.argmax(traded_arr[::-1], axis=0)
    has_any = traded_arr.any(axis=0)
    last_valid_pos = np.where(has_any, len(dates) - 1 - rev_idx, -1)

    # 真实日收益率：先做严格在市期间的前向填充以便跨停牌日正确计算复牌收益，停牌日收益为 0
    close_ff = close.ffill()
    ret = close_ff.pct_change().fillna(0.0)
    # 尚未上市或已退市之后置 0
    row_pos = np.arange(len(dates))[:, None]
    alive_arr = (listed_tdays.to_numpy() >= 1) & (row_pos <= last_valid_pos[None, :])
    ret = ret.where(alive_arr, 0.0)
    # 上市首日收益率置 0（避免从 NaN 或前值产生噪声）
    ret = ret.where(listed_tdays.to_numpy() >= 2, 0.0)
    # 极端数据保护：若单日 close_ff 前值 <= 0 置 0
    ret = ret.replace([np.inf, -np.inf], 0.0)

    # 全市场公募转债等权基准指数（剔除上市首日，避免新债上市跳空扭曲）
    eq_mask = traded & (listed_tdays >= 2)
    eq_ret = ret.where(eq_mask).mean(axis=1).fillna(0.0)
    market_index = pd.DataFrame({
        "eq_ret": eq_ret,
        "eq_nav": (1.0 + eq_ret).cumprod(),
        "median_price": close.where(traded).median(axis=1),
        "avg_price": close.where(traded).mean(axis=1),
        "median_premium": premium.where(traded).median(axis=1),
        "active_count": traded.sum(axis=1),
    }, index=dates)

    meta_aligned = meta_df.drop_duplicates("code").set_index("code").reindex(codes)

    return PreparedPanels(
        dates=dates,
        codes=codes,
        close=close,
        convert_value=convert_value,
        premium=premium,
        eff_scale=eff_scale,
        implied_stock_price=implied_stock,
        traded=traded,
        ret=ret,
        listed_tdays=listed_tdays,
        last_valid_pos=last_valid_pos,
        meta=meta_aligned,
        market_index=market_index,
    )


def _vectorized_ols_slope_r2(price_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """向量化计算对数价格滚动线性回归 (年化斜率 * R^2)，比 rolling.apply 快两个数量级。"""
    log_p = np.log(price_df.where(price_df > 0)).to_numpy(dtype=np.float64)
    n_rows, n_cols = log_p.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window:
        return pd.DataFrame(out, index=price_df.index, columns=price_df.columns)

    x = np.arange(window, dtype=np.float64)
    x_dev = x - x.mean()
    ss_x = float(np.sum(x_dev ** 2))

    # 使用 sliding_window_view 批量计算 (n_rows-window+1, n_cols, window)
    win = np.lib.stride_tricks.sliding_window_view(log_p, window_shape=window, axis=0)
    # win shape: (m, n_cols, window)
    y_mean = np.mean(win, axis=2, keepdims=True)
    y_dev = win - y_mean
    s_xy = np.sum(y_dev * x_dev[None, None, :], axis=2)
    ss_y = np.sum(y_dev ** 2, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = s_xy / ss_x
        r2 = np.where(ss_y > 1e-16, (s_xy ** 2) / (ss_x * ss_y), 0.0)
        score = (np.exp(np.clip(slope * 252.0, -5.0, 5.0)) - 1.0) * r2
    out[window - 1 :] = score
    return pd.DataFrame(out, index=price_df.index, columns=price_df.columns)


def compute_momentum_series(price_df: pd.DataFrame, window: int, skip: int, mode: str) -> pd.DataFrame:
    """
    计算动量因子矩阵（越高代表趋势越强）。
    区间为 [t - window, t - skip]：skip=1 可有效避开单日暴涨追高后的隔日回调。
    """
    p = price_df.where(price_df > 0).ffill()
    eff_win = window - skip
    p_end = p.shift(skip) if skip > 0 else p

    if mode == "raw":
        mom = p_end / p.shift(window) - 1.0
    elif mode == "sharpe":
        log_ret = np.log(p / p.shift(1))
        log_ret_s = log_ret.shift(skip) if skip > 0 else log_ret
        roll_sum = log_ret_s.rolling(eff_win, min_periods=max(3, eff_win - 2)).sum()
        roll_std = log_ret_s.rolling(eff_win, min_periods=max(3, eff_win - 2)).std()
        # 加入小常数 0.005 避免极低波动僵尸债因分母趋近 0 霸榜
        mom = roll_sum / (roll_std * np.sqrt(eff_win) + 0.005)
    elif mode == "slope":
        mom = _vectorized_ols_slope_r2(p_end, eff_win)
    else:
        raise ValueError(f"不支持的 mom_mode: {mode}，可选 sharpe / raw / slope")

    # 未交易日保持 NaN，避免停牌债伪造动量
    return mom.where(price_df.notna())


def compute_momentum_panel(panels: PreparedPanels, config: CBStrategyConfig) -> pd.DataFrame:
    """根据 mom_target (bond / stock / blend) 计算综合动量面板。"""
    if config.mom_target == "bond":
        return compute_momentum_series(panels.close, config.mom_window, config.mom_skip_days, config.mom_mode)
    elif config.mom_target == "stock":
        # 采用转股价值（天然复权除息并反映下修带来的内生价值提升）
        return compute_momentum_series(panels.convert_value, config.mom_window, config.mom_skip_days, config.mom_mode)
    elif config.mom_target == "blend":
        mb = compute_momentum_series(panels.close, config.mom_window, config.mom_skip_days, config.mom_mode)
        ms = compute_momentum_series(panels.convert_value, config.mom_window, config.mom_skip_days, config.mom_mode)
        # 截面标准化后等权融合（用百分位避免量纲差异）
        return 0.5 * mb.rank(axis=1, pct=True) + 0.5 * ms.rank(axis=1, pct=True)
    raise ValueError(f"不支持的 mom_target: {config.mom_target}")


def build_eligible_and_ranks(
    panels: PreparedPanels,
    config: CBStrategyConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    执行严格 Point-in-Time 排雷硬过滤并计算截面综合排名。
    返回: (eligible_mask, composite_score, rank_int)
    """
    dates = panels.dates
    n_dates = len(dates)
    n_codes = len(panels.codes)
    date_ns = dates.to_numpy()[:, None]  # (T, 1)

    meta = panels.meta
    # 1. 基础价格、溢价率、规模、隐含正股价
    elig = (
        panels.traded
        & (panels.close >= config.min_price)
        & (panels.close <= config.max_price)
        & (panels.premium >= config.min_premium_pct)
        & (panels.premium <= config.max_premium_pct)
        & (panels.eff_scale > 0)
        & (panels.eff_scale <= config.max_scale_yi)
        & (panels.listed_tdays >= config.min_listed_days)
    )

    if config.min_stock_price > 0:
        isp = panels.implied_stock_price
        # 仅在可计算出有效隐含正股价时检验（缺失时不误杀，但低价债已被 min_price 拦住）
        elig = elig & (isp.isna() | (isp >= config.min_stock_price))

    # 2. 剩余年限过滤（严格相对当日 date 计算）
    exp_dates = meta["expire_date"].to_numpy()[None, :]
    remain_days = (exp_dates - date_ns) / np.timedelta64(1, "D")
    remain_ok = np.isnan(remain_days) | (remain_days >= config.min_remain_years * 365.25)
    elig = elig & pd.DataFrame(remain_ok, index=dates, columns=panels.codes)

    # 3. 转股期过滤
    if config.require_in_conversion:
        ts_dates = meta["transfer_start_date"].to_numpy()[None, :]
        grace = np.timedelta64(int(config.conversion_grace_days), "D")
        ts_ok = np.isnat(ts_dates) | (date_ns >= (ts_dates - grace))
        elig = elig & pd.DataFrame(ts_ok, index=dates, columns=panels.codes)

    # 4. 强赎/到期赎回公告过滤（严格按公告日生效，杜绝未来函数）
    if config.exclude_redeem_notice:
        rn_dates = meta["redeem_notice_date"].to_numpy()[None, :]
        lead = np.timedelta64(int(config.redeem_lead_days), "D")
        rn_ok = np.isnat(rn_dates) | (date_ns < (rn_dates - lead))
        elig = elig & pd.DataFrame(rn_ok, index=dates, columns=panels.codes)

    # 5. 板块权限过滤（科创板 118xxx / 创业板 123xxx）
    if config.exclude_kcb:
        ok_kcb = np.array([not c.startswith("118") for c in panels.codes], dtype=bool)[None, :]
        elig = elig & pd.DataFrame(np.broadcast_to(ok_kcb, (n_dates, n_codes)), index=dates, columns=panels.codes)
    if config.exclude_cyb:
        ok_cyb = np.array([not c.startswith("123") for c in panels.codes], dtype=bool)[None, :]
        elig = elig & pd.DataFrame(np.broadcast_to(ok_cyb, (n_dates, n_codes)), index=dates, columns=panels.codes)

    # 6. （可选，默认关闭）静态信用评级过滤
    if config.use_rating_filter_in_backtest:
        norm_r = meta["rating"].fillna("").map(normalize_rating)
        bad_rating = norm_r.isin(set(config.excluded_ratings)).to_numpy()[None, :]
        elig = elig & pd.DataFrame(~np.broadcast_to(bad_rating, (n_dates, n_codes)), index=dates, columns=panels.codes)

    # 7. 动量/反转因子（若权重 > 0，要求因子值有效）
    if config.w_momentum > 0:
        mom = compute_momentum_panel(panels, config)
        elig = elig & mom.notna()
    else:
        mom = pd.DataFrame(0.0, index=dates, columns=panels.codes)

    # 8. 截面百分位排名（0 = 最优，1 = 最差）
    r_price = panels.close.where(elig).rank(axis=1, ascending=True, pct=True)
    r_prem = panels.premium.where(elig).rank(axis=1, ascending=True, pct=True)
    r_scale = panels.eff_scale.where(elig).rank(axis=1, ascending=True, pct=True)
    if config.w_momentum > 0:
        # mom_direction == -1 (反转低吸): 近期涨幅越小(ascending=True)排名越靠前
        # mom_direction == +1 (正向追涨): 近期涨幅越大(ascending=False)排名越靠前
        r_mom = mom.where(elig).rank(axis=1, ascending=(config.mom_direction < 0), pct=True)
    else:
        r_mom = 0.0

    total_w = config.w_price + config.w_premium + config.w_scale + config.w_momentum
    score = (
        config.w_price * r_price
        + config.w_premium * r_prem
        + config.w_scale * r_scale
        + config.w_momentum * r_mom
    ) / total_w
    score = score.where(elig)
    rank_int = score.rank(axis=1, ascending=True, method="first")
    return elig, score, rank_int


def _compute_target_exposure(market_index: pd.DataFrame, config: CBStrategyConfig) -> np.ndarray:
    """计算每日收盘观察到的目标转债总仓位（0~1），余仓自动切入防守资产。"""
    exp = np.ones(len(market_index), dtype=np.float64)
    if config.market_ma_days > 0:
        ma = market_index["eq_nav"].rolling(config.market_ma_days, min_periods=config.market_ma_days).mean()
        below = (market_index["eq_nav"] < ma).fillna(False).to_numpy()
        exp = np.where(below, np.minimum(exp, config.risk_off_ratio), exp)
    if config.max_median_price > 0:
        hot = (market_index["median_price"] > config.max_median_price).fillna(False).to_numpy()
        exp = np.where(hot, np.minimum(exp, config.overheat_ratio), exp)
    return exp


def _simulate_single_schedule(
    panels: PreparedPanels,
    elig_arr: np.ndarray,
    rank_arr: np.ndarray,
    target_exp_arr: np.ndarray,
    defensive_ret_arr: np.ndarray,
    config: CBStrategyConfig,
    start_pos: int,
    offset: int = 0,
    record_logs: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
    """
    模拟单一调仓日程的逐日净值、收益、换手与持仓权重（含自然权重漂移、缓冲区、涨跌停/停牌限制与强平退市）。
    时序说明：
      - 若 exec_lag == 1 (尾盘14:55调仓)：在第 t 天收盘基于第 t 天信号执行调仓，影响第 t+1 天收益。
      - 若 exec_lag == 2 (次日收盘成交)：在第 t 天收盘基于第 t-1 天信号执行调仓，影响第 t+1 天收益。
    """
    n_dates = len(panels.dates)
    n_codes = len(panels.codes)
    ret_arr = panels.ret.to_numpy(dtype=np.float64)
    traded_arr = panels.traded.to_numpy(dtype=bool)
    last_valid = panels.last_valid_pos
    # 2022-08-01 起沪深非首日可转债实行 ±20% 涨跌幅限制
    limit_active = np.asarray(panels.dates >= pd.Timestamp("2022-08-01"), dtype=bool)

    sig_shift = config.exec_lag - 1  # 0 => 同日尾盘; 1 => 前一日收盘信号
    single_cost = config.commission_rate + config.slippage_rate
    top_n = config.top_n
    buf_rank = config.buffer_rank
    rebal_step = config.rebalance_days

    w = np.zeros(n_codes, dtype=np.float64)
    w_def = 1.0
    nav = 1.0
    nav_gross = 1.0

    net_rets = np.zeros(n_dates, dtype=np.float64)
    gross_rets = np.zeros(n_dates, dtype=np.float64)
    turnovers = np.zeros(n_dates, dtype=np.float64)
    cb_exposures = np.zeros(n_dates, dtype=np.float64)
    sh_shares = np.zeros(n_dates, dtype=np.float64)
    is_sh = np.array([c.startswith("11") for c in panels.codes], dtype=bool)
    rebal_logs: List[dict] = []

    for t in range(start_pos, n_dates):
        # 1. 当日收益（由 t-1 收盘后持有的权重决定）
        day_gross = float(np.dot(w, ret_arr[t]) + w_def * defensive_ret_arr[t])
        gross_rets[t] = day_gross
        cb_exp_today = float(w.sum())
        cb_exposures[t] = cb_exp_today
        sh_shares[t] = float(w[is_sh].sum() / cb_exp_today) if cb_exp_today > 1e-6 else np.nan

        # 权重随真实涨跌幅自然漂移
        denom = 1.0 + day_gross
        if denom > 1e-9:
            w = w * (1.0 + ret_arr[t]) / denom
            w_def = w_def * (1.0 + defensive_ret_arr[t]) / denom
        else:
            w[:] = 0.0
            w_def = 1.0

        nav_gross *= max(denom, 1e-9)
        nav_before_cost = nav * max(denom, 1e-9)

        # 2. 在第 t 天收盘检查是否需要强制平仓即将退市/摘牌的持仓债
        forced_cost = 0.0
        forced_turn = 0.0
        for idx in np.flatnonzero(w > 1e-8):
            if t >= last_valid[idx]:
                sell_w = w[idx]
                w[idx] = 0.0
                w_def += sell_w
                forced_turn += sell_w
                if config.min_commission > 0:
                    order_val = sell_w * config.capital * nav_before_cost
                    comm = max(order_val * config.commission_rate, config.min_commission) / max(config.capital * nav_before_cost, 1e-6)
                    forced_cost += comm + sell_w * config.slippage_rate
                else:
                    forced_cost += sell_w * single_cost

        # 3. 若 t 为计划调仓日（且最后一天不再无谓调仓），执行缓冲区调仓
        trade_cost = forced_cost
        trade_turn = forced_turn
        sig_t = t - sig_shift
        if t < n_dates - 1 and sig_t >= 0 and ((t - start_pos + offset) % rebal_step == 0):
            t_exp = float(target_exp_arr[sig_t])
            elig_s = elig_arr[sig_t]
            rank_s = rank_arr[sig_t]
            traded_exec = traded_arr[t]
            ret_exec = ret_arr[t]
            is_lim = limit_active[t]

            held_idx = np.flatnonzero(w > 1e-8)
            locked_idx = []   # 停牌或跌停卖不掉，强制锁定原权重
            kept_idx = []     # 仍在缓冲区内且未踩雷，继续保留

            for idx in held_idx:
                cannot_sell = (not traded_exec[idx]) or (is_lim and ret_exec[idx] <= -0.195)
                if cannot_sell:
                    locked_idx.append(idx)
                elif t_exp > 1e-6 and elig_s[idx] and rank_s[idx] <= buf_rank and t < last_valid[idx]:
                    kept_idx.append(idx)

            # 若目标总仓位为 0（风控空仓），仅保留卖不掉的锁仓债
            slots_for_flex = max(0, top_n - len(locked_idx))
            # 保留区按排名排序，若超出名额则只留更靠前的
            if len(kept_idx) > slots_for_flex:
                kept_idx.sort(key=lambda i: rank_s[i])
                kept_idx = kept_idx[:slots_for_flex]

            need_new = max(0, slots_for_flex - len(kept_idx)) if t_exp > 1e-6 else 0
            selected_set = set(locked_idx) | set(kept_idx)
            new_idx = []
            if need_new > 0:
                cand = np.flatnonzero(elig_s & traded_exec & (t < last_valid))
                # 排除已选和当日涨停买不进的债
                cand_filtered = [
                    int(i) for i in cand
                    if (int(i) not in selected_set) and not (is_lim and ret_exec[i] >= 0.195)
                ]
                cand_filtered.sort(key=lambda i: rank_s[i])
                new_idx = cand_filtered[:need_new]

            target_w = np.zeros(n_codes, dtype=np.float64)
            locked_w_sum = 0.0
            for idx in locked_idx:
                target_w[idx] = w[idx]
                locked_w_sum += w[idx]

            active_pick = kept_idx + new_idx
            if active_pick and t_exp > locked_w_sum:
                # 单只硬上限 = t_exp / top_n，防止合格债极少时过度集中
                per_bond = min(t_exp / top_n, (t_exp - locked_w_sum) / len(active_pick))
                for idx in active_pick:
                    target_w[idx] = per_bond

            # 避免对继续持有的标的小幅漂移 (< 1.5%) 反复零碎补仓/减仓造成无谓佣金
            for idx in kept_idx:
                if abs(target_w[idx] - w[idx]) < 0.015 and target_w.sum() - target_w[idx] + w[idx] <= 1.0:
                    target_w[idx] = w[idx]

            delta = np.abs(target_w - w)
            rebal_turn = float(delta.sum())
            if config.min_commission > 0:
                port_val = max(config.capital * nav_before_cost, 1e-6)
                changed = np.flatnonzero(delta > 1e-6)
                c_sum = 0.0
                for idx in changed:
                    ov = delta[idx] * port_val
                    c_sum += max(ov * config.commission_rate, config.min_commission) / port_val + delta[idx] * config.slippage_rate
                rebal_cost = c_sum
            else:
                rebal_cost = rebal_turn * single_cost

            if record_logs and (rebal_turn > 1e-6 or len(rebal_logs) == 0):
                bought = [panels.codes[i] for i in new_idx]
                sold = [panels.codes[i] for i in held_idx if target_w[i] <= 1e-8]
                holdings_list = [panels.codes[i] for i in np.flatnonzero(target_w > 1e-8)]
                rebal_logs.append({
                    "date": panels.dates[t],
                    "signal_date": panels.dates[sig_t],
                    "n_holdings": len(holdings_list),
                    "cb_exposure": float(target_w.sum()),
                    "turnover": rebal_turn,
                    "eligible_count": int(elig_s.sum()),
                    "median_price": float(panels.market_index["median_price"].iloc[sig_t]),
                    "bought": ",".join(bought),
                    "sold": ",".join(sold),
                    "holdings": ",".join(holdings_list),
                    "nav": nav_before_cost * (1.0 - rebal_cost),
                })

            w = target_w
            w_def = max(0.0, 1.0 - float(w.sum()))
            trade_turn += rebal_turn
            trade_cost += rebal_cost

        turnovers[t] = trade_turn
        net_step = denom * (1.0 - trade_cost) - 1.0
        net_rets[t] = net_step
        nav *= max(1.0 + net_step, 1e-9)

    return net_rets, gross_rets, turnovers, cb_exposures, sh_shares, rebal_logs


def run_cb_backtest(
    panels: PreparedPanels,
    config: CBStrategyConfig,
    defensive_ret: Optional[pd.Series] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    运行完整可转债多因子轮动回测。
    返回: (daily_result_df, rebalance_logs_df)
    """
    config.validate()
    dates = panels.dates
    start_ts = pd.Timestamp(config.start_date)
    start_pos = int(dates.searchsorted(start_ts))
    # 确保至少完成动量窗口预热
    min_warm = config.mom_window + 2 if config.w_momentum > 0 else 2
    start_pos = max(start_pos, min_warm)
    if start_pos >= len(dates) - 5:
        raise ValueError("有效回测交易日过少，请检查 start_date / end_date 配置")

    if defensive_ret is None:
        daily_rf = (1.0 + config.defensive_annual_yield) ** (1.0 / 252.0) - 1.0
        def_arr = np.full(len(dates), daily_rf, dtype=np.float64)
    else:
        def_arr = defensive_ret.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)

    elig, _, rank_int = build_eligible_and_ranks(panels, config)
    elig_arr = elig.to_numpy(dtype=bool)
    rank_arr = rank_int.fillna(1e9).to_numpy(dtype=np.float64)
    target_exp_arr = _compute_target_exposure(panels.market_index, config)

    if config.use_tranche and config.rebalance_days > 1:
        k_n = config.rebalance_days
        net_sum = np.zeros(len(dates), dtype=np.float64)
        gross_sum = np.zeros(len(dates), dtype=np.float64)
        turn_sum = np.zeros(len(dates), dtype=np.float64)
        exp_sum = np.zeros(len(dates), dtype=np.float64)
        sh_list = []
        logs: List[dict] = []
        for k in range(k_n):
            nr, gr, tr, ex, sh, lg = _simulate_single_schedule(
                panels, elig_arr, rank_arr, target_exp_arr, def_arr, config,
                start_pos=start_pos, offset=k, record_logs=(k == 0),
            )
            net_sum += nr
            gross_sum += gr
            turn_sum += tr
            exp_sum += ex
            sh_list.append(sh)
            if k == 0:
                logs = lg
        net_rets = net_sum / k_n
        gross_rets = gross_sum / k_n
        turnovers = turn_sum / k_n
        cb_exp = exp_sum / k_n
        sh_stack = np.vstack(sh_list)
        valid_cnt = np.sum(~np.isnan(sh_stack), axis=0)
        sh_share = np.where(valid_cnt > 0, np.nansum(sh_stack, axis=0) / np.maximum(valid_cnt, 1), np.nan)
    else:
        net_rets, gross_rets, turnovers, cb_exp, sh_share, logs = _simulate_single_schedule(
            panels, elig_arr, rank_arr, target_exp_arr, def_arr, config,
            start_pos=start_pos, offset=0, record_logs=True,
        )

    idx_slice = dates[start_pos:]
    eq_ret = panels.market_index["eq_ret"].to_numpy()[start_pos:]
    res = pd.DataFrame({
        "strat_net_ret": net_rets[start_pos:],
        "strat_gross_ret": gross_rets[start_pos:],
        "bench_eq_ret": eq_ret,
        "defensive_ret": def_arr[start_pos:],
        "turnover": turnovers[start_pos:],
        "cb_exposure": cb_exp[start_pos:],
        "sh_share": sh_share[start_pos:],
        "eligible_count": elig_arr[start_pos:].sum(axis=1),
        "median_price": panels.market_index["median_price"].to_numpy()[start_pos:],
        "median_premium": panels.market_index["median_premium"].to_numpy()[start_pos:],
        "active_count": panels.market_index["active_count"].to_numpy()[start_pos:],
    }, index=idx_slice)

    res["strat_nav"] = (1.0 + res["strat_net_ret"]).cumprod()
    res["strat_gross_nav"] = (1.0 + res["strat_gross_ret"]).cumprod()
    res["bench_eq_nav"] = (1.0 + res["bench_eq_ret"]).cumprod()
    res["strat_dd"] = res["strat_nav"] / res["strat_nav"].cummax() - 1.0
    res["bench_eq_dd"] = res["bench_eq_nav"] / res["bench_eq_nav"].cummax() - 1.0

    logs_df = pd.DataFrame(logs)
    return res, logs_df


def evaluate_metrics(nav: pd.Series, daily_ret: pd.Series, rf: float = 0.02) -> Dict[str, float]:
    """计算标准量化绩效指标。"""
    n = len(nav)
    years = max(n / 252.0, 1e-6)
    total_ret = float(nav.iloc[-1] - 1.0)
    cagr = float(nav.iloc[-1] ** (1.0 / years) - 1.0) if nav.iloc[-1] > 0 else -1.0
    vol = float(daily_ret.std() * np.sqrt(252.0))
    excess = daily_ret - rf / 252.0
    sharpe = float(excess.mean() * 252.0 / vol) if vol > 1e-12 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < -1e-9 else 0.0
    downside = daily_ret[daily_ret < 0].std() * np.sqrt(252.0)
    sortino = float(excess.mean() * 252.0 / downside) if downside and downside > 1e-12 else 0.0
    active = daily_ret[daily_ret != 0]
    win_rate = float((active > 0).mean()) if len(active) > 0 else 0.0
    # 周胜率
    weekly = (1.0 + daily_ret).resample("W").prod() - 1.0
    w_win = float((weekly > 0).mean()) if len(weekly) > 0 else 0.0
    return {
        "total_ret": total_ret,
        "cagr": cagr,
        "vol": vol,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "daily_win": win_rate,
        "weekly_win": w_win,
    }


def _parse_redeem_count(text: str) -> Tuple[int, int]:
    """解析集思录强赎天计数，如 '17/15 | 30' -> (17, 15)，无计数返回 (0, 15)。"""
    if not text:
        return 0, 15
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(text))
    if not m:
        return 0, 15
    return int(m.group(1)), int(m.group(2))


def score_live_snapshot(
    snap_df: pd.DataFrame,
    recent_daily: pd.DataFrame,
    config: CBStrategyConfig,
) -> pd.DataFrame:
    """
    对实盘最新截面执行严格排雷与「三低 + 动量」打分（与回测完全同源）。
    """
    df = snap_df.copy()

    # 1. 利用近期历史日线 + 当日实时价计算每只债的最新动量因子
    if recent_daily is not None and not recent_daily.empty:
        hist_close = recent_daily.pivot(index="date", columns="code", values="close").sort_index()
        hist_cv = recent_daily.pivot(index="date", columns="code", values="convert_value").sort_index()
        # 如果最新实时价日期晚于历史表最后一天，追加为最新一行
        today = pd.Timestamp.now().normalize()
        last_hist = hist_close.index.max()
        live_price_s = df.set_index("code")["price"]
        live_cv_s = df.set_index("code")["convert_value"]
        if today > last_hist:
            # 仅在有有效实时价且非休市重复数据时更新（周末运行也能无缝用周五收盘价）
            if (df["amount_wan"] > 0).sum() > 20:
                new_close = live_price_s.reindex(hist_close.columns)
                # 判断是否与最后一行收盘价完全一致（避免休市日重复追加一天稀释动量）
                common = new_close.dropna().index.intersection(hist_close.columns)
                if len(common) > 20:
                    diff_ratio = (new_close[common] - hist_close.iloc[-1][common]).abs().mean()
                    if diff_ratio > 0.02:
                        hist_close.loc[today] = new_close
                        hist_cv.loc[today] = live_cv_s.reindex(hist_cv.columns)

        mb = compute_momentum_series(hist_close, config.mom_window, config.mom_skip_days, config.mom_mode).iloc[-1]
        ms = compute_momentum_series(hist_cv, config.mom_window, config.mom_skip_days, config.mom_mode).iloc[-1]
        ret_n = (hist_close.iloc[-1] / hist_close.shift(config.mom_window).iloc[-1] - 1.0) * 100.0
        vol_n = (np.log(hist_close / hist_close.shift(1)).tail(config.mom_window).std() * np.sqrt(252.0)) * 100.0

        df["mom_bond"] = df["code"].map(mb)
        df["mom_stock"] = df["code"].map(ms)
        df["ret_window_pct"] = df["code"].map(ret_n)
        df["ann_vol_pct"] = df["code"].map(vol_n)
        if config.mom_target == "bond":
            df["momentum"] = df["mom_bond"]
        elif config.mom_target == "stock":
            df["momentum"] = df["mom_stock"]
        else:
            df["momentum"] = 0.5 * df["mom_bond"].rank(pct=True) + 0.5 * df["mom_stock"].rank(pct=True)
    else:
        df["momentum"] = np.nan
        df["ret_window_pct"] = np.nan
        df["ann_vol_pct"] = np.nan

    # 2. 逐只记录剔除原因（方便实盘人工复核）
    today = pd.Timestamp.now().normalize()
    excl_ratings = set(config.excluded_ratings)
    reasons = []
    rc_nums = []
    for _, row in df.iterrows():
        rs = []
        name = str(row.get("name", ""))
        sname = str(row.get("stock_name", ""))
        rstatus = str(row.get("redeem_status", ""))
        rc_str = str(row.get("redeem_count_str", ""))
        rc_cur, rc_req = _parse_redeem_count(rc_str)
        rc_nums.append(rc_cur)

        price = row.get("price", np.nan)
        prem = row.get("premium_pct", np.nan)
        scale = row.get("eff_scale", np.nan)
        sprice = row.get("stock_price", np.nan)
        ry = row.get("remain_years", np.nan)
        amt = row.get("amount_wan", 0.0)
        rating = str(row.get("rating", "")).strip()
        ts_dt = row.get("transfer_start_date", pd.NaT)
        rn_dt = row.get("redeem_notice_date", pd.NaT)
        lt_dt = row.get("last_trade_date", pd.NaT)

        if "已公告强赎" in rstatus or "公告实施强赎" in rstatus or pd.notna(lt_dt) and (lt_dt - today).days <= 30:
            rs.append("已公告强赎/临近最后交易日")
        elif pd.notna(rn_dt) and rn_dt <= today and "不强赎" not in rstatus:
            rs.append("强赎/到期赎回公告")
        elif (
            "不强赎" not in rstatus
            and rc_cur >= config.max_redeem_count_warn
            and pd.notna(prem)
            and prem > config.redeem_warn_premium_pct
        ):
            rs.append(f"临近强赎({rc_cur}/{rc_req})且高溢价")

        code_str = str(row.get("code", "")).strip()
        if config.exclude_kcb and code_str.startswith("118"):
            rs.append("科创板转债(需50万权限)")
        if config.exclude_cyb and code_str.startswith("123"):
            rs.append("创业板转债(需10万权限)")
        if "ST" in sname.upper() or "退" in sname or "退" in name:
            rs.append("正股ST/退市风险")
        base_rating = normalize_rating(rating)
        if base_rating and base_rating in excl_ratings:
            rs.append(f"低评级({rating})")
        if pd.isna(price) or price <= 0:
            rs.append("无有效价格")
        else:
            if price < config.min_price:
                rs.append(f"低价雷(<{config.min_price:.0f})")
            if price > config.max_price:
                rs.append(f"超价格上限(>{config.max_price:.0f})")
        if pd.isna(prem) or prem < config.min_premium_pct or prem > config.max_premium_pct:
            rs.append(f"溢价率越界(>{config.max_premium_pct:.0f}%)")
        if pd.isna(scale) or scale <= 0 or scale > config.max_scale_yi:
            rs.append(f"规模超限(>{config.max_scale_yi:.0f}亿)")
        if pd.notna(sprice) and sprice < config.min_stock_price:
            rs.append(f"正股低价(<{config.min_stock_price:.1f}元)")
        if pd.notna(ry) and ry < config.min_remain_years:
            rs.append(f"临近到期(<{config.min_remain_years:.1f}年)")
        if config.require_in_conversion and pd.notna(ts_dt):
            if today < ts_dt - pd.Timedelta(days=config.conversion_grace_days):
                rs.append("未进转股期")
        if amt < config.min_amount_wan:
            rs.append(f"成交额不足(<{config.min_amount_wan:.0f}万)")
        if config.w_momentum > 0 and pd.isna(row.get("momentum", np.nan)):
            rs.append("历史动量不足")

        reasons.append("; ".join(rs))

    df["redeem_days_cur"] = rc_nums
    df["exclude_reason"] = reasons
    df["eligible"] = df["exclude_reason"] == ""

    # 3. 截面百分位打分（仅在合格池内）
    elig = df["eligible"]
    r_p = df.loc[elig, "price"].rank(ascending=True, pct=True)
    r_pr = df.loc[elig, "premium_pct"].rank(ascending=True, pct=True)
    r_sc = df.loc[elig, "eff_scale"].rank(ascending=True, pct=True)
    r_mo = (
        df.loc[elig, "momentum"].rank(ascending=(config.mom_direction < 0), pct=True)
        if config.w_momentum > 0
        else 0.0
    )
    tot_w = config.w_price + config.w_premium + config.w_scale + config.w_momentum

    df["rank_price_pct"] = r_p
    df["rank_prem_pct"] = r_pr
    df["rank_scale_pct"] = r_sc
    df["rank_mom_pct"] = r_mo if isinstance(r_mo, pd.Series) else np.nan
    df["score"] = np.nan
    df.loc[elig, "score"] = (
        config.w_price * r_p
        + config.w_premium * r_pr
        + config.w_scale * r_sc
        + config.w_momentum * r_mo
    ) / tot_w
    df["rank"] = df["score"].rank(ascending=True, method="first")

    return df.sort_values(["eligible", "rank", "price"], ascending=[False, True, True]).reset_index(drop=True)


def build_rebalance_orders(
    scored_df: pd.DataFrame,
    config: CBStrategyConfig,
    current_holdings: Optional[Dict[str, int]] = None,
    exposure_ratio: float = 1.0,
) -> pd.DataFrame:
    """
    结合缓冲区规则与 1手=10张 整手约束，生成实盘调仓指令表。
    current_holdings: {转债代码: 当前持有张数}（例如 {'123001': 100} 表示 10 手 = 100 张）
    """
    cur = {str(k).strip().zfill(6): int(v) for k, v in (current_holdings or {}).items() if int(v) > 0}
    lookup = scored_df.set_index("code")

    kept = []
    forced_sell = []
    buffer_sell = []

    for code, qty in cur.items():
        if code not in lookup.index:
            forced_sell.append((code, qty, "不在当前在市列表(请核查强赎/退市)"))
            continue
        row = lookup.loc[code]
        if not bool(row["eligible"]):
            forced_sell.append((code, qty, f"触发排雷: {row['exclude_reason']}"))
        elif exposure_ratio <= 1e-6:
            buffer_sell.append((code, qty, "风控空仓信号"))
        elif pd.notna(row["rank"]) and row["rank"] <= config.buffer_rank:
            kept.append((code, float(row["rank"]), qty))
        else:
            buffer_sell.append((code, qty, f"跌出缓冲区(当前第{int(row['rank'])}名 > {config.buffer_rank})"))

    kept.sort(key=lambda x: x[1])
    if len(kept) > config.top_n:
        for code, rk, qty in kept[config.top_n :]:
            buffer_sell.append((code, qty, f"超出持仓上限(保留前{config.top_n}名, 第{int(rk)}名)"))
        kept = kept[: config.top_n]

    kept_codes = {x[0] for x in kept}
    need_new = max(0, config.top_n - len(kept)) if exposure_ratio > 1e-6 else 0
    cand_df = scored_df[scored_df["eligible"] & (~scored_df["code"].isin(kept_codes))].head(need_new)

    per_budget = config.capital * exposure_ratio / config.top_n
    rows = []

    for code, qty, reason in forced_sell:
        p = float(lookup.loc[code, "price"]) if code in lookup.index and pd.notna(lookup.loc[code, "price"]) else np.nan
        name = str(lookup.loc[code, "name"]) if code in lookup.index else "-"
        rows.append({
            "action": "强制卖出(排雷)",
            "code": code, "name": name, "rank": np.nan,
            "price": p, "cur_zhang": qty, "target_zhang": 0,
            "delta_zhang": -qty, "est_amount": qty * p if pd.notna(p) else np.nan,
            "note": reason,
        })

    for code, qty, reason in buffer_sell:
        row = lookup.loc[code]
        p = float(row["price"])
        rows.append({
            "action": "轮出卖出",
            "code": code, "name": str(row["name"]), "rank": row["rank"],
            "price": p, "cur_zhang": qty, "target_zhang": 0,
            "delta_zhang": -qty, "est_amount": qty * p,
            "note": reason,
        })

    for code, rk, qty in kept:
        row = lookup.loc[code]
        p = float(row["price"])
        # 按 10 张 (1 手) 四舍五入
        target_zhang = max(10, int(round(per_budget / (p * 10.0))) * 10) if p > 0 else qty
        delta = target_zhang - qty
        act = "继续持有" if abs(delta * p) < per_budget * 0.25 else ("加仓再平衡" if delta > 0 else "减仓再平衡")
        rows.append({
            "action": act,
            "code": code, "name": str(row["name"]), "rank": rk,
            "price": p, "cur_zhang": qty, "target_zhang": target_zhang if act != "继续持有" else qty,
            "delta_zhang": delta if act != "继续持有" else 0,
            "est_amount": (target_zhang if act != "继续持有" else qty) * p,
            "note": f"缓冲区内保留 (溢价{row['premium_pct']:.1f}% | 规模{row['eff_scale']:.1f}亿)",
        })

    for _, row in cand_df.iterrows():
        p = float(row["price"])
        hands = max(1, int(per_budget // (p * 10.0))) if p > 0 else 0
        target_zhang = hands * 10
        rows.append({
            "action": "新晋买入",
            "code": str(row["code"]), "name": str(row["name"]), "rank": row["rank"],
            "price": p, "cur_zhang": 0, "target_zhang": target_zhang,
            "delta_zhang": target_zhang, "est_amount": target_zhang * p,
            "note": f"溢价{row['premium_pct']:.1f}% | 规模{row['eff_scale']:.1f}亿 | {config.mom_window}日{row.get('ret_window_pct', np.nan):+.1f}%",
        })

    return pd.DataFrame(rows)
