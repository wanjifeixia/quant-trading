#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可转债高弹性「三低 + 动量」策略参数配置模块
===========================================
所有排雷过滤阈值、因子权重、调仓规则与交易成本均集中在此管理，
支持通过预设风格（aggressive / balanced / momentum）快速切换并做横向对比。
"""

import re
from dataclasses import dataclass
from typing import Tuple

# 仅保留沪深公募可转债前缀（排除 1108/124/810 定向可转债及 132/120 可交换债）
PUBLIC_CB_PREFIXES: Tuple[str, ...] = ("110", "111", "113", "118", "123", "127", "128")
EXCLUDED_CB_PREFIXES: Tuple[str, ...] = ("1108",)

# 实盘默认剔除的低信用评级（回测默认不启用静态评级过滤，避免未来函数）
DEFAULT_EXCLUDED_RATINGS: Tuple[str, ...] = (
    "A-", "BBB+", "BBB", "BBB-",
    "BB+", "BB", "BB-",
    "B+", "B", "B-",
    "CCC", "CC", "C", "D",
)

_RATING_RE = re.compile(
    r"^(AAA|AA\+|AA-|AA|A\+|A-|A|BBB\+|BBB-|BBB|BB\+|BB-|BB|B\+|B-|B|CCC|CC|C|D)"
)


def normalize_rating(raw: str) -> str:
    """提取基础信用评级字母，避免 'A-sti' / 'BBB+sti' 等后缀绕过低评级过滤。"""
    s = str(raw or "").strip().upper()
    if not s or s == "NAN":
        return ""
    m = _RATING_RE.match(s)
    return m.group(1) if m else s


def is_public_cb_code(code: str) -> bool:
    """判断是否为沪深公募可转债 6 位代码。"""
    c = str(code).strip()
    if len(c) != 6 or not c.isdigit():
        return False
    if c.startswith(EXCLUDED_CB_PREFIXES):
        return False
    return c.startswith(PUBLIC_CB_PREFIXES)


@dataclass
class CBStrategyConfig:
    """可转债多因子轮动策略核心配置。"""

    # ---------- 策略预设名称 ----------
    name: str = "高弹性三低+动量"

    # ---------- 回测区间 ----------
    start_date: str = "2021-01-01"
    end_date: str = "2026-12-04"

    # ---------- 硬过滤排雷（生死线） ----------
    min_price: float = 92.0               # 转债价格下限（剔除深度违约/退市问题债）
    max_price: float = 155.0              # 转债价格上限（高弹性放宽至155，防极端泡沫妖债）
    min_premium_pct: float = -20.0        # 溢价率下限（防异常脏数据）
    max_premium_pct: float = 70.0         # 溢价率上限（剔除纯债化、无股性的高溢价债）
    max_scale_yi: float = 50.0            # 规模上限（亿元，剔除超大盘银行/周期慢债）
    min_stock_price: float = 2.5          # 正股不复权股价下限（防面值退市风险）
    min_remain_years: float = 0.5         # 剩余年限下限（年，剔除半年内到期债）
    min_listed_days: int = 5              # 上市天数下限（剔除新债首周异常波动）
    require_in_conversion: bool = True    # 是否要求已进入转股期
    conversion_grace_days: int = 0        # 允许距转股起始日提前几天纳入（0 = 必须已进入）
    exclude_redeem_notice: bool = True    # 剔除已公告强赎/到期赎回债
    redeem_lead_days: int = 0             # 仅用于压力测试：额外提前剔除天数（0 = 严格按公告日）
    exclude_kcb: bool = False             # True = 剔除 118xxx 科创板转债（需 50 万科创板权限）
    exclude_cyb: bool = False             # True = 剔除 123xxx 创业板转债（需 10 万创业板权限）

    # ---------- 实盘专属排雷（回测默认不启用静态字段防未来函数） ----------
    min_amount_wan: float = 500.0         # 实盘当日成交额下限（万元）
    max_redeem_count_warn: int = 12       # 强赎计数 >= 12/15 天且溢价率偏高时剔除/预警
    redeem_warn_premium_pct: float = 5.0  # 配合上面使用的溢价率阈值（%）
    use_rating_filter_in_backtest: bool = False  # 警告：东财评级为最新静态值，回测默认关闭！
    excluded_ratings: Tuple[str, ...] = DEFAULT_EXCLUDED_RATINGS

    # ---------- 因子权重（截面百分位排名加权，0=最优，1=最差） ----------
    w_price: float = 0.225                # 低价格权重
    w_premium: float = 0.300              # 低转股溢价率权重
    w_scale: float = 0.225                # 小规模权重
    w_momentum: float = 0.250             # 动量/反转因子权重（方向由 mom_direction 控制）

    # ---------- 动量 / 反转因子定义 ----------
    # 实证检验 (2021~2026, 含600只退市/强赎债, 严格lag=2):
    #   A股可转债 5~60 日正向动量呈显著负 Rank IC，而短期反转(-1, 分歧低吸)在样本内外均稳定为正。
    mom_direction: int = -1               # -1 = 反转低吸(近期回调越优); +1 = 正向追涨(近期涨幅越优)
    mom_window: int = 20                  # 动量/反转回看窗口（交易日）
    mom_skip_days: int = 0                # 跳过最近 K 个交易日
    mom_mode: str = "raw"                 # "raw"(区间涨跌幅), "sharpe"(收益/波动率), "slope"(斜率*R^2)
    mom_target: str = "bond"              # "bond"(转债), "stock"(转股价值), "blend"(各半)
    scale_source: str = "pit_or_issue"    # "pit_or_issue"(深市历史剩余/沪市发行) / "issue_only"

    # ---------- 持仓、调仓与缓冲区 ----------
    top_n: int = 10                       # 目标等权持仓只数
    buffer_rank: int = 18                 # 缓冲区排名（旧持仓未踩雷且仍在 buffer_rank 内不卖）
    rebalance_days: int = 10              # 调仓周期（交易日，10 ≈ 双周频，大幅降低换手与滑点）
    use_tranche: bool = False             # True = 资金分 rebalance_days 份错峰调仓，检验日期运气
    exec_lag: int = 1                     # 1 = T日尾盘14:55调仓(吃T->T+1); 2 = T日收盘信号,T+1收盘成交

    # ---------- 可选择时 / 避险开关 ----------
    market_ma_days: int = 0               # 等权转债指数均线过滤窗口（0 = 关闭；如 20/60）
    risk_off_ratio: float = 0.0           # 跌破均线时保留的转债仓位（0.0 = 全部切防守资产）
    defensive_annual_yield: float = 0.02  # 无国债ETF缓存时的防守年化收益（货基/短融约2%）
    max_median_price: float = 0.0         # 全市场中位数价格过热降仓线（0 = 关闭；如 135）
    overheat_ratio: float = 0.5           # 触发过热时保留的转债仓位

    # ---------- 交易成本（转债免印花税） ----------
    commission_rate: float = 0.0001       # 单边佣金率（万1）
    slippage_rate: float = 0.0010         # 单边滑点与买卖价差（千1，保守估计）
    min_commission: float = 0.0           # 单笔最低佣金（元，设为 5.0 可模拟“不免五”损耗）
    capital: float = 100000.0             # 模拟/实盘总资金（元）
    risk_free_rate: float = 0.02          # 无风险利率（计算夏普比率）

    # ---------- 路径 ----------
    cache_dir: str = "./cb_data_cache"
    etf_cache_dir: str = "../etf_momentum_backtest/etf_data_cache"
    defensive_etf_code: str = "511010"    # 国债 ETF（若本地存在缓存则直接复用）

    def validate(self) -> None:
        total_w = self.w_price + self.w_premium + self.w_scale + self.w_momentum
        if total_w <= 0:
            raise ValueError("因子权重之和必须 > 0")
        if self.top_n < 1:
            raise ValueError("top_n 必须 >= 1")
        if self.buffer_rank < self.top_n:
            self.buffer_rank = self.top_n
        if self.rebalance_days < 1:
            raise ValueError("rebalance_days 必须 >= 1")
        if self.exec_lag not in (1, 2):
            raise ValueError("exec_lag 仅支持 1 (尾盘调仓) 或 2 (次日收盘成交)")
        if self.mom_direction not in (-1, 1):
            raise ValueError("mom_direction 仅支持 -1 (反转低吸) 或 1 (正向追涨)")
        if self.mom_window < 3:
            raise ValueError("mom_window 必须 >= 3")
        if self.mom_skip_days < 0 or self.mom_skip_days >= self.mom_window - 1:
            raise ValueError("mom_skip_days 必须满足 0 <= skip < mom_window - 1")


def make_preset(preset: str, **overrides) -> CBStrategyConfig:
    """根据预设名称生成策略配置，并允许关键字覆盖任意参数。"""
    p = preset.lower().strip()
    if p == "aggressive":
        # 经 2021-2026 样本内外 & lag=2 验证：高弹性三低 + 20日回调反转低吸
        cfg = CBStrategyConfig(
            name="高弹性三低+反转",
            min_price=92.0,
            max_price=155.0,
            max_premium_pct=70.0,
            w_price=0.225,
            w_premium=0.300,
            w_scale=0.225,
            w_momentum=0.250,
            mom_direction=-1,
            mom_window=20,
            mom_skip_days=0,
            mom_mode="raw",
            mom_target="bond",
            top_n=10,
            buffer_rank=18,
            rebalance_days=10,
        )
    elif p == "balanced":
        cfg = CBStrategyConfig(
            name="高弹性纯三低",
            min_price=92.0,
            max_price=155.0,
            max_premium_pct=70.0,
            w_price=0.30,
            w_premium=0.40,
            w_scale=0.30,
            w_momentum=0.00,
            top_n=10,
            buffer_rank=18,
            rebalance_days=10,
        )
    elif p == "momentum":
        # 对照预设：三低 + 正向动量追涨（实证表现显著弱于反转低吸）
        cfg = CBStrategyConfig(
            name="三低+正动量(对照)",
            min_price=92.0,
            max_price=155.0,
            max_premium_pct=70.0,
            w_price=0.225,
            w_premium=0.300,
            w_scale=0.225,
            w_momentum=0.250,
            mom_direction=1,
            mom_window=20,
            mom_skip_days=1,
            mom_mode="sharpe",
            mom_target="bond",
            top_n=10,
            buffer_rank=18,
            rebalance_days=10,
        )
    elif p == "double_low":
        cfg = CBStrategyConfig(
            name="传统双低(对照)",
            min_price=92.0,
            max_price=135.0,
            max_premium_pct=60.0,
            max_scale_yi=9999.0,
            w_price=0.50,
            w_premium=0.50,
            w_scale=0.00,
            w_momentum=0.00,
            top_n=10,
            buffer_rank=18,
            rebalance_days=10,
        )
    else:
        raise ValueError(f"未知预设 '{preset}'，可选: aggressive / balanced / momentum / double_low")

    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.validate()
    return cfg
