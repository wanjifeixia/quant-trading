#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可转债数据拉取与本地缓存模块
============================
数据源说明：
1. 历史回测数据（含已退市、已强赎、已违约转债，无幸存者偏差）：
   - 东财公开数据中心 `RPT_BOND_CB_LIST`：全市场历史+在市可转债基础元数据
     （上市日、退市日、到期日、转股起始日、发行规模、强赎公告日、强赎执行价等）
   - 东财公开数据中心 `RPTA_WEB_KZZ_LS`：全市场逐日收盘价、转股价值、转股溢价率、
     当日真实转股价（含历次下修/除权）、纯债价值、深市历史剩余份额 (SYFE)
   - 按自然年缓存为 `.csv.gz`，避免重复拉取；内置 `--demo` 离线仿真生成器。
2. 实盘最新截面数据（用于每日/每周选债）：
   - 集思录强赎表 (`ak.bond_cb_redeem_jsl`)：全市场在市转债精确【剩余规模】(含沪深)、
     【强赎状态】、【强赎天计数】、转股起始日、到期日、正股价、转股价
   - 新浪实时行情 (`ak.bond_zh_hs_cov_spot`)：实时现价、涨跌幅、成交额、成交量
   - 集思录等权指数 (`ak.bond_cb_index_jsl`)：市场温度、中位数价格、中位数溢价率
   - 东财近 60 日历史日线：用于计算实盘个债动量与波动率
   - （可选）若提供集思录 cookie，可自动融合 `ak.bond_cb_jsl(cookie=...)`
"""

import glob
import os
import time
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from .config import CBStrategyConfig, is_public_cb_code

EM_API_URL = "https://datacenter-web.eastmoney.com/api/data/get"
EM_TOKEN = "894050c76af8597a853f5b408b759f5d"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://data.eastmoney.com/",
}


def _em_get_all_pages(
    session: requests.Session,
    params: Dict[str, str],
    page_size: int = 5000,
    max_retries: int = 4,
    sleep_sec: float = 0.08,
    verbose_label: str = "",
) -> pd.DataFrame:
    """分页拉取东财 datacenter-web 公开接口并合并为 DataFrame。"""
    p = dict(params)
    p["ps"] = str(page_size)
    p["p"] = "1"
    p.setdefault("token", EM_TOKEN)
    p.setdefault("source", "WEB")

    rows = []
    total_pages = 1
    page = 1
    while page <= total_pages:
        p["p"] = str(page)
        last_err = None
        for attempt in range(max_retries):
            try:
                resp = session.get(EM_API_URL, params=p, headers=HTTP_HEADERS, timeout=20)
                resp.raise_for_status()
                payload = resp.json()
                res = payload.get("result")
                if res is None:
                    # 无记录时东财返回 result=None 且 code=9201
                    if payload.get("code") == 9201:
                        return pd.DataFrame()
                    raise RuntimeError(f"东财接口返回异常: {payload.get('message')} (code={payload.get('code')})")
                if page == 1:
                    total_pages = int(res.get("pages", 1))
                batch = res.get("data") or []
                rows.extend(batch)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(0.6 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"拉取 {verbose_label or params.get('type')} 第 {page} 页失败: {last_err}") from last_err
        if verbose_label and (page == total_pages or page % 10 == 0):
            print(f"    {verbose_label}: 第 {page}/{total_pages} 页 (累计 {len(rows):,} 行)")
        page += 1
        if page <= total_pages and sleep_sec > 0:
            time.sleep(sleep_sec)

    return pd.DataFrame(rows)


def fetch_cb_metadata(cache_dir: str, force_refresh: bool = False) -> pd.DataFrame:
    """
    获取全市场历史 + 在市公募可转债基础元数据（含已退市、已强赎、已违约）。
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "cb_metadata.csv")
    if os.path.exists(cache_path) and not force_refresh:
        df = pd.read_csv(cache_path, dtype={"code": str, "stock_code": str})
        for col in ("list_date", "cease_date", "delist_date", "expire_date",
                    "transfer_start_date", "redeem_notice_date", "redeem_exec_date"):
            df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    print("  -> 正在下载全市场可转债元数据 (含历史退市/强赎债)...")
    fields = ",".join([
        "SECURITY_CODE", "SECUCODE", "SECURITY_NAME_ABBR",
        "CONVERT_STOCK_CODE", "SECURITY_SHORT_NAME",
        "LISTING_DATE", "CEASE_DATE", "DELIST_DATE", "EXPIRE_DATE",
        "TRANSFER_START_DATE", "ACTUAL_ISSUE_SCALE", "RATING",
        "NOTICE_DATE_SH", "EXECUTE_START_DATESH", "EXECUTE_PRICE_SH",
        "EXECUTE_REASON_SH", "IS_REDEEM", "TRADE_MARKET",
    ])
    session = requests.Session()
    raw = _em_get_all_pages(
        session,
        params={
            "type": "RPT_BOND_CB_LIST",
            "sty": fields,
            "st": "SECURITY_CODE",
            "sr": "1",
        },
        page_size=500,
        verbose_label="CB元数据",
    )
    if raw.empty:
        raise RuntimeError("未能获取到可转债元数据")

    df = pd.DataFrame({
        "code": raw["SECURITY_CODE"].astype(str).str.strip().str.zfill(6),
        "secucode": raw["SECUCODE"].astype(str).str.strip(),
        "name": raw["SECURITY_NAME_ABBR"].astype(str).str.strip(),
        "stock_code": raw["CONVERT_STOCK_CODE"].fillna("").astype(str).str.strip(),
        "stock_name": raw["SECURITY_SHORT_NAME"].fillna("").astype(str).str.strip(),
        "list_date": pd.to_datetime(raw["LISTING_DATE"], errors="coerce"),
        "cease_date": pd.to_datetime(raw["CEASE_DATE"], errors="coerce"),
        "delist_date": pd.to_datetime(raw["DELIST_DATE"], errors="coerce"),
        "expire_date": pd.to_datetime(raw["EXPIRE_DATE"], errors="coerce"),
        "transfer_start_date": pd.to_datetime(raw["TRANSFER_START_DATE"], errors="coerce"),
        "issue_scale": pd.to_numeric(raw["ACTUAL_ISSUE_SCALE"], errors="coerce"),
        "rating": raw["RATING"].fillna("").astype(str).str.strip(),
        "redeem_notice_date": pd.to_datetime(raw["NOTICE_DATE_SH"], errors="coerce"),
        "redeem_exec_date": pd.to_datetime(raw["EXECUTE_START_DATESH"], errors="coerce"),
        "redeem_exec_price": pd.to_numeric(raw["EXECUTE_PRICE_SH"], errors="coerce"),
        "redeem_reason": raw["EXECUTE_REASON_SH"].fillna("").astype(str).str.strip(),
        "market": raw["TRADE_MARKET"].fillna("").astype(str).str.strip(),
    })

    # 仅保留沪深公募可转债
    df = df[df["code"].map(is_public_cb_code)].drop_duplicates(subset=["code"], keep="last")
    df = df.sort_values("code").reset_index(drop=True)
    df.to_csv(cache_path, index=False, encoding="utf-8-sig")
    return df


def _fetch_daily_range_em(
    session: requests.Session,
    start_str: str,
    end_str: str,
    label: str,
) -> pd.DataFrame:
    """从东财 RPTA_WEB_KZZ_LS 拉取指定日期区间的全市场转债日线价值分析数据。"""
    fields = "DATE,ZCODE,BOND_NAME_ABBR,FCLOSE,SWAPVALUE,SWAPOR,SWAPPRICE,PUREBONDVALUE,SYFE"
    raw = _em_get_all_pages(
        session,
        params={
            "type": "RPTA_WEB_KZZ_LS",
            "sty": fields,
            "st": "DATE,ZCODE",
            "sr": "1,1",
            "filter": f"(DATE>='{start_str}')(DATE<='{end_str}')",
        },
        page_size=5000,
        sleep_sec=0.06,
        verbose_label=label,
    )
    if raw.empty:
        return pd.DataFrame(columns=[
            "date", "code", "name", "close", "convert_value",
            "premium_pct", "convert_price", "pure_bond_value", "remain_scale",
        ])

    df = pd.DataFrame({
        "date": pd.to_datetime(raw["DATE"], errors="coerce").dt.normalize(),
        "code": raw["ZCODE"].astype(str).str.strip().str.zfill(6),
        "name": raw["BOND_NAME_ABBR"].fillna("").astype(str).str.strip(),
        "close": pd.to_numeric(raw["FCLOSE"], errors="coerce"),
        "convert_value": pd.to_numeric(raw["SWAPVALUE"], errors="coerce"),
        "premium_pct": pd.to_numeric(raw["SWAPOR"], errors="coerce"),
        "convert_price": pd.to_numeric(raw["SWAPPRICE"], errors="coerce"),
        "pure_bond_value": pd.to_numeric(raw["PUREBONDVALUE"], errors="coerce"),
        # SYFE 单位为元（面值），换算为亿元
        "remain_scale": pd.to_numeric(raw["SYFE"], errors="coerce") / 1e8,
    })
    df = df[df["code"].map(is_public_cb_code)]
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df = df.drop_duplicates(subset=["date", "code"], keep="last")
    return df.sort_values(["date", "code"]).reset_index(drop=True)


def fetch_cb_history(
    config: CBStrategyConfig,
    force_refresh: bool = False,
    use_demo: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    加载全市场历史可转债面板数据与元数据（含动量预热期）。
    返回: (daily_df, meta_df)
    """
    if use_demo:
        print("[1/4] 正在生成离线高仿真可转债历史面板数据（含模拟强赎与违约退市）...")
        return _generate_synthetic_cb_data(config)

    os.makedirs(config.cache_dir, exist_ok=True)
    # 提前多拉取约 60 个自然日，用于回测起始日的动量窗口预热
    start_dt = pd.Timestamp(config.start_date) - pd.Timedelta(days=60)
    end_dt = pd.Timestamp(config.end_date)
    years = list(range(start_dt.year, end_dt.year + 1))

    try:
        print(f"[1/4] 正在加载全市场可转债历史数据 ({years[0]}~{years[-1]}，含退市/强赎债)...")
        meta_df = fetch_cb_metadata(config.cache_dir, force_refresh=force_refresh)

        session = requests.Session()
        parts = []
        current_year = datetime.now().year
        for yr in years:
            y_path = os.path.join(config.cache_dir, f"cb_daily_{yr}.csv.gz")
            need_dl = force_refresh or not os.path.exists(y_path)
            if not need_dl and yr == current_year:
                # 若当年缓存最新日期早于请求 end_date 超过 5 天，提示可 --refresh，不强制重下
                cached = pd.read_csv(y_path, dtype={"code": str}, parse_dates=["date"])
                if not cached.empty:
                    parts.append(cached)
                    print(f"  -> 缓存命中 {yr}: {len(cached):,} 行 (至 {cached['date'].max().strftime('%Y-%m-%d')})")
                    continue
                need_dl = True

            if not need_dl:
                cached = pd.read_csv(y_path, dtype={"code": str}, parse_dates=["date"])
                parts.append(cached)
                print(f"  -> 缓存命中 {yr}: {len(cached):,} 行")
            else:
                y_start = f"{yr}-01-01"
                y_end = f"{yr}-12-31"
                print(f"  -> 正在下载 {yr} 年全市场转债日线...")
                df_y = _fetch_daily_range_em(session, y_start, y_end, label=f"{yr}年")
                if not df_y.empty:
                    df_y.to_csv(y_path, index=False, compression="gzip", encoding="utf-8-sig")
                    parts.append(df_y)

        if not parts:
            raise RuntimeError("历史日线数据为空")

        daily = pd.concat(parts, ignore_index=True)
        daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
        daily = daily[(daily["date"] >= start_dt) & (daily["date"] <= end_dt)]
        daily = daily.drop_duplicates(subset=["date", "code"], keep="last")
        daily = daily.sort_values(["code", "date"]).reset_index(drop=True)

        # 严格过滤退市日当天及之后的冗余静态行（保留退市前真实交易日）
        delist_map = meta_df.set_index("code")["delist_date"]
        d_delist = daily["code"].map(delist_map)
        daily = daily[d_delist.isna() | (daily["date"] < d_delist)].copy()

        # 严格前向填充 convert_price 与 remain_scale（绝不向后填充未来数据！）
        daily["convert_price"] = daily.groupby("code")["convert_price"].ffill()
        daily["remain_scale"] = daily.groupby("code")["remain_scale"].ffill()

        # 若某只债无历史 SYFE（如沪市转债或尚未转股），按配置回退到发行规模
        issue_map = meta_df.set_index("code")["issue_scale"]
        daily["issue_scale"] = daily["code"].map(issue_map)
        if config.scale_source == "issue_only":
            daily["eff_scale"] = daily["issue_scale"]
        else:
            daily["eff_scale"] = daily["remain_scale"].where(
                daily["remain_scale"].notna() & (daily["remain_scale"] > 0),
                daily["issue_scale"],
            )

        # 隐含正股不复权股价（严格 PIT）= 转股价值 * 当日转股价 / 100
        daily["implied_stock_price"] = daily["convert_value"] * daily["convert_price"] / 100.0

        # 校验溢价率：若缺失则用 (close / convert_value - 1) * 100 补算
        calc_prem = (daily["close"] / daily["convert_value"] - 1.0) * 100.0
        daily["premium_pct"] = daily["premium_pct"].where(daily["premium_pct"].notna(), calc_prem)

        n_bonds = daily["code"].nunique()
        n_dates = daily["date"].nunique()
        n_delisted = meta_df[meta_df["code"].isin(daily["code"].unique()) & meta_df["delist_date"].notna()].shape[0]
        print(
            f"  -> 数据就绪: {len(daily):,} 行 | {n_dates} 个交易日 | "
            f"共 {n_bonds} 只公募转债（其中含 {n_delisted} 只已退市/强赎/到期债）"
        )
        return daily, meta_df
    except Exception as e:
        print(f"\n[警告] 在线拉取可转债历史数据失败 ({e})，自动切换为 --demo 离线仿真数据...")
        return _generate_synthetic_cb_data(config)


def load_defensive_etf_returns(config: CBStrategyConfig, dates: pd.DatetimeIndex) -> pd.Series:
    """
    尝试读取本地缓存的防守型国债 ETF (如 511010) 收益率；
    若无缓存，则回退为稳定的年化无风险/货基日收益。
    """
    daily_fallback = (1.0 + config.defensive_annual_yield) ** (1.0 / 252.0) - 1.0
    fallback = pd.Series(daily_fallback, index=dates, name="defensive_ret")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        config.etf_cache_dir,
        os.path.normpath(os.path.join(base_dir, config.etf_cache_dir)),
        os.path.normpath(os.path.join(base_dir, "..", "etf_momentum_backtest", "etf_data_cache")),
    ]
    for folder in candidates:
        if not os.path.isdir(folder):
            continue
        matches = glob.glob(os.path.join(folder, f"{config.defensive_etf_code}_*_hfq.csv"))
        if matches:
            df = pd.read_csv(matches[0], parse_dates=["日期"], index_col="日期").sort_index()
            ret = df["收盘"].pct_change().reindex(dates).fillna(daily_fallback)
            return ret.rename("defensive_ret")
    return fallback


def fetch_recent_history_for_screener(lookback_cal_days: int = 75) -> pd.DataFrame:
    """
    为实盘选债脚本快速拉取最近 N 个自然日的全市场转债日线（仅 2~4 次分页请求，约 2 秒）。
    """
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=lookback_cal_days)
    session = requests.Session()
    return _fetch_daily_range_em(
        session,
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
        label="近期动量日线",
    )


def fetch_live_cb_snapshot(
    cache_dir: str,
    jsl_cookie: Optional[str] = None,
    refresh_meta: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    拉取最新全市场在市可转债截面数据（实盘选债专用）。
    融合：
      - 集思录强赎表 (精确剩余规模、强赎状态、强赎计数、到期日、转股起始日)
      - 新浪实时行情 (最新现价、涨跌幅、成交额、成交量)
      - 东财元数据 (信用评级、上市日期、强赎公告日)
      - （可选）集思录主表 cookie
    返回: (snapshot_df, index_df)
    """
    import akshare as ak

    print("[1/3] 正在拉取最新全市场可转债实时截面与强赎状态...")
    redeem_df = ak.bond_cb_redeem_jsl()
    spot_df = ak.bond_zh_hs_cov_spot()
    meta_df = fetch_cb_metadata(cache_dir, force_refresh=refresh_meta)

    try:
        index_df = ak.bond_cb_index_jsl()
    except Exception:
        index_df = None

    # 标准化强赎表（涵盖几乎全部在市转债，提供沪深精确剩余规模）
    r = pd.DataFrame({
        "code": redeem_df["代码"].astype(str).str.strip().str.zfill(6),
        "name": redeem_df["名称"].astype(str).str.strip(),
        "jsl_price": pd.to_numeric(redeem_df["现价"], errors="coerce"),
        "stock_code": redeem_df["正股代码"].astype(str).str.strip(),
        "stock_name": redeem_df["正股名称"].astype(str).str.strip(),
        "issue_scale_jsl": pd.to_numeric(redeem_df["规模"], errors="coerce"),
        "remain_scale": pd.to_numeric(redeem_df["剩余规模"], errors="coerce"),
        "transfer_start_date": pd.to_datetime(redeem_df["转股起始日"], errors="coerce"),
        "last_trade_date": pd.to_datetime(redeem_df["最后交易日"], errors="coerce"),
        "expire_date": pd.to_datetime(redeem_df["到期日"], errors="coerce"),
        "convert_price": pd.to_numeric(redeem_df["转股价"], errors="coerce"),
        "stock_price": pd.to_numeric(redeem_df["正股价"], errors="coerce"),
        "redeem_trig_price": pd.to_numeric(redeem_df["强赎触发价"], errors="coerce"),
        "redeem_count_str": redeem_df["强赎天计数"].fillna("").astype(str).str.strip(),
        "redeem_status": redeem_df["强赎状态"].fillna("").astype(str).str.strip(),
    })
    r = r[r["code"].map(is_public_cb_code)].drop_duplicates(subset=["code"], keep="last")

    # 标准化新浪实时行情
    s = pd.DataFrame({
        "code": spot_df["code"].astype(str).str.strip().str.zfill(6),
        "spot_name": spot_df["name"].astype(str).str.strip(),
        "spot_price": pd.to_numeric(spot_df["trade"], errors="coerce"),
        "prev_close": pd.to_numeric(spot_df["settlement"], errors="coerce"),
        "pct_chg": pd.to_numeric(spot_df["changepercent"], errors="coerce"),
        "amount_wan": pd.to_numeric(spot_df["amount"], errors="coerce") / 1e4,
        "volume": pd.to_numeric(spot_df["volume"], errors="coerce"),
    })
    s = s[s["code"].map(is_public_cb_code)].drop_duplicates(subset=["code"], keep="last")

    # 合并
    snap = r.merge(s, on="code", how="left")
    m_cols = meta_df[["code", "list_date", "rating", "issue_scale", "redeem_notice_date"]].drop_duplicates("code")
    snap = snap.merge(m_cols, on="code", how="left")

    # 若用户提供集思录 cookie，补充 YTM/双低/评级/PB 等字段
    if jsl_cookie:
        try:
            jsl_full = ak.bond_cb_jsl(cookie=jsl_cookie)
            if len(jsl_full) > 50:
                jf = pd.DataFrame({
                    "code": jsl_full["代码"].astype(str).str.strip().str.zfill(6),
                    "ytm_pct": pd.to_numeric(jsl_full["到期税前收益"], errors="coerce"),
                    "stock_pb": pd.to_numeric(jsl_full["正股PB"], errors="coerce"),
                    "jsl_rating": jsl_full["债券评级"].fillna("").astype(str).str.strip(),
                    "turnover_pct": pd.to_numeric(jsl_full["换手率"], errors="coerce"),
                }).drop_duplicates("code")
                snap = snap.merge(jf, on="code", how="left")
                snap["rating"] = snap["jsl_rating"].where(snap["jsl_rating"] != "", snap["rating"])
                print(f"  -> 已融合集思录 Cookie 全量表 ({len(jf)} 只)")
        except Exception as e:
            print(f"  -> [提示] 集思录 Cookie 读取失败，已自动忽略 ({e})")

    # 现价优先用新浪有效成交价，若为 0（集合竞价/停牌）回退至集思录现价
    snap["price"] = snap["spot_price"].where(snap["spot_price"] > 0, snap["jsl_price"])
    snap["eff_scale"] = snap["remain_scale"].where(
        snap["remain_scale"].notna() & (snap["remain_scale"] > 0),
        snap["issue_scale_jsl"].fillna(snap["issue_scale"]),
    )
    snap["convert_value"] = np.where(
        snap["convert_price"] > 0,
        snap["stock_price"] * 100.0 / snap["convert_price"],
        np.nan,
    )
    snap["premium_pct"] = (snap["price"] / snap["convert_value"] - 1.0) * 100.0

    # 剩余年限（年）
    today = pd.Timestamp.now().normalize()
    snap["remain_years"] = (snap["expire_date"] - today).dt.days / 365.25
    snap["listed_days"] = (today - snap["list_date"]).dt.days
    snap["rating"] = snap["rating"].fillna("").astype(str).str.strip()
    snap["amount_wan"] = snap["amount_wan"].fillna(0.0)

    print(f"  -> 已获取 {len(snap)} 只在市公募可转债截面数据")
    return snap.reset_index(drop=True), index_df


def _generate_synthetic_cb_data(config: CBStrategyConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """生成含小规模弹性、动量延续、强赎退市与信用暴雷特征的离线仿真转债数据。"""
    rng = np.random.default_rng(2026)
    start_dt = pd.Timestamp(config.start_date) - pd.Timedelta(days=60)
    end_dt = pd.Timestamp(config.end_date)
    dates = pd.bdate_range(start_dt, end_dt)
    n_days = len(dates)
    n_bonds = 160

    mkt_ret = 0.00018 + 0.0009 * np.sin(np.linspace(0, 6 * np.pi, n_days)) + rng.normal(0, 0.0085, n_days)
    meta_rows = []
    daily_parts = []

    for i in range(n_bonds):
        code = f"{123001 + i}" if i % 2 == 0 else f"{113501 + i}"
        scale = float(np.clip(rng.lognormal(mean=1.7, sigma=0.75), 1.2, 60.0))
        list_idx = int(rng.integers(0, max(1, n_days // 4))) if i >= 80 else 0
        list_date = dates[list_idx]
        expire_date = list_date + pd.Timedelta(days=365 * 6)
        transfer_start = list_date + pd.Timedelta(days=180)
        is_default = i % 35 == 0  # 约 3% 模拟信用/面值退市雷
        conv_price = float(rng.uniform(6.0, 25.0))
        init_stock = conv_price * float(rng.uniform(0.65, 1.15))

        beta = 0.75 + 0.35 * (3.0 / max(scale, 1.5)) ** 0.3
        idio_vol = 0.018 + (0.006 if scale < 5 else 0.0)
        stock_rets = beta * mkt_ret[list_idx:] + rng.normal(0.0, idio_vol, n_days - list_idx)
        # 注入轻微中期趋势持续性（模拟正股动量）
        trend = np.convolve(rng.normal(0, 0.0018, n_days - list_idx + 25), np.ones(25) / 25, mode="valid")
        stock_rets = stock_rets + trend[: len(stock_rets)]

        if is_default and len(stock_rets) > 150:
            crash_start = int(rng.integers(80, len(stock_rets) - 60))
            stock_rets[crash_start : crash_start + 55] -= 0.032

        stock_p = init_stock * np.cumprod(1.0 + np.clip(stock_rets, -0.10, 0.10))
        conv_val = stock_p * 100.0 / conv_price

        # 期权定价近似：债底 + 看涨期权价值（违约债击穿债底）
        bond_floor = np.full_like(conv_val, 96.0)
        if is_default:
            bond_floor = np.where(stock_p < 2.2, np.clip(35.0 + stock_p * 25.0, 30.0, 95.0), 96.0)
        prem_base = 18.0 * np.exp(-np.maximum(conv_val - 80.0, 0.0) / 55.0) + (6.0 if scale < 4 else 1.0)
        cb_close = np.maximum(bond_floor, conv_val) + prem_base + rng.normal(0, 1.2, len(conv_val))
        cb_close = np.clip(cb_close, 25.0, 420.0)
        prem_pct = (cb_close / conv_val - 1.0) * 100.0

        # 模拟提前强赎或违约退市
        delist_date = pd.NaT
        redeem_notice = pd.NaT
        end_slice = len(conv_val)
        if is_default:
            low_hits = np.where(stock_p < 1.0)[0]
            if len(low_hits) > 10:
                end_slice = int(low_hits[10])
                delist_date = dates[list_idx + end_slice]
        else:
            high_hits = np.where((conv_val > 138.0) & (np.arange(len(conv_val)) > 160))[0]
            if len(high_hits) > 25:
                notice_idx = int(high_hits[15])
                end_slice = min(len(conv_val) - 1, notice_idx + 18)
                redeem_notice = dates[list_idx + notice_idx]
                delist_date = dates[list_idx + end_slice]

        d_slice = dates[list_idx : list_idx + end_slice]
        if len(d_slice) < 10:
            continue

        remain_s = np.clip(scale * (1.0 - 0.35 * np.maximum(conv_val[:end_slice] - 115.0, 0) / 100.0), 0.5, scale)
        daily_parts.append(pd.DataFrame({
            "date": d_slice,
            "code": code,
            "name": f"仿真转{i:03d}",
            "close": cb_close[:end_slice],
            "convert_value": conv_val[:end_slice],
            "premium_pct": prem_pct[:end_slice],
            "convert_price": conv_price,
            "pure_bond_value": bond_floor[:end_slice],
            "remain_scale": remain_s,
            "issue_scale": scale,
            "eff_scale": remain_s,
            "implied_stock_price": stock_p[:end_slice],
        }))
        meta_rows.append({
            "code": code,
            "secucode": f"{code}.SZ" if code.startswith("12") else f"{code}.SH",
            "name": f"仿真转{i:03d}",
            "stock_code": f"{300001 + i:06d}",
            "stock_name": f"仿真股{i:03d}",
            "list_date": list_date,
            "cease_date": expire_date,
            "delist_date": delist_date,
            "expire_date": expire_date,
            "transfer_start_date": transfer_start,
            "issue_scale": scale,
            "rating": "CC" if is_default else ("AA" if scale > 8 else "AA-"),
            "redeem_notice_date": redeem_notice,
            "redeem_exec_date": delist_date if pd.notna(redeem_notice) else pd.NaT,
            "redeem_exec_price": 100.5 if pd.notna(redeem_notice) else np.nan,
            "redeem_reason": "强赎" if pd.notna(redeem_notice) else "",
            "market": "CNSESZ" if code.startswith("12") else "CNSESH",
        })

    return (
        pd.concat(daily_parts, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True),
        pd.DataFrame(meta_rows),
    )
