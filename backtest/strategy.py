"""VWAP + 5m EMA momentum breakout/pullback strategy: indicators, setups, trade simulation.

Bar timestamps are bar START times (IST). A signal is evaluated on the CLOSE of
bar t using only data up to t; the stop-entry order is live during bar t+1.
No look-ahead: swing pivots are only used once confirmed (pivot_right bars later).
"""
import math
from datetime import time

import numpy as np
import pandas as pd

LONG, SHORT = 1, -1


# ---------------------------------------------------------------- indicators
def add_indicators(df, cfg):
    df = df.copy()
    idx = df.index
    df["date"] = idx.normalize()
    df["tod"] = idx.time
    g = df.groupby("date", sort=False)
    df["bar_no"] = g.cumcount()

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = (tp * df["volume"]).groupby(df["date"]).cumsum()
    cv = df["volume"].groupby(df["date"]).cumsum()
    df["vwap"] = np.where(cv > 0, pv / cv.replace(0, np.nan), tp)
    df["cum_vol"] = cv

    # EMAs / ATR run continuously across days (as on a normal 5m chart)
    df["ema_f"] = df["close"].ewm(span=cfg.ema_fast, adjust=False).mean()
    df["ema_s"] = df["close"].ewm(span=cfg.ema_slow, adjust=False).mean()
    prev_c = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(),
                    (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    df["day_open"] = g["open"].transform("first")
    day_close = g["close"].last()
    df["prev_close"] = df["date"].map(day_close.shift())

    # Relative volume: cumulative volume so far today vs. the average cumulative
    # volume at the same bar of the previous N sessions.
    piv = df.pivot_table(index="date", columns="bar_no", values="cum_vol")
    base = piv.shift(1).rolling(cfg.rvol_lookback_days, min_periods=5).mean()
    base_long = base.stack().rename("cum_vol_base")
    df = df.join(base_long, on=["date", "bar_no"])
    df["rvol"] = df["cum_vol"] / df["cum_vol_base"]
    df["ret_open"] = df["close"] / df["day_open"] - 1.0
    df["above_vwap"] = (df["close"] > df["vwap"]).astype(float)
    return df


def nifty_tone(ndf, cfg):
    """+1 bullish / -1 bearish / 0 neutral per timestamp, from Nifty 5m."""
    n = ndf.copy()
    n["date"] = n.index.normalize()
    n["ema_f"] = n["close"].ewm(span=cfg.ema_fast, adjust=False).mean()
    n["ema_s"] = n["close"].ewm(span=cfg.ema_slow, adjust=False).mean()
    n["day_open"] = n.groupby("date")["open"].transform("first")
    bull = (n["ema_f"] > n["ema_s"]) & (n["close"] > n["day_open"])
    bear = (n["ema_f"] < n["ema_s"]) & (n["close"] < n["day_open"])
    return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=n.index)


def breadth_tone(frames):
    """Fallback market tone when no Nifty data: breadth of the whole universe."""
    panel = pd.concat([f[["ret_open", "above_vwap"]] for f in frames.values()])
    agg = panel.groupby(level=0).mean()
    bull = (agg["ret_open"] > 0) & (agg["above_vwap"] >= 0.5)
    bear = (agg["ret_open"] < 0) & (agg["above_vwap"] <= 0.5)
    return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=agg.index)


def sector_tone(frames, sectors, cfg):
    """Per symbol: sector peers' (excluding itself) tone at each bar: +1/-1/0, NaN if < 2 peers."""
    rows = []
    for sym, f in frames.items():
        rows.append(pd.DataFrame({"sector": sectors.get(sym, "OTHER"), "ret": f["ret_open"],
                                  "abv": f["above_vwap"]}, index=f.index))
    panel = pd.concat(rows)
    panel["dt"] = panel.index
    tot = panel.groupby(["dt", "sector"]).agg(ret_sum=("ret", "sum"), abv_sum=("abv", "sum"),
                                              n=("ret", "count"))
    out = {}
    for sym, f in frames.items():
        sec = sectors.get(sym, "OTHER")
        key = pd.MultiIndex.from_arrays([f.index, [sec] * len(f)])
        t = tot.reindex(key)
        n = t["n"].values - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            pr = (t["ret_sum"].values - f["ret_open"].values) / n
            pa = (t["abv_sum"].values - f["above_vwap"].values) / n
        bull = (pr > 0) & (pa >= cfg.sector_breadth_min)
        bear = (pr < 0) & ((1 - pa) >= cfg.sector_breadth_min)
        tone = np.where(bull, 1.0, np.where(bear, -1.0, 0.0))
        tone[n < 2] = np.nan  # too few peers: don't filter
        out[sym] = pd.Series(tone, index=f.index)
    return out


# ---------------------------------------------------------------- helpers
def _ceil_tick(x, tick):
    return math.ceil(round(x / tick, 6)) * tick


def _floor_tick(x, tick):
    return math.floor(round(x / tick, 6)) * tick


def charges(buy_value, sell_value, n_orders):
    """Approximate Indian discount-broker intraday (MIS) equity charges, ₹."""
    brokerage = sum(min(20.0, 0.0003 * v) for v in n_orders)
    stt = 0.00025 * sell_value
    exch = 0.0000297 * (buy_value + sell_value)
    sebi = 0.000001 * (buy_value + sell_value)
    stamp = 0.00003 * buy_value
    gst = 0.18 * (brokerage + exch + sebi)
    return brokerage + stt + exch + sebi + stamp + gst


# ---------------------------------------------------------------- setup logic (shared by backtest + live scanner)
class DayCtx:
    """Arrays for one symbol, plus confirmed-pivot flags for one session [s, e)."""

    def __init__(self, df, s, e, cfg, mkt_tone=None, sec_tone=None):
        self.df, self.s, self.e = df, s, e
        sl = slice(s, e)
        self.h, self.l = df["high"].values[sl], df["low"].values[sl]
        self.c = df["close"].values[sl]
        self.vwap, self.ef, self.es = (df[x].values[sl] for x in ("vwap", "ema_f", "ema_s"))
        self.atr, self.rvol = df["atr"].values[sl], df["rvol"].values[sl]
        self.prevc = df["prev_close"].values[sl]
        self.tod = df["tod"].values[sl]
        idx = df.index[sl]
        self.mt = mkt_tone.reindex(idx).values if mkt_tone is not None else np.full(e - s, np.nan)
        self.st = sec_tone.reindex(idx).values if sec_tone is not None else np.full(e - s, np.nan)
        n, pl, pr, h, l = e - s, cfg.pivot_left, cfg.pivot_right, self.h, self.l
        self.ph, self.pl = np.zeros(n, bool), np.zeros(n, bool)
        for p in range(pl, n - pr):
            if h[p] > h[p - pl:p].max() and h[p] >= h[p + 1:p + 1 + pr].max():
                self.ph[p] = True
            if l[p] < l[p - pl:p].min() and l[p] <= l[p + 1:p + 1 + pr].min():
                self.pl[p] = True


def setup_at(ctx, k, side, cfg):
    """Evaluate the close of local bar k. Returns (level, trigger) or a str reason it fails."""
    c, vwap, ef, es = ctx.c[k], ctx.vwap[k], ctx.ef[k], ctx.es[k]
    if not (ctx.rvol[k] >= cfg.rvol_min):
        return "rvol"
    if side == LONG and not (c > vwap and c > ef > es):
        return "trend"
    if side == SHORT and not (c < vwap and c < ef < es):
        return "trend"
    if cfg.use_nifty_filter and ctx.mt[k] != side:
        return "nifty"
    if cfg.use_sector_filter and not np.isnan(ctx.st[k]) and ctx.st[k] != side:
        return "sector"
    if abs(c - vwap) / vwap * 100 > cfg.max_vwap_dist_pct:
        return "extended"
    if ctx.atr[k] > 0 and abs(c - es) / ctx.atr[k] > cfg.max_ema_dist_atr:
        return "extended"
    h, l, pr = ctx.h, ctx.l, cfg.pivot_right
    levels = []
    for p in range(k - pr, max(0, k - cfg.swing_lookback_bars) - 1, -1):  # most recent confirmed pivot
        if side == LONG and ctx.ph[p] and h[p + 1:k + 1].max() < h[p]:
            levels.append(h[p]); break
        if side == SHORT and ctx.pl[p] and l[p + 1:k + 1].min() > l[p]:
            levels.append(l[p]); break
    if k + 1 >= cfg.shelf_bars:
        sh, sl_ = h[k + 1 - cfg.shelf_bars:k + 1].max(), l[k + 1 - cfg.shelf_bars:k + 1].min()
        if (sh - sl_) / c * 100 <= cfg.shelf_max_range_pct:
            levels.append(sh if side == LONG else sl_)
    levels = [x for x in levels if (x > c if side == LONG else x < c)]
    if not levels:
        return "no_level"
    level = min(levels) if side == LONG else max(levels)
    if abs(level - c) / c * 100 > cfg.max_level_dist_pct:
        return "level_far"
    tick = cfg.tick
    trigger = (_floor_tick(level, tick) + tick) if side == LONG else (_ceil_tick(level, tick) - tick)
    return level, round(trigger, 2)


def circuit_ok(ctx, k, side, price, cfg):
    pc = ctx.prevc[k]
    if pc > 0 and not np.isnan(pc):
        return (price / pc - 1) * 100 * side < cfg.circuit_band_pct - cfg.circuit_buffer_pct
    return True


def choose_stop(ctx, k, side, entry, entry_tod, cfg):
    """Nearest of VWAP / nearest clean confirmed swing with risk inside the band, else None."""
    h, l, tick = ctx.h, ctx.l, cfg.tick
    cands = [ctx.vwap[k]]
    for p in range(k - cfg.pivot_right, -1, -1):
        if side == LONG and ctx.pl[p] and l[p + 1:k + 1].min() > l[p] and l[p] < entry:
            cands.append(l[p]); break
        if side == SHORT and ctx.ph[p] and h[p + 1:k + 1].max() < h[p] and h[p] > entry:
            cands.append(h[p]); break
    stops = []
    for x in cands:
        sl = (_floor_tick(x, tick) - tick) if side == LONG else (_ceil_tick(x, tick) + tick)
        if (entry - sl) * side > 0:
            stops.append(round(sl, 2))
    stops.sort(key=lambda x: abs(entry - x))
    max_r = cfg.max_risk_pct_late if entry_tod >= cfg.tight_risk_after else cfg.max_risk_pct
    for x in stops:
        rp = abs(entry - x) / entry * 100
        if rp >= cfg.min_risk_pct:
            return x if rp <= max_r else None
    return None


def day_bounds(df):
    dates = df["date"].values
    starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    return zip(starts, np.r_[starts[1:], len(df)])


# ---------------------------------------------------------------- per-symbol backtest scan
def scan_symbol(sym, df, mkt_tone, sec_tone, cfg):
    """Return a list of candidate trades (dicts) for one symbol.

    Every bar that qualifies and triggers produces a candidate; the portfolio
    layer then applies one-trade-per-stock-per-day / leverage / daily limits.
    """
    H, L, O = (df[c].values for c in ("high", "low", "open"))
    ts = df.index
    out = []
    for s, e in day_bounds(df):
        ctx = DayCtx(df, s, e, cfg, mkt_tone, sec_tone)
        for k in range(e - s - 1):
            t, j = s + k, s + k + 1  # signal bar, entry bar
            if ctx.tod[k] < cfg.first_signal_time or ctx.tod[k + 1] >= cfg.entry_cutoff:
                continue
            for side in (LONG, SHORT):
                res = setup_at(ctx, k, side, cfg)
                if isinstance(res, str):
                    continue
                level, trigger = res
                # did bar j trade strictly beyond the level?
                if side == LONG:
                    if H[j] < trigger or O[j] > trigger * (1 + cfg.max_gap_through_pct / 100):
                        continue
                    fill = max(trigger, O[j]) * (1 + cfg.slippage_pct / 100)
                else:
                    if L[j] > trigger or O[j] < trigger * (1 - cfg.max_gap_through_pct / 100):
                        continue
                    fill = min(trigger, O[j]) * (1 - cfg.slippage_pct / 100)
                if not circuit_ok(ctx, k, side, fill, cfg):
                    continue
                sl = choose_stop(ctx, k, side, fill, ctx.tod[k + 1], cfg)
                if sl is None:
                    continue
                trade = simulate(sym, df, j, e, side, fill, sl, cfg)
                if trade is None:
                    continue
                trade.update(signal_time=ts[t], level=level, trigger=trigger, rvol=float(ctx.rvol[k]))
                out.append(trade)
    return out


def simulate(sym, df, j, day_end, side, fill, sl, cfg):
    """Walk bars from the entry bar j to square-off. Conservative intrabar ordering:
    if a bar touches both the stop and a target, the stop is assumed hit first;
    targets are not credited on the entry bar itself."""
    H, L, O, C = (df[c].values for c in ("high", "low", "open", "close"))
    tods, ts = df["tod"].values, df.index
    risk = abs(fill - sl)
    max_notional = cfg.capital * cfg.max_leverage
    qty = int(cfg.risk_per_trade // risk)
    qty = min(qty, int(max_notional // fill))
    if qty <= 0:
        return None
    t1 = fill + side * cfg.t1_r * risk
    t2 = fill + side * cfg.t2_r * risk
    slip = cfg.slippage_pct / 100

    if cfg.exit_mode == "t1":
        legs = [(qty, t1)]
    elif cfg.exit_mode == "t2":
        legs = [(qty, t2)]
    else:
        q1 = int(round(qty * cfg.t1_fraction))
        legs = [(q1, t1), (qty - q1, t2)] if 0 < q1 < qty else [(qty, t2)]

    fills = []          # (qty, price, reason, time)
    open_legs = list(legs)
    stop = sl
    exit_bar = j
    for b in range(j, day_end):
        if tods[b] >= cfg.square_off:
            px = O[b]
            for q, _ in open_legs:
                fills.append((q, px, "EOD", ts[b]))
            open_legs = []
            exit_bar = b
            break
        # stop first (gap-aware)
        hit_stop = (L[b] <= stop) if side == LONG else (H[b] >= stop)
        if hit_stop:
            if b == j:
                px = stop
            else:
                px = min(O[b], stop) if side == LONG else max(O[b], stop)
            px = px * (1 - slip) if side == LONG else px * (1 + slip)
            reason = "SL" if stop == sl else "BE"
            for q, _ in open_legs:
                fills.append((q, px, reason, ts[b]))
            open_legs = []
            exit_bar = b
            break
        if b == j:
            continue
        moved = False
        remaining = []
        for q, tgt in open_legs:
            hit = (H[b] >= tgt) if side == LONG else (L[b] <= tgt)
            if hit:
                px = max(O[b], tgt) if side == LONG else min(O[b], tgt)
                fills.append((q, px, "T1" if tgt == t1 else "T2", ts[b]))
                if tgt == t1:
                    moved = True
            else:
                remaining.append((q, tgt))
        open_legs = remaining
        if moved and cfg.move_sl_to_be_after_t1:
            stop = fill
        if not open_legs:
            exit_bar = b
            break
    if open_legs:  # data ended before square-off
        b = day_end - 1
        for q, _ in open_legs:
            fills.append((q, C[b], "EOD", ts[b]))
        exit_bar = b

    gross = sum(q * (px - fill) * side for q, px, _, _ in fills)
    entry_val = qty * fill
    exit_val = sum(q * px for q, px, _, _ in fills)
    buy_val, sell_val = (entry_val, exit_val) if side == LONG else (exit_val, entry_val)
    orders = [entry_val] + [q * px for q, px, _, _ in fills]
    cost = charges(buy_val, sell_val, orders) if cfg.apply_charges else 0.0
    net = gross - cost
    reasons = "+".join(dict.fromkeys(r for _, _, r, _ in fills))
    return dict(
        symbol=sym, side="BUY" if side == LONG else "SELL", date=ts[j].normalize(),
        entry_time=ts[j], exit_time=fills[-1][3] if fills else ts[exit_bar],
        entry=round(fill, 2), stop=sl, t1=round(t1, 2), t2=round(t2, 2), qty=qty,
        risk_pct=risk / fill * 100, notional=entry_val, exit_reason=reasons,
        gross_pnl=gross, charges=cost, net_pnl=net,
        r_gross=gross / (qty * risk), r_net=net / (qty * risk),
    )
