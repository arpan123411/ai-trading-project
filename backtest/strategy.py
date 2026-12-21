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


# ---------------------------------------------------------------- per-symbol scan
def scan_symbol(sym, df, mkt_tone, sec_tone, cfg):
    """Return a list of candidate trades (dicts) for one symbol.

    Every bar that qualifies and triggers produces a candidate; the portfolio
    layer then applies one-trade-per-stock-per-day / leverage / daily limits.
    """
    H, L, O, C = (df[c].values for c in ("high", "low", "open", "close"))
    vwap, ef, es, atr = (df[c].values for c in ("vwap", "ema_f", "ema_s", "atr"))
    rvol, prevc = df["rvol"].values, df["prev_close"].values
    dates = df["date"].values
    tods = df["tod"].values
    ts = df.index
    mt = mkt_tone.reindex(ts).values if mkt_tone is not None else np.full(len(df), np.nan)
    st = sec_tone.reindex(ts).values if sec_tone is not None else np.full(len(df), np.nan)
    tick, lb, pl, pr = cfg.tick, cfg.swing_lookback_bars, cfg.pivot_left, cfg.pivot_right

    out = []
    day_starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    day_ends = np.r_[day_starts[1:], len(df)]
    for s, e in zip(day_starts, day_ends):
        h, l = H[s:e], L[s:e]
        n = e - s
        # pivot flags (index local to the day), usable only from local index p+pr
        ph = np.zeros(n, bool)
        pl_ = np.zeros(n, bool)
        for p in range(pl, n - pr):
            if h[p] > h[p - pl:p].max() and h[p] >= h[p + 1:p + 1 + pr].max():
                ph[p] = True
            if l[p] < l[p - pl:p].min() and l[p] <= l[p + 1:p + 1 + pr].min():
                pl_[p] = True

        for k in range(n - 1):
            t = s + k
            j = t + 1  # entry bar
            if tods[t] < cfg.first_signal_time or tods[j] >= cfg.entry_cutoff:
                continue
            if not (rvol[t] >= cfg.rvol_min):
                continue
            c = C[t]
            for side in (LONG, SHORT):
                # ---- trend filter
                if side == LONG:
                    if not (c > vwap[t] and c > ef[t] > es[t]):
                        continue
                else:
                    if not (c < vwap[t] and c < ef[t] < es[t]):
                        continue
                if cfg.use_nifty_filter and mt[t] != side:
                    continue
                if cfg.use_sector_filter and not np.isnan(st[t]) and st[t] != side:
                    continue
                # ---- not extended
                if abs(c - vwap[t]) / vwap[t] * 100 > cfg.max_vwap_dist_pct:
                    continue
                if atr[t] > 0 and abs(c - es[t]) / atr[t] > cfg.max_ema_dist_atr:
                    continue

                # ---- entry level: nearest unbroken swing / consolidation shelf
                levels = []
                lo_k = max(0, k - lb)
                for p in range(k - pr, lo_k - 1, -1):  # most recent confirmed pivot first
                    if side == LONG and ph[p] and h[p + 1:k + 1].max() < h[p]:
                        levels.append(h[p]); break
                    if side == SHORT and pl_[p] and l[p + 1:k + 1].min() > l[p]:
                        levels.append(l[p]); break
                if k + 1 >= cfg.shelf_bars:
                    sh, sl_ = h[k + 1 - cfg.shelf_bars:k + 1].max(), l[k + 1 - cfg.shelf_bars:k + 1].min()
                    if (sh - sl_) / c * 100 <= cfg.shelf_max_range_pct:
                        levels.append(sh if side == LONG else sl_)
                levels = [x for x in levels if (x > c if side == LONG else x < c)]
                if not levels:
                    continue
                level = min(levels) if side == LONG else max(levels)
                if abs(level - c) / c * 100 > cfg.max_level_dist_pct:
                    continue
                trigger = (_floor_tick(level, tick) + tick) if side == LONG else (_ceil_tick(level, tick) - tick)
                trigger = round(trigger, 2)

                # ---- did bar j trade strictly beyond the level?
                if side == LONG:
                    if H[j] < trigger:
                        continue
                    if O[j] > trigger * (1 + cfg.max_gap_through_pct / 100):
                        continue
                    fill = max(trigger, O[j]) * (1 + cfg.slippage_pct / 100)
                else:
                    if L[j] > trigger:
                        continue
                    if O[j] < trigger * (1 - cfg.max_gap_through_pct / 100):
                        continue
                    fill = min(trigger, O[j]) * (1 - cfg.slippage_pct / 100)

                # ---- circuit proximity
                if prevc[t] > 0 and not np.isnan(prevc[t]):
                    move = (fill / prevc[t] - 1) * 100 * side
                    if move >= cfg.circuit_band_pct - cfg.circuit_buffer_pct:
                        continue

                # ---- stop: VWAP or nearest clean confirmed swing, risk within band
                cands = [vwap[t]]
                for p in range(k - pr, -1, -1):
                    if side == LONG and pl_[p] and l[p + 1:k + 1].min() > l[p] and l[p] < fill:
                        cands.append(l[p]); break
                    if side == SHORT and ph[p] and h[p + 1:k + 1].max() < h[p] and h[p] > fill:
                        cands.append(h[p]); break
                stops = []
                for x in cands:
                    sl = (_floor_tick(x, tick) - tick) if side == LONG else (_ceil_tick(x, tick) + tick)
                    if (fill - sl) * side > 0:
                        stops.append(round(sl, 2))
                stops.sort(key=lambda x: abs(fill - x))  # nearest first
                max_r = cfg.max_risk_pct_late if tods[j] >= cfg.tight_risk_after else cfg.max_risk_pct
                sl = None
                for x in stops:
                    rp = abs(fill - x) / fill * 100
                    if rp >= cfg.min_risk_pct:
                        if rp <= max_r:
                            sl = x
                        break
                if sl is None:
                    continue

                trade = simulate(sym, df, j, e, side, fill, sl, cfg)
                if trade is None:
                    continue
                trade.update(signal_time=ts[t], level=level, trigger=trigger, rvol=float(rvol[t]))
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
