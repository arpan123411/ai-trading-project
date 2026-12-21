"""All strategy and backtest parameters in one place.

Every rule from the written strategy maps to a field here, so a tweak
(risk %, R:R, RVOL threshold, cutoff time...) is a one-line change or a
command-line override (see run_backtest.py --set key=value).
"""
from dataclasses import dataclass, field, asdict
from datetime import time


@dataclass
class Config:
    # ---- Capital & sizing ----
    capital: float = 100_000.0          # ₹1,00,000
    risk_per_trade: float = 1_000.0     # ₹1,000 risk per trade
    max_leverage: float = 5.0           # MIS cap: notional <= 5x capital (per trade AND in total)
    one_trade_per_stock_per_day: bool = True
    max_trades_per_day: int = 0         # 0 = unlimited (bounded only by leverage)
    daily_loss_limit_r: float = 0.0     # 0 = off; e.g. 3 => stop for the day after -3R net

    # ---- Session timing (IST) ----
    first_signal_time: time = time(9, 30)   # need a few bars for VWAP / swings
    entry_cutoff: time = time(14, 45)       # no NEW fills at/after this
    tight_risk_after: time = time(14, 0)    # tighter SL band after 2:00 PM
    square_off: time = time(15, 15)         # MIS exit if neither SL nor T2 hit

    # ---- Trend & filter ----
    ema_fast: int = 9
    ema_slow: int = 20
    rvol_min: float = 1.5               # today's cum. volume vs 10-day avg at the same time of day
    rvol_lookback_days: int = 10
    use_nifty_filter: bool = True       # Nifty 5m EMA9/20 aligned + on right side of its day open
    use_sector_filter: bool = True      # sector peers: avg move since open + >= 50% on right side of VWAP
    sector_breadth_min: float = 0.5

    # ---- Entry zone ----
    pivot_left: int = 2                 # swing high/low = fractal with 2 bars each side
    pivot_right: int = 2
    swing_lookback_bars: int = 12       # "nearby" swing: formed within the last hour
    shelf_bars: int = 4                 # consolidation shelf: last N bars...
    shelf_max_range_pct: float = 0.4    # ...inside a range of <= 0.4%
    max_level_dist_pct: float = 0.6     # level must be within 0.6% of the signal-bar close
    tick: float = 0.05
    max_gap_through_pct: float = 0.2    # skip if the bar opens > 0.2% beyond the trigger (gap through)

    # ---- "Not extended" & circuit ----
    max_vwap_dist_pct: float = 1.5      # skip if price is > 1.5% away from VWAP
    max_ema_dist_atr: float = 2.0       # skip if price is > 2 ATR(14) away from EMA20
    circuit_band_pct: float = 10.0      # assumed price band vs previous close
    circuit_buffer_pct: float = 1.5     # skip within 1.5% of the band

    # ---- Stop loss ----
    min_risk_pct: float = 0.3
    max_risk_pct: float = 1.0
    max_risk_pct_late: float = 0.6      # after tight_risk_after

    # ---- Targets & exits ----
    t1_r: float = 1.5
    t2_r: float = 2.0
    exit_mode: str = "split"            # split: 50% at T1, SL->BE, 50% at T2 | t1: all at T1 | t2: all at T2
    t1_fraction: float = 0.5
    move_sl_to_be_after_t1: bool = True

    # ---- Frictions ----
    slippage_pct: float = 0.02          # per side on stop-type fills (entry & SL)
    apply_charges: bool = True          # Indian intraday equity charges (brokerage, STT, etc.)

    def to_dict(self):
        d = asdict(self)
        return {k: (v.strftime("%H:%M") if isinstance(v, time) else v) for k, v in d.items()}


def apply_overrides(cfg: Config, overrides):
    """overrides: list of 'key=value' strings."""
    for item in overrides or []:
        key, _, raw = item.partition("=")
        key = key.strip()
        if not hasattr(cfg, key):
            raise SystemExit(f"Unknown config key: {key}")
        cur = getattr(cfg, key)
        if isinstance(cur, bool):
            val = raw.lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            val = int(raw)
        elif isinstance(cur, float):
            val = float(raw)
        elif isinstance(cur, time):
            h, m = raw.split(":")
            val = time(int(h), int(m))
        else:
            val = raw
        setattr(cfg, key, val)
    return cfg
