"""Portfolio layer + statistics."""
import numpy as np
import pandas as pd

from .strategy import add_indicators, nifty_tone, breadth_tone, sector_tone, scan_symbol


def prepare(raw, sectors, nifty_raw, cfg):
    frames = {s: add_indicators(df, cfg) for s, df in raw.items()}
    if nifty_raw is not None and len(nifty_raw):
        mkt, mkt_src = nifty_tone(nifty_raw, cfg), "Nifty 50 (5m)"
    else:
        mkt, mkt_src = breadth_tone(frames), "universe breadth (no Nifty data)"
    sec = sector_tone(frames, sectors, cfg) if cfg.use_sector_filter else {}
    return frames, mkt, sec, mkt_src


def candidates(frames, mkt, sec, cfg):
    rows = []
    for sym, f in frames.items():
        rows.extend(scan_symbol(sym, f, mkt, sec.get(sym), cfg))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def select(cands, cfg):
    """Apply portfolio rules in time order: one trade per stock per day, total
    notional <= capital x leverage, optional daily trade cap / loss limit.
    Same-bar ties go to the higher relative volume."""
    if cands.empty:
        return cands
    c = cands.sort_values(["entry_time", "rvol"], ascending=[True, False]).reset_index(drop=True)
    cap = cfg.capital * cfg.max_leverage
    taken, open_pos = [], []          # open_pos: (exit_time, notional, symbol)
    traded_today, busy = set(), {}
    day, n_today, realized = None, 0, []
    for i, r in c.iterrows():
        if r["date"] != day:
            day, n_today, realized = r["date"], 0, []
            traded_today = set()
        t = r["entry_time"]
        open_pos = [p for p in open_pos if p[0] > t]
        # realized P&L of trades closed before this entry (daily loss limit)
        if cfg.daily_loss_limit_r > 0:
            closed_r = sum(x["r_net"] for x in realized if x["exit_time"] <= t)
            if closed_r <= -cfg.daily_loss_limit_r:
                continue
        if cfg.one_trade_per_stock_per_day and r["symbol"] in traded_today:
            continue
        if busy.get(r["symbol"]) is not None and busy[r["symbol"]] > t:
            continue
        if cfg.max_trades_per_day and n_today >= cfg.max_trades_per_day:
            continue
        if sum(p[1] for p in open_pos) + r["notional"] > cap:
            continue
        taken.append(i)
        open_pos.append((r["exit_time"], r["notional"], r["symbol"]))
        traded_today.add(r["symbol"])
        busy[r["symbol"]] = r["exit_time"]
        n_today += 1
        realized.append(r)
    return c.loc[taken].reset_index(drop=True)


def stats(trades, cfg, all_days):
    if trades.empty:
        return {"trades": 0}
    t = trades
    wins, losses = t[t.net_pnl > 0], t[t.net_pnl <= 0]
    daily = t.groupby("date")["net_pnl"].sum().reindex(all_days, fill_value=0.0)
    eq = cfg.capital + daily.cumsum()
    dd = eq - eq.cummax()
    streak = cur = 0
    for v in t.sort_values("exit_time").net_pnl:
        cur = cur + 1 if v <= 0 else 0
        streak = max(streak, cur)
    pf = wins.net_pnl.sum() / -losses.net_pnl.sum() if len(losses) and losses.net_pnl.sum() < 0 else np.inf
    sharpe = daily.mean() / daily.std() * np.sqrt(250) if daily.std() > 0 else np.nan
    return {
        "trades": len(t),
        "trading_days": len(all_days),
        "days_with_trades": int(t.date.nunique()),
        "trades_per_day": len(t) / max(1, len(all_days)),
        "win_rate": len(wins) / len(t) * 100,
        "avg_win": wins.net_pnl.mean() if len(wins) else 0.0,
        "avg_loss": losses.net_pnl.mean() if len(losses) else 0.0,
        "avg_r_gross": t.r_gross.mean(),
        "avg_r_net": t.r_net.mean(),
        "expectancy_rs": t.net_pnl.mean(),
        "profit_factor": pf,
        "gross_pnl": t.gross_pnl.sum(),
        "charges": t.charges.sum(),
        "net_pnl": t.net_pnl.sum(),
        "return_pct": t.net_pnl.sum() / cfg.capital * 100,
        "max_drawdown": dd.min(),
        "max_drawdown_pct": (dd / eq.cummax()).min() * 100,
        "best_day": daily.max(),
        "worst_day": daily.min(),
        "green_days_pct": (daily[daily != 0] > 0).mean() * 100 if (daily != 0).any() else 0.0,
        "sharpe_daily_ann": sharpe,
        "max_losing_streak": streak,
        "avg_notional": t.notional.mean(),
        "avg_risk_pct": t.risk_pct.mean(),
    }


def breakdown(trades, key):
    if trades.empty:
        return pd.DataFrame()
    g = trades.groupby(key)
    return pd.DataFrame({
        "trades": g.size(),
        "win_rate_%": g.apply(lambda x: (x.net_pnl > 0).mean() * 100, include_groups=False),
        "avg_R_net": g.r_net.mean(),
        "net_pnl": g.net_pnl.sum(),
    }).sort_values("net_pnl", ascending=False)
