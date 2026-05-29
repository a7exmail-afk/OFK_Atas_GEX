"""
backtest_candlestick.py — Backtests the "engulfing reversal + 3-bar hold" setup
on NQ (or any OHLC series), independent of the GEX pipeline.

────────────────────────────────────────────────────────────────────────────
THE SETUP (as specified by the trader)
────────────────────────────────────────────────────────────────────────────
A move is underway; we wait for a reversal *engulfing* candle, then require the
next 3 candles to confirm by holding the reversal candle's body. We enter at
market right after the confirmation, stop behind the reversal candle's wick,
and target 1:2.

LONG (mirror of SHORT):
  1. Preceding down-move:  the engulfing candle makes the lowest low of the last
     `trend_lookback` bars (a local swing low — price was moving down into it).
  2. Bullish engulfing:    candle i is bullish (close > open), candle i-1 is
     bearish (close < open), and i's body engulfs i-1's body
     (open_i <= close_{i-1}  AND  close_i >= open_{i-1}).
  3. Confirmation:         each of the next `confirm_bars` (default 3) candles
     closes NOT BELOW the body of the engulfing candle. For a bullish engulfing
     the body bottom is its OPEN, so:  close_{i+k} >= open_i  for k = 1..3.
  4. Entry:                market at the OPEN of the bar right after the last
     confirmation candle  (bar index i + confirm_bars + 1).
  5. Stop:                 behind the wick of the reversal candle — the
     engulfing candle's LOW  (optionally minus a tick buffer).
  6. Target:               risk = entry - stop;  target = entry + RR * risk
     (RR default 2.0  →  1:2).

SHORT is the exact mirror (up-move → bearish engulfing → 3 candles close NOT
ABOVE the body (= open of the bearish engulfing) → short, stop above the high).

────────────────────────────────────────────────────────────────────────────
ASSUMPTIONS (documented so they are easy to change)
────────────────────────────────────────────────────────────────────────────
- "A move is underway" is operationalised as the engulfing candle being the
  swing extreme of the last `trend_lookback` bars. Tune with --trend-lookback.
- Intrabar tie: if a single bar's range touches BOTH the stop and the target,
  we assume the STOP filled first (conservative). Flip with --optimistic.
- One position at a time by default (no pyramiding). Allow with --allow-overlap.
- Globex / full session by default (no time-of-day filter), per the spec.
- Fills are at the exact entry/stop/target price; add slippage with --slippage-ticks.

────────────────────────────────────────────────────────────────────────────
USAGE
────────────────────────────────────────────────────────────────────────────
  # Validate the engine on hand-crafted bars (deterministic asserts):
  python backtest_candlestick.py --selftest

  # Dry-run on synthetic 5m data (NOT real results — engine smoke test):
  python backtest_candlestick.py --synthetic --days 63

  # Real run on your exported data:
  python backtest_candlestick.py --csv path/to/NQ_5m.csv --side both

CSV format: a header row with columns for a timestamp and open/high/low/close
(volume optional). Column names are auto-detected (case-insensitive), accepting
common variants: time/datetime/date/timestamp, o/open, h/high, l/low, c/close.
"""
from __future__ import annotations

import argparse
import csv as csvmod
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple


# ── Data model ────────────────────────────────────────────────────────────────
@dataclass
class Bar:
    ts: datetime
    o: float
    h: float
    l: float
    c: float
    v: float = 0.0


@dataclass
class Trade:
    side: str            # "long" | "short"
    signal_idx: int      # index of the engulfing candle
    entry_idx: int
    entry_ts: datetime
    entry: float
    stop: float
    target: float
    risk_pts: float
    exit_idx: int = -1
    exit_ts: Optional[datetime] = None
    exit: float = 0.0
    outcome: str = ""    # "win" | "loss" | "timeout"
    r_result: float = 0.0  # in R units (+RR on win, -1 on loss, fractional on timeout)


# ── CSV loading ─────────────────────────────────────────────────────────────
_TS_FORMATS = (
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S%z", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M", "%Y%m%d %H%M%S", "%Y-%m-%d",
)


def _parse_ts(raw: str) -> datetime:
    raw = raw.strip().strip('"')
    # Epoch seconds / millis
    if raw.replace(".", "", 1).isdigit() and len(raw.split(".")[0]) >= 9:
        val = float(raw)
        if val > 1e12:  # millis
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc)
    for fmt in _TS_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognised timestamp: {raw!r}")


def _pick(header: List[str], *candidates: str) -> Optional[int]:
    low = [h.strip().lower() for h in header]
    for cand in candidates:
        if cand in low:
            return low.index(cand)
    return None


def load_csv(path: Path) -> List[Bar]:
    with open(path, newline="") as f:
        reader = csvmod.reader(f)
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    header = rows[0]
    # If the first row is data (no letters), synthesise a positional header.
    has_header = any(any(ch.isalpha() for ch in cell) for cell in header)
    if not has_header:
        header = ["datetime", "open", "high", "low", "close", "volume"][: len(header)]
        data_rows = rows
    else:
        data_rows = rows[1:]

    # Separate date + time columns?
    i_dt = _pick(header, "datetime", "timestamp", "time", "date")
    i_date = _pick(header, "date")
    i_time = _pick(header, "time")
    i_o = _pick(header, "open", "o")
    i_h = _pick(header, "high", "h")
    i_l = _pick(header, "low", "l")
    i_c = _pick(header, "close", "c", "last")
    i_v = _pick(header, "volume", "vol", "v")
    if None in (i_o, i_h, i_l, i_c):
        raise ValueError(f"Could not find OHLC columns in header: {header}")

    split_dt = i_dt is None and i_date is not None and i_time is not None

    bars: List[Bar] = []
    for r in data_rows:
        try:
            if split_dt:
                ts = _parse_ts(f"{r[i_date].strip()} {r[i_time].strip()}")
            else:
                ts = _parse_ts(r[i_dt if i_dt is not None else 0])
            bars.append(Bar(
                ts=ts,
                o=float(r[i_o]), h=float(r[i_h]),
                l=float(r[i_l]), c=float(r[i_c]),
                v=float(r[i_v]) if (i_v is not None and r[i_v].strip()) else 0.0,
            ))
        except (ValueError, IndexError):
            continue  # skip malformed line
    bars.sort(key=lambda b: b.ts)
    return bars


# ── Pattern detection ─────────────────────────────────────────────────────────
def is_bullish_engulf(prev: Bar, cur: Bar) -> bool:
    return (cur.c > cur.o and prev.c < prev.o
            and cur.o <= prev.c and cur.c >= prev.o)


def is_bearish_engulf(prev: Bar, cur: Bar) -> bool:
    return (cur.c < cur.o and prev.c > prev.o
            and cur.o >= prev.c and cur.c <= prev.o)


# ── Backtest engine ─────────────────────────────────────────────────────────
@dataclass
class Params:
    side: str = "both"           # long | short | both
    confirm_bars: int = 3
    rr: float = 2.0
    trend_lookback: int = 5      # bars before the engulfing used to confirm the move
    buffer_ticks: float = 0.0    # extra ticks beyond the wick for the stop
    slippage_ticks: float = 0.0  # adverse fill on entry
    tick_size: float = 0.25      # NQ tick
    point_value: float = 20.0    # NQ = $20 / point
    commission: float = 0.0      # $ per round-turn per contract
    max_hold_bars: int = 0       # 0 = hold until stop/target or data end
    allow_overlap: bool = False
    optimistic: bool = False     # target-first on an inside-bar tie


def _swing_low(bars: List[Bar], i: int, lookback: int) -> bool:
    """Engulfing candle i is the lowest low of [i-lookback, i]."""
    lo = min(bars[k].l for k in range(max(0, i - lookback), i + 1))
    return bars[i].l <= lo + 1e-9


def _swing_high(bars: List[Bar], i: int, lookback: int) -> bool:
    hi = max(bars[k].h for k in range(max(0, i - lookback), i + 1))
    return bars[i].h >= hi - 1e-9


def _detect_signals(bars: List[Bar], p: Params) -> List[Tuple[str, int]]:
    """Return (side, signal_idx) for every bar that completes a valid, confirmed
    setup with a valid entry bar available."""
    out: List[Tuple[str, int]] = []
    n = len(bars)
    need_after = p.confirm_bars + 1  # confirms + the entry bar
    for i in range(p.trend_lookback + 1, n - need_after):
        prev, cur = bars[i - 1], bars[i]

        if p.side in ("long", "both") and is_bullish_engulf(prev, cur):
            if _swing_low(bars, i, p.trend_lookback):
                body_bottom = cur.o  # bullish body bottom = open
                if all(bars[i + k].c >= body_bottom - 1e-9
                       for k in range(1, p.confirm_bars + 1)):
                    out.append(("long", i))

        if p.side in ("short", "both") and is_bearish_engulf(prev, cur):
            if _swing_high(bars, i, p.trend_lookback):
                body_top = cur.o  # bearish body top = open
                if all(bars[i + k].c <= body_top + 1e-9
                       for k in range(1, p.confirm_bars + 1)):
                    out.append(("short", i))
    return out


def _simulate_one(bars: List[Bar], side: str, i: int, p: Params) -> Optional[Trade]:
    eng = bars[i]
    entry_idx = i + p.confirm_bars + 1
    if entry_idx >= len(bars):
        return None
    slip = p.slippage_ticks * p.tick_size
    buf = p.buffer_ticks * p.tick_size

    if side == "long":
        entry = bars[entry_idx].o + slip
        stop = eng.l - buf
        risk = entry - stop
        if risk <= 0:
            return None
        target = entry + p.rr * risk
    else:  # short
        entry = bars[entry_idx].o - slip
        stop = eng.h + buf
        risk = stop - entry
        if risk <= 0:
            return None
        target = entry - p.rr * risk

    t = Trade(side=side, signal_idx=i, entry_idx=entry_idx,
              entry_ts=bars[entry_idx].ts, entry=entry, stop=stop,
              target=target, risk_pts=risk)

    last = len(bars) - 1 if p.max_hold_bars <= 0 else min(len(bars) - 1, entry_idx + p.max_hold_bars - 1)
    for j in range(entry_idx, last + 1):
        b = bars[j]
        if side == "long":
            hit_stop = b.l <= stop
            hit_tgt = b.h >= target
        else:
            hit_stop = b.h >= stop
            hit_tgt = b.l <= target
        if hit_stop and hit_tgt:
            win = p.optimistic  # tie → stop first unless optimistic
        elif hit_stop:
            win = False
        elif hit_tgt:
            win = True
        else:
            continue
        t.exit_idx, t.exit_ts = j, b.ts
        t.exit = target if win else stop
        t.outcome = "win" if win else "loss"
        t.r_result = p.rr if win else -1.0
        return t

    # Unresolved at data end → mark to market at last close.
    b = bars[last]
    t.exit_idx, t.exit_ts, t.exit = last, b.ts, b.c
    t.outcome = "timeout"
    t.r_result = ((b.c - entry) if side == "long" else (entry - b.c)) / risk
    return t


def run_backtest(bars: List[Bar], p: Params) -> List[Trade]:
    signals = _detect_signals(bars, p)
    trades: List[Trade] = []
    next_free = -1
    for side, i in signals:
        if not p.allow_overlap and i + p.confirm_bars + 1 <= next_free:
            continue
        t = _simulate_one(bars, side, i, p)
        if t is None:
            continue
        trades.append(t)
        next_free = t.exit_idx
    return trades


# ── Metrics & reporting ───────────────────────────────────────────────────────
def _max_drawdown(equity: List[float]) -> float:
    peak = -math.inf
    mdd = 0.0
    for v in equity:
        peak = max(peak, v)
        mdd = max(mdd, peak - v)
    return mdd


def summarize(trades: List[Trade], p: Params) -> dict:
    def block(ts: List[Trade]) -> dict:
        n = len(ts)
        wins = [t for t in ts if t.outcome == "win"]
        losses = [t for t in ts if t.outcome == "loss"]
        timeouts = [t for t in ts if t.outcome == "timeout"]
        r_list = [t.r_result for t in ts]
        gross_win = sum(r for r in r_list if r > 0)
        gross_loss = sum(r for r in r_list if r < 0)
        total_r = sum(r_list)
        # cumulative equity in R for drawdown
        eq, run = [], 0.0
        for r in r_list:
            run += r
            eq.append(run)
        money = sum(t.r_result * t.risk_pts * p.point_value - p.commission for t in ts)
        return {
            "trades": n,
            "wins": len(wins),
            "losses": len(losses),
            "timeouts": len(timeouts),
            "win_rate": (len(wins) / n * 100.0) if n else 0.0,
            "total_R": total_r,
            "expectancy_R": (total_r / n) if n else 0.0,
            "profit_factor": (gross_win / abs(gross_loss)) if gross_loss else math.inf,
            "max_dd_R": _max_drawdown(eq),
            "net_usd": money,
        }

    return {
        "all": block(trades),
        "long": block([t for t in trades if t.side == "long"]),
        "short": block([t for t in trades if t.side == "short"]),
    }


def _fmt(s: dict) -> str:
    pf = "inf" if s["profit_factor"] == math.inf else f"{s['profit_factor']:.2f}"
    return (f"trades={s['trades']:>4}  win%={s['win_rate']:5.1f}  "
            f"W/L/TO={s['wins']}/{s['losses']}/{s['timeouts']}  "
            f"totalR={s['total_R']:+7.1f}  exp/trade={s['expectancy_R']:+.3f}R  "
            f"PF={pf:>5}  maxDD={s['max_dd_R']:.1f}R  net=${s['net_usd']:+,.0f}")


def print_report(bars: List[Bar], trades: List[Trade], p: Params) -> dict:
    rep = summarize(trades, p)
    span = f"{bars[0].ts:%Y-%m-%d %H:%M} → {bars[-1].ts:%Y-%m-%d %H:%M}" if bars else "n/a"
    print("=" * 78)
    print("ENGULFING REVERSAL + 3-BAR HOLD  —  BACKTEST REPORT")
    print("=" * 78)
    print(f"Bars: {len(bars):,}   Span: {span}")
    print(f"Setup: side={p.side}  confirm_bars={p.confirm_bars}  RR=1:{p.rr:g}  "
          f"trend_lookback={p.trend_lookback}  stop=wick-{p.buffer_ticks}tk  "
          f"slippage={p.slippage_ticks}tk  tie={'target' if p.optimistic else 'stop'}-first")
    print("-" * 78)
    print(f"ALL   : {_fmt(rep['all'])}")
    print(f"LONG  : {_fmt(rep['long'])}")
    print(f"SHORT : {_fmt(rep['short'])}")
    print("=" * 78)
    return rep


def write_trades_csv(trades: List[Trade], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csvmod.writer(f)
        w.writerow(["side", "signal_ts", "entry_ts", "entry", "stop", "target",
                    "risk_pts", "exit_ts", "exit", "outcome", "R"])
        for t in trades:
            w.writerow([
                t.side,
                f"{t.entry_ts:%Y-%m-%d %H:%M}",  # signal ~ entry-1; entry_ts is precise
                f"{t.entry_ts:%Y-%m-%d %H:%M}",
                f"{t.entry:.2f}", f"{t.stop:.2f}", f"{t.target:.2f}",
                f"{t.risk_pts:.2f}",
                f"{t.exit_ts:%Y-%m-%d %H:%M}" if t.exit_ts else "",
                f"{t.exit:.2f}", t.outcome, f"{t.r_result:+.3f}",
            ])


def write_equity_csv(trades: List[Trade], path: Path) -> None:
    run = 0.0
    with open(path, "w", newline="") as f:
        w = csvmod.writer(f)
        w.writerow(["n", "exit_ts", "trade_R", "cum_R"])
        for n, t in enumerate(trades, 1):
            run += t.r_result
            w.writerow([n, f"{t.exit_ts:%Y-%m-%d %H:%M}" if t.exit_ts else "",
                        f"{t.r_result:+.3f}", f"{run:+.3f}"])


def maybe_plot_equity(trades: List[Trade], path: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    run, eq = 0.0, []
    for t in trades:
        run += t.r_result
        eq.append(run)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(range(1, len(eq) + 1), eq, lw=1.4)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_title("Equity curve (R) — engulfing reversal + 3-bar hold")
    ax.set_xlabel("trade #")
    ax.set_ylabel("cumulative R")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ── Synthetic data (engine smoke test only — NOT real market data) ────────────
def make_synthetic(days: int = 63, seed: int = 7, start_price: float = 18000.0,
                   bars_per_day: int = 276) -> List[Bar]:
    """Random-walk 5m Globex-ish bars. For validating the engine only."""
    rng = random.Random(seed)
    bars: List[Bar] = []
    px = start_price
    ts = datetime(2026, 2, 24, 18, 0, tzinfo=timezone.utc)  # ~Globex open
    step = timedelta(minutes=5)
    for _ in range(days):
        for _ in range(bars_per_day):
            o = px
            # intrabar mini random walk for realistic H/L
            hi = lo = o
            for _ in range(5):
                px += rng.gauss(0, 6.0)
                hi = max(hi, px)
                lo = min(lo, px)
            c = px
            bars.append(Bar(ts=ts, o=round(o, 2), h=round(hi, 2),
                            l=round(lo, 2), c=round(c, 2),
                            v=rng.randint(100, 2000)))
            ts += step
        ts += timedelta(hours=1)  # daily maintenance gap
    return bars


# ── Self-test (deterministic asserts on hand-crafted bars) ────────────────────
def _selftest() -> int:
    def b(o, h, l, c):
        # timestamp is irrelevant to the logic; use a running clock
        _selftest.t = getattr(_selftest, "t", datetime(2026, 1, 1, tzinfo=timezone.utc))
        bar = Bar(ts=_selftest.t, o=o, h=h, l=l, c=c, v=1)
        _selftest.t += timedelta(minutes=5)
        return bar

    p = Params(side="both", confirm_bars=3, rr=2.0, trend_lookback=5, tick_size=1.0)

    # ── Case 1: LONG winner ──────────────────────────────────────────────────
    # 6 down bars (engulfing makes the swing low), bullish engulf, 3 confirms
    # holding the body (open=100), then target hit before stop.
    bars = [
        b(130, 131, 129, 130), b(129, 130, 128, 128), b(128, 129, 126, 126),
        b(126, 127, 124, 124), b(124, 125, 121, 122),
        # engulfed bearish candle i-1:
        b(105, 106, 100, 101),
        # bullish ENGULFING i: body 100→107 engulfs 101→105, low=99 (swing low)
        b(100, 108, 99, 107),
        # 3 confirms close >= 100 (body bottom):
        b(107, 110, 105, 109), b(109, 112, 107, 111), b(111, 113, 108, 112),
        # entry bar (open=112). risk = 112-99 = 13, target = 112+26 = 138.
        b(112, 120, 111, 119),
        b(119, 140, 118, 139),   # high 140 >= 138 → WIN
    ]
    trades = run_backtest(bars, p)
    assert len(trades) == 1, f"C1 expected 1 trade, got {len(trades)}"
    t = trades[0]
    assert t.side == "long" and t.outcome == "win", f"C1 {t.side}/{t.outcome}"
    assert abs(t.stop - 99) < 1e-6 and abs(t.entry - 112) < 1e-6, f"C1 stop/entry {t.stop}/{t.entry}"
    assert abs(t.target - 138) < 1e-6, f"C1 target {t.target}"
    print("  [ok] Case 1: LONG winner detected, entry/stop/target correct")

    # ── Case 2: LONG loser (stop hit first) ──────────────────────────────────
    bars2 = [
        b(130, 131, 129, 130), b(129, 130, 128, 128), b(128, 129, 126, 126),
        b(126, 127, 124, 124), b(124, 125, 121, 122),
        b(105, 106, 100, 101),
        b(100, 108, 99, 107),
        b(107, 110, 105, 109), b(109, 112, 107, 111), b(111, 113, 108, 112),
        b(112, 120, 111, 119),
        b(119, 121, 98, 100),    # low 98 <= stop 99 → LOSS
    ]
    trades2 = run_backtest(bars2, p)
    assert len(trades2) == 1 and trades2[0].outcome == "loss", \
        f"C2 {[ (x.side,x.outcome) for x in trades2 ]}"
    assert abs(trades2[0].r_result + 1.0) < 1e-9, f"C2 R {trades2[0].r_result}"
    print("  [ok] Case 2: LONG loser, R = -1.0")

    # ── Case 3: confirmation fails (a confirm candle closes below the body) ───
    bars3 = [
        b(130, 131, 129, 130), b(129, 130, 128, 128), b(128, 129, 126, 126),
        b(126, 127, 124, 124), b(124, 125, 121, 122),
        b(105, 106, 100, 101),
        b(100, 108, 99, 107),
        b(107, 110, 105, 109), b(109, 112, 99, 98),   # closes 98 < body 100 → INVALID
        b(98, 100, 97, 99),
        b(99, 105, 98, 104), b(104, 130, 103, 129),
    ]
    trades3 = run_backtest(bars3, p)
    assert len(trades3) == 0, f"C3 expected 0 trades, got {len(trades3)}"
    print("  [ok] Case 3: confirmation rejection works (0 trades)")

    # ── Case 4: SHORT winner (mirror) ────────────────────────────────────────
    bars4 = [
        b(70, 71, 69, 70), b(71, 72, 70, 72), b(72, 74, 71, 74),
        b(74, 76, 73, 76), b(76, 79, 75, 78),
        b(95, 100, 94, 99),                 # bullish candle i-1
        b(100, 101, 92, 93),                # bearish ENGULFING: body 100→93 engulfs 95→99, high=101 (swing high)
        b(93, 95, 90, 91), b(91, 93, 88, 89), b(89, 91, 86, 88),
        b(88, 89, 80, 81),                  # entry open=88, risk=101-88=13, target=88-26=62
        b(81, 82, 60, 61),                  # low 60 <= 62 → WIN
    ]
    trades4 = run_backtest(bars4, p)
    assert len(trades4) == 1, f"C4 expected 1 trade, got {len(trades4)}"
    assert trades4[0].side == "short" and trades4[0].outcome == "win", \
        f"C4 {trades4[0].side}/{trades4[0].outcome}"
    assert abs(trades4[0].stop - 101) < 1e-6 and abs(trades4[0].entry - 88) < 1e-6, \
        f"C4 stop/entry {trades4[0].stop}/{trades4[0].entry}"
    print("  [ok] Case 4: SHORT winner detected (mirror logic)")

    print("\nALL SELF-TESTS PASSED ✓")
    return 0


# ── CLI ───────────────────────────────────────────────────────────────────────
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Engulfing reversal + 3-bar hold backtest")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--csv", type=str, help="Path to OHLC CSV (real data)")
    src.add_argument("--synthetic", action="store_true",
                     help="Use synthetic random-walk data (engine smoke test, NOT real)")
    src.add_argument("--selftest", action="store_true",
                     help="Run deterministic engine asserts and exit")
    ap.add_argument("--days", type=int, default=63, help="Synthetic: trading days (~3mo=63)")
    ap.add_argument("--seed", type=int, default=7, help="Synthetic: RNG seed")
    ap.add_argument("--side", choices=["long", "short", "both"], default="both")
    ap.add_argument("--confirm-bars", type=int, default=3)
    ap.add_argument("--rr", type=float, default=2.0, help="Reward:risk (2.0 = 1:2)")
    ap.add_argument("--trend-lookback", type=int, default=5)
    ap.add_argument("--buffer-ticks", type=float, default=0.0)
    ap.add_argument("--slippage-ticks", type=float, default=0.0)
    ap.add_argument("--tick-size", type=float, default=0.25)
    ap.add_argument("--point-value", type=float, default=20.0)
    ap.add_argument("--commission", type=float, default=0.0)
    ap.add_argument("--max-hold-bars", type=int, default=0)
    ap.add_argument("--allow-overlap", action="store_true")
    ap.add_argument("--optimistic", action="store_true", help="Tie → target fills first")
    ap.add_argument("--out-dir", type=str, default="data", help="Where to write outputs")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.selftest:
        return _selftest()

    p = Params(
        side=args.side, confirm_bars=args.confirm_bars, rr=args.rr,
        trend_lookback=args.trend_lookback, buffer_ticks=args.buffer_ticks,
        slippage_ticks=args.slippage_ticks, tick_size=args.tick_size,
        point_value=args.point_value, commission=args.commission,
        max_hold_bars=args.max_hold_bars, allow_overlap=args.allow_overlap,
        optimistic=args.optimistic,
    )

    if args.csv:
        bars = load_csv(Path(args.csv))
        tag = Path(args.csv).stem
    elif args.synthetic:
        bars = make_synthetic(days=args.days, seed=args.seed)
        tag = f"synthetic_{args.days}d"
        print("⚠  SYNTHETIC DATA — results are an engine smoke test, NOT a real edge.\n")
    else:
        print("Nothing to do. Pass --csv FILE, --synthetic, or --selftest.")
        return 2

    if len(bars) < 30:
        print(f"Not enough bars ({len(bars)}).")
        return 1

    trades = run_backtest(bars, p)
    print_report(bars, trades, p)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trades_path = out_dir / f"backtest_engulf_{tag}_{stamp}_trades.csv"
    equity_path = out_dir / f"backtest_engulf_{tag}_{stamp}_equity.csv"
    write_trades_csv(trades, trades_path)
    write_equity_csv(trades, equity_path)
    print(f"\nTrades  → {trades_path}")
    print(f"Equity  → {equity_path}")
    png = maybe_plot_equity(trades, out_dir / f"backtest_engulf_{tag}_{stamp}_equity.png")
    if png:
        print(f"Plot    → {png}")
    else:
        print("Plot    → (matplotlib not installed; skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
