"""Generate a small, realistic MOCK parking dataset with injected data problems.

Why mock data?  Real gate / payment feeds are private.  The generator simulates
true vehicle sessions first, then writes the files an operator would actually
have (gate events, payments, event calendar, weather) *after* corrupting them:

  * every gate has its own constant clock offset (unsynchronised gate clocks)
  * ~4% of exits and ~2% of entries are never recorded (unmatched events)
  * ~1.5% of scans are duplicated within a few seconds
  * ~2% of plates are typed inconsistently (case / spaces / hyphens), ~0.3% blank
  * ~3% of payments are missing

The *true* sessions are saved separately in data/truth/ and are used ONLY to
validate the cleaning (never by the pipeline itself).

Usage:  python generate_data.py
"""
import heapq
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = pd.Timestamp("2026-09-01")
DAYS = 60
OUT = Path(__file__).parent / "data"

LOTS = pd.DataFrame(
    [("S", "Stadium Lot", 400, 40), ("D", "Downtown Garage", 600, 30), ("T", "Station Lot", 250, 20)],
    columns=["lot_id", "lot_name", "capacity", "hourly_rate"],
)
GATES_BY_LOT = {"S": ["S1", "S2"], "D": ["D1", "D2"], "T": ["T1"]}
# Injected clock error per gate, in seconds (+ = gate clock runs ahead of real time)
GATE_OFFSET_S = {"S1": 0, "S2": 420, "D1": -300, "D2": 0, "T1": 180}
CAR_SHARE = {"S": 0.12, "D": 0.08, "T": 0.02}  # share of event cars parking in each lot
STATES = ["MH", "KA", "DL", "GJ", "TN", "UP", "RJ"]


def _g(h, mu, sd):
    return math.exp(-0.5 * ((h - mu) / sd) ** 2)


def base_rate(lot, hour, weekend):
    """Expected non-event arrivals per hour."""
    h = hour + 0.5
    if lot == "D":  # downtown: commuter peaks on weekdays, shopping on weekends
        return 6 + 28 * _g(h, 13, 3) if weekend else 6 + 40 * _g(h, 9, 1.5) + 15 * _g(h, 13, 2) + 12 * _g(h, 18, 1.5)
    if lot == "T":  # station: early commuters, long stays
        return 2 + 4 * _g(h, 10, 3) if weekend else 2 + 22 * _g(h, 7.5, 1.2) + 4 * _g(h, 17.5, 1.5)
    return 3 + 9 * _g(h, 14, 3) if weekend else 3 + 7 * _g(h, 12, 3)  # stadium lot, quiet without events


def dwell_minutes(lot, rng):
    median = {"S": 120, "D": 240, "T": 540}[lot]
    sigma = {"S": 0.6, "D": 0.7, "T": 0.35}[lot]
    return float(np.clip(rng.lognormal(math.log(median), sigma), 10, 24 * 60))


def make_weather(rng, days):
    hours = pd.date_range(START, periods=days * 24, freq="h")
    rainy_day = rng.random(days) < 0.28
    rows = []
    for i, t in enumerate(hours):
        temp = 26 + 5 * math.sin((t.hour - 9) / 24 * 2 * math.pi) + rng.normal(0, 0.8)
        rain = float(rng.exponential(1.5)) if (rainy_day[i // 24] and rng.random() < 0.5) else 0.0
        rows.append((t, round(temp, 1), round(rain, 2)))
    return pd.DataFrame(rows, columns=["ts", "temp_c", "rain_mm"])


def make_events(rng, days, n_events):
    cand = np.arange(1, days)  # never on day 0 (warm-up day)
    w = np.array([3.0 if (START + pd.Timedelta(days=int(d))).dayofweek >= 4 else 1.0 for d in cand])
    chosen = np.sort(rng.choice(cand, size=min(n_events, len(cand)), replace=False, p=w / w.sum()))
    rows = []
    for k, d in enumerate(chosen, 1):
        start = START + pd.Timedelta(days=int(d), hours=19, minutes=30)
        att = int(rng.integers(5000, 12001))
        lots = "S;D;T" if att > 9000 else "S;D"
        rows.append((f"E{k:03d}", rng.choice(["Cricket match", "Concert", "Football match"]), "City Stadium",
                     start, start + pd.Timedelta(hours=3), att, lots))
    return pd.DataFrame(rows, columns=["event_id", "name", "venue", "start_ts", "end_ts",
                                       "expected_attendance", "affected_lots"])


def make_plates(rng, n):
    plates = set()
    while len(plates) < n:
        plates.add(f"{rng.choice(STATES)}{int(rng.integers(1, 50)):02d}"
                   f"{''.join(rng.choice(list('ABCDEFGHJKLMNPRSTUVWXYZ'), 2))}{int(rng.integers(1000, 10000))}")
    return sorted(plates)


def simulate(rng, weather, events, days):
    """True sessions: dict rows with entry_true, exit_true, gates, plate, ..."""
    rain = weather["rain_mm"].to_numpy()
    plates = make_plates(rng, 4000)
    busy = {}
    sessions = []
    for lot in LOTS.itertuples():
        arrivals = []
        for i in range(days * 24):
            t = START + pd.Timedelta(hours=i)
            lam = base_rate(lot.lot_id, t.hour, t.dayofweek >= 5) * (0.8 if rain[i] > 0.5 else 1.0)
            for _ in range(rng.poisson(lam)):
                arrivals.append((t + pd.Timedelta(seconds=float(rng.uniform(0, 3600))), False, None))
        for ev in events.itertuples():
            if lot.lot_id in ev.affected_lots.split(";"):
                cars = int(ev.expected_attendance / 2.5 * CAR_SHARE[lot.lot_id])
                for o in np.clip(rng.normal(-60, 35, cars), -180, 20):
                    arrivals.append((ev.start_ts + pd.Timedelta(minutes=float(o)), True, ev.end_ts))
        arrivals.sort(key=lambda a: a[0])
        heap = []
        for ts, is_ev, end in arrivals:
            while heap and heap[0] <= ts:
                heapq.heappop(heap)
            if len(heap) >= lot.capacity:
                continue  # lot full: car turned away
            if is_ev:
                exit_ts = end + pd.Timedelta(minutes=float(max(rng.normal(25, 12), 3)))
            else:
                exit_ts = ts + pd.Timedelta(minutes=dwell_minutes(lot.lot_id, rng))
            for _ in range(30):
                p = plates[int(rng.integers(len(plates)))]
                if busy.get((p, lot.lot_id), pd.Timestamp.min) <= ts:
                    break
            else:
                continue
            busy[(p, lot.lot_id)] = exit_ts + pd.Timedelta(minutes=10)
            heapq.heappush(heap, exit_ts)
            sessions.append(dict(lot_id=lot.lot_id, plate=p, entry_true=ts, exit_true=exit_ts,
                                 entry_gate=str(rng.choice(GATES_BY_LOT[lot.lot_id])),
                                 exit_gate=str(rng.choice(GATES_BY_LOT[lot.lot_id])),
                                 is_event_arrival=is_ev, rate=int(lot.hourly_rate)))
    df = pd.DataFrame(sessions).sort_values("entry_true").reset_index(drop=True)
    df.insert(0, "session_id", [f"T{i:06d}" for i in range(1, len(df) + 1)])
    return df


def _dirty(plate, rng):
    k = int(rng.integers(3))
    if k == 0:
        return plate.lower()
    if k == 1:
        return plate[:4] + " " + plate[4:]
    return plate[:2] + "-" + plate[2:4] + "-" + plate[4:]


def corrupt(truth, rng, days):
    """Turn true sessions into the messy files an operator would really have."""
    end = START + pd.Timedelta(days=days)
    gate_rows, pay_rows = [], []
    for s in truth.itertuples():
        e_ts = s.entry_true + pd.Timedelta(seconds=GATE_OFFSET_S[s.entry_gate] + float(rng.uniform(-2, 2)))
        x_ts = s.exit_true + pd.Timedelta(seconds=GATE_OFFSET_S[s.exit_gate] + float(rng.uniform(-2, 2)))
        if s.entry_true < end and rng.random() > 0.02:
            gate_rows.append((s.lot_id, s.entry_gate, s.plate, "ENTRY", e_ts))
        if s.exit_true < end and rng.random() > 0.04:
            gate_rows.append((s.lot_id, s.exit_gate, s.plate, "EXIT", x_ts))
        # payments are made on a synchronised server clock, 2-12 min before the exit
        paid = max(s.exit_true - pd.Timedelta(minutes=float(rng.uniform(2, 12))), s.entry_true + pd.Timedelta(minutes=1))
        hours = max(1, math.ceil((s.exit_true - s.entry_true).total_seconds() / 3600))
        if paid < end and rng.random() > 0.03:
            pay_rows.append((s.lot_id, s.plate, paid, hours * s.rate, str(rng.choice(["UPI", "CARD", "CASH"]))))
    g = pd.DataFrame(gate_rows, columns=["lot_id", "gate_id", "plate", "event_type", "timestamp"])
    dup = g[rng.random(len(g)) < 0.015].copy()
    dup["timestamp"] = dup["timestamp"] + pd.to_timedelta(rng.uniform(1, 20, len(dup)), unit="s")
    g = pd.concat([g, dup], ignore_index=True)
    r = rng.random(len(g))
    g["plate"] = [None if x < 0.003 else (_dirty(p, rng) if x < 0.023 else p) for p, x in zip(g["plate"], r)]
    g = g.sort_values("timestamp").reset_index(drop=True)
    g.insert(0, "event_id", [f"G{i:06d}" for i in range(1, len(g) + 1)])
    g["timestamp"] = g["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    p = pd.DataFrame(pay_rows, columns=["lot_id", "plate", "paid_ts", "amount", "method"])
    p["plate"] = [_dirty(x, rng) if rng.random() < 0.01 else x for x in p["plate"]]
    p = p.sort_values("paid_ts").reset_index(drop=True)
    p.insert(0, "txn_id", [f"P{i:06d}" for i in range(1, len(p) + 1)])
    p["paid_ts"] = p["paid_ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return g, p


def generate(out_dir=OUT, days=DAYS, n_events=14, seed=SEED):
    out_dir = Path(out_dir)
    raw, truth_dir = out_dir / "raw", out_dir / "truth"
    raw.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    weather = make_weather(rng, days)
    events = make_events(rng, days, n_events)
    truth = simulate(rng, weather, events, days)
    gate, pay = corrupt(truth, rng, days)

    LOTS.to_csv(raw / "lots.csv", index=False)
    gate.to_csv(raw / "gate_events.csv", index=False)
    pay.to_csv(raw / "payments.csv", index=False)
    events.to_csv(raw / "events.csv", index=False)
    weather.to_csv(raw / "weather.csv", index=False)
    truth.to_csv(truth_dir / "truth_sessions.csv", index=False)
    print(f"Wrote {len(gate):,} gate events, {len(pay):,} payments, {len(events)} events, "
          f"{len(weather):,} weather rows to {raw}")
    return out_dir


if __name__ == "__main__":
    generate()
