"""Smart Parking analytics pipeline.

raw CSVs  ->  clean  ->  correct gate clocks  ->  rebuild sessions  ->  occupancy
          ->  peak periods  ->  event vs non-event comparison  ->  SQLite

Run:  python pipeline.py            (uses data/raw, generates it first if missing)
      python pipeline.py --regenerate
"""
import argparse
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
TRUTH_DIR = ROOT / "data" / "truth"
DB_PATH = ROOT / "data" / "parking.db"

DUP_WINDOW_S = 120        # same plate/gate/type within 2 min = duplicate scan
PAY_MATCH_MIN = 60        # exit <-> payment matching tolerance
MAX_DWELL_H = 48          # longer "sessions" are treated as a missing event
MIN_GATE_N = 30           # min matched exits needed to trust a gate-clock estimate
WARMUP_DAYS = 1           # first day excluded from statistics (lot starts empty)
RAIN_DAY_MM = 2.0         # daily rain total that counts as a "rainy day"
BIN = "15min"
METRICS = ["entries", "peak_occ_pct", "evening_peak_pct", "avg_dwell_min", "revenue"]


# --------------------------------------------------------------------------- helpers
def norm_plate(s):
    """'mh-12 ab 1234' -> 'MH12AB1234'; blank -> None."""
    if s is None or (isinstance(s, float) and np.isnan(s)) or pd.isna(s):
        return None
    p = re.sub(r"[^A-Z0-9]", "", str(s).upper())
    return p or None


def _ns(series):
    return pd.Series(series).to_numpy("datetime64[ns]")


def occupancy_at(entries, exits, grid):
    """Vehicles inside at each grid instant = entries so far - exits so far."""
    e = np.sort(_ns(pd.Series(entries).dropna()))
    x = np.sort(_ns(pd.Series(exits).dropna()))
    g = grid.to_numpy("datetime64[ns]")
    return np.maximum(np.searchsorted(e, g, side="right") - np.searchsorted(x, g, side="right"), 0)


def load_raw(raw_dir=RAW_DIR):
    raw_dir = Path(raw_dir)
    return dict(
        lots=pd.read_csv(raw_dir / "lots.csv"),
        gate=pd.read_csv(raw_dir / "gate_events.csv", parse_dates=["timestamp"]),
        pay=pd.read_csv(raw_dir / "payments.csv", parse_dates=["paid_ts"]),
        events=pd.read_csv(raw_dir / "events.csv", parse_dates=["start_ts", "end_ts"]),
        weather=pd.read_csv(raw_dir / "weather.csv", parse_dates=["ts"]),
    )


# --------------------------------------------------------------------------- 1. clean
def clean_gate_events(raw):
    """Normalise plates, drop blanks and duplicate scans."""
    ev = raw.copy()
    stats = {"gate_rows_raw": len(ev)}
    ev["plate_raw"] = ev["plate"]
    ev["plate"] = ev["plate"].map(norm_plate)
    ev["event_type"] = ev["event_type"].astype(str).str.strip().str.upper()
    ev = ev[ev["event_type"].isin(["ENTRY", "EXIT"])]
    stats["plates_reformatted"] = int((ev["plate"].notna() & (ev["plate"] != ev["plate_raw"])).sum())
    stats["rows_blank_plate_dropped"] = int(ev["plate"].isna().sum())
    ev = ev.dropna(subset=["plate", "timestamp"])
    ev = ev.sort_values(["plate", "lot_id", "gate_id", "event_type", "timestamp"])
    gap = ev.groupby(["plate", "lot_id", "gate_id", "event_type"])["timestamp"].diff().dt.total_seconds()
    dup = gap < DUP_WINDOW_S
    stats["duplicate_scans_removed"] = int(dup.sum())
    ev = ev[~dup].rename(columns={"timestamp": "ts_raw"}).sort_values("ts_raw").reset_index(drop=True)
    return ev.drop(columns=["plate_raw"]), stats


def clean_payments(raw):
    p = raw.copy()
    p["plate"] = p["plate"].map(norm_plate)
    p = p.dropna(subset=["plate", "paid_ts"]).sort_values("paid_ts").reset_index(drop=True)
    p["pay_id"] = np.arange(len(p))
    return p


# --------------------------------------------------------------------------- 2. clocks
def estimate_gate_offsets(ev, pay):
    """Estimate each gate clock's error using payments as the reference clock.

    Payments come from one synchronised server.  For every EXIT we find the same
    vehicle's payment; (exit time - payment time) should be the same typical lag at
    every gate.  A gate whose median lag differs from the median-of-gates is running
    fast/slow by that difference.  Assumes most gates are right (median reference).
    """
    ex = ev[ev["event_type"] == "EXIT"][["plate", "lot_id", "gate_id", "ts_raw"]].sort_values("ts_raw")
    m = pd.merge_asof(ex, pay[["plate", "lot_id", "paid_ts"]], left_on="ts_raw", right_on="paid_ts",
                      by=["plate", "lot_id"], direction="nearest", tolerance=pd.Timedelta(minutes=PAY_MATCH_MIN))
    m = m.dropna(subset=["paid_ts"])
    m["lag_s"] = (m["ts_raw"] - m["paid_ts"]).dt.total_seconds()
    off = m.groupby("gate_id")["lag_s"].agg(n_matched_exits="count", median_lag_s="median").reset_index()
    all_gates = pd.DataFrame({"gate_id": sorted(ev["gate_id"].unique())})
    off = all_gates.merge(off, on="gate_id", how="left")
    off["n_matched_exits"] = off["n_matched_exits"].fillna(0).astype(int)
    trusted = off["n_matched_exits"] >= MIN_GATE_N
    ref = float(off.loc[trusted, "median_lag_s"].median()) if trusted.any() else 0.0
    off["offset_s"] = np.where(trusted, (off["median_lag_s"] - ref).round(), 0.0)
    off["trusted"] = trusted
    return off, ref


# --------------------------------------------------------------------------- 3. sessions
def pair_sessions(ev):
    """Rebuild entry->exit sequences per (plate, lot) on the corrected clock."""
    recs = []

    def rec(plate, lot, entry, exit_, status, bound=pd.NaT):
        recs.append(dict(plate=plate, lot_id=lot,
                         entry_ts=entry[0] if entry else pd.NaT, entry_gate=entry[1] if entry else None,
                         exit_ts=exit_[0] if exit_ else pd.NaT, exit_gate=exit_[1] if exit_ else None,
                         status=status, bound_ts=bound))

    for (plate, lot), grp in ev.sort_values("ts_corr").groupby(["plate", "lot_id"], sort=False):
        open_ = None
        for ts, typ, gate in zip(grp["ts_corr"], grp["event_type"], grp["gate_id"]):
            if typ == "ENTRY":
                if open_ is not None:                       # previous entry never saw an exit
                    rec(plate, lot, open_, None, "unmatched_entry", bound=ts)
                open_ = (ts, gate)
            else:
                if open_ is None:                           # exit with no entry
                    rec(plate, lot, None, (ts, gate), "orphan_exit")
                elif (ts - open_[0]).total_seconds() / 3600 > MAX_DWELL_H:
                    rec(plate, lot, open_, None, "unmatched_entry", bound=ts)
                    rec(plate, lot, None, (ts, gate), "orphan_exit")
                    open_ = None
                else:
                    rec(plate, lot, open_, (ts, gate), "matched")
                    open_ = None
        if open_ is not None:
            rec(plate, lot, open_, None, "unmatched_entry")
    return pd.DataFrame(recs)


def build_sessions(ev, pay, ref_lag_s, data_end):
    s = pair_sessions(ev)
    for c in ["entry_ts", "exit_ts", "bound_ts"]:
        s[c] = pd.to_datetime(s[c])
    s["sid"] = np.arange(len(s))

    # typical dwell per lot, from fully observed sessions
    dwell = (s.loc[s.status == "matched"].assign(d=lambda d: (d.exit_ts - d.entry_ts).dt.total_seconds() / 60)
             .groupby("lot_id")["d"].median())
    global_dwell = float(dwell.median()) if len(dwell) else 120.0
    s["lot_dwell_min"] = s["lot_id"].map(dwell).fillna(global_dwell)

    # 1) attach payments to sessions that have an exit
    s["paid_ts"], s["paid_amount"], s["pay_id"] = pd.NaT, np.nan, np.nan
    left = s[s["exit_ts"].notna()].sort_values("exit_ts")
    m = pd.merge_asof(left[["sid", "plate", "lot_id", "exit_ts"]], pay[["plate", "lot_id", "paid_ts", "amount", "pay_id"]],
                      left_on="exit_ts", right_on="paid_ts", by=["plate", "lot_id"], direction="nearest",
                      tolerance=pd.Timedelta(minutes=PAY_MATCH_MIN)).set_index("sid")
    idx = m.index[m["paid_ts"].notna()]
    s.loc[s["sid"].isin(idx), ["paid_ts", "paid_amount", "pay_id"]] = (
        m.loc[s.loc[s["sid"].isin(idx), "sid"], ["paid_ts", "amount", "pay_id"]].to_numpy())
    s["paid_ts"] = pd.to_datetime(s["paid_ts"])

    # 2) unmatched entries: look for an unused payment after the entry (and before the next entry)
    used = set(s["pay_id"].dropna().astype(int))
    rem = pay[~pay["pay_id"].isin(used)].sort_values("paid_ts")
    um = s[s["status"] == "unmatched_entry"].sort_values("entry_ts")
    if len(um) and len(rem):
        m2 = pd.merge_asof(um[["sid", "plate", "lot_id", "entry_ts", "bound_ts"]],
                           rem[["plate", "lot_id", "paid_ts", "amount", "pay_id"]], left_on="entry_ts",
                           right_on="paid_ts", by=["plate", "lot_id"], direction="forward",
                           tolerance=pd.Timedelta(hours=24))
        ok = m2["paid_ts"].notna() & (m2["bound_ts"].isna() | (m2["paid_ts"] < m2["bound_ts"]))
        for r in m2[ok].itertuples():
            s.loc[s.sid == r.sid, ["paid_ts", "paid_amount", "pay_id"]] = [r.paid_ts, r.amount, r.pay_id]
        s["paid_ts"] = pd.to_datetime(s["paid_ts"])

    # 3) impute the missing side
    one_min = pd.Timedelta(minutes=1)
    for i in s.index[s["status"] == "unmatched_entry"]:
        if pd.notna(s.at[i, "paid_ts"]):
            est = s.at[i, "paid_ts"] + pd.Timedelta(seconds=ref_lag_s)
            s.at[i, "status"] = "exit_from_payment"
        else:
            est = s.at[i, "entry_ts"] + pd.Timedelta(minutes=float(s.at[i, "lot_dwell_min"]))
            s.at[i, "status"] = "exit_median_dwell"
        s.at[i, "exit_ts"] = min(max(est, s.at[i, "entry_ts"] + one_min), data_end).round("s")
    for i in s.index[s["status"] == "orphan_exit"]:
        s.at[i, "entry_ts"] = (s.at[i, "exit_ts"] - pd.Timedelta(minutes=float(s.at[i, "lot_dwell_min"]))).round("s")
        s.at[i, "status"] = "entry_imputed"

    s["dwell_min"] = ((s["exit_ts"] - s["entry_ts"]).dt.total_seconds() / 60).round(1)
    s = s.sort_values("entry_ts").reset_index(drop=True)
    s["session_id"] = [f"S{i:06d}" for i in range(1, len(s) + 1)]
    s["is_imputed"] = s["status"] != "matched"
    cols = ["session_id", "lot_id", "plate", "entry_ts", "exit_ts", "dwell_min", "entry_gate", "exit_gate",
            "status", "is_imputed", "paid_ts", "paid_amount"]
    return s[cols]


# --------------------------------------------------------------------------- 4. occupancy
def build_occupancy(sessions, lots, start, end):
    grid = pd.date_range(start, end, freq=BIN, inclusive="left")
    frames = []
    matched = sessions[~sessions["is_imputed"]]
    for lot in lots.itertuples():
        a = sessions[sessions.lot_id == lot.lot_id]
        b = matched[matched.lot_id == lot.lot_id]
        est = occupancy_at(a["entry_ts"], a["exit_ts"], grid)
        low = occupancy_at(b["entry_ts"], b["exit_ts"], grid)
        frames.append(pd.DataFrame({
            "ts": grid, "lot_id": lot.lot_id, "occupancy_est": est, "occupancy_matched": low,
            "capacity": lot.capacity, "occ_pct": np.minimum(est / lot.capacity, 1.0),
            "over_capacity": est > lot.capacity}))
    occ = pd.concat(frames, ignore_index=True)
    occ["date"] = occ["ts"].dt.normalize()
    return occ


# --------------------------------------------------------------------------- 5. daily / peaks / events
def build_daily(sessions, occ, pay, events, weather, lots, start):
    occ = occ.assign(hour=occ["ts"].dt.hour)
    d = occ.groupby(["lot_id", "date"]).agg(peak_occ_pct=("occ_pct", "max"), peak_occupancy=("occupancy_est", "max"),
                                            mean_occ_pct=("occ_pct", "mean")).reset_index()
    ev_pk = occ[occ["hour"].between(17, 22)].groupby(["lot_id", "date"])["occ_pct"].max().rename("evening_peak_pct")
    d = d.merge(ev_pk.reset_index(), on=["lot_id", "date"], how="left")

    s = sessions.assign(date=sessions["entry_ts"].dt.normalize())
    d = d.merge(s.groupby(["lot_id", "date"]).size().rename("entries").reset_index(), on=["lot_id", "date"], how="left")
    d = d.merge(s[~s["is_imputed"]].groupby(["lot_id", "date"])["dwell_min"].mean().rename("avg_dwell_min").reset_index(),
                on=["lot_id", "date"], how="left")
    d = d.merge(s.groupby(["lot_id", "date"])["is_imputed"].mean().rename("imputed_share").reset_index(),
                on=["lot_id", "date"], how="left")
    rev = pay.assign(date=pay["paid_ts"].dt.normalize()).groupby(["lot_id", "date"])["amount"].sum().rename("revenue")
    d = d.merge(rev.reset_index(), on=["lot_id", "date"], how="left")
    d["entries"] = d["entries"].fillna(0)
    d["revenue"] = d["revenue"].fillna(0.0)

    w = weather.assign(date=weather["ts"].dt.normalize()).groupby("date").agg(
        rain_mm=("rain_mm", "sum"), temp_c=("temp_c", "mean")).reset_index()
    d = d.merge(w, on="date", how="left")
    d["rainy_day"] = d["rain_mm"].fillna(0) >= RAIN_DAY_MM

    flag = set()
    ev_name = {}
    for e in events.itertuples():
        for lot in str(e.affected_lots).split(";"):
            flag.add((lot.strip(), e.start_ts.normalize()))
            ev_name[(lot.strip(), e.start_ts.normalize())] = e.name
    d["is_event_day"] = [(l, t) in flag for l, t in zip(d["lot_id"], d["date"])]
    d["event_name"] = [ev_name.get((l, t)) for l, t in zip(d["lot_id"], d["date"])]
    d["day_type"] = np.where(d["date"].dt.dayofweek >= 5, "weekend", "weekday")
    d["in_analysis"] = d["date"] >= (start + pd.Timedelta(days=WARMUP_DAYS))
    return d


def build_profile_and_peaks(occ, daily):
    o = occ.drop(columns=["is_event_day"], errors="ignore").merge(
        daily[["lot_id", "date", "is_event_day", "day_type", "in_analysis"]], on=["lot_id", "date"])
    o = o[o["in_analysis"]]
    o["scope"] = np.where(o["is_event_day"], "event_day", "non_event_day")
    o["hour"] = o["ts"].dt.hour
    prof = o.groupby(["lot_id", "scope", "day_type", "hour"])["occ_pct"].mean().rename("mean_occ_pct").reset_index()

    rows = []
    for (lot, scope, dt), g in prof.groupby(["lot_id", "scope", "day_type"]):
        g = g.sort_values("hour")
        top = g["mean_occ_pct"].max()
        hours = g.loc[g["mean_occ_pct"] >= 0.85 * top, "hour"].tolist()
        blocks, cur = [], []
        for h in hours:
            if cur and h == cur[-1] + 1:
                cur.append(h)
            else:
                if cur:
                    blocks.append(cur)
                cur = [h]
        if cur:
            blocks.append(cur)
        for b in blocks:
            sel = g[g["hour"].isin(b)]["mean_occ_pct"]
            rows.append(dict(lot_id=lot, scope=scope, day_type=dt, start_hour=b[0], end_hour=b[-1] + 1,
                             mean_occ_pct=sel.mean(), peak_occ_pct=sel.max()))
    return prof, pd.DataFrame(rows)


def bootstrap_diff(a, b, n=2000, seed=0):
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, len(a), (n, len(a)))].mean(axis=1)
    db = b[rng.integers(0, len(b), (n, len(b)))].mean(axis=1)
    lo, hi = np.percentile(da - db, [2.5, 97.5])
    return float(lo), float(hi)


def compare_event_days(daily):
    d = daily[daily["in_analysis"]]
    rows = []
    for (lot, dt), g in d.groupby(["lot_id", "day_type"]):
        e, n = g[g["is_event_day"]], g[~g["is_event_day"]]
        if e.empty or n.empty:
            continue
        for m in METRICS:
            a, b = e[m].dropna().to_numpy(float), n[m].dropna().to_numpy(float)
            if len(a) == 0 or len(b) == 0:
                continue
            lo, hi = bootstrap_diff(a, b)
            rows.append(dict(
                lot_id=lot, day_type=dt, metric=m, n_event_days=len(a), n_non_event_days=len(b),
                event_mean=a.mean(), non_event_mean=b.mean(), diff=a.mean() - b.mean(),
                pct_diff=(a.mean() / b.mean() - 1) * 100 if b.mean() else np.nan,
                ci_low=lo, ci_high=hi, ci_excludes_zero=bool(lo > 0 or hi < 0) if not np.isnan(lo) else False,
                low_sample=len(a) < 3, rainy_share_event=e["rainy_day"].mean(), rainy_share_non_event=n["rainy_day"].mean()))
    return pd.DataFrame(rows)


def build_summary(daily, prof, peaks, sessions, quality):
    d = daily[daily["in_analysis"]]
    rows = []

    def add(measure, lot, value, unit, note):
        rows.append(dict(measure=measure, lot_id=lot, value=value, unit=unit, description=note))

    for lot, g in d.groupby("lot_id"):
        ne, ev = g[~g["is_event_day"]], g[g["is_event_day"]]
        add("avg_daily_peak_occupancy", lot, 100 * ne["peak_occ_pct"].mean(), "% of capacity", "Mean of each non-event day's highest occupancy")
        if len(ev):
            add("avg_daily_peak_occupancy_event", lot, 100 * ev["peak_occ_pct"].mean(), "% of capacity", "Same measure on event days")
            base = ne.groupby("day_type")[["entries", "peak_occ_pct"]].mean()
            up = ev.apply(lambda r: r["entries"] / base.loc[r["day_type"], "entries"] - 1, axis=1)
            pp = ev.apply(lambda r: r["peak_occ_pct"] - base.loc[r["day_type"], "peak_occ_pct"], axis=1)
            add("event_day_entries_uplift", lot, 100 * up.mean(), "%", "Event-day entries vs non-event days of the same type (weekday/weekend)")
            add("event_day_peak_uplift", lot, 100 * pp.mean(), "pct-points", "Event-day peak occupancy minus matching non-event baseline")
        add("avg_daily_entries", lot, ne["entries"].mean(), "vehicles/day", "Mean entries per non-event day")
        add("avg_daily_revenue", lot, ne["revenue"].mean(), "currency/day", "Mean payments per non-event day (from payment records)")
        add("median_dwell", lot, sessions.loc[(sessions.lot_id == lot) & ~sessions.is_imputed, "dwell_min"].median(), "minutes", "Median stay of fully observed sessions")
        pk = peaks[(peaks.lot_id == lot) & (peaks.scope == "non_event_day") & (peaks.day_type == "weekday")]
        if len(pk):
            top = pk.sort_values("mean_occ_pct", ascending=False).iloc[0]
            add("weekday_peak_window_start_hour", lot, top["start_hour"], "hour", f"Weekday peak window {int(top['start_hour']):02d}:00-{int(top['end_hour']):02d}:00 (>=85% of the daily profile maximum)")
        add("share_sessions_with_imputation", lot, 100 * sessions.loc[sessions.lot_id == lot, "is_imputed"].mean(), "%", "Sessions where an entry or exit had to be estimated")
        add("share_time_over_capacity", lot, 100 * float(daily.loc[daily.lot_id == lot, "peak_occupancy"].gt(
            quality.get("_cap", {}).get(lot, np.inf)).mean()), "% of days", "Days where estimated occupancy exceeded capacity (data-quality flag)")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- validation (mock data only)
def validate_against_truth(sessions, ev_raw, lots, grid, truth_dir=TRUTH_DIR):
    path = Path(truth_dir) / "truth_sessions.csv"
    if not path.exists():
        return []
    t = pd.read_csv(path, parse_dates=["entry_true", "exit_true"])
    out = []
    mask = grid >= grid[0] + pd.Timedelta(days=WARMUP_DAYS)
    for lot in lots.itertuples():
        truth = occupancy_at(t.loc[t.lot_id == lot.lot_id, "entry_true"], t.loc[t.lot_id == lot.lot_id, "exit_true"], grid)
        a = sessions[sessions.lot_id == lot.lot_id]
        est = occupancy_at(a["entry_ts"], a["exit_ts"], grid)
        r = ev_raw[ev_raw.lot_id == lot.lot_id]
        # naive baseline: raw rows, raw clocks, no cleaning, no repair of missing events
        naive = (np.searchsorted(np.sort(_ns(r.loc[r.event_type == "ENTRY", "timestamp"])), grid.to_numpy("datetime64[ns]"), side="right")
                 - np.searchsorted(np.sort(_ns(r.loc[r.event_type == "EXIT", "timestamp"])), grid.to_numpy("datetime64[ns]"), side="right"))
        out.append((lot.lot_id, float(np.abs(est - truth)[mask].mean()), float(np.abs(naive - truth)[mask].mean()),
                    float(truth[mask].mean())))
    return out


# --------------------------------------------------------------------------- orchestration
def run(raw_dir=RAW_DIR, db_path=DB_PATH, truth_dir=TRUTH_DIR, verbose=True):
    raw = load_raw(raw_dir)
    lots, events, weather = raw["lots"], raw["events"], raw["weather"]
    ev, stats = clean_gate_events(raw["gate"])
    pay = clean_payments(raw["pay"])

    offsets, ref_lag = estimate_gate_offsets(ev, pay)
    ev["ts_corr"] = ev["ts_raw"] - pd.to_timedelta(ev["gate_id"].map(offsets.set_index("gate_id")["offset_s"]).fillna(0), unit="s")

    start = pay["paid_ts"].min().floor("D")           # observation window from the synchronised payment clock
    end = pay["paid_ts"].max().floor("D") + pd.Timedelta(days=1)
    sessions = build_sessions(ev, pay, ref_lag, end)
    occ = build_occupancy(sessions, lots, start, end)
    daily = build_daily(sessions, occ, pay, events, weather, lots, start)
    occ = occ.merge(daily[["lot_id", "date", "is_event_day"]], on=["lot_id", "date"], how="left")
    prof, peaks = build_profile_and_peaks(occ, daily)
    comp = compare_event_days(daily)
    quality_ctx = {"_cap": lots.set_index("lot_id")["capacity"].to_dict()}
    summary = build_summary(daily, prof, peaks, sessions, quality_ctx)

    n = len(sessions)
    st = sessions["status"].value_counts()
    q = [
        ("gate_rows_raw", stats["gate_rows_raw"], "Rows in gate_events.csv"),
        ("rows_blank_plate_dropped", stats["rows_blank_plate_dropped"], "Unusable: no plate to link entry and exit"),
        ("plates_reformatted", stats["plates_reformatted"], "Case/space/hyphen variants normalised (MH12AB1234)"),
        ("duplicate_scans_removed", stats["duplicate_scans_removed"], f"Same plate+gate+type within {DUP_WINDOW_S}s"),
        ("sessions_total", n, "Rebuilt entry->exit sessions"),
        ("sessions_matched", int(st.get("matched", 0)), "Both entry and exit observed"),
        ("exit_missing_imputed_from_payment", int(st.get("exit_from_payment", 0)), "Exit estimated = payment time + typical lag"),
        ("exit_missing_imputed_median_dwell", int(st.get("exit_median_dwell", 0)), "Exit estimated = entry + lot median dwell"),
        ("entry_missing_imputed", int(st.get("entry_imputed", 0)), "Entry estimated = exit - lot median dwell"),
        ("share_sessions_imputed_pct", round(100 * (1 - st.get("matched", 0) / max(n, 1)), 2), "Higher = occupancy less certain"),
        ("sessions_with_payment_pct", round(100 * sessions["paid_amount"].notna().mean(), 2), "Sessions linked to a payment"),
        ("reference_exit_payment_lag_s", round(ref_lag, 1), "Median seconds between payment and exit on the reference clock"),
    ]
    for r in offsets.itertuples():
        q.append((f"gate_clock_offset_{r.gate_id}_s", float(r.offset_s), f"Estimated from {r.n_matched_exits} payment-matched exits"))
    if (truth := validate_against_truth(sessions, raw["gate"].assign(plate=raw["gate"]["plate"].map(norm_plate)),
                                        lots, pd.date_range(start, end, freq=BIN, inclusive="left"), truth_dir)):
        for lot, mae, naive, mean_truth in truth:
            q.append((f"validation_{lot}_MAE_cleaned", round(mae, 2), f"MOCK DATA ONLY: mean abs. occupancy error vs hidden truth (mean true occupancy {mean_truth:.0f})"))
            q.append((f"validation_{lot}_MAE_naive", round(naive, 2), "Same error if raw logs are used without cleaning"))
    quality = pd.DataFrame(q, columns=["measure", "value", "note"])

    gate_clean = ev[["event_id", "lot_id", "gate_id", "plate", "event_type", "ts_raw", "ts_corr"]]
    tables = {
        "lots": lots, "events": events, "weather": weather, "payments": pay.drop(columns=["pay_id"]),
        "gate_events_clean": gate_clean, "gate_offsets": offsets, "sessions": sessions,
        "occupancy_15min": occ, "daily_summary": daily, "hourly_profile": prof, "peak_periods": peaks,
        "event_comparison": comp, "summary_measures": summary, "data_quality": quality,
    }
    save_db(tables, db_path)
    if verbose:
        print_report(tables)
    return tables


def save_db(tables, db_path):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    for name, df in tables.items():
        df.to_sql(name, con, index=False)
    for sql in ["CREATE INDEX ix_sess_lot ON sessions(lot_id, entry_ts)", "CREATE INDEX ix_sess_plate ON sessions(plate)",
                "CREATE INDEX ix_occ ON occupancy_15min(lot_id, ts)", "CREATE INDEX ix_gate_plate ON gate_events_clean(plate)",
                "CREATE INDEX ix_pay_plate ON payments(plate)"]:
        con.execute(sql)
    con.commit()
    con.close()


def print_report(t):
    pd.set_option("display.width", 160, "display.max_columns", 20, "display.float_format", "{:,.2f}".format)
    print("\n=== Gate clock offsets (seconds, + = gate ahead) ===")
    print(t["gate_offsets"][["gate_id", "n_matched_exits", "offset_s"]].to_string(index=False))
    print("\n=== Data quality ===")
    print(t["data_quality"][["measure", "value"]].to_string(index=False))
    print("\n=== Summary measures ===")
    print(t["summary_measures"][["measure", "lot_id", "value", "unit"]].to_string(index=False))
    print("\n=== Event vs non-event (entries) ===")
    c = t["event_comparison"]
    print(c[c.metric == "entries"][["lot_id", "day_type", "n_event_days", "event_mean", "non_event_mean", "pct_diff", "ci_low", "ci_high"]].to_string(index=False))
    print(f"\nSQLite database written to {DB_PATH}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true", help="re-create the mock raw data first")
    args = ap.parse_args(argv)
    if args.regenerate or not (RAW_DIR / "gate_events.csv").exists():
        sys.path.insert(0, str(ROOT))
        import generate_data
        generate_data.generate()
    run()


if __name__ == "__main__":
    main()
