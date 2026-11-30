"""Smart Parking Demand & Event Impact dashboard.   Run:  streamlit run app.py"""
import re
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
DB = ROOT / "data" / "parking.db"
DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

st.set_page_config(page_title="Smart Parking Analytics", layout="wide")
st.title("Smart Parking: Demand & Event Impact")

if not DB.exists():
    st.warning("Database not found. Build it from the mock data first.")
    if st.button("Build data now (takes ~15 s)"):
        import pipeline
        pipeline.main(["--regenerate"])
        st.rerun()
    st.stop()


@st.cache_data(show_spinner=False)
def q(sql, params=()):
    con = sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


lots = q("SELECT * FROM lots")
lot_name = dict(zip(lots.lot_id, lots.lot_name))
occ_all = q("SELECT * FROM occupancy_15min")
occ_all["ts"] = pd.to_datetime(occ_all["ts"])
occ_all["date"] = pd.to_datetime(occ_all["date"])
daily_all = q("SELECT * FROM daily_summary")
daily_all["date"] = pd.to_datetime(daily_all["date"])
for _c in ["in_analysis", "is_event_day", "rainy_day"]:  # SQLite stores booleans as 0/1
    daily_all[_c] = daily_all[_c].astype(bool)
events = q("SELECT * FROM events")
events["start_ts"], events["end_ts"] = pd.to_datetime(events["start_ts"]), pd.to_datetime(events["end_ts"])

# ----------------------------------------------------------------- sidebar filters
with st.sidebar:
    st.header("Filters")
    sel = st.multiselect("Lots", list(lot_name), default=list(lot_name), format_func=lambda x: f"{x} - {lot_name[x]}")
    dmin, dmax = daily_all["date"].min().date(), daily_all["date"].max().date()
    rng = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    d0, d1 = (rng if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax))
    st.caption("Mock data: 3 lots, 60 days, gate/payment/event/weather files in data/raw.")

occ = occ_all[occ_all.lot_id.isin(sel) & (occ_all.ts.dt.date >= d0) & (occ_all.ts.dt.date <= d1)]
daily = daily_all[daily_all.lot_id.isin(sel) & (daily_all.date.dt.date >= d0) & (daily_all.date.dt.date <= d1)]

tabs = st.tabs(["Overview", "Occupancy", "Peak periods", "Event vs non-event", "Data quality & limits", "Inspect records"])

# ----------------------------------------------------------------- overview
with tabs[0]:
    sm = q("SELECT * FROM summary_measures")
    sm = sm[sm.lot_id.isin(sel)]
    st.subheader("Key summary measures")
    cols = st.columns(max(len(sel), 1))
    for c, lot in zip(cols, sel):
        s = sm[sm.lot_id == lot].set_index("measure")["value"]
        with c:
            st.markdown(f"**{lot} - {lot_name[lot]}**")
            if "avg_daily_peak_occupancy" in s:
                st.metric("Typical daily peak (non-event)", f"{s['avg_daily_peak_occupancy']:.0f}% full")
            if "event_day_peak_uplift" in s:
                st.metric("Event-day peak uplift", f"+{s['event_day_peak_uplift']:.0f} pts",
                          f"{s['event_day_entries_uplift']:+.0f}% entries")
            if "median_dwell" in s:
                st.metric("Median stay", f"{s['median_dwell'] / 60:.1f} h")
            if "share_sessions_with_imputation" in s:
                st.metric("Sessions with estimated entry/exit", f"{s['share_sessions_with_imputation']:.1f}%")
    st.subheader("Interpretation")
    st.markdown(
        "- **Stadium lot** is almost empty on normal days but fills to ~capacity on event nights; event arrivals "
        "cluster in the 2 h before kick-off, so the peak is sharp and short.\n"
        "- **Downtown garage** shows its normal weekday commuter build-up; events add a second, evening peak "
        "(spill-over parking).\n"
        "- **Station lot** is dominated by long commuter stays and is only mildly affected by events.\n"
        "- Event uplift is an *association*: events fall mostly on Fri-Sun and some days are rainy, so the comparison "
        "is made within weekday / weekend groups and the rain share is reported next to every comparison.\n"
        "- All figures depend on estimated occupancy; see *Data quality & limits* for what was corrected or imputed.")
    with st.expander("All summary measures"):
        st.dataframe(sm, hide_index=True)

# ----------------------------------------------------------------- occupancy
with tabs[1]:
    st.subheader("Estimated occupancy (15-minute resolution)")
    st.caption("Line = estimate incl. imputed sessions. Dotted = fully observed sessions only (lower bound). "
               "Grey dashes = capacity. Shaded bands = nearby events.")
    mode = st.radio("View", ["Full range", "Single day"], horizontal=True)
    o = occ
    if mode == "Single day":
        day = st.date_input("Day", value=d0, min_value=d0, max_value=d1, key="oday")
        o = occ[occ.ts.dt.date == day]
    fig = go.Figure()
    for lot in sel:
        g = o[o.lot_id == lot]
        fig.add_trace(go.Scatter(x=g.ts, y=g.occupancy_est, name=f"{lot} estimate", mode="lines"))
        fig.add_trace(go.Scatter(x=g.ts, y=g.occupancy_matched, name=f"{lot} observed only", mode="lines",
                                 line=dict(dash="dot", width=1)))
        if len(g):
            fig.add_trace(go.Scatter(x=[g.ts.min(), g.ts.max()], y=[g.capacity.iloc[0]] * 2, mode="lines",
                                     name=f"{lot} capacity", line=dict(dash="dash", color="grey", width=1)))
    if len(o):
        for e in events[(events.end_ts >= o.ts.min()) & (events.start_ts <= o.ts.max())].itertuples():
            fig.add_vrect(x0=e.start_ts - pd.Timedelta(hours=3), x1=e.end_ts, opacity=0.12, line_width=0)
    fig.update_layout(height=480, yaxis_title="Vehicles inside", xaxis_title=None, legend_orientation="h")
    st.plotly_chart(fig)

# ----------------------------------------------------------------- peaks
with tabs[2]:
    st.subheader("When is it busiest?")
    scope = st.radio("Days included", ["non_event_day", "event_day"], horizontal=True,
                     format_func=lambda s: "Normal days" if s == "non_event_day" else "Event days")
    h = occ.merge(daily[["lot_id", "date", "is_event_day", "in_analysis"]], on=["lot_id", "date"], suffixes=("", "_d"))
    h = h[h["in_analysis"] & (h["is_event_day_d"] == (scope == "event_day"))]
    h = h.assign(dow=h.ts.dt.dayofweek, hour=h.ts.dt.hour)
    cols = st.columns(max(len(sel), 1))
    for c, lot in zip(cols, sel):
        g = h[h.lot_id == lot]
        with c:
            if g.empty:
                st.info(f"{lot}: no days in this selection")
                continue
            pv = g.pivot_table(index="dow", columns="hour", values="occ_pct", aggfunc="mean").reindex(range(7))
            pv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            f = px.imshow(pv * 100, aspect="auto", color_continuous_scale="YlOrRd", zmin=0, zmax=100,
                          labels=dict(x="Hour", y="", color="% full"), title=f"{lot} - {lot_name[lot]}")
            st.plotly_chart(f)
    st.markdown("**Peak windows** (hours at >= 85% of that lot's busiest hour of the day profile)")
    pk = q("SELECT lot_id, scope, day_type, start_hour, end_hour, mean_occ_pct, peak_occ_pct FROM peak_periods")
    pk = pk[pk.lot_id.isin(sel) & (pk.scope == scope)].copy()
    pk["window"] = pk.start_hour.map("{:02d}:00".format) + " - " + pk.end_hour.map("{:02d}:00".format)
    pk["mean_occ_pct"], pk["peak_occ_pct"] = (pk.mean_occ_pct * 100).round(1), (pk.peak_occ_pct * 100).round(1)
    st.dataframe(pk[["lot_id", "day_type", "window", "mean_occ_pct", "peak_occ_pct"]], hide_index=True)
    top = daily.sort_values("peak_occupancy", ascending=False).head(10)
    st.markdown("**Ten busiest lot-days**")
    st.dataframe(top[["date", "lot_id", "peak_occupancy", "peak_occ_pct", "is_event_day", "event_name", "rain_mm"]],
                 use_container_width=True, hide_index=True)

# ----------------------------------------------------------------- event vs non-event
with tabs[3]:
    st.subheader("Event days vs non-event days")
    names = {"entries": "Entries per day", "peak_occ_pct": "Daily peak occupancy (fraction of capacity)",
             "evening_peak_pct": "Evening (17-23h) peak occupancy", "avg_dwell_min": "Average stay (min)",
             "revenue": "Revenue per day"}
    metric = st.selectbox("Metric", list(names), format_func=names.get)
    d = daily[daily.in_analysis]
    f = px.box(d, x="lot_id", y=metric, color=d.is_event_day.map({True: "Event day", False: "Non-event day"}),
               facet_col="day_type", points="all", labels={"color": ""})
    st.plotly_chart(f)
    comp = q("SELECT * FROM event_comparison")
    comp = comp[comp.lot_id.isin(sel) & (comp.metric == metric)]
    st.markdown("Difference in means (event - non-event) with 95% bootstrap interval, **within** weekday / weekend:")
    st.dataframe(comp.drop(columns=["metric"]).round(3), hide_index=True)
    st.caption("`low_sample` = fewer than 3 event days (interval unreliable or missing). "
               "`rainy_share_*` shows how many days in each group were rainy - a possible confounder.")
    prof = q("SELECT * FROM hourly_profile")
    lot_p = st.selectbox("Hour-of-day profile for lot", sel or list(lot_name), format_func=lambda x: f"{x} - {lot_name[x]}")
    dt_p = st.radio("Day type", ["weekday", "weekend"], horizontal=True)
    pp = prof[(prof.lot_id == lot_p) & (prof.day_type == dt_p)]
    st.plotly_chart(px.line(pp, x="hour", y="mean_occ_pct", color="scope", markers=True,
                            labels={"mean_occ_pct": "Mean occupancy (fraction)"}))

# ----------------------------------------------------------------- quality
with tabs[4]:
    st.subheader("Data problems found and how they were handled")
    dq = q("SELECT * FROM data_quality")
    st.dataframe(dq, hide_index=True)
    off = q("SELECT gate_id, n_matched_exits, median_lag_s, offset_s FROM gate_offsets")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(off, x="gate_id", y="offset_s", title="Estimated gate-clock error (s)"))
    stat = q("SELECT status, COUNT(*) AS sessions FROM sessions GROUP BY status")
    c2.plotly_chart(px.pie(stat, names="status", values="sessions", title="Session reconstruction status"))
    st.markdown("""
**Method**
1. Plates normalised (case/space/hyphen); blank plates dropped; repeat scans within 2 min removed.
2. **Gate clocks:** each exit is matched to the same vehicle's payment (server clock). A gate's median
   exit-minus-payment lag, compared with the median across gates, gives its clock error, which is then subtracted.
3. **Sequences:** per plate and lot, ENTRY -> EXIT pairs are rebuilt on the corrected clock. An entry followed by another
   entry, or an exit without an entry, is flagged.
4. **Missing sides are estimated:** missing exit = payment time + typical lag, else entry + lot median dwell;
   missing entry = exit - lot median dwell.
5. **Occupancy** = entries so far - exits so far at every 15-min instant (full estimate and observed-only lower bound).

**Limitations**
- Gate offsets are assumed constant and the *majority* of gates correct (median reference); a drifting clock would need a time-varying fit.
- Imputed sessions use a lot-level median stay, so their individual times are approximate; occupancy peaks are most reliable when the imputed share is small.
- Vehicles with a blank/misread plate cannot be linked and are dropped, which slightly under-counts occupancy.
- Cars turned away from a full lot are not observed, so demand during sell-out events is under-stated (the stadium lot is capacity-limited).
- Event vs non-event is observational: few event days per group (see `n_event_days`), events cluster on Fri-Sun, and weather is only partly controlled.
- The first day is excluded (lot starts empty); the last hours are censored at the end of the data.
- Data are **simulated**. The *validation_* rows compare the cleaned estimate with the hidden ground truth, which is only possible for mock data.
""")

# ----------------------------------------------------------------- inspect
with tabs[5]:
    st.subheader("Supporting records")
    c1, c2, c3 = st.columns(3)
    status = c1.multiselect("Session status", ["matched", "exit_from_payment", "exit_median_dwell", "entry_imputed"])
    plate_q = c2.text_input("Plate contains (e.g. MH12)").strip().upper()
    day_q = c3.date_input("Entry date (optional)", value=None, min_value=dmin, max_value=dmax, key="insp_day")
    sql = "SELECT * FROM sessions WHERE lot_id IN ({})".format(",".join("?" * len(sel)) or "''")
    params = list(sel)
    if status:
        sql += " AND status IN ({})".format(",".join("?" * len(status)))
        params += status
    if plate_q:
        sql += " AND plate LIKE ?"
        params.append(f"%{re.sub('[^A-Z0-9]', '', plate_q)}%")
    if day_q:
        sql += " AND date(entry_ts) = ?"
        params.append(str(day_q))
    sess = q(sql + " ORDER BY entry_ts LIMIT 2000", tuple(params))
    st.caption(f"{len(sess)} sessions shown (max 2000)")
    st.dataframe(sess, hide_index=True)
    if len(sess):
        plate = st.selectbox("Trace one vehicle", sess.plate.unique()[:200])
        st.markdown("Cleaned gate events (raw clock vs corrected clock):")
        st.dataframe(q("SELECT * FROM gate_events_clean WHERE plate = ? ORDER BY ts_corr", (plate,)), hide_index=True)
        st.markdown("Payments:")
        st.dataframe(q("SELECT * FROM payments WHERE plate = ? ORDER BY paid_ts", (plate,)), hide_index=True)
    with st.expander("Run your own read-only SQL"):
        st.caption("Tables: " + ", ".join(q("SELECT name FROM sqlite_master WHERE type='table'").name))
        user_sql = st.text_area("SELECT ...", "SELECT lot_id, status, COUNT(*) AS n FROM sessions GROUP BY 1, 2")
        if user_sql.strip().lower().startswith("select") and ";" not in user_sql.strip().rstrip(";"):
            try:
                st.dataframe(q(user_sql.strip().rstrip(";") + " LIMIT 5000"))
            except Exception as exc:  # show SQL errors to the user
                st.error(str(exc))
        else:
            st.info("Only a single SELECT statement is allowed.")
