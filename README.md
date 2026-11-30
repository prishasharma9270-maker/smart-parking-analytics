# Smart Parking: Demand & Event Impact

Parking analytics app: cleans gate logs with unsynchronised clocks and unmatched exits, estimates occupancy,
finds peak periods and compares event vs non-event days. Python + pandas + SQLite + Streamlit.

## Run in VS Code
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python pipeline.py --regenerate   # builds data/raw/*.csv and data/parking.db  (~15 s)
streamlit run app.py              # opens the dashboard
python -m pytest -q               # 7 tests
```
Or use **Run and Debug** in VS Code: "1. Build data + database", then "2. Run dashboard".

## Files
| File | Purpose |
|---|---|
| `generate_data.py` | Mock data (3 lots, 60 days): gate events, payments, event calendar, weather, with injected problems. Hidden ground truth goes to `data/truth/` (validation only). |
| `pipeline.py` | Clean -> fix gate clocks -> rebuild sessions -> occupancy -> peaks -> event comparison -> SQLite. |
| `app.py` | Dashboard: overview, occupancy, peak heatmaps, event vs non-event, data quality, record inspector + read-only SQL box. |
| `tests/test_pipeline.py` | Checks plate cleaning, sequence pairing, clock recovery, accuracy vs naive, event effect. |

Data in `data/raw`: `lots`, `gate_events`, `payments`, `events`, `weather` (CSV). To use real data, keep the same columns.

## Data problems handled
- **Unsynchronised gate clocks** -> per-gate offset estimated from exit-minus-payment lag (payments are on a server clock). Injected errors (S2 +420 s, D1 -300 s, T1 +180 s) are recovered to within ~6 s.
- **Unmatched exits/entries** -> sessions rebuilt per plate+lot; missing exit estimated from payment time (else lot median stay); missing entry from exit minus median stay. Every session carries a `status` flag.
- Duplicate scans, inconsistent plates (`mh-12 ab 1234`), blank plates.

## Summary measures (mock run)
| Measure | Stadium | Downtown | Station |
|---|---|---|---|
| Typical daily peak occupancy, normal days | 7% | 25% | 29% |
| Daily peak occupancy, event days | 95% | 59% | 47% |
| Event-day entries vs same day-type baseline | +272% | +66% | +105% |
| Median stay (fully observed sessions) | 3.4 h | 4.2 h | 8.9 h |

Cleaning accuracy on the mock data (mean abs. occupancy error, vehicles): cleaned 0.3 / 1.0 / 0.3 vs 107 / 208 / 68 for raw logs.

**Interpretation:** events drive demand mainly at the stadium lot, which is near-empty otherwise and fills before kick-off;
the downtown garage gains a clear evening peak, the station lot only a modest rise. Weekday peaks come mid-morning
(commuter build-up), weekend peaks around midday.

## Limitations
Constant-offset assumption and majority-correct reference gates; imputed sessions use median stay; unreadable plates are
dropped; turned-away cars are unobserved (demand under-stated at sell-outs); few event days per group, events cluster on
Fri-Sun, weather only reported as a confounder; first day excluded; data are simulated, so validation numbers show the
method works, not how it will do on a real site.
