"""Run with:  python -m pytest -q"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_data  # noqa: E402
import pipeline  # noqa: E402


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    d = tmp_path_factory.mktemp("parking")
    generate_data.generate(d, days=21, n_events=5, seed=7)
    return pipeline.run(d / "raw", d / "p.db", d / "truth", verbose=False), d / "p.db"


def test_norm_plate():
    assert pipeline.norm_plate("mh-12 ab 1234") == "MH12AB1234"
    assert pipeline.norm_plate("  ") is None and pipeline.norm_plate(None) is None


def test_pair_sessions_cases():
    t = pd.Timestamp("2026-09-02 10:00")
    rows = [("A", "S", "ENTRY", t, "S1"), ("A", "S", "EXIT", t + pd.Timedelta(hours=2), "S1"),   # matched
            ("B", "S", "ENTRY", t, "S1"), ("B", "S", "ENTRY", t + pd.Timedelta(hours=3), "S1"),  # missing exit
            ("C", "S", "EXIT", t, "S2")]                                                         # missing entry
    ev = pd.DataFrame(rows, columns=["plate", "lot_id", "event_type", "ts_corr", "gate_id"])
    s = pipeline.pair_sessions(ev)
    assert sorted(s["status"]) == ["matched", "orphan_exit", "unmatched_entry", "unmatched_entry"]


def test_gate_clock_offsets_recovered(result):
    tables, _ = result
    off = tables["gate_offsets"].set_index("gate_id")["offset_s"]
    for gate, true in generate_data.GATE_OFFSET_S.items():
        assert abs(off[gate] - true) <= 30, (gate, off[gate], true)


def test_cleaning_beats_naive_occupancy(result):
    q = result[0]["data_quality"].set_index("measure")["value"]
    for lot in "SDT":
        assert q[f"validation_{lot}_MAE_cleaned"] * 10 < q[f"validation_{lot}_MAE_naive"]


def test_no_negative_dwell_and_unique_sessions(result):
    s = result[0]["sessions"]
    assert (s["dwell_min"] > 0).all() and s["session_id"].is_unique


def test_event_days_busier_at_stadium(result):
    c = result[0]["event_comparison"]
    row = c[(c.lot_id == "S") & (c.metric == "peak_occ_pct")]
    assert (row["diff"] > 0.3).all()


def test_database_tables(result):
    _, db = result
    con = sqlite3.connect(db)
    names = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    con.close()
    assert {"sessions", "occupancy_15min", "daily_summary", "event_comparison", "data_quality"} <= names
