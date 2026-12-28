"""Offline unit tests for restaurant-pareto-shortlist builder script."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent / "build_pareto_shortlist.py"
SPEC = importlib.util.spec_from_file_location("build_pareto_shortlist", SCRIPT_PATH)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MOD)


def test_assign_pareto_layers_maximizes_both_axes():
    rows = [
        {"name": "A", "pred": 4.10, "voi": 98.4},  # L1
        {"name": "B", "pred": 4.30, "voi": 94.0},  # L1
        {"name": "C", "pred": 4.78, "voi": 85.1},  # L1
        {"name": "D", "pred": 4.25, "voi": 89.0},  # L2 (dominated by B)
        {"name": "E", "pred": 4.50, "voi": 60.0},  # L2 (dominated by C)
        {"name": "F", "pred": 3.80, "voi": 40.0},  # L3 (dominated by D, E)
    ]
    layers = MOD.assign_pareto_layers(rows, max_layers=3)
    by_name = {r["name"]: lay for r, lay in zip(rows, layers, strict=True)}
    assert by_name["A"] == 1
    assert by_name["B"] == 1
    assert by_name["C"] == 1
    assert by_name["D"] == 2
    assert by_name["E"] == 2
    assert by_name["F"] == 3


def test_parse_day_fit_handles_continuous_split_late_closed_and_overnight():
    # Continuous Sunday 12:00 - 23:00 fits 16:30 - 19:20
    periods = [{"open": {"day": 0, "hour": 12, "minute": 0}, "close": {"day": 0, "hour": 23, "minute": 0}}]
    fit, _ = MOD.parse_day_fit(periods, ["Sunday: 12:00 – 11:00 PM"], 0, 990, 1160)  # noqa: RUF001
    assert fit == "open_window"

    # Split dinner reopening at 17:00 fits 16:30 - 19:20 with 30m grace
    split_periods = [
        {"open": {"day": 0, "hour": 12, "minute": 0}, "close": {"day": 0, "hour": 15, "minute": 30}},
        {"open": {"day": 0, "hour": 17, "minute": 0}, "close": {"day": 0, "hour": 21, "minute": 0}},
    ]
    fit, _ = MOD.parse_day_fit(split_periods, ["Sunday: 12:00 – 3:30 PM, 5:00 – 9:00 PM"], 0, 990, 1160)  # noqa: RUF001
    assert fit == "opens_late"
    assert MOD.format_24h_hours("12:00 – 3:30 PM, 5:00 – 9:00 PM", fit) == "17:00–21:00 (split service)"  # noqa: RUF001

    # Lunch-only (closes 15:00) is outside evening slot
    lunch_only = [{"open": {"day": 0, "hour": 11, "minute": 30}, "close": {"day": 0, "hour": 15, "minute": 0}}]
    fit, _ = MOD.parse_day_fit(lunch_only, ["Sunday: 11:30 AM – 3:00 PM"], 0, 990, 1160)  # noqa: RUF001
    assert fit == "closed_or_outside"

    # Closed on target weekday
    fit, text = MOD.parse_day_fit([], ["Sunday: Closed"], 0, 990, 1160)
    assert fit == "closed_or_outside"
    assert text == "Closed"

    # Overnight close past midnight (Friday 16:00 -> Saturday 01:00)
    overnight = [{"open": {"day": 5, "hour": 16, "minute": 0}, "close": {"day": 6, "hour": 1, "minute": 0}}]
    fit, _ = MOD.parse_day_fit(overnight, ["Friday: 4:00 PM – 1:00 AM"], 5, 1080, 1260)  # noqa: RUF001
    assert fit == "open_window"


def test_safe_coercions_handle_pandas_na_and_nan():
    assert MOD.safe_float("<NA>") is None
    assert MOD.safe_float(float("nan")) is None
    assert MOD.safe_float("4.6") == 4.6
    assert MOD.safe_int("<NA>", 0) == 0
    assert MOD.safe_int("1243") == 1243
    assert MOD.safe_str(float("nan")) == ""
    assert MOD.safe_str("<NA>") == ""
    assert MOD.extract_cid("https://maps.google.com/?cid=16226555085967541762&g_mp=abc") == "16226555085967541762"


def test_render_pareto_html_validates_js_and_theme_constraints():
    rich = [
        ["Sanxia Renjia", "Bromley", 10.0, 4.30, 3.74, 4.87, 94.0, 81, 4.4, 579, "Three Gorges", 1, "12:00–22:00", "16226555085967541762", 4],  # noqa: RUF001
        ["Adchaya Restaurant", "Colliers Wood", 4.7, 4.20, 3.81, 4.59, 71.6, 91, 4.4, 155, "Jaffna Tamil", 1, "11:00–22:00", "2565676612758739787", 2],  # noqa: RUF001
    ]
    bg = [[3.35, 0.0, 4.0, 4.8]]
    html = MOD.render_pareto_html(rich, bg, day_idx=5, min_pred=3.0, max_dist=14)
    assert "Friday open" in html
    assert '"Fri"' in html
    assert "__RICH_JSON__" not in html
    assert "__BG_JSON__" not in html
    for required in ('id="pred-slider"', 'id="pred-input"', 'id="table-body"', 'id="search-input"', 'data-pace="3"'):
        assert required in html
    for forbidden in ("h-screen", "100vh", ":root", "bg-slate-", "text-white", "--vscode-"):
        assert forbidden not in html
    MOD.validate_html_js(html)


def test_partition_pareto_arrays_keeps_all_active_venues_rich():
    records = [
        {
            "display_name": "High Open", "area": "Croydon", "dist_km": 6.6,
            "pred": 4.67, "tree_pred": 4.23, "lin_pred": 5.11, "voi": 87.6,
            "match_score": 84, "maps_rating": 4.8, "maps_reviews": 520,
            "cuisine": "Kerala", "dining_pace": 4, "day_fit": "open_window", "day_hours_raw": "12:30 - 10:30 PM",
            "maps_url": "https://maps.google.com/?cid=17089474190260577852",
        },
        {
            "display_name": "Lower Unchecked", "area": "Brixton", "dist_km": 4.2,
            "pred": 3.45, "tree_pred": 3.40, "lin_pred": 3.50, "voi": 0.0,
            "match_score": 62, "maps_rating": 4.6, "maps_reviews": 180,
            "cuisine": "Peruvian", "dining_pace": None, "day_fit": "unknown", "day_hours_raw": "Unverified",
            "maps_url": "https://maps.google.com/?cid=12345",
        },
    ]
    rich, bg, day_open_count = MOD._partition_pareto_arrays(records)
    assert len(rich) == 2
    assert bg == []
    assert day_open_count == 1
    assert rich[0][14] == 4
    assert rich[1][0] == "Lower Unchecked"
    assert rich[1][11] == 0
    assert rich[1][12] == "Unverified"
    assert rich[1][14] is None


def test_parse_hhmm_validation():
    assert MOD.parse_hhmm("16:30") == 990
    with pytest.raises(ValueError):
        MOD.parse_hhmm("25:00")
