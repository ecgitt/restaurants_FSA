"""Pure restaurant proximity, priority, and Active Learning VoI scoring.

This module intentionally has zero imports from ``app.services`` so offline
tests, skills, and downstream pipelines can import scoring primitives cheaply.
"""
from __future__ import annotations

import datetime
import json
import logging
import math
import os
import re
from typing import Any, overload

import numpy as np
import pandas as pd

_OUTCODES_JSON_PATH = os.path.join(os.path.dirname(__file__), "london_outcodes.json")
LONDON_OUTCODE_CENTROIDS: dict[str, tuple[float, float]] = {}

if os.path.exists(_OUTCODES_JSON_PATH):
    try:
        with open(_OUTCODES_JSON_PATH, encoding="utf-8") as _f:
            _raw_coords = json.load(_f)
            LONDON_OUTCODE_CENTROIDS = {
                k.upper(): (float(v[0]), float(v[1])) for k, v in _raw_coords.items()
            }
    except Exception as exc:
        logging.getLogger(__name__).debug("Failed to load london_outcodes.json: %s", exc)

if not LONDON_OUTCODE_CENTROIDS:
    LONDON_OUTCODE_CENTROIDS = {
        "SW16": (51.4277, -0.1294),
        "SW2": (51.4500, -0.1200),
        "SW4": (51.4600, -0.1400),
        "SW8": (51.4750, -0.1300),
        "SW9": (51.4650, -0.1150),
        "SW11": (51.4650, -0.1650),
        "SW12": (51.4450, -0.1500),
        "SW17": (51.4300, -0.1650),
        "SW19": (51.4200, -0.2050),
        "SE1": (51.4990, -0.0900),
        "SE5": (51.4700, -0.0900),
        "SE11": (51.4880, -0.1100),
        "SE15": (51.4700, -0.0650),
        "SE24": (51.4550, -0.1000),
        "SE27": (51.4350, -0.1050),
        "EC1": (51.5230, -0.0980),
        "EC2": (51.5180, -0.0850),
        "WC1": (51.5220, -0.1220),
        "WC2": (51.5120, -0.1240),
        "W1": (51.5150, -0.1420),
        "W2": (51.5160, -0.1780),
        "N1": (51.5380, -0.1020),
        "E1": (51.5150, -0.0600),
        "E2": (51.5300, -0.0600),
        "E8": (51.5450, -0.0750),
    }

UNKNOWN_OUTCODE = "UNKNOWN"

_OUTCODE_PREFIXES_LONGEST_FIRST: tuple[str, ...] = tuple(
    sorted(LONDON_OUTCODE_CENTROIDS.keys(), key=len, reverse=True)
)

UNKNOWN_LOCATION_PROXIMITY_SCORE = 10.0


def first_present(row: Any, *keys: str) -> Any:
    """First value in ``row`` that is neither absent nor NaN."""
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if not isinstance(value, str) and pd.isna(value):
            continue
        return value
    return None


def extract_outcode(postcode_str: Any) -> str:
    """Extract the UK outcode (e.g. 'SW4 7UL' -> 'SW4'), or ``UNKNOWN_OUTCODE``."""
    if postcode_str is None or (not isinstance(postcode_str, str) and pd.isna(postcode_str)):
        return UNKNOWN_OUTCODE
    s = str(postcode_str).strip().upper()
    if not s:
        return UNKNOWN_OUTCODE
    if " " in s:
        return s.split(" ")[0].strip() or UNKNOWN_OUTCODE
    clean = re.sub(r"[^A-Z0-9]", "", s)
    if len(clean) >= 5 and re.match(r"^[A-Z0-9]+[0-9][A-Z]{2}$", clean):
        return clean[:-3]
    return clean or UNKNOWN_OUTCODE


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two WGS84 points in kilometers."""
    try:
        lat1, lon1, lat2, lon2 = float(lat1), float(lon1), float(lat2), float(lon2)
    except (ValueError, TypeError):
        return 5.0
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(r * c, 2)


def lookup_outcode_coordinates(outcode: str) -> tuple[float, float] | None:
    """Centroid ``(lat, lon)`` for a UK outcode or postcode, or ``None`` if unknown."""
    if outcode is None or (not isinstance(outcode, str) and pd.isna(outcode)):
        return None

    clean_oc = extract_outcode(outcode)
    if clean_oc == UNKNOWN_OUTCODE:
        return None
    if clean_oc in LONDON_OUTCODE_CENTROIDS:
        return LONDON_OUTCODE_CENTROIDS[clean_oc]

    for k in _OUTCODE_PREFIXES_LONGEST_FIRST:
        if clean_oc.startswith(k):
            return LONDON_OUTCODE_CENTROIDS[k]

    return None


def get_outcode_coordinates(outcode: str) -> tuple[float, float]:
    """Centroid ``(lat, lon)`` for an anchor outcode, defaulting to SW16."""
    return lookup_outcode_coordinates(outcode) or LONDON_OUTCODE_CENTROIDS.get(
        "SW16", (51.4212, -0.1292)
    )


def _column_or_missing(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series([None] * len(df), index=df.index, dtype=object)


def _absent_mask(series: pd.Series) -> pd.Series:
    is_str = series.map(lambda v: isinstance(v, str)).astype(bool)
    return (~is_str) & series.isna()


def _first_present_column(df: pd.DataFrame, *names: str) -> pd.Series:
    present = [n for n in names if n in df.columns]
    if not present:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    out = df[present[0]].astype(object).copy()
    for name in present[1:]:
        out = out.where(~_absent_mask(out), df[name])
    return out


def _per_distinct_value(series: pd.Series, fn, na_result):
    codes, uniques = pd.factorize(series)
    results = [fn(value) for value in uniques]
    results.append(na_result)
    return [results[code] for code in codes]


def _round_like_python(values, ndigits: int):
    flat = np.asarray(values, dtype=float)
    rounded = np.array([round(v, ndigits) for v in flat.ravel().tolist()], dtype=float)
    return rounded.reshape(flat.shape)


def _haversine_km_array(lat, lon, anchor_lat: float, anchor_lon: float):
    r = 6371.0
    phi1 = np.radians(lat)
    phi2 = np.radians(anchor_lat)
    delta_phi = np.radians(anchor_lat - lat)
    delta_lambda = np.radians(anchor_lon - lon)
    a = (
        np.sin(delta_phi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return _round_like_python(r * c, 2)


def _staleness_days(score_ts: Any, curr_date: datetime.date) -> int:
    days_ago = 45
    if score_ts and pd.notna(score_ts):
        try:
            if isinstance(score_ts, str):
                score_date = datetime.datetime.strptime(score_ts[:10], "%Y-%m-%d").date()
            elif isinstance(score_ts, (datetime.date, datetime.datetime, pd.Timestamp)):
                score_date = score_ts.date() if hasattr(score_ts, "date") else score_ts
            else:
                score_date = curr_date
            days_ago = max(0, (curr_date - score_date).days)
        except Exception:
            days_ago = 45
    return days_ago


def _scope_score(in_scope: Any) -> float:
    if in_scope is True or in_scope == 1 or str(in_scope).lower() in ("true", "1"):
        return 100.0
    if in_scope is False or in_scope == 0 or str(in_scope).lower() in ("false", "0"):
        return 0.0
    return 50.0


def compute_active_learning_voi_scores(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Compute decision-theoretic Active Learning Value-of-Information scores (0-100):
    ``(desk_voi_score, visit_voi_score)``."""
    if df is None or df.empty:
        empty = pd.Series([], dtype=float)
        return empty, empty.copy()

    sit_down = _column_or_missing(df, "pillar_is_sit_down")
    is_true_sit_down = sit_down.map(
        lambda v: v is True or str(v).lower() in ("true", "1")
    ).astype(bool)
    pred_sit_down = pd.to_numeric(_column_or_missing(df, "predicted_is_sit_down"), errors="coerce")
    is_pred_non_sit_down = (pred_sit_down.notna() & (pred_sit_down < 0.5)).astype(bool)
    est_type = _column_or_missing(df, "pillar_establishment_type")
    is_restaurant_dining = est_type.map(
        lambda v: isinstance(v, str) and v.strip() == "RESTAURANT_DINING"
    ).astype(bool)
    in_scope_col = _column_or_missing(df, "in_scope")
    is_out_of_scope = in_scope_col.map(
        lambda v: v is False or str(v).lower() in ("false", "0")
    ).astype(bool)

    tree_num = pd.to_numeric(_column_or_missing(df, "tree_pred"), errors="coerce")
    lin_num = pd.to_numeric(_column_or_missing(df, "lin_pred"), errors="coerce")
    has_both_preds = (tree_num.notna() & lin_num.notna()).to_numpy()
    is_stage1_capped = (
        has_both_preds
        & (tree_num.fillna(99.0).to_numpy(dtype=float) <= 2.0)
        & (lin_num.fillna(99.0).to_numpy(dtype=float) <= 2.0)
        & (
            tree_num.fillna(-1.0).to_numpy(dtype=float)
            == lin_num.fillna(-2.0).to_numpy(dtype=float)
        )
    )

    is_stage2 = (
        is_true_sit_down.to_numpy()
        & is_restaurant_dining.to_numpy()
        & ~is_pred_non_sit_down.to_numpy()
        & ~is_out_of_scope.to_numpy()
        & ~is_stage1_capped
    )

    user_rating_num = pd.to_numeric(_column_or_missing(df, "user_rating"), errors="coerce")
    is_rated = user_rating_num.notna().to_numpy()
    is_unrated = ~is_rated
    rating_source_str = (
        _column_or_missing(df, "rating_source")
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    is_visited = is_rated & (rating_source_str == "visited").to_numpy()
    is_desk_or_null_rated = is_rated & ~is_visited

    match_num = (
        pd.to_numeric(_column_or_missing(df, "match_score"), errors="coerce")
        .fillna(50.0)
        .clip(0.0, 100.0)
    )
    prior_pred = (0.802 + 0.040 * match_num).clip(1.0, 6.0)
    hybrid_pred = pd.to_numeric(
        _column_or_missing(df, "predicted_user_rating"), errors="coerce"
    ).fillna(prior_pred)

    comm_num = pd.to_numeric(_column_or_missing(df, "pillar_community_score"), errors="coerce").fillna(5.0)
    rev_num = pd.to_numeric(_column_or_missing(df, "maps_reviews"), errors="coerce").fillna(0.0).clip(lower=0.0)
    log_rev_scale = (np.log10(rev_num + 1.0) * 2.5).clip(1.0, 10.0)
    enclave_vs_hype_gap = (comm_num - log_rev_scale).abs() * (40.0 / 9.0)
    fallback_delta_models = (10.0 / 9.0) * (enclave_vs_hype_gap.to_numpy(dtype=float) / 100.0)

    tree_minus_lin = (tree_num.fillna(0.0) - lin_num.fillna(0.0)).abs().to_numpy(dtype=float)
    delta_models = np.where(has_both_preds, tree_minus_lin, fallback_delta_models)
    delta_prior = (hybrid_pred - prior_pred).abs().to_numpy(dtype=float)
    sigma_qbc = np.sqrt(0.60 * np.square(delta_models) + 0.40 * np.square(delta_prior))
    sigma_std = np.sqrt(0.25 * np.square(delta_models) + 0.35 * np.square(delta_prior))

    borough_col = _first_present_column(df, "localauthorityname", "LocalAuthorityName")
    borough_key = borough_col.fillna("").astype(str).str.strip().str.lower()
    has_borough = (borough_key != "").to_numpy()

    stg2_labeled_series = pd.Series((is_stage2 & is_rated).astype(float), index=df.index)
    visited_series = pd.Series(is_visited.astype(float), index=df.index)
    n_stg2_borough = np.where(
        has_borough,
        stg2_labeled_series.groupby(borough_key).transform("sum").to_numpy(dtype=float),
        0.0,
    )
    n_visited_borough = np.where(
        has_borough,
        visited_series.groupby(borough_key).transform("sum").to_numpy(dtype=float),
        0.0,
    )

    geo_specificity = (
        _first_present_column(df, "pillar_geo_specificity", "pillar_dish_specificity")
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )
    i_sparse = (geo_specificity == "HYPER_LOCAL_CITY").to_numpy(dtype=float)

    desk_leverage = 1.0 + (0.75 / np.sqrt(1.0 + n_stg2_borough)) + (0.25 * i_sparse)
    raw_desk_voi = sigma_qbc * desk_leverage
    scaled_desk_voi = np.clip((raw_desk_voi / (4.40 * (5.0 / 9.0))) * 100.0, 0.0, 100.0)
    desk_eligible = is_stage2 & is_unrated
    desk_scores = np.where(desk_eligible, _round_like_python(scaled_desk_voi, 1), 0.0)

    visit_leverage = 1.0 + (0.80 / np.sqrt(1.0 + n_visited_borough))
    hybrid_arr = hybrid_pred.to_numpy(dtype=float)
    dining_threshold = 29.0 / 9.0

    ucb_90 = hybrid_arr + 1.28 * sigma_std
    raw_visit_new = np.maximum(0.0, ucb_90 - dining_threshold) * (1.0 + 0.35 * (1.8 * sigma_std)) * visit_leverage
    scaled_visit_new = np.clip((raw_visit_new / (7.50 * (5.0 / 9.0))) * 100.0, 0.0, 100.0)
    unrated_visit_eligible = is_stage2 & is_unrated & (hybrid_arr >= 3.5)

    y_desk = np.nan_to_num(user_rating_num.to_numpy(dtype=float), nan=0.0)
    delta_anchor = np.abs(y_desk - hybrid_arr) + 0.50 * sigma_std
    raw_visit_confirm = np.maximum(0.0, y_desk - dining_threshold) * (1.0 + 0.60 * (1.8 * delta_anchor)) * visit_leverage
    scaled_visit_confirm = np.clip((raw_visit_confirm / (16.50 * (5.0 / 9.0))) * 100.0, 0.0, 100.0)
    confirm_visit_eligible = is_stage2 & is_desk_or_null_rated & (y_desk >= 4.0)

    visit_combined = np.select(
        [unrated_visit_eligible, confirm_visit_eligible],
        [scaled_visit_new, scaled_visit_confirm],
        default=0.0,
    )
    visit_scores = np.where(visit_combined > 0.0, _round_like_python(visit_combined, 1), 0.0)

    return (
        pd.Series(desk_scores, index=df.index, dtype=float),
        pd.Series(visit_scores, index=df.index, dtype=float),
    )


def compute_plausible_conflict_score(df: pd.DataFrame) -> pd.Series:
    """Backward-compatible wrapper returning ``desk_voi_score`` (0-100)."""
    desk_voi, _ = compute_active_learning_voi_scores(df)
    return desk_voi


@overload
def calculate_restaurant_priority(
    df: None,
    anchor_lat: Any = None,
    anchor_lon: Any = None,
    weights: dict[str, float] | None = None,
    today_date: datetime.date | None = None,
) -> None: ...


@overload
def calculate_restaurant_priority(
    df: pd.DataFrame,
    anchor_lat: Any = None,
    anchor_lon: Any = None,
    weights: dict[str, float] | None = None,
    today_date: datetime.date | None = None,
) -> pd.DataFrame: ...


def calculate_restaurant_priority(
    df: pd.DataFrame | None,
    anchor_lat: Any = None,
    anchor_lon: Any = None,
    weights: dict[str, float] | None = None,
    today_date: datetime.date | None = None,
) -> pd.DataFrame | None:
    """Compute distance, proximity score, staleness score, Maps prior, priority, and VoI scores."""
    if df is None or df.empty:
        return df

    sw16_c = LONDON_OUTCODE_CENTROIDS.get("SW16", (51.4212, -0.1292))
    try:
        anchor_lat = float(anchor_lat) if anchor_lat is not None else sw16_c[0]
        anchor_lon = float(anchor_lon) if anchor_lon is not None else sw16_c[1]
    except (ValueError, TypeError):
        anchor_lat, anchor_lon = sw16_c

    weights = weights or {"prox": 0.35, "stale": 0.35, "prior": 0.20, "scope": 0.10}
    w_prox = weights.get("prox", 0.35)
    w_stale = weights.get("stale", 0.35)
    w_prior = weights.get("prior", 0.20)
    w_scope = weights.get("scope", 0.10)
    total_w = w_prox + w_stale + w_prior + w_scope
    if total_w > 0:
        w_prox, w_stale, w_prior, w_scope = (
            w_prox / total_w,
            w_stale / total_w,
            w_prior / total_w,
            w_scope / total_w,
        )

    curr_date = today_date or datetime.date.today()
    res_df = df.copy()

    lat = pd.to_numeric(_column_or_missing(res_df, "latitude"), errors="coerce")
    lon = pd.to_numeric(_column_or_missing(res_df, "longitude"), errors="coerce")
    has_exact = (lat.between(45.0, 60.0) & lon.between(-10.0, 5.0)).to_numpy()
    exact_dist = _haversine_km_array(
        lat.to_numpy(dtype=float),
        lon.to_numpy(dtype=float),
        anchor_lat,
        anchor_lon,
    )

    postcodes = _first_present_column(res_df, "postcode", "PostCode")
    postcodes = postcodes.where(~has_exact, other=None)
    centroids = _per_distinct_value(
        postcodes,
        lambda pc: lookup_outcode_coordinates(str(pc) if pc else ""),
        None,
    )
    cent_lat = np.array([c[0] if c else np.nan for c in centroids], dtype=float)
    cent_lon = np.array([c[1] if c else np.nan for c in centroids], dtype=float)
    fallback_dist = _haversine_km_array(cent_lat, cent_lon, anchor_lat, anchor_lon)

    distances = np.where(has_exact, exact_dist, fallback_dist)
    prox_scores = np.where(
        np.isnan(distances),
        UNKNOWN_LOCATION_PROXIMITY_SCORE,
        _round_like_python(100.0 * np.exp(-0.20 * np.nan_to_num(distances, nan=0.0)), 1),
    )

    predicted = _column_or_missing(res_df, "predicted_user_rating")
    profiled = _column_or_missing(res_df, "gemini_profiled_at")
    unscored = (predicted.isna() | profiled.isna()).to_numpy()

    predicted_at = _column_or_missing(res_df, "predicted_at")
    score_ts = predicted_at.where(
        predicted_at.notna(),
        _column_or_missing(res_df, "first_seen"),
    )
    score_ts = score_ts.astype(object).where(~unscored, other=None)
    days_ago = np.array(
        _per_distinct_value(score_ts, lambda ts: _staleness_days(ts, curr_date), 45),
        dtype=float,
    )

    stale_scores = np.select(
        [unscored, days_ago >= 60, days_ago >= 30, days_ago >= 14],
        [100.0, 80.0, 60.0, 40.0],
        default=15.0,
    )

    maps_rating = _column_or_missing(res_df, "maps_rating")
    maps_reviews = _column_or_missing(res_df, "maps_reviews")
    rating_num = pd.to_numeric(maps_rating, errors="coerce")
    reviews_num = pd.to_numeric(maps_reviews, errors="coerce")
    unreadable = (rating_num.isna() | (maps_reviews.notna() & reviews_num.isna())).to_numpy()
    usable = maps_rating.notna().to_numpy() & ~unreadable
    base = np.maximum(0.0, (np.nan_to_num(rating_num.to_numpy(dtype=float)) - 3.0) * 50.0)
    reviews = np.nan_to_num(reviews_num.to_numpy(dtype=float), nan=0.0)
    boost = np.minimum(15.0, np.log10(np.maximum(1.0, reviews + 1.0)) * 5.0)
    prior_scores = np.where(usable, _round_like_python(np.minimum(100.0, base + boost), 1), 50.0)

    scope_scores = np.array(
        _per_distinct_value(_column_or_missing(res_df, "in_scope"), _scope_score, 50.0),
        dtype=float,
    )
    is_out_of_scope = scope_scores == 0.0

    priority_scores = _round_like_python(
        (w_prox * prox_scores)
        + (w_stale * stale_scores)
        + (w_prior * prior_scores)
        + (w_scope * scope_scores),
        1,
    )
    user_rating = _column_or_missing(res_df, "user_rating")
    already_rated = (
        user_rating.notna() & (user_rating.astype(str).str.strip() != "")
    ).to_numpy()
    priority_scores = np.where(
        already_rated,
        _round_like_python(priority_scores * 0.1, 1),
        priority_scores,
    )
    priority_scores = np.where(is_out_of_scope, 0.0, priority_scores)

    desk_voi, visit_voi = compute_active_learning_voi_scores(res_df)

    res_df["distance_km"] = distances
    res_df["priority_score"] = priority_scores
    res_df["proximity_score"] = prox_scores
    res_df["staleness_score"] = stale_scores
    res_df["maps_prior_score"] = prior_scores
    res_df["desk_voi_score"] = desk_voi
    res_df["visit_voi_score"] = visit_voi
    res_df["conflict_score"] = desk_voi

    return res_df
