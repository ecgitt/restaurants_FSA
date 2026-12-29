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


_BRAND_STRIP_RE = re.compile(
    r"\([^)]*\)|\b(at|in)\s+the\b.*|\b(ltd|limited|plc|uk|llp|inc|restaurant|restaurants|cafe|deli|bombay|soho|victoria|waterloo|kingston|battersea)\b"
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")

_VOI_NUMERIC_COLUMNS: tuple[str, ...] = (
    "match_score",
    "maps_rating",
    "log_maps_reviews",
    "price_level",
    "enclave_vs_hype_ratio",
    "pillar_value_rating",
    "pillar_community_score",
    "pillar_linguistic_score",
    "pillar_culinary_score",
    "pillar_dining_pace",
    "pillar_cooking_quality",
    "pillar_anti_hype",
)

VOI_MIN_PRED = 3.0
VOI_FIXED_VISIT_COST = 0.75
VOI_RIDGE_LAMBDA = 15.0
VOI_MAPS_EB_PRIOR_REVIEWS = 15.0
VOI_MAPS_LOG_FLOOR_REVIEWS = 20.0
VOI_MAPS_FULL_WEIGHT_REVIEWS = 25.0
VOI_MISSING_MAPS_MULT = 0.20


def _normalized_brand_key_py(name: Any, fhrsid: Any, idx: int) -> str:
    raw = "" if (name is None or (not isinstance(name, str) and pd.isna(name))) else str(name).strip().lower()
    stripped = _NON_ALNUM_RE.sub("", _BRAND_STRIP_RE.sub("", raw))
    fallback = _NON_ALNUM_RE.sub("", raw)
    key = stripped or fallback
    if key:
        return key
    fid = "" if (fhrsid is None or (not isinstance(fhrsid, str) and pd.isna(fhrsid))) else str(fhrsid).strip()
    return f"__fhrsid_{fid}" if fid else f"__row_{idx}"


def _hill_scale_0_100(raw: np.ndarray, eligible: np.ndarray, half_point: float) -> np.ndarray:
    """Smooth, non-saturating 0-100 Hill scaling (capped at 99.9)."""
    if half_point <= 1e-12:
        return np.zeros(len(raw), dtype=float)
    r = np.maximum(0.0, np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0))
    scaled = np.clip((100.0 * r) / (r + half_point), 0.0, 99.9)
    out = np.where(eligible & (r > 0.0), _round_like_python(scaled, 1), 0.0)
    return out


def _finite_numeric(series: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(arr), arr, np.nan)


def _voi_numeric_source(
    df: pd.DataFrame,
    col: str,
    mr_shrunk: np.ndarray,
    log_rev_floored: np.ndarray,
    enclave_floored: np.ndarray,
) -> np.ndarray | None:
    if col == "maps_rating":
        return mr_shrunk if "maps_rating" in df.columns else None
    if col == "log_maps_reviews":
        return log_rev_floored if "maps_reviews" in df.columns else None
    if col == "enclave_vs_hype_ratio":
        ok = "maps_reviews" in df.columns and "pillar_community_score" in df.columns
        return enclave_floored if ok else None
    if col not in df.columns:
        return None
    return _finite_numeric(df[col])


def _standardize_voi_column(
    raw_col: np.ndarray,
    is_visited_s2: np.ndarray,
    is_stage2: np.ndarray,
) -> np.ndarray | None:
    clean = np.where(np.isfinite(raw_col), raw_col, np.nan)
    s2_vals = clean[is_stage2]
    finite_s2 = s2_vals[np.isfinite(s2_vals)]
    if len(finite_s2) < 2 or float(np.std(finite_s2)) < 1e-8:
        return None
    vis_vals = clean[is_visited_s2]
    finite_vis = vis_vals[np.isfinite(vis_vals)]
    imp_val = float(np.mean(finite_vis)) if len(finite_vis) > 0 else float(np.mean(finite_s2))
    imputed = np.where(np.isnan(clean), imp_val, clean)
    s2_imp = imputed[is_stage2]
    sd = float(np.std(s2_imp))
    if not np.isfinite(sd) or sd < 1e-8:
        return None
    return np.clip((imputed - float(np.mean(s2_imp))) / sd, -3.0, 3.0).reshape(-1, 1)


def _build_voi_design_matrix(
    df: pd.DataFrame,
    is_visited_s2: np.ndarray,
    is_stage2: np.ndarray,
    maps_rating_arr: np.ndarray,
    maps_reviews_arr: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Build Option-1 clean design matrix [intercept, z-scored reliable nums, geo OHE]."""
    has_mr_rev = np.isfinite(maps_rating_arr) & np.isfinite(maps_reviews_arr)
    vis_mr_vals = maps_rating_arr[is_visited_s2 & has_mr_rev]
    mu_mr = float(np.mean(vis_mr_vals)) if len(vis_mr_vals) > 0 else 4.2
    rev_nonneg = np.maximum(np.nan_to_num(maps_reviews_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    # Leave maps_rating NaN when maps_reviews is missing so unshrunk ratings cannot perturb EVR.
    mr_shrunk = np.where(
        has_mr_rev,
        (rev_nonneg * np.nan_to_num(maps_rating_arr, nan=mu_mr, posinf=mu_mr, neginf=mu_mr) + VOI_MAPS_EB_PRIOR_REVIEWS * mu_mr)
        / (rev_nonneg + VOI_MAPS_EB_PRIOR_REVIEWS),
        np.nan,
    )
    log_rev_floored = np.where(
        np.isnan(maps_reviews_arr),
        np.nan,
        np.log10(np.maximum(rev_nonneg, VOI_MAPS_LOG_FLOOR_REVIEWS) + 1.0),
    )
    comm_arr = _finite_numeric(_column_or_missing(df, "pillar_community_score"))
    # Review floor 30.0 matches model_features.py (distinct from 20.0 log-review leverage floor).
    enclave_floored = np.where(
        np.isnan(maps_reviews_arr) | np.isnan(comm_arr),
        np.nan,
        comm_arr / np.log10(np.maximum(rev_nonneg, 30.0) + 50.0),
    )

    num_blocks = []
    for col in _VOI_NUMERIC_COLUMNS:
        raw_col = _voi_numeric_source(df, col, mr_shrunk, log_rev_floored, enclave_floored)
        if raw_col is None:
            continue
        block = _standardize_voi_column(raw_col, is_visited_s2, is_stage2)
        if block is not None:
            num_blocks.append(block)

    cat_blocks: list[np.ndarray] = []
    if "pillar_geo_specificity" in df.columns:
        geo = (
            df["pillar_geo_specificity"]
            .fillna("__MISSING__")
            .astype(str)
            .str.strip()
            .str.upper()
            .to_numpy()
        )
        cats = sorted(set(geo[is_stage2].tolist()))
        if len(cats) >= 2:
            cat_blocks = [(geo == cat).astype(float).reshape(-1, 1) for cat in cats]

    if not num_blocks and not cat_blocks:
        return np.ones((len(df), 1), dtype=float), False
    return np.hstack([np.ones((len(df), 1), dtype=float), *num_blocks, *cat_blocks]), True


def _dedup_visited_stage2_mask(df: pd.DataFrame, is_stage2: np.ndarray, is_visited: np.ndarray) -> np.ndarray:
    """Keep one visited Stage-2 row per brand, matching `brand_dedup_order_sql`."""
    vis_s2_indices = np.where(is_stage2 & is_visited)[0]
    mask = np.zeros(len(df), dtype=bool)
    if len(vis_s2_indices) == 0:
        return mask
    names = _column_or_missing(df, "businessname").tolist()
    fhrsids = _column_or_missing(df, "fhrsid").tolist()
    statuses = _column_or_missing(df, "fsa_status").tolist()
    ranked = []
    for pos in vis_s2_indices:
        fid_str = "" if (fhrsids[pos] is None or (not isinstance(fhrsids[pos], str) and pd.isna(fhrsids[pos]))) else str(fhrsids[pos])
        fid_num = pd.to_numeric(fid_str, errors="coerce")
        has_num = pd.notna(fid_num) and np.isfinite(float(fid_num))
        raw_st = statuses[pos]
        st_val = "active" if (raw_st is None or (not isinstance(raw_st, str) and pd.isna(raw_st))) else str(raw_st).lower()
        active_ord = 0 if st_val == "active" else 1
        bkey = _normalized_brand_key_py(names[pos], fhrsids[pos], int(pos))
        # Match SQL: active first, numeric FHRSID DESC NULLS LAST, string FHRSID DESC.
        inv_str = tuple(-ord(ch) for ch in fid_str)
        ranked.append((bkey, active_ord, 0 if has_num else 1, -float(fid_num) if has_num else 0.0, inv_str, int(pos)))
    ranked.sort()
    seen: set[str] = set()
    for item in ranked:
        bkey, pos = item[0], item[-1]
        if bkey not in seen:
            seen.add(bkey)
            mask[pos] = True
    return mask


def _compute_evr_voi_scores(
    X_all: np.ndarray,
    is_visited_s2_dedup: np.ndarray,
    is_stage2: np.ndarray,
    desk_eligible: np.ndarray,
    unrated_visit_eligible: np.ndarray,
    confirm_visit_eligible: np.ndarray,
    hybrid_arr: np.ndarray,
    y_desk: np.ndarray,
    miss_maps: np.ndarray,
    rev_nonneg: np.ndarray,
    maps_rel: np.ndarray,
    delta_nl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    X_v = X_all[is_visited_s2_dedup]
    reg = np.full(X_v.shape[1], VOI_RIDGE_LAMBDA, dtype=float)
    reg[0] = 1e-6  # Leave intercept unpenalized.
    precision = X_v.T @ X_v + np.diag(reg)
    try:
        sigma = np.linalg.inv(precision)
    except np.linalg.LinAlgError:
        sigma = np.linalg.pinv(precision)

    u_mask = unrated_visit_eligible & (~miss_maps) & (rev_nonneg >= VOI_MAPS_LOG_FLOOR_REVIEWS)
    if not np.any(u_mask):
        u_mask = unrated_visit_eligible
    if not np.any(u_mask):
        u_mask = desk_eligible
    if not np.any(u_mask):
        u_mask = is_stage2

    X_u = X_all[u_mask]
    w_u = np.square(np.maximum(0.1, hybrid_arr[u_mask] - 2.9))
    A = sigma @ (X_u.T @ (w_u[:, None] * X_u)) @ sigma
    num = np.maximum(0.0, np.einsum("ij,jk,ik->i", X_all, A, X_all))
    v_i = np.maximum(1e-8, np.einsum("ij,jk,ik->i", X_all, sigma, X_all))
    evr = num / (1.0 + v_i)

    ref_preds = hybrid_arr[desk_eligible] if np.any(desk_eligible) else hybrid_arr[is_stage2]
    y_alt = float(np.clip(np.percentile(ref_preds, 95), 3.5, 5.0))
    raw_visit_new = (evr * maps_rel) / (VOI_FIXED_VISIT_COST + np.maximum(0.0, y_alt - hybrid_arr))
    raw_visit_confirm = (
        evr * (1.0 + 0.5 * np.abs(y_desk - hybrid_arr)) * maps_rel
    ) / (VOI_FIXED_VISIT_COST + np.maximum(0.0, y_alt - np.maximum(hybrid_arr, y_desk)))
    raw_visit = np.select([unrated_visit_eligible, confirm_visit_eligible], [raw_visit_new, raw_visit_confirm], default=0.0)
    pos_unr_v = raw_visit_new[unrated_visit_eligible & (raw_visit_new > 0.0)]
    pos_all_v = raw_visit[(unrated_visit_eligible | confirm_visit_eligible) & (raw_visit > 0.0)]
    v_half = float(np.median(pos_unr_v)) if len(pos_unr_v) > 0 else (float(np.median(pos_all_v)) if len(pos_all_v) > 0 else 0.0)
    visit_scores = _hill_scale_0_100(raw_visit, unrated_visit_eligible | confirm_visit_eligible, v_half)

    evr_pos = evr[desk_eligible & (evr > 0.0)]
    evr_med = float(np.median(evr_pos)) if len(evr_pos) > 0 else 1.0
    delta_pos = delta_nl[desk_eligible & (delta_nl > 0.0)]
    delta_med = max(float(np.median(delta_pos)), 0.25) if len(delta_pos) > 0 else 0.25
    raw_desk = np.sqrt(0.60 * np.square(evr / max(evr_med, 1e-8)) + 0.40 * np.square(delta_nl / delta_med))
    desk_pos = raw_desk[desk_eligible & (raw_desk > 0.0)]
    d_half = float(np.median(desk_pos)) if len(desk_pos) > 0 else 1.0
    return _hill_scale_0_100(raw_desk, desk_eligible, d_half), visit_scores


def compute_active_learning_voi_scores(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Compute borough-free, opportunity-cost-aware Active Learning VoI scores (0-100):
    ``(desk_voi_score, visit_voi_score)``."""
    if df is None or df.empty:
        empty = pd.Series([], dtype=float)
        return empty, empty.copy()

    is_true_sit_down = _column_or_missing(df, "pillar_is_sit_down").map(
        lambda v: v is True or str(v).lower() in ("true", "1")
    ).astype(bool)
    pred_sit_down = pd.to_numeric(_column_or_missing(df, "predicted_is_sit_down"), errors="coerce")
    is_pred_non_sit_down = (pred_sit_down.notna() & (pred_sit_down < 0.5)).astype(bool)
    is_restaurant_dining = _column_or_missing(df, "pillar_establishment_type").map(
        lambda v: isinstance(v, str) and v.strip() == "RESTAURANT_DINING"
    ).astype(bool)
    is_out_of_scope = _column_or_missing(df, "in_scope").map(
        lambda v: v is False or str(v).lower() in ("false", "0")
    ).astype(bool)

    tree_num = pd.to_numeric(_column_or_missing(df, "tree_pred"), errors="coerce")
    lin_num = pd.to_numeric(_column_or_missing(df, "lin_pred"), errors="coerce")
    has_both_preds = (tree_num.notna() & lin_num.notna()).to_numpy()
    is_stage1_capped = (
        has_both_preds
        & (tree_num.fillna(99.0).to_numpy(dtype=float) <= 2.0)
        & (lin_num.fillna(99.0).to_numpy(dtype=float) <= 2.0)
        & (tree_num.fillna(-1.0).to_numpy(dtype=float) == lin_num.fillna(-2.0).to_numpy(dtype=float))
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
    rating_source_str = _column_or_missing(df, "rating_source").fillna("").astype(str).str.strip().str.lower()
    is_visited = is_rated & (rating_source_str == "visited").to_numpy()
    is_desk_or_null_rated = is_rated & ~is_visited
    is_visited_s2_dedup = _dedup_visited_stage2_mask(df, is_stage2, is_visited)

    match_num = pd.Series(
        np.clip(np.nan_to_num(_finite_numeric(_column_or_missing(df, "match_score")), nan=50.0), 0.0, 100.0),
        index=df.index,
    )
    prior_pred = (2.0 + 0.025 * match_num).clip(1.0, 6.0)
    pred_finite = _finite_numeric(_column_or_missing(df, "predicted_user_rating"))
    hybrid_arr = np.where(np.isnan(pred_finite), prior_pred.to_numpy(dtype=float), pred_finite)

    maps_rating_arr = _finite_numeric(_column_or_missing(df, "maps_rating"))
    maps_reviews_arr = _finite_numeric(_column_or_missing(df, "maps_reviews"))
    miss_maps = np.isnan(maps_rating_arr) | np.isnan(maps_reviews_arr)
    rev_nonneg = np.maximum(np.nan_to_num(maps_reviews_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    maps_rel = np.where(
        miss_maps,
        VOI_MISSING_MAPS_MULT,
        VOI_MISSING_MAPS_MULT + (1.0 - VOI_MISSING_MAPS_MULT) * np.minimum(1.0, rev_nonneg / VOI_MAPS_FULL_WEIGHT_REVIEWS),
    )

    comm_finite = _finite_numeric(_column_or_missing(df, "pillar_community_score"))
    comm_arr = np.where(np.isnan(comm_finite), 5.0, comm_finite)
    log_rev_scale = np.clip(np.log10(rev_nonneg + 1.0) * 2.5, 1.0, 10.0)
    fallback_delta = np.clip(np.abs(comm_arr - log_rev_scale) * 0.15, 0.0, 1.5)
    tree_arr = _finite_numeric(_column_or_missing(df, "tree_pred"))
    lin_arr = _finite_numeric(_column_or_missing(df, "lin_pred"))
    has_both_finite = np.isfinite(tree_arr) & np.isfinite(lin_arr)
    raw_diff = np.where(has_both_finite, tree_arr - lin_arr, 0.0)
    offset_mask = is_stage2 & is_unrated & has_both_finite
    diff_offset = (
        float(np.median(raw_diff[offset_mask]))
        if np.sum(offset_mask) >= 3
        else (float(np.median(raw_diff[is_stage2 & has_both_finite])) if np.any(is_stage2 & has_both_finite) else 0.0)
    )
    delta_nl = np.where(has_both_finite, np.abs(raw_diff - diff_offset), fallback_delta)

    desk_eligible = is_stage2 & is_unrated
    unrated_visit_eligible = is_stage2 & is_unrated & (hybrid_arr >= VOI_MIN_PRED)
    y_desk = np.nan_to_num(_finite_numeric(_column_or_missing(df, "user_rating")), nan=0.0)
    confirm_visit_eligible = is_stage2 & is_desk_or_null_rated & (y_desk >= 4.0)

    if int(np.sum(is_visited_s2_dedup)) >= 2 and np.any(is_stage2):
        X_all, has_features = _build_voi_design_matrix(df, is_visited_s2_dedup, is_stage2, maps_rating_arr, maps_reviews_arr)
        if has_features and X_all.shape[1] >= 2:
            desk_scores, visit_scores = _compute_evr_voi_scores(
                X_all, is_visited_s2_dedup, is_stage2, desk_eligible,
                unrated_visit_eligible, confirm_visit_eligible, hybrid_arr,
                y_desk, miss_maps, rev_nonneg, maps_rel, delta_nl,
            )
            return pd.Series(desk_scores, index=df.index, dtype=float), pd.Series(visit_scores, index=df.index, dtype=float)

    delta_prior = np.abs(hybrid_arr - prior_pred.to_numpy(dtype=float))
    sigma_qbc = np.sqrt(0.60 * np.square(delta_nl) + 0.40 * np.square(delta_prior))
    desk_scores = _hill_scale_0_100(sigma_qbc, desk_eligible, 0.45)
    raw_visit_new = ((0.35 + sigma_qbc) * maps_rel) / (VOI_FIXED_VISIT_COST + np.maximum(0.0, 4.0 - hybrid_arr))
    raw_visit_confirm = ((0.35 + np.abs(y_desk - hybrid_arr) + 0.50 * sigma_qbc) * maps_rel) / (
        VOI_FIXED_VISIT_COST + np.maximum(0.0, 4.0 - np.maximum(hybrid_arr, y_desk))
    )
    raw_visit = np.select([unrated_visit_eligible, confirm_visit_eligible], [raw_visit_new, raw_visit_confirm], default=0.0)
    visit_scores = _hill_scale_0_100(raw_visit, unrated_visit_eligible | confirm_visit_eligible, 0.45)
    return pd.Series(desk_scores, index=df.index, dtype=float), pd.Series(visit_scores, index=df.index, dtype=float)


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
