#!/usr/bin/env python3
"""Build a live-verified restaurant shortlist and interactive Pareto frontier HTML
widget (Value of Visiting vs. Predicted Rating > min_pred) from BigQuery `fsa_master`
and the Google Places API.

Usage:
    .venv/bin/python skills/restaurant-pareto-shortlist/scripts/build_pareto_shortlist.py \
        --day sunday --start 16:30 --end 19:20 --min-pred 3.0 --max-dist 14 \
        --out-dir /path/to/scratch
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402
from google.cloud import bigquery  # noqa: E402

from app.core.bq_client import (  # noqa: E402
    DEFAULT_ACCOUNT as _BQ_DEFAULT_ACCOUNT,
)
from app.core.bq_client import (  # noqa: E402
    make_bq_client as _core_make_bq_client,
)
from app.core.bq_client import (  # noqa: E402
    resolve_gcp_account,
    validate_bq_table_path,
)
from app.core.priority_scoring import calculate_restaurant_priority  # noqa: E402

DEFAULT_PROJECT = "filipegracio-ai-learning"
DEFAULT_TABLE = "filipegracio-ai-learning.filipegracio_fsa_restaurants.fsa_master"
DEFAULT_ACCOUNT = os.environ.get("GCP_ACCOUNT", _BQ_DEFAULT_ACCOUNT)
DEFAULT_ANCHOR_LAT = 51.4309  # SW16 2BG
DEFAULT_ANCHOR_LON = -0.1257
BQ_LABELS = {"datacloud": "jetski"}

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "references" / "pareto_template.html"

# Google Places API v1 regularOpeningHours.periods day index (0 = Sunday .. 6 = Saturday)
DAY_TO_PLACES_IDX = {
    "sunday": 0, "sun": 0,
    "monday": 1, "mon": 1,
    "tuesday": 2, "tue": 2, "tues": 2,
    "wednesday": 3, "wed": 3,
    "thursday": 4, "thu": 4, "thur": 4, "thurs": 4,
    "friday": 5, "fri": 5,
    "saturday": 6, "sat": 6,
}
DAY_CANONICAL = {
    0: ("Sunday", "Sun"),
    1: ("Monday", "Mon"),
    2: ("Tuesday", "Tue"),
    3: ("Wednesday", "Wed"),
    4: ("Thursday", "Thu"),
    5: ("Friday", "Fri"),
    6: ("Saturday", "Sat"),
}

AREA_BY_POSTCODE_PREFIX = {
    "BR2 9": "Bromley South", "BR1 1": "Bromley", "BR1 5": "Bromley",
    "BR3 3": "Beckenham", "BR3 1": "Beckenham", "BR4 0": "West Wickham",
    "CR0 3": "West Croydon", "CR0 1": "South Croydon", "CR0 2": "West Croydon",
    "CR0 6": "Addiscombe", "CR7": "Thornton Heath",
    "E1 1": "Whitechapel", "E1 2": "Whitechapel", "E1 8": "Aldgate East",
    "E14": "Canary Wharf", "KT17": "Ewell", "KT3": "New Malden",
    "KT4": "Worcester Park", "KT6": "Surbiton",
    "SE19": "Crystal Palace", "SE20": "Penge", "SE14": "New Cross",
    "SE6": "Catford", "SE4": "Brockley", "SE8": "Deptford",
    "SE5": "Camberwell", "SE15": "Peckham", "SE17": "Elephant and Castle",
    "SE1": "Elephant and Castle", "SE25": "South Norwood",
    "SW19 1ED": "South Wimbledon", "SW19 1AZ": "Colliers Wood", "SW19": "Wimbledon",
    "SW17": "Tooting", "SW16 4": "Norbury", "SW16": "Streatham",
    "SW12": "Balham", "SW8": "Battersea", "SW18": "Earlsfield",
    "SW4": "Clapham", "SW2": "Brixton", "SW9": "Brixton", "SM1": "Sutton",
}


def safe_float(val: Any, default: float | None = None) -> float | None:
    try:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return default
        s = str(val).strip()
        if s in ("", "<NA>", "nan", "NaN", "None"):
            return default
        return float(s)
    except (ValueError, TypeError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    f = safe_float(val, None)
    return round(f) if f is not None else default


def safe_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    return "" if s in ("<NA>", "nan", "NaN", "None") else s


def parse_hhmm(hhmm: str) -> int:
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", hhmm)
    if not m:
        raise ValueError(f"Expected HH:MM time, got {hhmm!r}")
    h, mn = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 23 and 0 <= mn <= 59):
        raise ValueError(f"Out-of-range time {hhmm!r}")
    return h * 60 + mn


def extract_cid(url: str | None) -> str:
    m = re.search(r"cid=(\d+)", safe_str(url))
    return m.group(1) if m else ""


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", safe_str(text).lower())


def clean_display_name(name: str) -> str:
    s = safe_str(name).replace("&", "and").replace("\\and", "and").replace("\\!", "!")
    return re.sub(r"\s+", " ", s).strip()


def clean_cuisine(cuisine: str, max_len: int = 34) -> str:
    s = safe_str(cuisine).replace("&", "and") or "Regional"
    if len(s) > max_len:
        return s[: max_len - 3].rstrip(" ,;-/(") + "…"
    return s


def resolve_area(postcode: str, borough: str) -> str:
    pc = safe_str(postcode).upper()
    for pref, label in sorted(AREA_BY_POSTCODE_PREFIX.items(), key=lambda kv: -len(kv[0])):
        if pc.startswith(pref):
            return label
    return safe_str(borough).replace("&", "and") or "London"


def format_24h_hours(hours_text: str, fit: str) -> str:
    if fit == "unknown" and hours_text and (
        hours_text.startswith("HTTP ") or hours_text.startswith("Error:")
    ):
        return f"Places error ({hours_text})"
    if not hours_text or fit == "unknown":
        return "Unverified"
    if fit == "closed_or_outside":
        return f"Outside slot ({hours_text})"
    if "open 24 hours" in hours_text.lower():
        return "Open 24 hours"

    s = hours_text.replace("\u202f", " ").replace("\u2009", " ").replace("–", "-").strip()  # noqa: RUF001
    parts = [p.strip() for p in s.split(",")]
    formatted = []
    for part in parts:
        m = re.match(
            r"^(\d{1,2}):(\d{2})(?:\s*(AM|PM))?\s*-\s*(\d{1,2}):(\d{2})\s*(AM|PM)$",
            part,
            re.I,
        )
        if m:
            h1, m1, ap1, h2, m2, ap2 = m.groups()
            ap2 = ap2.upper()
            ap1 = (ap1 or ap2).upper()
            h1_i, h2_i = int(h1), int(h2)
            t1 = (0 if h1_i == 12 else h1_i) if ap1 == "AM" else (12 if h1_i == 12 else h1_i + 12)
            t2 = (0 if h2_i == 12 else h2_i) if ap2 == "AM" else (12 if h2_i == 12 else h2_i + 12)
            formatted.append(f"{t1:02d}:{int(m1):02d}–{t2:02d}:{int(m2):02d}")  # noqa: RUF001
        else:
            formatted.append(part)
    if fit == "opens_late":
        return f"{formatted[-1]} (split service)"
    return ", ".join(formatted)


def _extract_day_text(weekday_descs: list[str], day_idx: int) -> str:
    day_name = DAY_CANONICAL[day_idx][0].lower()
    for line in weekday_descs or []:
        if line.lower().startswith(day_name):
            return line.split(":", 1)[1].strip() if ":" in line else line
    return ""


def _extract_day_intervals(periods: list[dict], day_idx: int) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for p in periods or []:
        op = p.get("open") or {}
        cl = p.get("close") or {}
        if op.get("day") != day_idx:
            continue
        s_min = int(op.get("hour", 0)) * 60 + int(op.get("minute", 0))
        if not cl:
            e_min = 24 * 60
        elif cl.get("day") != day_idx:
            e_min = 24 * 60 + int(cl.get("hour", 0)) * 60 + int(cl.get("minute", 0))
        else:
            e_min = int(cl.get("hour", 0)) * 60 + int(cl.get("minute", 0))
        intervals.append((s_min, e_min))
    return intervals


def parse_day_fit(
    periods: list[dict],
    weekday_descs: list[str],
    day_idx: int,
    start_min: int,
    end_min: int,
    late_grace_min: int = 30,
) -> tuple[str, str]:
    """Check whether a venue fits ``[start_min, end_min]`` on ``day_idx`` (0=Sun..6=Sat)."""
    day_text = _extract_day_text(weekday_descs, day_idx)
    if not periods and not day_text:
        return "unknown", "Hours not listed"
    if "closed" in day_text.lower():
        return "closed_or_outside", "Closed"
    if "open 24 hours" in day_text.lower():
        return "open_window", "Open 24 hours"

    intervals = _extract_day_intervals(periods, day_idx)
    if not intervals:
        return "closed_or_outside", day_text or "Closed"

    min_stay_end = max(start_min + 60, end_min - 20)
    if any(s <= start_min and e >= min_stay_end for s, e in intervals):
        return "open_window", day_text
    if any(s <= start_min + late_grace_min and e >= max(s + 90, end_min - 5) for s, e in intervals):
        return "opens_late", day_text
    return "closed_or_outside", day_text or "Outside window"


def assign_pareto_layers(
    rows: list[dict[str, Any]],
    x_key: str = "pred",
    y_key: str = "voi",
    max_layers: int = 3,
) -> list[int]:
    """Assign 1-indexed Pareto dominance layers maximizing both `x_key` and `y_key`."""
    n = len(rows)
    layers = [0] * n
    remaining = set(range(n))
    for lay in range(1, max_layers + 1):
        if not remaining:
            break
        rem_list = list(remaining)
        front = []
        for i in rem_list:
            xi, yi = rows[i][x_key], rows[i][y_key]
            dominated = any(
                rows[j][x_key] >= xi
                and rows[j][y_key] >= yi
                and (rows[j][x_key] > xi or rows[j][y_key] > yi)
                for j in rem_list
                if j != i
            )
            if not dominated:
                front.append(i)
        for i in front:
            layers[i] = lay
            remaining.remove(i)
    return layers


def _gcloud_env(account: str) -> dict:
    acct = resolve_gcp_account(account)
    env = dict(os.environ)
    env["CLOUDSDK_CORE_ACCOUNT"] = acct
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    prev = env.get("CLOUDSDK_METRICS_ENVIRONMENT", "")
    if "datacloud.jetski" not in prev:
        env["CLOUDSDK_METRICS_ENVIRONMENT"] = f"{prev} datacloud.jetski".strip()
    return env


def make_bq_client(project_id: str, account: str) -> bigquery.Client:
    return _core_make_bq_client(project_id, account=resolve_gcp_account(account))


def get_maps_key(project_id: str, account: str) -> str:
    acct = resolve_gcp_account(account)
    gcloud_bin = shutil.which("gcloud") or "gcloud"
    return subprocess.check_output(  # noqa: S603
        [
            gcloud_bin, "secrets", "versions", "access", "latest",
            "--secret=maps-key", f"--project={project_id}",
        ],
        env=_gcloud_env(acct),
        text=True,
    ).strip()


def fetch_places_live(
    row: dict[str, Any],
    api_key: str,
    day_idx: int,
    start_min: int,
    end_min: int,
) -> dict[str, Any]:
    url = "https://places.googleapis.com/v1/places:searchText"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": (
            "places.displayName,places.businessStatus,places.googleMapsUri,"
            "places.websiteUri,places.rating,places.userRatingCount,places.regularOpeningHours"
        ),
    }
    name = safe_str(row.get("businessname"))
    pc = safe_str(row.get("postcode"))
    addr1 = safe_str(row.get("addressline1"))
    queries = [f"{name} {addr1} {pc}".strip()] if addr1 else []
    queries.append(f"{name} {pc}".strip())

    last_http_error: str | None = None
    for q in queries:
        try:
            resp = requests.post(url, json={"textQuery": q}, headers=headers, timeout=10)
            if resp.status_code == 200:
                places = resp.json().get("places") or []
                if places:
                    p = places[0]
                    roh = p.get("regularOpeningHours") or {}
                    fit, day_text = parse_day_fit(
                        roh.get("periods") or [],
                        roh.get("weekdayDescriptions") or [],
                        day_idx=day_idx,
                        start_min=start_min,
                        end_min=end_min,
                    )
                    return {
                        "fhrsid": safe_str(row.get("fhrsid")),
                        "places_name": (p.get("displayName") or {}).get("text"),
                        "live_status": p.get("businessStatus"),
                        "live_maps_url": p.get("googleMapsUri"),
                        "live_website_url": p.get("websiteUri"),
                        "live_rating": p.get("rating"),
                        "live_reviews": p.get("userRatingCount"),
                        "day_fit": fit,
                        "day_hours_raw": day_text,
                    }
            elif resp.status_code in (400, 404):
                last_http_error = f"HTTP {resp.status_code}"
                continue
            else:
                return {
                    "fhrsid": safe_str(row.get("fhrsid")),
                    "live_status": None,
                    "day_fit": "unknown",
                    "day_hours_raw": f"HTTP {resp.status_code}",
                }
        except Exception as exc:
            return {
                "fhrsid": safe_str(row.get("fhrsid")),
                "live_status": None,
                "day_fit": "unknown",
                "day_hours_raw": f"Error: {exc}",
            }
    return {
        "fhrsid": safe_str(row.get("fhrsid")),
        "live_status": None,
        "day_fit": "unknown",
        "day_hours_raw": last_http_error or "Not found",
    }


def render_pareto_html(
    rich_arrays: list[list[Any]],
    bg_arrays: list[list[Any]],
    day_idx: int,
    min_pred: float,
    max_dist: int,
    template_path: Path = TEMPLATE_PATH,
) -> str:
    day_label, day_short = DAY_CANONICAL[day_idx]
    slider_max = max(20, int(max_dist))
    html = template_path.read_text(encoding="utf-8")
    replacements = {
        "__DAY_LABEL__": day_label,
        "__DAY_SHORT_JSON__": json.dumps(day_short),
        "__MIN_PRED__": f"{min_pred:.1f}",
        "__MAX_DIST__": str(int(max_dist)),
        "__SLIDER_MAX__": str(slider_max),
        "__RICH_JSON__": json.dumps(rich_arrays, separators=(",", ":"), ensure_ascii=False),
        "__BG_JSON__": json.dumps(bg_arrays, separators=(",", ":"), ensure_ascii=False),
    }
    for token, value in replacements.items():
        html = html.replace(token, value)
    return html


def validate_html_js(html: str) -> None:
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    if len(scripts) != 1:
        raise ValueError(f"Expected 1 inline <script> block, found {len(scripts)}")
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(scripts[0])
            js_path = tf.name
        node_bin = shutil.which("node")
        if node_bin is not None:
            proc = subprocess.run([node_bin, "--check", js_path], capture_output=True, text=True)  # noqa: S603
            os.unlink(js_path)
            if proc.returncode != 0:
                raise RuntimeError(f"Generated JS syntax error:\n{proc.stderr}")
        else:
            os.unlink(js_path)
    except FileNotFoundError:
        pass  # node not installed; skip runtime syntax check


def _load_active_candidates(args: argparse.Namespace) -> list[dict[str, Any]]:
    table = validate_bq_table_path(args.table)
    client = make_bq_client(args.project, args.account)
    query = f"""
    SELECT
      fhrsid, businessname, addressline1, postcode, localauthorityname,
      fsa_status, first_seen,
      in_scope, user_rating, rating_source,
      predicted_user_rating, tree_pred, lin_pred, match_score,
      maps_rating, maps_reviews, price_level, business_status,
      pillar_is_sit_down, pillar_establishment_type,
      pillar_geo_region, pillar_geo_specificity,
      pillar_value_rating, pillar_community_score, pillar_linguistic_score,
      pillar_culinary_score, pillar_dining_pace, pillar_cooking_quality,
      pillar_anti_hype,
      maps_url, website_url,
      LEFT(summary_reasoning, 260) AS summary,
      latitude, longitude,
      ROUND(ST_DISTANCE(ST_GEOGPOINT(longitude, latitude),
            ST_GEOGPOINT({args.anchor_lon}, {args.anchor_lat})) / 1000.0, 1) AS dist_km
    FROM `{table}`
    """  # noqa: S608
    df_all = client.query(query, job_config=bigquery.QueryJobConfig(labels=BQ_LABELS)).to_dataframe()
    vis_df = df_all[df_all["rating_source"].fillna("").str.strip().str.lower() == "visited"]
    vis_urls = set(vis_df["maps_url"].dropna().astype(str))
    vis_names = set(vis_df["businessname"].dropna().str.strip().str.lower())

    # Include all historical visited rows so delisted visited brands still anchor VoI.
    is_active = df_all["fsa_status"].fillna("active") == "active"
    is_visited = df_all["rating_source"].fillna("").str.strip().str.lower() == "visited"
    df_voi_ctx = df_all[is_active | is_visited].copy()
    df_voi_ctx = calculate_restaurant_priority(
        df_voi_ctx, anchor_lat=args.anchor_lat, anchor_lon=args.anchor_lon
    )
    df_act = df_voi_ctx[df_voi_ctx["fsa_status"].fillna("active") == "active"].copy()
    df_act["dist_km"] = df_act["dist_km"].fillna(df_act["distance_km"].round(1))
    cand = df_act[
        df_act["in_scope"].fillna(False).astype(bool)
        & (df_act["user_rating"].isna())
        & df_act["pillar_is_sit_down"].fillna(False).astype(bool)
        & (df_act["pillar_establishment_type"] == "RESTAURANT_DINING")
        & (df_act["business_status"].isna() | (df_act["business_status"] == "OPERATIONAL"))
        & (df_act["predicted_user_rating"].notna())
        & (df_act["predicted_user_rating"] > args.min_pred)
    ].copy().sort_values(["visit_voi_score", "predicted_user_rating", "match_score"], ascending=False)

    records: list[dict[str, Any]] = []
    seen_keys = set()
    dist_cap = max(20.0, args.max_dist + 6.0)
    for _, r in cand.iterrows():
        mu = safe_str(r.get("maps_url"))
        raw_name = safe_str(r.get("businessname"))
        dist = safe_float(r.get("dist_km"), 99.0)
        if (mu and mu in vis_urls) or raw_name.lower() in vis_names or (dist is not None and dist > dist_cap):
            continue
        disp = clean_display_name(raw_name)
        area = resolve_area(safe_str(r.get("postcode")), safe_str(r.get("localauthorityname")))
        dedup_k = mu or f"{norm_key(disp)}|{norm_key(area)}"
        name_area_k = f"{norm_key(disp)}|{norm_key(area)}"
        if dedup_k in seen_keys or name_area_k in seen_keys:
            continue
        seen_keys.update((dedup_k, name_area_k))
        records.append({
            "fhrsid": safe_str(r.get("fhrsid")),
            "businessname": raw_name,
            "display_name": disp,
            "addressline1": safe_str(r.get("addressline1")),
            "postcode": safe_str(r.get("postcode")),
            "borough": safe_str(r.get("localauthorityname")).replace("&", "and"),
            "area": area,
            "dist_km": round(dist, 1) if dist is not None else 99.0,
            "pred": round(safe_float(r.get("predicted_user_rating"), 0.0) or 0.0, 2),
            "tree_pred": round(safe_float(r.get("tree_pred")), 2) if safe_float(r.get("tree_pred")) is not None else None,
            "lin_pred": round(safe_float(r.get("lin_pred")), 2) if safe_float(r.get("lin_pred")) is not None else None,
            "voi": round(safe_float(r.get("visit_voi_score"), 0.0) or 0.0, 1),
            "match_score": safe_int(r.get("match_score"), 0),
            "maps_rating": round(safe_float(r.get("maps_rating")), 1) if safe_float(r.get("maps_rating")) is not None else None,
            "maps_reviews": safe_int(r.get("maps_reviews"), 0),
            "cuisine": clean_cuisine(safe_str(r.get("pillar_geo_region"))),
            "dining_pace": safe_int(r.get("pillar_dining_pace"), 0) or None,
            "maps_url": mu,
            "website_url": safe_str(r.get("website_url")),
            "summary": safe_str(r.get("summary")).replace("&", "and"),
            "live_status": None,
            "day_fit": "unknown",
            "day_hours_raw": "Unverified",
        })
    return records


def _load_places_cache(cache_path: str | None) -> dict[str, dict[str, Any]]:
    places_cache: dict[str, dict[str, Any]] = {}
    if not cache_path or not Path(cache_path).exists():
        return places_cache
    raw_cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    items = raw_cache if isinstance(raw_cache, list) else (raw_cache.get("all_checked") or raw_cache.get("records") or [])
    fit_aliases = {
        "open_1630": "open_window",
        "opens_1700": "opens_late",
        "closed_or_lunch_only": "closed_or_outside",
    }
    for it in items:
        fid = safe_str(it.get("fhrsid"))
        fit_raw = it.get("day_fit") or it.get("sunday_fit")
        if fid and fit_raw:
            places_cache[fid] = {
                "places_name": it.get("places_name"),
                "live_status": it.get("live_status"),
                "live_maps_url": it.get("live_maps_url") or it.get("maps_url"),
                "live_website_url": it.get("live_website_url") or it.get("website_url"),
                "live_rating": safe_float(it.get("live_rating") or it.get("maps_rating")),
                "live_reviews": safe_int(it.get("live_reviews") or it.get("maps_reviews"), 0),
                "day_fit": fit_aliases.get(fit_raw, fit_raw),
                "day_hours_raw": it.get("day_hours_raw") or it.get("sunday_hours") or "Unverified",
            }
    return places_cache


def _apply_places_verification(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    day_idx: int,
    start_min: int,
    end_min: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    places_cache = _load_places_cache(args.places_cache)
    # Compute pre-layers both within --max-dist and across all records so far-away
    # venues cannot starve local frontier candidates of live Google Places hours checks.
    within_dist = [r for r in records if r["dist_km"] <= args.max_dist]
    pre_layers_all = assign_pareto_layers(records, max_layers=4)
    pre_layers_dist = assign_pareto_layers(within_dist, max_layers=4)
    check_ids = (
        {r["fhrsid"] for r in within_dist[: args.places_pool]}
        | {r["fhrsid"] for r in sorted(within_dist, key=lambda x: (-x["pred"], -x["voi"]))[:60]}
        | {r["fhrsid"] for r, lay in zip(within_dist, pre_layers_dist, strict=True) if lay > 0}
        | {r["fhrsid"] for r, lay in zip(records, pre_layers_all, strict=True) if lay > 0}
    )
    to_fetch = []
    for r in records:
        if r["fhrsid"] in places_cache:
            _merge_places_meta(r, places_cache[r["fhrsid"]])
        elif not args.skip_places and r["fhrsid"] in check_ids:
            to_fetch.append(r)

    if to_fetch:
        api_key = get_maps_key(args.project, args.account)
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(fetch_places_live, r, api_key, day_idx, start_min, end_min) for r in to_fetch]
            for fut in as_completed(futs):
                lv = fut.result()
                places_cache[lv["fhrsid"]] = lv
        for r in to_fetch:
            _merge_places_meta(r, places_cache.get(r["fhrsid"], {}))

    closed_statuses = ("CLOSED_PERMANENTLY", "CLOSED_TEMPORARILY")
    closed_dropped = [r["display_name"] for r in records if r.get("live_status") in closed_statuses]
    active = [r for r in records if r.get("live_status") not in closed_statuses]
    return active, closed_dropped


def _partition_pareto_arrays(
    records: list[dict[str, Any]],
    max_dist: float | None = None,
) -> tuple[list[list[Any]], list[list[Any]], int]:
    all_layers = assign_pareto_layers(records, max_layers=3)
    for r, lay in zip(records, all_layers, strict=True):
        r["pareto_all_layer"] = lay
        r["day_open"] = r["day_fit"] in ("open_window", "opens_late")
        r["day_hours_fmt"] = format_24h_hours(r["day_hours_raw"], r["day_fit"])
        r["pareto_day_layer"] = 0

    day_open_idx = [
        i
        for i, r in enumerate(records)
        if r["day_open"] and (max_dist is None or r["dist_km"] <= max_dist)
    ]
    day_layers = assign_pareto_layers([records[i] for i in day_open_idx], max_layers=3)
    for idx, lay in zip(day_open_idx, day_layers, strict=True):
        records[idx]["pareto_day_layer"] = lay
    day_open_total = sum(1 for r in records if r["day_open"])

    rich_arrays: list[list[Any]] = []
    bg_arrays: list[list[Any]] = []
    for r in records:
        rich_arrays.append([
            r["display_name"],
            r["area"],
            r["dist_km"],
            r["pred"],
            r["tree_pred"],
            r["lin_pred"],
            r["voi"],
            r["match_score"],
            r["maps_rating"],
            r["maps_reviews"],
            r["cuisine"],
            1 if r["day_open"] else 0,
            r["day_hours_fmt"],
            extract_cid(r["maps_url"]),
            r.get("dining_pace"),
        ])
    return rich_arrays, bg_arrays, day_open_total


def build_shortlist(args: argparse.Namespace) -> dict[str, Any]:
    day_key = args.day.strip().lower()
    if day_key not in DAY_TO_PLACES_IDX:
        raise ValueError(f"Unsupported --day {args.day!r}; use monday..sunday")
    day_idx = DAY_TO_PLACES_IDX[day_key]
    start_min = parse_hhmm(args.start)
    end_min = parse_hhmm(args.end)

    records = _load_active_candidates(args)
    records, closed_dropped = _apply_places_verification(records, args, day_idx, start_min, end_min)
    rich_arrays, bg_arrays, day_open_count = _partition_pareto_arrays(records, max_dist=args.max_dist)

    html = render_pareto_html(
        rich_arrays=rich_arrays,
        bg_arrays=bg_arrays,
        day_idx=day_idx,
        min_pred=args.min_pred,
        max_dist=round(args.max_dist),
    )
    validate_html_js(html)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "pareto_frontier_rendered.html"
    html_path.write_text(html, encoding="utf-8")

    day_open_within_dist = [r for r in records if r["day_open"] and r["dist_km"] <= args.max_dist]
    summary = {
        "day": DAY_CANONICAL[day_idx][0],
        "window": f"{args.start}–{args.end}",  # noqa: RUF001
        "min_pred": args.min_pred,
        "max_dist": args.max_dist,
        "total_active_candidates": len(records),
        "rich_interactive_count": len(rich_arrays),
        "background_cloud_count": len(bg_arrays),
        "day_open_verified_count": day_open_count,
        "day_open_within_dist_count": len(day_open_within_dist),
        "closed_dropped": closed_dropped,
        "pareto_day_layer1": sorted(
            [r for r in day_open_within_dist if r["pareto_day_layer"] == 1],
            key=lambda x: (-x["voi"], -x["pred"]),
        ),
        "pareto_day_layer2": sorted(
            [r for r in day_open_within_dist if r["pareto_day_layer"] == 2],
            key=lambda x: (-x["voi"], -x["pred"]),
        ),
        "top_by_voi": day_open_within_dist[: args.top_n],
        "top_by_pred": sorted(day_open_within_dist, key=lambda x: (-x["pred"], -x["voi"]))[: args.top_n],
        "html_path": str(html_path),
    }
    (out_dir / "shortlist_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _merge_places_meta(rec: dict[str, Any], lv: dict[str, Any]) -> None:
    if not lv:
        return
    rec["live_status"] = lv.get("live_status")
    rec["day_fit"] = lv.get("day_fit") or "unknown"
    rec["day_hours_raw"] = lv.get("day_hours_raw") or "Unverified"
    if not rec["maps_url"] and lv.get("live_maps_url"):
        rec["maps_url"] = safe_str(lv["live_maps_url"])
    if not rec["website_url"] and lv.get("live_website_url"):
        rec["website_url"] = safe_str(lv["live_website_url"])
    if rec["maps_rating"] is None and safe_float(lv.get("live_rating")) is not None:
        rec["maps_rating"] = round(safe_float(lv["live_rating"]), 1)
    if rec["maps_reviews"] == 0 and safe_int(lv.get("live_reviews"), 0) > 0:
        rec["maps_reviews"] = safe_int(lv["live_reviews"], 0)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build live-verified restaurant shortlist and interactive Pareto frontier HTML."
    )
    parser.add_argument("--day", default="sunday", help="Target weekday (monday..sunday)")
    parser.add_argument("--start", default="16:30", help="Meal start time in 24h HH:MM")
    parser.add_argument("--end", default="19:20", help="Meal end time in 24h HH:MM")
    parser.add_argument("--min-pred", type=float, default=3.0, help="Minimum predicted rating (1-6)")
    parser.add_argument("--max-dist", type=float, default=14.0, help="Default max distance in km")
    parser.add_argument("--top-n", type=int, default=50, help="Count of top candidates in summary JSON")
    parser.add_argument("--places-pool", type=int, default=130, help="Top-N VoI pool to check via Google Places")
    parser.add_argument("--anchor-lat", type=float, default=DEFAULT_ANCHOR_LAT)
    parser.add_argument("--anchor-lon", type=float, default=DEFAULT_ANCHOR_LON)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--table", default=DEFAULT_TABLE)
    parser.add_argument("--account", default=DEFAULT_ACCOUNT)
    parser.add_argument("--places-cache", default=None, help="Optional JSON file with same-day Places checks")
    parser.add_argument("--skip-places", action="store_true", help="Skip live Google Places API calls")
    parser.add_argument("--out-dir", required=True, help="Output directory (e.g. conversation scratch dir)")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    summary = build_shortlist(args)
    print(
        f"Built Pareto shortlist for {summary['day']} ({summary['window']}): "
        f"{summary['total_active_candidates']} active > {summary['min_pred']}, "
        f"{summary['day_open_verified_count']} verified open, "
        f"{len(summary['pareto_day_layer1'])} on L1 frontier."
    )
    print(f"HTML: {summary['html_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
