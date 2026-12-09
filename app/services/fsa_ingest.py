"""UK FSA establishment ingestion and coordinate normalization helpers."""
from __future__ import annotations

import datetime
import logging
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.services.api_client import fetch_api_data
from app.services.bq_ingest import ORIGINAL_COLUMNS_TO_KEEP

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAGES = 50


def parse_coordinates(coordinate_pairs_str: str) -> Tuple[List[Tuple[float, float]], List[str]]:
    """Parse newline-separated coordinate pairs ``(lon, lat)``."""
    valid_coords: List[Tuple[float, float]] = []
    errors: List[str] = []
    for i, line in enumerate(coordinate_pairs_str.strip().split("\n")):
        cleaned = line.strip()
        if not cleaned:
            continue
        try:
            lon, lat = cleaned.split(",")
            valid_coords.append((float(lon.strip()), float(lat.strip())))
        except ValueError:
            errors.append(f"Error parsing coordinate line {i + 1}: '{cleaned}'.")
    return valid_coords, errors


def fetch_data_for_all_coordinates(
    valid_coords: List[Tuple[float, float]], max_results: int, max_pages: int = DEFAULT_MAX_PAGES
) -> List[Dict[str, Any]]:
    """Fetch and aggregate paginated FSA establishment records for coordinates."""
    all_establishments: List[Dict[str, Any]] = []
    for lon, lat in valid_coords:
        for page in range(1, max_pages + 1):
            resp = fetch_api_data(lon, lat, max_results, page)
            time.sleep(1)
            if not resp:
                break
            ests = (
                resp.get("FHRSEstablishment", {})
                .get("EstablishmentCollection", {})
                .get("EstablishmentDetail", [])
                or []
            )
            all_establishments.extend(ests)
            if len(ests) < max_results:
                break
        else:
            logger.warning(
                "Hit the %d-page limit for (%s, %s) without reaching a short page. "
                "Results may be truncated, or the API may be ignoring the page parameter.",
                max_pages,
                lon,
                lat,
            )
    return all_establishments


def normalize_fhrsid(value: Any) -> str:
    """Normalize FHRSIDs across int API values and string BigQuery keys."""
    try:
        return str(int(value))
    except (ValueError, TypeError):
        return str(value).strip().lower()


def extract_fsa_coordinates(est: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Flatten the FSA API's nested ``Geocode`` into ``(latitude, longitude)``."""
    geocode = est.get("Geocode") or est.get("geocode") or {}
    if not isinstance(geocode, dict):
        return None, None

    def _as_float(*keys: str) -> Optional[float]:
        for key in keys:
            value = geocode.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
        return None

    return _as_float("Latitude", "latitude"), _as_float("Longitude", "longitude")


class _ProcessMasterResult(tuple):
    """2-tuple ``(new_records, summary_msg)`` that also exposes ``.seen_ids``."""

    seen_ids: set


def process_and_update_master_data(
    master_data: Iterable[Any],
    api_data: Dict[str, Any],
    today_date: Optional[str] = None,
    *,
    return_seen_ids: bool = False,
) -> Any:
    """Identify newly added establishments and seen FHRSIDs from an FSA API payload."""
    today_str = today_date or datetime.datetime.now().strftime("%Y-%m-%d")
    raw_ests = (
        api_data.get("FHRSEstablishment", {})
        .get("EstablishmentCollection", {})
        .get("EstablishmentDetail", [])
    )
    messages: List[str] = []
    if raw_ests is None:
        api_ests: List[Dict[str, Any]] = []
        messages.append(
            "No 'EstablishmentDetail' found in API response or it was None. "
            "No new establishments from API to process."
        )
    elif not raw_ests:
        api_ests = []
        messages.append("API response contained no establishments in 'EstablishmentDetail'.")
    else:
        api_ests = raw_ests

    existing_ids = set()
    for est in master_data:
        fid = (est.get("FHRSID") or est.get("fhrsid")) if isinstance(est, dict) else est
        if fid is not None:
            existing_ids.add(normalize_fhrsid(fid))

    new_records = []
    processed_ids = set()
    seen_ids = set()
    for est in api_ests:
        if isinstance(est, dict) and est.get("FHRSID") is not None:
            cid = normalize_fhrsid(est["FHRSID"])
            est["FHRSID"] = cid
            seen_ids.add(cid)
            if cid not in existing_ids and cid not in processed_ids:
                est["first_seen"] = today_date or today_str
                est["latitude"], est["longitude"] = extract_fsa_coordinates(est)
                new_records.append({k: est.get(k) for k in ORIGINAL_COLUMNS_TO_KEEP})
                processed_ids.add(cid)

    count = len(new_records)
    if count > 0:
        summary_msg = f"Processed API response. Identified {count} unique new restaurant records to be added."
    elif messages:
        summary_msg = " ".join(messages)
    else:
        summary_msg = (
            "Processed API response. No new restaurant records identified "
            "(or all were duplicates within the batch or already in BigQuery)."
        )
    if return_seen_ids:
        return new_records, seen_ids, summary_msg
    res = _ProcessMasterResult((new_records, summary_msg))
    res.seen_ids = seen_ids
    return res


def parse_bq_path(bq_path: str) -> Tuple[str, str, str]:
    """Parse ``project.dataset.table`` format."""
    parts = bq_path.split(".")
    if len(parts) != 3:
        raise ValueError(f"Invalid BigQuery Path: '{bq_path}'. Expected format: 'project.dataset.table'")
    return parts[0], parts[1], parts[2]
