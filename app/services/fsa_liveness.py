"""FSA establishment liveness probing, delisting, and supersession reconciliation."""
from __future__ import annotations

import datetime
import logging
import math
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests
from google.cloud import bigquery

from app.core.bq_client import make_bq_client, wait_for_job
from app.core.pillar_schema import PILLAR_FIELDS
from app.services.fsa_ingest import extract_fsa_coordinates
from app.services.gemini_enrichment import GEMINI_BQ_TIMEOUT_SECONDS, TEMP_TABLE_OPTIONS

logger = logging.getLogger(__name__)

DEFAULT_BQ_PATH = "filipegracio-ai-learning.filipegracio_fsa_restaurants.fsa_master"
STAGING_TABLE_NAME = "fsa_liveness_check"
FSA_ESTABLISHMENT_URL = "https://api.ratings.food.gov.uk/Establishments/{fhrsid}"
FSA_HEADERS = {
    "x-api-version": "2",
    "Accept": "application/json",
    "User-Agent": "restaurants-fsa-liveness-reconciler/1.0",
}
MAX_SUPERSESSION_DISTANCE_M = 100.0
_SCOPE_CHUNK_SIZE = 500

CARRY_OVER_NULL_ONLY_COLUMNS: tuple[str, ...] = (
    "user_rating_10pt_backup",
    "user_rating_7pt_backup",
    "gemini_insights_structured",
    "gemini_profiled_at",
    "price_level",
    "maps_rating",
    "maps_reviews",
    "maps_url",
    "business_status",
    "website_url",
    "maps_types",
    "maps_found",
    "maps_lookup_at",
    "latitude",
    "longitude",
    *(f.column for f in PILLAR_FIELDS),
)

_STAGING_SCHEMA = [
    bigquery.SchemaField("fhrsid", "STRING"),
    bigquery.SchemaField("status_code", "INT64"),
    bigquery.SchemaField("fsa_status", "STRING"),
    bigquery.SchemaField("businessname", "STRING"),
    bigquery.SchemaField("addressline1", "STRING"),
    bigquery.SchemaField("addressline2", "STRING"),
    bigquery.SchemaField("addressline3", "STRING"),
    bigquery.SchemaField("postcode", "STRING"),
    bigquery.SchemaField("ratingvalue", "STRING"),
    bigquery.SchemaField("newratingpending", "BOOL"),
    bigquery.SchemaField("latitude", "FLOAT64"),
    bigquery.SchemaField("longitude", "FLOAT64"),
    bigquery.SchemaField("checked_at", "DATE"),
]


def _sql_literal(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, float)):
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return "NULL"
        return str(val)
    escaped = str(val).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def haversine_meters(
    lat1: float | None,
    lon1: float | None,
    lat2: float | None,
    lon2: float | None,
) -> float | None:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    if lat1 is None or lon1 is None or lat2 is None or lon2 is None:
        return None
    try:
        phi1, lam1 = math.radians(float(lat1)), math.radians(float(lon1))
        phi2, lam2 = math.radians(float(lat2)), math.radians(float(lon2))
    except (TypeError, ValueError):
        return None
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * 6371000.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _parse_active_probe_payload(fid: str, data: Any) -> dict[str, Any]:
    is_dict = isinstance(data, dict)
    lat_val, lon_val = extract_fsa_coordinates(data) if is_dict else (None, None)
    nrp_raw = data.get("NewRatingPending") if is_dict else None
    if isinstance(nrp_raw, str):
        nrp_val: bool | None = nrp_raw.strip().lower() == "true"
    elif isinstance(nrp_raw, bool):
        nrp_val = nrp_raw
    else:
        nrp_val = None
    return {
        "fhrsid": fid,
        "status_code": 200,
        "fsa_status": "active",
        "businessname": _clean_str(data.get("BusinessName")) if is_dict else None,
        "addressline1": _clean_str(data.get("AddressLine1")) if is_dict else None,
        "addressline2": _clean_str(data.get("AddressLine2")) if is_dict else None,
        "addressline3": _clean_str(data.get("AddressLine3")) if is_dict else None,
        "postcode": _clean_str(data.get("PostCode")) if is_dict else None,
        "ratingvalue": _clean_str(data.get("RatingValue")) if is_dict else None,
        "newratingpending": nrp_val,
        "latitude": lat_val,
        "longitude": lon_val,
        "error": None,
    }


def _probe_result_stub(
    fid: str,
    status_code: int | None,
    fsa_status: str | None,
    error: str | None,
) -> dict[str, Any]:
    return {
        "fhrsid": fid,
        "status_code": status_code,
        "fsa_status": fsa_status,
        "businessname": None,
        "addressline1": None,
        "addressline2": None,
        "addressline3": None,
        "postcode": None,
        "ratingvalue": None,
        "newratingpending": None,
        "latitude": None,
        "longitude": None,
        "error": error,
    }


def probe_establishment(
    fhrsid: str,
    session: requests.Session | None = None,
    retries: int = 3,
    backoff: float = 0.5,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Probe a single FHRSID on the FSA API (``/Establishments/{id}``)."""
    fid = str(fhrsid).strip()
    url = FSA_ESTABLISHMENT_URL.format(fhrsid=fid)
    http = session or requests
    last_error: str | None = None
    last_status: int | None = None

    for attempt in range(max(1, retries)):
        try:
            resp = http.get(url, headers=FSA_HEADERS, timeout=timeout)
            last_status = resp.status_code
            if resp.status_code == 200:
                data = resp.json() if resp.content else {}
                return _parse_active_probe_payload(fid, data)
            if resp.status_code == 404:
                return _probe_result_stub(fid, 404, "delisted", None)
            last_error = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < retries - 1 and backoff > 0:
            time.sleep(backoff * (2**attempt))

    return _probe_result_stub(fid, last_status, None, last_error or "Unknown probe error")


def probe_establishments(
    fhrsids: Sequence[str],
    session: requests.Session | None = None,
    retries: int = 4,
    backoff: float = 1.0,
    timeout: float = 10.0,
    max_workers: int = 1,
    sleep_seconds: float = 0.2,
) -> dict[str, dict[str, Any]]:
    """Probe a collection of FHRSIDs against the FSA API."""
    unique_ids = [str(fid).strip() for fid in dict.fromkeys(fhrsids) if str(fid).strip()]
    results: dict[str, dict[str, Any]] = {}
    if not unique_ids:
        return results

    if session is not None or max_workers <= 1:
        own_session = session is None
        sess = session or requests.Session()
        try:
            for idx, fid in enumerate(unique_ids):
                results[fid] = probe_establishment(
                    fid, session=sess, retries=retries, backoff=backoff, timeout=timeout
                )
                if sleep_seconds > 0 and idx < len(unique_ids) - 1:
                    time.sleep(sleep_seconds)
        finally:
            if own_session:
                sess.close()
        return results

    tls = threading.local()

    def _worker_probe(fid: str) -> dict[str, Any]:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            tls.session = sess
        return probe_establishment(
            fid, session=sess, retries=retries, backoff=backoff, timeout=timeout
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_id = {pool.submit(_worker_probe, fid): fid for fid in unique_ids}
        for fut in as_completed(future_to_id):
            fid = future_to_id[fut]
            results[fid] = fut.result()
    return results


def _norm_name(val: Any) -> str:
    return str(val or "").strip().lower()


def _norm_postcode(val: Any) -> str:
    return str(val or "").strip().upper()


def _can_supersede(delisted_row: dict[str, Any], active_row: dict[str, Any]) -> tuple[bool, float]:
    if delisted_row.get("fsa_status") != "delisted" or active_row.get("fsa_status") != "active":
        return False, float("inf")
    if str(delisted_row.get("fhrsid")) == str(active_row.get("fhrsid")):
        return False, float("inf")

    d_name = _norm_name(delisted_row.get("businessname"))
    a_name = _norm_name(active_row.get("businessname"))
    if not d_name or d_name != a_name:
        return False, float("inf")

    d_pc = _norm_postcode(delisted_row.get("postcode"))
    a_pc = _norm_postcode(active_row.get("postcode"))
    dist = haversine_meters(
        delisted_row.get("latitude"),
        delisted_row.get("longitude"),
        active_row.get("latitude"),
        active_row.get("longitude"),
    )

    if d_pc and a_pc:
        if d_pc != a_pc:
            return False, float("inf")
        if dist is not None and dist > MAX_SUPERSESSION_DISTANCE_M:
            return False, float("inf")
        return True, dist if dist is not None else 0.0

    if not d_pc and not a_pc and dist is not None and dist <= MAX_SUPERSESSION_DISTANCE_M:
        return True, dist

    return False, float("inf")


def _row_sort_key(row: dict[str, Any]) -> tuple[str, int, str]:
    first_seen = str(row.get("first_seen") or "")
    fid_str = str(row.get("fhrsid") or "")
    try:
        fid_int = int(fid_str)
    except ValueError:
        fid_int = -1
    return (first_seen, fid_int, fid_str)


def _apply_probe_statuses(
    working: dict[str, dict[str, Any]],
    probe_results: dict[str, dict[str, Any]],
    today_str: str,
) -> None:
    refresh_cols = (
        "businessname",
        "addressline1",
        "addressline2",
        "addressline3",
        "postcode",
        "ratingvalue",
        "newratingpending",
    )
    for fid, r in working.items():
        probe = probe_results.get(fid)
        if not probe or probe.get("fsa_status") is None:
            continue
        if probe["fsa_status"] == "delisted":
            r["fsa_status"] = "delisted"
            if not r.get("delisted_at"):
                r["delisted_at"] = today_str
        elif probe["fsa_status"] == "active":
            r["fsa_status"] = "active"
            r["delisted_at"] = None
            r["last_seen"] = today_str
            for col in refresh_cols:
                if probe.get(col) is not None:
                    r[col] = probe[col]


def _resolve_supersession_links(working: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    active_rows = [r for r in working.values() if r.get("fsa_status") == "active"]
    delisted_rows = [r for r in working.values() if r.get("fsa_status") == "delisted"]
    superseded_by_target: dict[str, list[dict[str, Any]]] = {}

    for d_row in delisted_rows:
        candidates: list[tuple[float, tuple[str, int, str], dict[str, Any]]] = []
        for a_row in active_rows:
            ok, dist = _can_supersede(d_row, a_row)
            if ok:
                candidates.append((dist, _row_sort_key(a_row), a_row))
        if not candidates:
            continue
        candidates.sort(key=lambda item: (item[0], -item[1][1], item[1][0]))
        best_dist = candidates[0][0]
        best_matches = [c for c in candidates if abs(c[0] - best_dist) < 1e-6]
        best_matches.sort(key=lambda item: item[1], reverse=True)
        target_id = str(best_matches[0][2]["fhrsid"])
        d_row["superseded_by"] = target_id
        superseded_by_target.setdefault(target_id, []).append(d_row)
    return superseded_by_target


def _is_field_empty(col: str, val: Any) -> bool:
    return val is None or (col == "gemini_insights_structured" and str(val).strip() == "")


def _carry_over_single_target(a_row: dict[str, Any], d_list: list[dict[str, Any]]) -> None:
    d_sorted = sorted(d_list, key=_row_sort_key, reverse=True)
    rated_d = [d for d in d_sorted if d.get("user_rating") is not None]
    if rated_d:
        best_d = rated_d[0]
        should_copy = a_row.get("user_rating") is None or (
            str(best_d.get("first_seen") or "") > str(a_row.get("first_seen") or "")
        )
        if should_copy:
            was_unrated = a_row.get("user_rating") is None
            a_row["user_rating"] = best_d["user_rating"]
            if best_d.get("rating_source") is not None:
                a_row["rating_source"] = best_d["rating_source"]
            if was_unrated and best_d.get("in_scope") is True:
                a_row["in_scope"] = True

    if a_row.get("in_scope") is None:
        for d in d_sorted:
            if d.get("in_scope") is not None:
                a_row["in_scope"] = d["in_scope"]
                break

    for col in CARRY_OVER_NULL_ONLY_COLUMNS:
        if not _is_field_empty(col, a_row.get(col)):
            continue
        for d in d_sorted:
            d_val = d.get(col)
            if not _is_field_empty(col, d_val):
                a_row[col] = d_val
                break


def reconcile_in_memory(
    rows: Iterable[dict[str, Any]],
    probe_results: dict[str, dict[str, Any]],
    today: str | None = None,
) -> list[dict[str, Any]]:
    """Apply probe liveness updates, supersession links, and carry-over in memory."""
    today_str = today or datetime.date.today().isoformat()
    working: dict[str, dict[str, Any]] = {}
    for raw in rows:
        r = dict(raw)
        fid = str(r["fhrsid"])
        r["fhrsid"] = fid
        r.setdefault("fsa_status", "active")
        r.setdefault("last_seen", r.get("first_seen"))
        r.setdefault("delisted_at", None)
        r.setdefault("superseded_by", None)
        working[fid] = r

    _apply_probe_statuses(working, probe_results, today_str)
    superseded_by_target = _resolve_supersession_links(working)
    for target_id, d_list in superseded_by_target.items():
        _carry_over_single_target(working[target_id], d_list)

    for fid, r in working.items():
        if r.get("fsa_status") == "active":
            probe = probe_results.get(fid) or {}
            if r.get("latitude") is None and probe.get("latitude") is not None:
                r["latitude"] = probe["latitude"]
            if r.get("longitude") is None and probe.get("longitude") is not None:
                r["longitude"] = probe["longitude"]

    return list(working.values())


def build_candidates_query(
    bq_path: str,
    only_duplicates: bool = False,
    only_non_standard_ratings: bool = False,
    fhrsids: Sequence[str] | None = None,
) -> str:
    """Build SQL to select rows to probe for liveness."""
    if fhrsids:
        quoted = ", ".join(_sql_literal(str(f).strip()) for f in fhrsids if str(f).strip())
        where_clause = f"WHERE fhrsid IN ({quoted})"
    elif only_duplicates:
        where_clause = f"""
        WHERE CONCAT(IFNULL(businessname, ''), '|', IFNULL(postcode, '')) IN (
          SELECT CONCAT(IFNULL(businessname, ''), '|', IFNULL(postcode, ''))
          FROM `{bq_path}`
          GROUP BY 1
          HAVING COUNT(*) > 1
        )
        """  # noqa: S608
    elif only_non_standard_ratings:
        where_clause = """
        WHERE fsa_status IS DISTINCT FROM 'delisted'
          AND (ratingvalue IS NULL OR ratingvalue NOT IN ('1', '2', '3', '4', '5'))
        """
    else:
        where_clause = ""

    return f"""
    SELECT *
    FROM `{bq_path}`
    {where_clause}
    ORDER BY businessname, postcode, first_seen, fhrsid
    """  # noqa: S608


def _probe_structs_sql(valid: Sequence[dict[str, Any]], today_str: str) -> str:
    structs: list[str] = []
    for p in valid:
        structs.append(
            "STRUCT("
            f"{_sql_literal(str(p['fhrsid']))} AS fhrsid, "
            f"CAST({_sql_literal(p.get('status_code'))} AS INT64) AS status_code, "
            f"{_sql_literal(p.get('fsa_status'))} AS fsa_status, "
            f"CAST({_sql_literal(p.get('businessname'))} AS STRING) AS businessname, "
            f"CAST({_sql_literal(p.get('addressline1'))} AS STRING) AS addressline1, "
            f"CAST({_sql_literal(p.get('addressline2'))} AS STRING) AS addressline2, "
            f"CAST({_sql_literal(p.get('addressline3'))} AS STRING) AS addressline3, "
            f"CAST({_sql_literal(p.get('postcode'))} AS STRING) AS postcode, "
            f"CAST({_sql_literal(p.get('ratingvalue'))} AS STRING) AS ratingvalue, "
            f"CAST({_sql_literal(p.get('newratingpending'))} AS BOOL) AS newratingpending, "
            f"CAST({_sql_literal(p.get('latitude'))} AS FLOAT64) AS latitude, "
            f"CAST({_sql_literal(p.get('longitude'))} AS FLOAT64) AS longitude, "
            f"DATE('{today_str}') AS checked_at"
            ")"
        )
    return ",\n      ".join(structs)


def build_staging_table_sql(
    staging_path: str,
    probe_results: Sequence[dict[str, Any]],
    today_str: str,
) -> str:
    """Build SQL to materialize a 1-day-expiring ``fsa_liveness_check`` staging table."""
    valid = [p for p in probe_results if p.get("fsa_status") in ("active", "delisted")]
    if not valid:
        return f"""
        CREATE OR REPLACE TABLE `{staging_path}`
        {TEMP_TABLE_OPTIONS} AS
        SELECT
          CAST(NULL AS STRING) AS fhrsid,
          CAST(NULL AS INT64) AS status_code,
          CAST(NULL AS STRING) AS fsa_status,
          CAST(NULL AS STRING) AS businessname,
          CAST(NULL AS STRING) AS addressline1,
          CAST(NULL AS STRING) AS addressline2,
          CAST(NULL AS STRING) AS addressline3,
          CAST(NULL AS STRING) AS postcode,
          CAST(NULL AS STRING) AS ratingvalue,
          CAST(NULL AS BOOL) AS newratingpending,
          CAST(NULL AS FLOAT64) AS latitude,
          CAST(NULL AS FLOAT64) AS longitude,
          DATE('{today_str}') AS checked_at
        FROM (SELECT 1) WHERE FALSE
        """  # noqa: S608

    unnest_body = _probe_structs_sql(valid, today_str)
    return f"""
    CREATE OR REPLACE TABLE `{staging_path}`
    {TEMP_TABLE_OPTIONS} AS
    SELECT * FROM UNNEST([
      {unnest_body}
    ])
    """  # noqa: S608


def build_staging_insert_sql(
    staging_path: str,
    probe_results: Sequence[dict[str, Any]],
    today_str: str,
) -> str:
    """Build ``INSERT INTO`` SQL for subsequent staging chunks."""
    valid = [p for p in probe_results if p.get("fsa_status") in ("active", "delisted")]
    unnest_body = _probe_structs_sql(valid, today_str)
    return f"""
    INSERT INTO `{staging_path}`
    SELECT * FROM UNNEST([
      {unnest_body}
    ])
    """  # noqa: S608


def build_liveness_merge_sql(bq_path: str, staging_path: str, today_str: str) -> str:
    """Build ``MERGE`` SQL applying ``fsa_liveness_check`` results to ``fsa_master``."""
    return f"""
    MERGE `{bq_path}` AS T
    USING `{staging_path}` AS S
    ON T.fhrsid = S.fhrsid
    WHEN MATCHED AND S.fsa_status = 'delisted' THEN
      UPDATE SET
        fsa_status = 'delisted',
        delisted_at = COALESCE(T.delisted_at, DATE('{today_str}'))
    WHEN MATCHED AND S.fsa_status = 'active' THEN
      UPDATE SET
        fsa_status = 'active',
        delisted_at = NULL,
        last_seen = DATE('{today_str}'),
        businessname = COALESCE(S.businessname, T.businessname),
        addressline1 = COALESCE(S.addressline1, T.addressline1),
        addressline2 = COALESCE(S.addressline2, T.addressline2),
        addressline3 = COALESCE(S.addressline3, T.addressline3),
        postcode = COALESCE(S.postcode, T.postcode),
        ratingvalue = COALESCE(S.ratingvalue, T.ratingvalue),
        newratingpending = COALESCE(S.newratingpending, T.newratingpending)
    """  # noqa: S608


def build_link_superseded_sql(bq_path: str, new_ids: Sequence[str] | None = None) -> str:
    """Build SQL that sets ``superseded_by`` on ``delisted`` rows matching an ``active`` row."""
    scope_clause = ""
    if new_ids:
        quoted = ", ".join(_sql_literal(str(fid).strip()) for fid in new_ids if str(fid).strip())
        if quoted:
            scope_clause = f"AND (A.fhrsid IN ({quoted}) OR D.fhrsid IN ({quoted}))"

    return f"""
    MERGE `{bq_path}` AS T
    USING (
      SELECT
        delisted_fhrsid,
        active_fhrsid
      FROM (
        SELECT
          D.fhrsid AS delisted_fhrsid,
          A.fhrsid AS active_fhrsid,
          ROW_NUMBER() OVER (
            PARTITION BY D.fhrsid
            ORDER BY
              COALESCE(
                ST_DISTANCE(
                  ST_GEOGPOINT(D.longitude, D.latitude),
                  ST_GEOGPOINT(A.longitude, A.latitude)
                ),
                0.0
              ) ASC,
              A.first_seen DESC,
              SAFE_CAST(A.fhrsid AS INT64) DESC,
              A.fhrsid DESC
          ) AS rn
        FROM `{bq_path}` AS D
        JOIN `{bq_path}` AS A
          ON D.fhrsid != A.fhrsid
         AND D.fsa_status = 'delisted'
         AND A.fsa_status = 'active'
         AND D.businessname IS NOT NULL
         AND A.businessname IS NOT NULL
         AND LOWER(TRIM(D.businessname)) = LOWER(TRIM(A.businessname))
         AND (
           (
             D.postcode IS NOT NULL AND A.postcode IS NOT NULL
             AND TRIM(D.postcode) != '' AND TRIM(A.postcode) != ''
             AND UPPER(TRIM(D.postcode)) = UPPER(TRIM(A.postcode))
           )
           OR (
             D.postcode IS NULL AND A.postcode IS NULL
             AND D.latitude IS NOT NULL AND D.longitude IS NOT NULL
             AND A.latitude IS NOT NULL AND A.longitude IS NOT NULL
           )
         )
         AND (
           D.latitude IS NULL OR D.longitude IS NULL
           OR A.latitude IS NULL OR A.longitude IS NULL
           OR ST_DISTANCE(
                ST_GEOGPOINT(D.longitude, D.latitude),
                ST_GEOGPOINT(A.longitude, A.latitude)
              ) <= {MAX_SUPERSESSION_DISTANCE_M}
         )
         {scope_clause}
      )
      WHERE rn = 1
    ) AS S
    ON T.fhrsid = S.delisted_fhrsid
    WHEN MATCHED AND T.superseded_by IS DISTINCT FROM S.active_fhrsid THEN
      UPDATE SET T.superseded_by = S.active_fhrsid
    """  # noqa: S608


def build_carry_over_sql(bq_path: str, new_ids: Sequence[str] | None = None) -> str:
    """Build SQL that carries user ratings and metadata from superseded rows to active rows."""
    scope_clause = ""
    if new_ids:
        quoted = ", ".join(_sql_literal(str(fid).strip()) for fid in new_ids if str(fid).strip())
        if quoted:
            scope_clause = f"AND (D.superseded_by IN ({quoted}) OR D.fhrsid IN ({quoted}))"

    agg_exprs: list[str] = []
    set_exprs: list[str] = [
        """user_rating = CASE
          WHEN T.user_rating IS NULL AND S.d_user_rating IS NOT NULL THEN S.d_user_rating
          WHEN T.user_rating IS NOT NULL AND S.d_user_rating IS NOT NULL
               AND S.d_rated_first_seen IS NOT NULL
               AND (T.first_seen IS NULL OR S.d_rated_first_seen > T.first_seen)
          THEN S.d_user_rating
          ELSE T.user_rating
        END""",
        """rating_source = CASE
          WHEN T.user_rating IS NULL AND S.d_user_rating IS NOT NULL
          THEN COALESCE(S.d_rating_source, T.rating_source)
          WHEN T.user_rating IS NOT NULL AND S.d_user_rating IS NOT NULL
               AND S.d_rated_first_seen IS NOT NULL
               AND (T.first_seen IS NULL OR S.d_rated_first_seen > T.first_seen)
          THEN COALESCE(S.d_rating_source, T.rating_source)
          ELSE COALESCE(T.rating_source, S.d_rating_source)
        END""",
        """in_scope = CASE
          WHEN T.user_rating IS NULL AND S.d_user_rating IS NOT NULL AND S.d_rated_in_scope IS TRUE
          THEN TRUE
          ELSE COALESCE(T.in_scope, S.d_in_scope)
        END""",
    ]

    for col in CARRY_OVER_NULL_ONLY_COLUMNS:
        if col == "gemini_insights_structured":
            agg_exprs.append(
                f"ARRAY_AGG(IF(TRIM(D.{col}) != '', D.{col}, NULL) IGNORE NULLS "
                f"ORDER BY D.first_seen DESC, SAFE_CAST(D.fhrsid AS INT64) DESC, D.fhrsid DESC LIMIT 1)[SAFE_OFFSET(0)] AS d_{col}"
            )
            set_exprs.append(
                f"{col} = IF(T.{col} IS NOT NULL AND TRIM(T.{col}) != '', T.{col}, S.d_{col})"
            )
        else:
            agg_exprs.append(
                f"ARRAY_AGG(D.{col} IGNORE NULLS "
                f"ORDER BY D.first_seen DESC, SAFE_CAST(D.fhrsid AS INT64) DESC, D.fhrsid DESC LIMIT 1)[SAFE_OFFSET(0)] AS d_{col}"
            )
            set_exprs.append(f"{col} = COALESCE(T.{col}, S.d_{col})")

    agg_sql = ",\n        ".join(agg_exprs)
    set_sql = ",\n        ".join(set_exprs)

    return f"""
    MERGE `{bq_path}` AS T
    USING (
      SELECT
        D.superseded_by AS active_fhrsid,
        ARRAY_AGG(
          D.user_rating IGNORE NULLS
          ORDER BY D.first_seen DESC, SAFE_CAST(D.fhrsid AS INT64) DESC, D.fhrsid DESC
          LIMIT 1
        )[SAFE_OFFSET(0)] AS d_user_rating,
        ARRAY_AGG(
          IF(D.user_rating IS NOT NULL, D.rating_source, NULL) IGNORE NULLS
          ORDER BY D.first_seen DESC, SAFE_CAST(D.fhrsid AS INT64) DESC, D.fhrsid DESC
          LIMIT 1
        )[SAFE_OFFSET(0)] AS d_rating_source,
        ARRAY_AGG(
          IF(D.user_rating IS NOT NULL, D.first_seen, NULL) IGNORE NULLS
          ORDER BY D.first_seen DESC, SAFE_CAST(D.fhrsid AS INT64) DESC, D.fhrsid DESC
          LIMIT 1
        )[SAFE_OFFSET(0)] AS d_rated_first_seen,
        ARRAY_AGG(
          IF(D.user_rating IS NOT NULL, D.in_scope, NULL) IGNORE NULLS
          ORDER BY D.first_seen DESC, SAFE_CAST(D.fhrsid AS INT64) DESC, D.fhrsid DESC
          LIMIT 1
        )[SAFE_OFFSET(0)] AS d_rated_in_scope,
        ARRAY_AGG(
          D.in_scope IGNORE NULLS
          ORDER BY D.first_seen DESC, SAFE_CAST(D.fhrsid AS INT64) DESC, D.fhrsid DESC
          LIMIT 1
        )[SAFE_OFFSET(0)] AS d_in_scope,
        {agg_sql}
      FROM `{bq_path}` AS D
      WHERE D.fsa_status = 'delisted'
        AND D.superseded_by IS NOT NULL
        {scope_clause}
      GROUP BY D.superseded_by
    ) AS S
    ON T.fhrsid = S.active_fhrsid AND T.fsa_status = 'active'
    WHEN MATCHED THEN
      UPDATE SET
        {set_sql}
    """  # noqa: S608


def print_reconciliation_report(
    before_rows: Sequence[dict[str, Any]],
    after_rows: Sequence[dict[str, Any]],
    mode_label: str,
) -> None:
    """Print before/after status counts and duplicate groups."""
    before_active = sum(1 for r in before_rows if (r.get("fsa_status") or "active") == "active")
    before_delisted = sum(1 for r in before_rows if r.get("fsa_status") == "delisted")
    before_superseded = sum(1 for r in before_rows if r.get("superseded_by"))
    after_active = sum(1 for r in after_rows if (r.get("fsa_status") or "active") == "active")
    after_delisted = sum(1 for r in after_rows if r.get("fsa_status") == "delisted")
    after_superseded = sum(1 for r in after_rows if r.get("superseded_by"))

    print(f"\n=== FSA Liveness Reconciliation Report ({mode_label}) ===")
    print(
        f"Before (scoped rows={len(before_rows)}): "
        f"active={before_active}, delisted={before_delisted}, superseded={before_superseded}"
    )
    print(
        f"After  (scoped rows={len(after_rows)}): "
        f"active={after_active}, delisted={after_delisted}, superseded={after_superseded}"
    )

    orig_key_by_id: dict[str, tuple[str, str]] = {
        str(r.get("fhrsid")): (str(r.get("businessname") or ""), str(r.get("postcode") or ""))
        for r in before_rows
        if r.get("fhrsid") is not None
    }
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in after_rows:
        fid = str(r.get("fhrsid"))
        key = orig_key_by_id.get(fid, (str(r.get("businessname") or ""), str(r.get("postcode") or "")))
        groups.setdefault(key, []).append(r)

    rated_groups = [
        (k, g)
        for k, g in sorted(groups.items())
        if len(g) > 1 and any(row.get("user_rating") is not None for row in g)
    ]
    print(f"\n--- Rated Duplicate Groups ({len(rated_groups)}) ---")
    for (name, postcode), g in rated_groups:
        row_parts = [
            f"{r['fhrsid']}[{r.get('fsa_status')} -> {r.get('superseded_by') or '-'} | "
            f"rating={r.get('user_rating')} ({r.get('rating_source')}) | in_scope={r.get('in_scope')}]"
            for r in sorted(g, key=_row_sort_key)
        ]
        print(f"  * {name} ({postcode}): " + "; ".join(row_parts))

    both_live_groups = [
        (k, g)
        for k, g in sorted(groups.items())
        if len(g) > 1 and all(row.get("fsa_status") == "active" for row in g)
    ]
    print(f"\n--- Kept-Live Duplicate Pairs ({len(both_live_groups)}) ---")
    for (name, postcode), g in both_live_groups:
        row_parts = [
            f"{r['fhrsid']}[name={r.get('businessname')}, status={r.get('fsa_status')}, "
            f"superseded_by={r.get('superseded_by')}, addr={r.get('addressline1')}]"
            for r in sorted(g, key=_row_sort_key)
        ]
        print(f"  * {name} ({postcode}): " + "; ".join(row_parts))


def _load_staging_via_temp_json(
    client: bigquery.Client,
    staging_path: str,
    probes: Sequence[dict[str, Any]],
    today_str: str,
) -> None:
    payload = [
        {
            "fhrsid": str(p["fhrsid"]),
            "status_code": p.get("status_code"),
            "fsa_status": p.get("fsa_status"),
            "businessname": p.get("businessname"),
            "addressline1": p.get("addressline1"),
            "addressline2": p.get("addressline2"),
            "addressline3": p.get("addressline3"),
            "postcode": p.get("postcode"),
            "ratingvalue": p.get("ratingvalue"),
            "newratingpending": p.get("newratingpending"),
            "latitude": p.get("latitude"),
            "longitude": p.get("longitude"),
            "checked_at": today_str,
        }
        for p in probes
    ]
    tbl = bigquery.Table(staging_path, schema=_STAGING_SCHEMA)
    tbl.expires = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1)
    client.create_table(tbl, exists_ok=True)
    load_cfg = bigquery.LoadJobConfig(
        schema=_STAGING_SCHEMA,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    wait_for_job(
        client.load_table_from_json(payload, staging_path, job_config=load_cfg),
        timeout=GEMINI_BQ_TIMEOUT_SECONDS,
    )


def _run_scoped_supersession(
    client: bigquery.Client, bq_path: str, scoped_ids: Sequence[str] | None
) -> None:
    if not scoped_ids:
        wait_for_job(client.query(build_link_superseded_sql(bq_path)), timeout=GEMINI_BQ_TIMEOUT_SECONDS)
        wait_for_job(client.query(build_carry_over_sql(bq_path)), timeout=GEMINI_BQ_TIMEOUT_SECONDS)
        return

    for offset in range(0, len(scoped_ids), _SCOPE_CHUNK_SIZE):
        chunk = scoped_ids[offset : offset + _SCOPE_CHUNK_SIZE]
        wait_for_job(
            client.query(build_link_superseded_sql(bq_path, new_ids=chunk)),
            timeout=GEMINI_BQ_TIMEOUT_SECONDS,
        )
        wait_for_job(
            client.query(build_carry_over_sql(bq_path, new_ids=chunk)),
            timeout=GEMINI_BQ_TIMEOUT_SECONDS,
        )


def reconcile_fsa_liveness(
    bq_path: str = DEFAULT_BQ_PATH,
    execute: bool = False,
    only_duplicates: bool = False,
    only_non_standard_ratings: bool = False,
    fhrsids: Sequence[str] | None = None,
    max_workers: int = 1,
    sleep_seconds: float = 0.2,
    *,
    client: bigquery.Client | None = None,
) -> dict[str, Any]:
    """Run liveness probing and (when ``execute=True``) BigQuery MERGE + supersession."""
    parts = bq_path.split(".")
    if len(parts) != 3:
        raise ValueError(f"Expected project.dataset.table, got: {bq_path}")
    project_id, dataset_id, _ = parts
    staging_path = f"{project_id}.{dataset_id}.{STAGING_TABLE_NAME}"
    today_str = datetime.date.today().isoformat()

    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    cand_sql = build_candidates_query(
        bq_path=bq_path,
        only_duplicates=only_duplicates,
        only_non_standard_ratings=only_non_standard_ratings,
        fhrsids=fhrsids,
    )
    before_rows = [dict(r) for r in wait_for_job(bq_client.query(cand_sql), timeout=GEMINI_BQ_TIMEOUT_SECONDS)]
    target_ids = [str(r["fhrsid"]) for r in before_rows if r.get("fhrsid") is not None]
    logger.info("Probing %d FHRSID(s) on the FSA API (max_workers=%d)...", len(target_ids), max_workers)

    probe_map = probe_establishments(target_ids, max_workers=max_workers, sleep_seconds=sleep_seconds)
    n_200 = sum(1 for p in probe_map.values() if p.get("status_code") == 200)
    n_404 = sum(1 for p in probe_map.values() if p.get("status_code") == 404)
    n_err = sum(1 for p in probe_map.values() if p.get("fsa_status") is None)
    print(f"Probe results: 200 (active)={n_200}, 404 (delisted)={n_404}, errors/skipped={n_err}")

    if not execute:
        after_rows = reconcile_in_memory(before_rows, probe_map, today=today_str)
        print_reconciliation_report(before_rows, after_rows, mode_label="DRY-RUN")
        return {
            "mode": "dry_run",
            "probed": len(target_ids),
            "active_probes": n_200,
            "delisted_probes": n_404,
            "error_probes": n_err,
            "after_rows": after_rows,
        }

    all_probes = [p for p in probe_map.values() if p.get("fsa_status") in ("active", "delisted")]
    _load_staging_via_temp_json(bq_client, staging_path, all_probes, today_str)
    wait_for_job(
        bq_client.query(build_liveness_merge_sql(bq_path, staging_path, today_str)),
        timeout=GEMINI_BQ_TIMEOUT_SECONDS,
    )

    scoped = target_ids if (only_duplicates or only_non_standard_ratings or fhrsids) else None
    _run_scoped_supersession(bq_client, bq_path, scoped)

    coord_fill_sql = f"""
    MERGE `{bq_path}` AS T
    USING `{staging_path}` AS S
    ON T.fhrsid = S.fhrsid AND T.fsa_status = 'active' AND S.fsa_status = 'active'
    WHEN MATCHED AND (T.latitude IS NULL OR T.longitude IS NULL)
         AND S.latitude IS NOT NULL AND S.longitude IS NOT NULL THEN
      UPDATE SET
        latitude = COALESCE(T.latitude, S.latitude),
        longitude = COALESCE(T.longitude, S.longitude)
    """
    wait_for_job(bq_client.query(coord_fill_sql), timeout=GEMINI_BQ_TIMEOUT_SECONDS)

    after_sql = (
        f"SELECT * FROM `{bq_path}` WHERE fhrsid IN (SELECT fhrsid FROM `{staging_path}`) "  # noqa: S608
        "ORDER BY businessname, postcode, first_seen, fhrsid"
        if target_ids
        else cand_sql
    )
    after_rows = [dict(r) for r in wait_for_job(bq_client.query(after_sql), timeout=GEMINI_BQ_TIMEOUT_SECONDS)]
    print_reconciliation_report(before_rows, after_rows, mode_label="EXECUTED")

    totals_sql = f"""
    SELECT
      COUNT(*) AS total_rows,
      COUNTIF(fsa_status = 'active') AS active_rows,
      COUNTIF(fsa_status = 'delisted') AS delisted_rows,
      COUNTIF(superseded_by IS NOT NULL) AS superseded_rows
    FROM `{bq_path}`
    """  # noqa: S608
    totals = [dict(r) for r in wait_for_job(bq_client.query(totals_sql), timeout=60.0)]
    if totals:
        print(f"\nFull Table Totals (`{bq_path}`): {totals[0]}")

    return {
        "mode": "executed",
        "probed": len(target_ids),
        "active_probes": n_200,
        "delisted_probes": n_404,
        "error_probes": n_err,
        "after_rows": after_rows,
        "table_totals": totals[0] if totals else {},
    }


def touch_seen_fhrsids(
    project_id: str,
    dataset_id: str,
    table_id: str,
    ids: Iterable[str],
    today: str | None = None,
    rating_updates: dict[str, dict[str, Any]] | None = None,
    *,
    client: bigquery.Client | None = None,
) -> int:
    """Stamp ``last_seen = @today, fsa_status = 'active', delisted_at = NULL``."""
    clean_ids = sorted({str(fid).strip() for fid in ids if fid is not None and str(fid).strip()})
    if not clean_ids:
        return 0
    today_str = today or datetime.date.today().strftime("%Y-%m-%d")
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)

    if rating_updates:
        return _touch_seen_with_rating_updates(
            bq_client, project_id, dataset_id, table_ref, clean_ids, today_str, rating_updates
        )

    sql = f"""
    MERGE `{table_ref}` AS T
    USING (SELECT id AS fhrsid FROM UNNEST(@ids) AS id) AS S
    ON T.fhrsid = S.fhrsid
    WHEN MATCHED THEN
      UPDATE SET
        last_seen = @today,
        fsa_status = 'active',
        delisted_at = NULL
    """  # noqa: S608
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("ids", "STRING", clean_ids),
            bigquery.ScalarQueryParameter("today", "DATE", today_str),
        ]
    )
    job = bq_client.query(sql, job_config=job_config)
    wait_for_job(job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
    affected = getattr(job, "num_dml_affected_rows", None)
    return int(affected) if isinstance(affected, int) else len(clean_ids)


def _touch_seen_with_rating_updates(
    bq_client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    table_ref: str,
    clean_ids: list[str],
    today_str: str,
    rating_updates: dict[str, dict[str, Any]],
) -> int:
    payload: list[dict[str, Any]] = []
    for fid in clean_ids:
        upd = rating_updates.get(fid) or {}
        rv = upd.get("ratingvalue")
        nrp = upd.get("newratingpending")
        lat_val = upd.get("latitude")
        lon_val = upd.get("longitude")
        rv_clean = str(rv).strip() if rv is not None and str(rv).strip() else None
        if isinstance(nrp, bool):
            nrp_clean: bool | None = nrp
        elif isinstance(nrp, str) and nrp.strip().lower() in ("true", "false"):
            nrp_clean = nrp.strip().lower() == "true"
        else:
            nrp_clean = None
        lat_clean = (
            float(lat_val)
            if isinstance(lat_val, (int, float)) and not isinstance(lat_val, bool)
            else None
        )
        lon_clean = (
            float(lon_val)
            if isinstance(lon_val, (int, float)) and not isinstance(lon_val, bool)
            else None
        )
        payload.append({
            "fhrsid": fid,
            "ratingvalue": rv_clean,
            "newratingpending": nrp_clean,
            "latitude": lat_clean,
            "longitude": lon_clean,
        })

    touch_schema = [
        bigquery.SchemaField("fhrsid", "STRING"),
        bigquery.SchemaField("ratingvalue", "STRING"),
        bigquery.SchemaField("newratingpending", "BOOL"),
        bigquery.SchemaField("latitude", "FLOAT64"),
        bigquery.SchemaField("longitude", "FLOAT64"),
    ]
    temp_table_ref = f"{project_id}.{dataset_id}.temp_touch_seen_{uuid.uuid4().hex[:12]}"
    try:
        temp_table = bigquery.Table(temp_table_ref, schema=touch_schema)
        temp_table.expires = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1)
        bq_client.create_table(temp_table, exists_ok=True)
        load_cfg = bigquery.LoadJobConfig(
            schema=touch_schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        wait_for_job(
            bq_client.load_table_from_json(payload, temp_table_ref, job_config=load_cfg),
            timeout=GEMINI_BQ_TIMEOUT_SECONDS,
        )
        sql = f"""
        MERGE `{table_ref}` AS T
        USING `{temp_table_ref}` AS S
        ON T.fhrsid = S.fhrsid
        WHEN MATCHED THEN
          UPDATE SET
            last_seen = @today,
            fsa_status = 'active',
            delisted_at = NULL,
            ratingvalue = COALESCE(S.ratingvalue, T.ratingvalue),
            newratingpending = COALESCE(S.newratingpending, T.newratingpending),
            latitude = COALESCE(T.latitude, S.latitude),
            longitude = COALESCE(T.longitude, S.longitude)
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("today", "DATE", today_str)]
        )
        job = bq_client.query(sql, job_config=job_config)
        wait_for_job(job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
        affected = getattr(job, "num_dml_affected_rows", None)
        return int(affected) if isinstance(affected, int) else len(clean_ids)
    finally:
        try:
            bq_client.delete_table(temp_table_ref, not_found_ok=True)
        except Exception as cleanup_exc:
            logger.warning("Could not drop temp table %s: %s", temp_table_ref, cleanup_exc)


def candidates_for_liveness_check(
    project_id: str,
    dataset_id: str,
    table_id: str,
    area_bbox: tuple[float, float, float, float],
    today: str | None = None,
    *,
    client: bigquery.Client | None = None,
) -> list[str]:
    """Return active FHRSIDs inside ``area_bbox`` needing liveness verification."""
    min_lat, max_lat, min_lon, max_lon = (float(x) for x in area_bbox)
    today_str = today or datetime.date.today().strftime("%Y-%m-%d")
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    sql = f"""
    SELECT fhrsid
    FROM `{table_ref}`
    WHERE fsa_status IS DISTINCT FROM 'delisted'
      AND (
        last_seen IS NULL
        OR last_seen < @today
        OR ratingvalue IS NULL
        OR ratingvalue NOT IN ('1', '2', '3', '4', '5')
      )
      AND latitude IS NOT NULL
      AND longitude IS NOT NULL
      AND latitude BETWEEN @min_lat AND @max_lat
      AND longitude BETWEEN @min_lon AND @max_lon
    ORDER BY fhrsid
    """  # noqa: S608
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("today", "DATE", today_str),
            bigquery.ScalarQueryParameter("min_lat", "FLOAT64", min_lat),
            bigquery.ScalarQueryParameter("max_lat", "FLOAT64", max_lat),
            bigquery.ScalarQueryParameter("min_lon", "FLOAT64", min_lon),
            bigquery.ScalarQueryParameter("max_lon", "FLOAT64", max_lon),
        ]
    )
    rows = list(wait_for_job(bq_client.query(sql, job_config=job_config), timeout=60.0))
    return [str(r.fhrsid) for r in rows if getattr(r, "fhrsid", None) is not None]


def mark_fhrsids_delisted(
    project_id: str,
    dataset_id: str,
    table_id: str,
    ids: Iterable[str],
    today: str | None = None,
    *,
    client: bigquery.Client | None = None,
) -> int:
    """Mark 404'd FHRSIDs as ``fsa_status = 'delisted'``."""
    clean_ids = sorted({str(fid).strip() for fid in ids if fid is not None and str(fid).strip()})
    if not clean_ids:
        return 0
    today_str = today or datetime.date.today().strftime("%Y-%m-%d")
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    sql = f"""
    MERGE `{table_ref}` AS T
    USING (SELECT id AS fhrsid FROM UNNEST(@ids) AS id) AS S
    ON T.fhrsid = S.fhrsid
    WHEN MATCHED THEN
      UPDATE SET
        fsa_status = 'delisted',
        delisted_at = COALESCE(T.delisted_at, @today)
    """  # noqa: S608
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("ids", "STRING", clean_ids),
            bigquery.ScalarQueryParameter("today", "DATE", today_str),
        ]
    )
    job = bq_client.query(sql, job_config=job_config)
    wait_for_job(job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
    affected = getattr(job, "num_dml_affected_rows", None)
    return int(affected) if isinstance(affected, int) else len(clean_ids)


def link_superseded(
    project_id: str,
    dataset_id: str,
    table_id: str,
    new_ids: Sequence[str] | None = None,
    *,
    client: bigquery.Client | None = None,
) -> int:
    """Link ``delisted`` rows to matching ``active`` successors and carry over metadata."""
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)

    if not new_ids:
        link_job = bq_client.query(build_link_superseded_sql(table_ref, new_ids=None))
        wait_for_job(link_job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
        linked = getattr(link_job, "num_dml_affected_rows", 0) or 0
        carry_job = bq_client.query(build_carry_over_sql(table_ref))
        wait_for_job(carry_job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
        return int(linked) if isinstance(linked, int) else 0

    total_linked = 0
    for offset in range(0, len(new_ids), _SCOPE_CHUNK_SIZE):
        chunk = new_ids[offset : offset + _SCOPE_CHUNK_SIZE]
        link_job = bq_client.query(build_link_superseded_sql(table_ref, new_ids=chunk))
        wait_for_job(link_job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
        affected = getattr(link_job, "num_dml_affected_rows", 0) or 0
        total_linked += int(affected) if isinstance(affected, int) else 0
        carry_job = bq_client.query(build_carry_over_sql(table_ref, new_ids=chunk))
        wait_for_job(carry_job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
    return total_linked
