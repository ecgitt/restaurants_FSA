"""Google Places (New) lookup and BigQuery temp-table MERGE enrichment."""
from __future__ import annotations

import datetime
import logging
import os
import time
import uuid
from collections.abc import Callable
from typing import Any

import requests
from google.cloud import bigquery

from app.core.bq_client import make_bq_client, validate_bq_table_path, wait_for_job
from app.core.profile_freshness import (
    PreFlightEnrichmentError,
    max_allowed_enrichment_failures,
)

logger = logging.getLogger(__name__)

DEFAULT_BQ_PATH = "filipegracio-ai-learning.filipegracio_fsa_restaurants.fsa_master"

MAPS_HTTP_TIMEOUT_SECONDS = 10
MAPS_BQ_TIMEOUT_SECONDS = 60
MAPS_PROGRESS_EVERY = 10
MAPS_MERGE_BATCH_SIZE = 50
PLACES_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
PLACES_FIELD_MASK = (
    "places.priceLevel,places.rating,places.userRatingCount,"
    "places.location,places.googleMapsUri,places.businessStatus,"
    "places.types,places.websiteUri"
)

PL_MAP = {
    "PRICE_LEVEL_FREE": 0,
    "PRICE_LEVEL_INEXPENSIVE": 1,
    "PRICE_LEVEL_MODERATE": 2,
    "PRICE_LEVEL_EXPENSIVE": 3,
    "PRICE_LEVEL_VERY_EXPENSIVE": 4,
}

_MAPS_UPDATE_SCHEMA = [
    bigquery.SchemaField("fhrsid", "STRING"),
    bigquery.SchemaField("price_level", "INT64"),
    bigquery.SchemaField("maps_rating", "FLOAT64"),
    bigquery.SchemaField("maps_reviews", "INT64"),
    bigquery.SchemaField("latitude", "FLOAT64"),
    bigquery.SchemaField("longitude", "FLOAT64"),
    bigquery.SchemaField("maps_url", "STRING"),
    bigquery.SchemaField("business_status", "STRING"),
    bigquery.SchemaField("website_url", "STRING"),
    bigquery.SchemaField("maps_types", "STRING"),
    bigquery.SchemaField("maps_found", "BOOL"),
]


def _get_bq_path() -> str:
    return os.environ.get("BQ_PATH", DEFAULT_BQ_PATH)


def _get_api_key() -> str | None:
    return os.environ.get("GOOGLE_MAPS_API_KEY")


def _run_bq_query(
    client: bigquery.Client,
    sql: str,
    timeout: float,
    job_config: bigquery.QueryJobConfig | None = None,
):
    job = client.query(sql, job_config=job_config) if job_config is not None else client.query(sql)
    return wait_for_job(job, timeout=timeout)


def _flush_maps_updates(
    client: bigquery.Client,
    table_ref: str,
    batch: list[dict[str, Any]],
    bq_timeout: float,
    raise_on_error: bool,
) -> None:
    if not batch:
        return
    project_dataset, _ = table_ref.rsplit(".", 1)
    temp_table_ref = f"{project_dataset}.temp_maps_updates_{uuid.uuid4().hex[:12]}"
    payload = [
        {
            "fhrsid": str(u["fhrsid"]),
            "price_level": int(u["price_level"]) if u.get("price_level") is not None else None,
            "maps_rating": u.get("maps_rating"),
            "maps_reviews": u.get("maps_reviews"),
            "latitude": u.get("latitude"),
            "longitude": u.get("longitude"),
            "maps_url": u.get("maps_url"),
            "business_status": u.get("business_status"),
            "website_url": u.get("website_url"),
            "maps_types": u.get("maps_types"),
            "maps_found": bool(u.get("maps_found")),
        }
        for u in batch
    ]

    try:
        temp_table = bigquery.Table(temp_table_ref, schema=_MAPS_UPDATE_SCHEMA)
        temp_table.expires = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1)
        client.create_table(temp_table, exists_ok=True)
        load_cfg = bigquery.LoadJobConfig(
            schema=_MAPS_UPDATE_SCHEMA,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        load_job = client.load_table_from_json(payload, temp_table_ref, job_config=load_cfg)
        wait_for_job(load_job, timeout=bq_timeout)

        merge_q = f"""
            MERGE `{table_ref}` T
            USING `{temp_table_ref}` S
            ON T.fhrsid = S.fhrsid
            WHEN MATCHED THEN UPDATE SET
                price_level=S.price_level,
                maps_rating=S.maps_rating,
                maps_reviews=S.maps_reviews,
                latitude=IFNULL(S.latitude, T.latitude),
                longitude=IFNULL(S.longitude, T.longitude),
                maps_url=S.maps_url,
                business_status=S.business_status,
                website_url=S.website_url,
                maps_types=S.maps_types,
                maps_found=S.maps_found,
                maps_lookup_at=CURRENT_TIMESTAMP()
            """
        _run_bq_query(client, merge_q, timeout=bq_timeout)
    except Exception as e:
        logger.error("Maps BigQuery MERGE error: %s", e)
        if raise_on_error:
            raise PreFlightEnrichmentError(f"Maps BigQuery MERGE failed or timed out: {e}") from e
    finally:
        try:
            client.delete_table(temp_table_ref, not_found_ok=True)
        except Exception as cleanup_exc:
            logger.warning("Could not drop temp table %s: %s", temp_table_ref, cleanup_exc)


def _fetch_target_rows(
    client: bigquery.Client,
    table_ref: str,
    fhrsids: list[str] | None,
    limit: int,
    force_regen: bool,
    bq_timeout: float,
    raise_on_error: bool,
) -> list[Any]:
    params: list[Any] = [bigquery.ScalarQueryParameter("limit", "INT64", int(limit))]
    fhrsid_filter = ""
    if fhrsids:
        fhrsid_filter = "AND fhrsid IN UNNEST(@fhrsids)"
        params.append(bigquery.ArrayQueryParameter("fhrsids", "STRING", [str(f) for f in fhrsids]))

    null_filter = "" if force_regen else "AND maps_lookup_at IS NULL"
    query = (
        f"SELECT fhrsid, BusinessName, PostCode, AddressLine1 FROM `{table_ref}` "  # noqa: S608
        f"WHERE BusinessName IS NOT NULL AND fsa_status IS DISTINCT FROM 'delisted' "
        f"{null_filter} {fhrsid_filter} LIMIT @limit"
    )
    job_config = bigquery.QueryJobConfig(query_parameters=params)
    try:
        return list(_run_bq_query(client, query, timeout=bq_timeout, job_config=job_config))
    except Exception as e:
        logger.error("Error fetching from BQ: %s", e)
        if raise_on_error:
            raise PreFlightEnrichmentError(f"Maps BigQuery SELECT failed or timed out: {e}") from e
        return []


def _lookup_single_place(
    row: Any,
    headers: dict[str, str],
    request_timeout: float,
) -> tuple[dict[str, Any] | None, bool, str | None, str]:
    search_query = (
        f"{row.BusinessName} {row.PostCode}"
        if row.PostCode
        else f"{row.BusinessName} {row.AddressLine1}"
    )
    try:
        resp = requests.post(
            PLACES_SEARCH_URL,
            json={"textQuery": search_query},
            headers=headers,
            timeout=request_timeout,
        )
        if resp.status_code >= 400:
            err = f"HTTP {resp.status_code}"
            logger.warning("Error fetching for %s: %s", row.BusinessName, err)
            return None, False, err, f"{row.BusinessName} ({err})"

        places = resp.json().get("places") if resp.status_code == 200 else None
        if resp.status_code == 200 and places:
            p = places[0]
            pr = p.get("priceLevel")
            pl = PL_MAP.get(pr, pr) if isinstance(pr, (str, int)) else None
            loc = p.get("location", {})
            rating_val = p.get("rating")
            update = {
                "fhrsid": row.fhrsid,
                "price_level": pl,
                "maps_rating": rating_val,
                "maps_reviews": p.get("userRatingCount"),
                "latitude": loc.get("latitude"),
                "longitude": loc.get("longitude"),
                "maps_url": p.get("googleMapsUri"),
                "business_status": p.get("businessStatus"),
                "website_url": p.get("websiteUri"),
                "maps_types": ",".join(p.get("types", [])) if p.get("types") else None,
                "maps_found": True,
            }
            rating_str = f"{rating_val}★" if rating_val is not None else "no rating"
            return update, True, None, f"{row.BusinessName} ({rating_str})"

        miss = {
            "fhrsid": row.fhrsid,
            "price_level": None,
            "maps_rating": None,
            "maps_reviews": None,
            "latitude": None,
            "longitude": None,
            "maps_url": None,
            "business_status": None,
            "website_url": None,
            "maps_types": None,
            "maps_found": False,
        }
        return miss, False, None, f"{row.BusinessName} (not found)"
    except Exception as e:
        logger.warning("Error fetching for %s: %s", row.BusinessName, e)
        return None, False, str(e), f"{row.BusinessName} (error)"


def _flush_batch_with_progress(
    client: bigquery.Client,
    table_ref: str,
    pending_updates: list[dict[str, Any]],
    total_merged: int,
    total_rows: int,
    bq_timeout: float,
    raise_on_error: bool,
    progress_callback: Callable[[str], None] | None,
) -> int:
    _flush_maps_updates(client, table_ref, pending_updates, bq_timeout, raise_on_error)
    new_total = total_merged + len(pending_updates)
    pending_updates.clear()
    if progress_callback:
        progress_callback(f"💾 Merged Maps batch to BigQuery ({new_total}/{total_rows} complete)")
    return new_total


def enrich_restaurants_by_fhrsid(
    fhrsids: list[str] | None = None,
    limit: int = 1000,
    force_regen: bool = False,
    *,
    bq_path: str | None = None,
    request_timeout: float = MAPS_HTTP_TIMEOUT_SECONDS,
    bq_timeout: float = MAPS_BQ_TIMEOUT_SECONDS,
    raise_on_error: bool = True,
    progress_callback: Callable[[str], None] | None = None,
    client: bigquery.Client | None = None,
) -> int:
    """Enrich pending restaurants with Google Places metadata and MERGE into BigQuery."""
    resolved_bq_path = validate_bq_table_path(_get_bq_path() if bq_path is None else bq_path)
    api_key = _get_api_key()
    project_id, dataset_id, table_id = resolved_bq_path.split(".")
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    table_ref = f"{project_id}.{dataset_id}.{table_id}"

    rows_to_update = _fetch_target_rows(
        bq_client, table_ref, fhrsids, limit, force_regen, bq_timeout, raise_on_error
    )
    if not rows_to_update:
        return 0

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key or "",
        "X-Goog-FieldMask": PLACES_FIELD_MASK,
    }

    total_rows = len(rows_to_update)
    pending_updates: list[dict[str, Any]] = []
    total_updated = 0
    total_merged = 0
    found_count = 0
    miss_count = 0
    http_failures = 0
    last_http_error: str | None = None

    for idx, row in enumerate(rows_to_update, start=1):
        update, found, err, label = _lookup_single_place(row, headers, request_timeout)
        if update is not None:
            pending_updates.append(update)
            total_updated += 1
            if found:
                found_count += 1
            else:
                miss_count += 1
        elif err is not None:
            http_failures += 1
            last_http_error = err

        if progress_callback and (idx % MAPS_PROGRESS_EVERY == 0 or idx == total_rows):
            pct = round(100 * idx / total_rows)
            progress_callback(
                f"🗺️ Maps lookup {idx}/{total_rows} ({pct}%): {found_count} found, "
                f"{miss_count} not found — latest: {label}"
            )

        if len(pending_updates) >= MAPS_MERGE_BATCH_SIZE:
            total_merged = _flush_batch_with_progress(
                bq_client,
                table_ref,
                pending_updates,
                total_merged,
                total_rows,
                bq_timeout,
                raise_on_error,
                progress_callback,
            )

        time.sleep(0.05)

    if pending_updates:
        _flush_batch_with_progress(
            bq_client,
            table_ref,
            pending_updates,
            total_merged,
            total_rows,
            bq_timeout,
            raise_on_error,
            progress_callback,
        )

    allowed_failures = max_allowed_enrichment_failures(total_rows)
    if raise_on_error and http_failures > allowed_failures:
        raise PreFlightEnrichmentError(
            f"Maps Places API failed for {http_failures}/{total_rows} restaurants "
            f"(allowed <= {allowed_failures}; last error: {last_http_error})."
        )

    return total_updated
