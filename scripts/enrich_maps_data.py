import datetime
import logging
import os
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from google.cloud import bigquery
import requests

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


def _get_api_key() -> Optional[str]:
    return os.environ.get("GOOGLE_MAPS_API_KEY")


def _wait_job(job: Any, timeout: float):
    try:
        return job.result(timeout=timeout)
    except Exception:
        try:
            job.cancel()
        except Exception as cancel_exc:
            logger.warning("Failed to cancel stalled BigQuery job: %s", cancel_exc)
        raise


def _run_bq_query(
    client: bigquery.Client,
    sql: str,
    timeout: float,
    job_config: Optional[bigquery.QueryJobConfig] = None,
):
    job = client.query(sql, job_config=job_config) if job_config is not None else client.query(sql)
    return _wait_job(job, timeout=timeout)


def _flush_maps_updates(
    client: bigquery.Client,
    table_ref: str,
    batch: List[Dict[str, Any]],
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
        temp_table.expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)
        client.create_table(temp_table, exists_ok=True)
        load_cfg = bigquery.LoadJobConfig(
            schema=_MAPS_UPDATE_SCHEMA,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        load_job = client.load_table_from_json(payload, temp_table_ref, job_config=load_cfg)
        _wait_job(load_job, timeout=bq_timeout)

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


def enrich_restaurants_by_fhrsid(
    fhrsids: Optional[List[str]] = None,
    limit: int = 1000,
    force_regen: bool = False,
    *,
    request_timeout: float = MAPS_HTTP_TIMEOUT_SECONDS,
    bq_timeout: float = MAPS_BQ_TIMEOUT_SECONDS,
    raise_on_error: bool = True,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> int:
    bq_path = _get_bq_path()
    api_key = _get_api_key()
    project_id, dataset_id, table_id = bq_path.split(".")
    client = bigquery.Client(project=project_id)
    table_ref = f"{project_id}.{dataset_id}.{table_id}"

    params: List[Any] = [bigquery.ScalarQueryParameter("limit", "INT64", int(limit))]
    if fhrsids:
        fhrsid_filter = "AND fhrsid IN UNNEST(@fhrsids)"
        params.append(bigquery.ArrayQueryParameter("fhrsids", "STRING", [str(f) for f in fhrsids]))
    else:
        fhrsid_filter = ""

    null_filter = "" if force_regen else "AND maps_lookup_at IS NULL"
    query = (
        f"SELECT fhrsid, BusinessName, PostCode, AddressLine1 FROM `{table_ref}` "
        f"WHERE BusinessName IS NOT NULL AND fsa_status IS DISTINCT FROM 'delisted' "
        f"{null_filter} {fhrsid_filter} LIMIT @limit"
    )
    job_config = bigquery.QueryJobConfig(query_parameters=params)
    try:
        rows_to_update = list(_run_bq_query(client, query, timeout=bq_timeout, job_config=job_config))
    except Exception as e:
        logger.error("Error fetching from BQ: %s", e)
        if raise_on_error:
            raise PreFlightEnrichmentError(f"Maps BigQuery SELECT failed or timed out: {e}") from e
        return 0

    if not rows_to_update:
        return 0

    url = "https://places.googleapis.com/v1/places:searchText"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key or "",
        "X-Goog-FieldMask": (
            "places.priceLevel,places.rating,places.userRatingCount,"
            "places.location,places.googleMapsUri,places.businessStatus,"
            "places.types,places.websiteUri"
        ),
    }

    total_rows = len(rows_to_update)
    pending_updates: List[Dict[str, Any]] = []
    total_updated = 0
    total_merged = 0
    found_count = 0
    miss_count = 0
    http_failures = 0
    last_http_error: Optional[str] = None

    for idx, row in enumerate(rows_to_update, start=1):
        search_query = f"{row.BusinessName} {row.PostCode}" if row.PostCode else f"{row.BusinessName} {row.AddressLine1}"
        latest_label = f"{row.BusinessName}"
        try:
            resp = requests.post(
                url,
                json={"textQuery": search_query},
                headers=headers,
                timeout=request_timeout,
            )
            if resp.status_code >= 400:
                http_failures += 1
                last_http_error = f"HTTP {resp.status_code}"
                latest_label = f"{row.BusinessName} (HTTP {resp.status_code})"
                logger.warning("Error fetching for %s: HTTP %s", row.BusinessName, resp.status_code)
            elif resp.status_code == 200 and "places" in resp.json() and resp.json()["places"]:
                p = resp.json()["places"][0]
                pr = p.get("priceLevel")
                pl = PL_MAP.get(pr, pr) if isinstance(pr, (str, int)) else None
                loc = p.get("location", {})
                rating_val = p.get("rating")
                pending_updates.append({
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
                })
                total_updated += 1
                found_count += 1
                rating_str = f"{rating_val}★" if rating_val is not None else "no rating"
                latest_label = f"{row.BusinessName} ({rating_str})"
            else:
                pending_updates.append({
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
                })
                total_updated += 1
                miss_count += 1
                latest_label = f"{row.BusinessName} (not found)"
        except Exception as e:
            http_failures += 1
            last_http_error = str(e)
            latest_label = f"{row.BusinessName} (error)"
            logger.warning("Error fetching for %s: %s", row.BusinessName, e)

        if progress_callback and (idx % MAPS_PROGRESS_EVERY == 0 or idx == total_rows):
            pct = int(round(100 * idx / total_rows))
            progress_callback(
                f"🗺️ Maps lookup {idx}/{total_rows} ({pct}%): {found_count} found, "
                f"{miss_count} not found — latest: {latest_label}"
            )

        if len(pending_updates) >= MAPS_MERGE_BATCH_SIZE:
            _flush_maps_updates(client, table_ref, pending_updates, bq_timeout, raise_on_error)
            total_merged += len(pending_updates)
            pending_updates = []
            if progress_callback:
                progress_callback(f"💾 Merged Maps batch to BigQuery ({total_merged}/{total_rows} complete)")

        time.sleep(0.05)

    if pending_updates:
        _flush_maps_updates(client, table_ref, pending_updates, bq_timeout, raise_on_error)
        total_merged += len(pending_updates)
        pending_updates = []
        if progress_callback:
            progress_callback(f"💾 Merged Maps batch to BigQuery ({total_merged}/{total_rows} complete)")

    allowed_failures = max_allowed_enrichment_failures(len(rows_to_update))
    if raise_on_error and http_failures > allowed_failures:
        raise PreFlightEnrichmentError(
            f"Maps Places API failed for {http_failures}/{len(rows_to_update)} restaurants "
            f"(allowed <= {allowed_failures}; last error: {last_http_error})."
        )

    return total_updated


if __name__ == "__main__":
    enrich_restaurants_by_fhrsid()
