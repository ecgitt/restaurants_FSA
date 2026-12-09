"""UK postcode demographic lookup via api.postcodes.io and BigQuery storage."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from google.cloud import bigquery
import requests

from app.core.bq_client import make_bq_client, wait_for_job
from app.core.profile_freshness import PreFlightEnrichmentError

logger = logging.getLogger(__name__)

POSTCODES_API_URL = "https://api.postcodes.io/postcodes"
POSTCODES_HTTP_TIMEOUT_SECONDS = 10
POSTCODES_BQ_TIMEOUT_SECONDS = 60
DEFAULT_BQ_PATH = os.environ.get(
    "BQ_PATH", "filipegracio-ai-learning.filipegracio_fsa_restaurants.fsa_master"
)


def build_missing_postcodes_query(
    master_table_ref: str, target_table_ref: str, limit: Optional[int] = None
) -> str:
    """Build SQL for missing postcodes deduplicated by normalized postcode key."""
    limit_clause = f"\n        LIMIT {int(limit)}" if limit else ""
    return f"""
        SELECT ARRAY_AGG(PostCode ORDER BY LENGTH(PostCode), PostCode LIMIT 1)[OFFSET(0)] AS postcode
        FROM `{master_table_ref}`
        WHERE PostCode IS NOT NULL AND TRIM(PostCode) != ''
          AND REPLACE(UPPER(PostCode), ' ', '') NOT IN (
              SELECT REPLACE(UPPER(postcode), ' ', '')
              FROM `{target_table_ref}`
              WHERE postcode IS NOT NULL
          )
        GROUP BY REPLACE(UPPER(PostCode), ' ', ''){limit_clause}
    """


def ensure_demographics_table(
    client: bigquery.Client, project_id: str, dataset_id: str, target_table: str
) -> bigquery.Table:
    """Ensure the target postcode demographics reference table exists."""
    table_ref = f"{project_id}.{dataset_id}.{target_table}"
    schema = [
        bigquery.SchemaField("postcode", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("lsoa", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("msoa", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("imd_rank", "INTEGER", mode="NULLABLE"),
        bigquery.SchemaField("admin_district", "STRING", mode="NULLABLE"),
    ]
    return client.create_table(bigquery.Table(table_ref, schema=schema), exists_ok=True)


def _fetch_postcode_batch(batch: List[str], request_timeout: float) -> tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        response = requests.post(
            POSTCODES_API_URL,
            json={"postcodes": batch},
            timeout=request_timeout,
        )
        if response.status_code != 200:
            msg = f"api.postcodes.io returned status code {response.status_code}"
            logger.warning("%s for batch starting %s", msg, batch[0] if batch else "")
            return [], msg

        rows: List[Dict[str, Any]] = []
        for item in response.json().get("result", []):
            q = item.get("query")
            r = item.get("result")
            if r and isinstance(r, dict):
                rows.append({
                    "postcode": q,
                    "lsoa": r.get("lsoa"),
                    "msoa": r.get("msoa"),
                    "imd_rank": r.get("index_of_multiple_deprivation"),
                    "admin_district": r.get("admin_district"),
                })
            else:
                rows.append({
                    "postcode": q,
                    "lsoa": None,
                    "msoa": None,
                    "imd_rank": None,
                    "admin_district": None,
                })
        return rows, None
    except Exception as e:
        msg = f"Error fetching batch from api.postcodes.io: {e}"
        logger.error(msg)
        return [], msg


def enrich_postcodes(
    project_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    master_table: str = "fsa_master",
    target_table: str = "uk_postcode_demographics",
    batch_size: int = 100,
    limit: Optional[int] = None,
    *,
    request_timeout: float = POSTCODES_HTTP_TIMEOUT_SECONDS,
    bq_timeout: float = POSTCODES_BQ_TIMEOUT_SECONDS,
    raise_on_error: bool = True,
    client: Optional[bigquery.Client] = None,
) -> int:
    """Enrich missing postcodes from ``fsa_master`` using ``api.postcodes.io``."""
    if not project_id or not dataset_id:
        parts = DEFAULT_BQ_PATH.split(".")
        project_id = project_id or parts[0]
        dataset_id = dataset_id or parts[1]

    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    ensure_demographics_table(bq_client, project_id, dataset_id, target_table)

    master_table_ref = f"{project_id}.{dataset_id}.{master_table}"
    target_table_ref = f"{project_id}.{dataset_id}.{target_table}"
    query = build_missing_postcodes_query(master_table_ref, target_table_ref, limit)

    logger.info("Checking for missing postcodes in master table...")
    try:
        results = wait_for_job(bq_client.query(query), timeout=bq_timeout)
        missing_postcodes = [row.postcode.strip() for row in results if row.postcode]
    except Exception as e:
        logger.error("Failed to query missing postcodes from BigQuery: %s", e)
        if raise_on_error:
            raise PreFlightEnrichmentError(f"Postcode BigQuery SELECT failed or timed out: {e}") from e
        return 0

    if not missing_postcodes:
        logger.info("No missing postcodes to enrich. All postcodes are up to date.")
        return 0

    rows_to_insert: List[Dict[str, Any]] = []
    batch_errors: List[str] = []
    for i in range(0, len(missing_postcodes), batch_size):
        batch_rows, err = _fetch_postcode_batch(missing_postcodes[i : i + batch_size], request_timeout)
        rows_to_insert.extend(batch_rows)
        if err:
            batch_errors.append(err)

    if not rows_to_insert:
        logger.warning("No valid rows to insert.")
        if batch_errors and raise_on_error:
            raise PreFlightEnrichmentError(f"Postcode API enrichment failed: {batch_errors[0]}")
        return 0

    errors = bq_client.insert_rows_json(target_table_ref, rows_to_insert)
    if errors:
        logger.error("Errors occurred while inserting rows: %s", errors)
        if raise_on_error:
            raise PreFlightEnrichmentError(f"Postcode BigQuery insert failed: {errors}")
        return 0

    logger.info("Successfully enriched and stored %d postcodes.", len(rows_to_insert))
    return len(rows_to_insert)
