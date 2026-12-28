"""Weekly Cloud Run Job ingesting UK FSA establishments and reconciling liveness."""
from __future__ import annotations

import argparse
import datetime
import logging
import math
import os
import sys
from collections.abc import Sequence
from typing import Any

import pandas as pd
from google.cloud import bigquery

from app.core.bq_client import make_bq_client, wait_for_job
from app.services.bq_ingest import (
    MASTER_BQ_SCHEMA,
    BigQueryExecutionError,
    append_to_bigquery,
    load_fhrsids_from_bq,
)
from app.services.fsa_ingest import (
    extract_fsa_coordinates,
    fetch_data_for_all_coordinates,
    normalize_fhrsid,
    parse_bq_path,
    process_and_update_master_data,
)
from app.services.fsa_liveness import (
    candidates_for_liveness_check,
    link_superseded,
    mark_fhrsids_delisted,
    probe_establishments,
    touch_seen_fhrsids,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "filipegracio-ai-learning")
DATASET_ID = "filipegracio_fsa_restaurants"
CONFIG_TABLE_ID = "config_search_params"


def compute_area_bbox(lat: float, lon: float, radius_km: float = 5.0) -> tuple[float, float, float, float]:
    """Compute ``(min_lat, max_lat, min_lon, max_lon)`` around ``(lat, lon)`` for ``radius_km``."""
    lat_delta = float(radius_km) / 111.0
    cos_lat = max(0.1, abs(math.cos(math.radians(float(lat)))))
    lon_delta = float(radius_km) / (111.0 * cos_lat)
    return (
        float(lat) - lat_delta,
        float(lat) + lat_delta,
        float(lon) - lon_delta,
        float(lon) + lon_delta,
    )


def _unpack_process_result(res, all_api_establishments) -> tuple[list[dict], set[str], str]:
    if isinstance(res, tuple) and len(res) == 3:
        new_restaurants, seen_ids, summary_msg = res
        return new_restaurants, set(seen_ids or ()), summary_msg
    new_restaurants, summary_msg = res
    seen_ids = getattr(res, "seen_ids", None)
    if seen_ids is None:
        seen_ids = {
            normalize_fhrsid(e["FHRSID"])
            for e in (all_api_establishments or [])
            if isinstance(e, dict) and e.get("FHRSID") is not None
        }
    return new_restaurants, set(seen_ids), summary_msg


def get_config_params() -> list[dict]:
    """Read deduplicated configuration parameters from BigQuery."""
    client = make_bq_client(PROJECT_ID, client_cls=bigquery.Client)
    table_ref = f"{PROJECT_ID}.{DATASET_ID}.{CONFIG_TABLE_ID}"
    query = f"""
    SELECT
      ANY_VALUE(latitude) AS latitude,
      ANY_VALUE(longitude) AS longitude,
      max_results,
      COALESCE(radius, 5.0) AS radius,
      target_bq_table
    FROM `{table_ref}`
    GROUP BY ROUND(latitude, 4), ROUND(longitude, 4), max_results, COALESCE(radius, 5.0), target_bq_table
    """  # noqa: S608
    logger.info("Reading config from %s", table_ref)
    results = wait_for_job(client.query(query), timeout=60.0)
    return [dict(row) for row in results]


def _append_new_records(
    new_restaurants: list[dict],
    project_id: str,
    dataset_id: str,
    table_id: str,
) -> None:
    if not new_restaurants:
        logger.info("No new restaurants to append.")
        return
    logger.info("Appending %d new records to BigQuery...", len(new_restaurants))
    df_new = pd.DataFrame(new_restaurants)
    df_new.columns = [c.lower() for c in df_new.columns]
    success = append_to_bigquery(
        df=df_new,
        project_id=project_id,
        dataset_id=dataset_id,
        table_id=table_id,
        bq_schema=MASTER_BQ_SCHEMA,
    )
    if not success:
        raise BigQueryExecutionError(f"Failed to append {len(new_restaurants)} new records to {table_id}")
    logger.info("Append successful.")


def _collect_api_rating_updates(all_api_establishments: list[dict]) -> dict[str, dict[str, Any]]:
    updates: dict[str, dict[str, Any]] = {}
    for est in all_api_establishments or []:
        if not isinstance(est, dict) or est.get("FHRSID") is None:
            continue
        fid_norm = normalize_fhrsid(est["FHRSID"])
        rv = est.get("RatingValue")
        nrp = est.get("NewRatingPending")
        est_lat, est_lon = extract_fsa_coordinates(est)
        if rv is not None or nrp is not None or est_lat is not None or est_lon is not None:
            updates[fid_norm] = {
                "ratingvalue": rv,
                "newratingpending": nrp,
                "latitude": est_lat,
                "longitude": est_lon,
            }
    return updates


def _reconcile_unseen_liveness(
    project_id: str,
    dataset_id: str,
    table_id: str,
    lat: float,
    lon: float,
    radius_km: float,
    today_str: str,
) -> list[str]:
    area_bbox = compute_area_bbox(lat, lon, radius_km=radius_km)
    unseen = candidates_for_liveness_check(project_id, dataset_id, table_id, area_bbox, today=today_str)
    if not unseen:
        return []

    logger.info("Probing %d unseen active candidate(s) in search bbox...", len(unseen))
    probes = probe_establishments(unseen)
    newly_delisted: list[str] = []
    still_live: list[str] = []
    probe_rating_updates: dict[str, dict[str, Any]] = {}
    for fid, info in probes.items():
        status = info.get("status_code") or info.get("http_status")
        if status == 404:
            newly_delisted.append(fid)
        elif status == 200:
            still_live.append(fid)
            rv = info.get("ratingvalue")
            nrp = info.get("newratingpending")
            if rv is not None or nrp is not None:
                probe_rating_updates[fid] = {"ratingvalue": rv, "newratingpending": nrp}

    if still_live:
        live_kwargs: dict[str, Any] = {"today": today_str}
        if probe_rating_updates:
            live_kwargs["rating_updates"] = probe_rating_updates
        touch_seen_fhrsids(project_id, dataset_id, table_id, still_live, **live_kwargs)
    if newly_delisted:
        cnt = mark_fhrsids_delisted(project_id, dataset_id, table_id, newly_delisted, today=today_str)
        logger.info("Marked %d establishment(s) delisted (404 on FSA API).", cnt)
    return newly_delisted


def run_sync_for_config(config: dict) -> None:
    """Run synchronization for a single configuration row."""
    lat = config.get("latitude")
    lon = config.get("longitude")
    max_results_raw = config.get("max_results")
    max_results = int(max_results_raw) if max_results_raw is not None else 5000
    target_bq_path = config.get("target_bq_table")
    if not isinstance(target_bq_path, str) or not target_bq_path.strip():
        raise ValueError(f"Missing target_bq_table in config: {config}")

    logger.info("Starting sync for target: %s with max_results: %s", target_bq_path, max_results)
    project_id, dataset_id, table_id = parse_bq_path(target_bq_path)

    if lat is None or lon is None:
        raise ValueError(f"Missing latitude or longitude in config: {config}")

    all_api_establishments = fetch_data_for_all_coordinates([(float(lon), float(lat))], max_results)
    logger.info("Fetched %d records from API.", len(all_api_establishments))
    combined_api_data = {
        "FHRSEstablishment": {"EstablishmentCollection": {"EstablishmentDetail": all_api_establishments}}
    }

    existing_fhrsids = load_fhrsids_from_bq(project_id, dataset_id, table_id)
    logger.info("Loaded %d existing records.", len(existing_fhrsids))

    today_str = datetime.date.today().strftime("%Y-%m-%d")
    proc_res = process_and_update_master_data(existing_fhrsids, combined_api_data)
    new_restaurants, seen_ids, summary_msg = _unpack_process_result(proc_res, all_api_establishments)
    logger.info("Process summary: %s", summary_msg)

    _append_new_records(new_restaurants, project_id, dataset_id, table_id)

    if not seen_ids:
        return

    api_rating_updates = _collect_api_rating_updates(all_api_establishments)
    touch_kwargs: dict[str, Any] = {"today": today_str}
    if api_rating_updates:
        touch_kwargs["rating_updates"] = api_rating_updates
    touched = touch_seen_fhrsids(project_id, dataset_id, table_id, seen_ids, **touch_kwargs)
    logger.info("Touched last_seen=%s on %d active establishments.", today_str, touched)

    radius_km = float(config.get("radius") or 5.0)
    _reconcile_unseen_liveness(
        project_id, dataset_id, table_id, float(lat), float(lon), radius_km, today_str
    )
    linked = link_superseded(project_id, dataset_id, table_id, new_ids=None)
    logger.info("Linked %d superseded establishment(s) to active successors.", linked)


def _is_cloud_run_runtime() -> bool:
    return bool(os.environ.get("CLOUD_RUN_JOB") or os.environ.get("K_SERVICE"))


def main(argv: Sequence[str] | None = None, *, allow_local: bool = False) -> None:
    """Run every configured search area and fail loudly on any search area error."""
    if argv is not None:
        parser = argparse.ArgumentParser(description="Weekly FSA establishment fetch and liveness sync.")
        parser.add_argument(
            "--allow-local",
            action="store_true",
            help="Explicitly allow running outside Cloud Run.",
        )
        args = parser.parse_args(argv)
        allow_local = allow_local or bool(args.allow_local)

    if not (_is_cloud_run_runtime() or allow_local):
        raise SystemExit(
            "Weekly fetch refused outside Cloud Run (CLOUD_RUN_JOB / K_SERVICE not set). "
            "Pass --allow-local to run manually from a workstation."
        )

    logger.info("Starting Weekly Fetch Job")
    try:
        configs = get_config_params()
    except Exception as e:
        logger.exception("Could not read the search configuration: %s", e)
        raise SystemExit(
            f"Weekly fetch aborted: could not read the search configuration: {e}"
        ) from e

    if not configs:
        logger.warning("No configuration found in config table.")
        return

    failures = []
    for config in configs:
        try:
            run_sync_for_config(config)
        except Exception as e:
            logger.exception("Error processing config %s: %s", config, e)
            failures.append(e)

    if failures:
        raise SystemExit(
            f"Weekly fetch: {len(failures)} of {len(configs)} search areas failed. First error: {failures[0]}"
        )
    logger.info("Weekly Fetch Job complete: %d search areas processed.", len(configs))


if __name__ == "__main__":
    main(sys.argv[1:])
