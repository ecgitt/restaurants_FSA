"""Thin CLI entrypoint for UK postcode demographics enrichment."""
from __future__ import annotations

import argparse

from app.services.postcode_enrichment import (  # noqa: F401
    DEFAULT_BQ_PATH,
    POSTCODES_API_URL,
    POSTCODES_BQ_TIMEOUT_SECONDS,
    POSTCODES_HTTP_TIMEOUT_SECONDS,
    build_missing_postcodes_query,
    enrich_postcodes,
    ensure_demographics_table,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrich UK Postcode Demographics in BigQuery")
    parser.add_argument("--project_id", default=None, help="GCP Project ID")
    parser.add_argument("--dataset_id", default=None, help="BigQuery Dataset ID")
    parser.add_argument("--master_table", default="fsa_master", help="Master restaurant table ID")
    parser.add_argument("--target_table", default="uk_postcode_demographics", help="Target demographics table ID")
    parser.add_argument("--limit", type=int, default=None, help="Max missing postcodes to enrich")
    args = parser.parse_args()

    enrich_postcodes(
        project_id=args.project_id,
        dataset_id=args.dataset_id,
        master_table=args.master_table,
        target_table=args.target_table,
        limit=args.limit,
    )
