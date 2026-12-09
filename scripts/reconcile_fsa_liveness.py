"""Thin CLI entrypoint for FSA liveness reconciliation."""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence

from app.services.fsa_liveness import (  # noqa: F401
    CARRY_OVER_NULL_ONLY_COLUMNS,
    DEFAULT_BQ_PATH,
    FSA_ESTABLISHMENT_URL,
    FSA_HEADERS,
    MAX_SUPERSESSION_DISTANCE_M,
    STAGING_TABLE_NAME,
    build_candidates_query,
    build_carry_over_sql,
    build_link_superseded_sql,
    build_liveness_merge_sql,
    build_staging_insert_sql,
    build_staging_table_sql,
    haversine_meters,
    print_reconciliation_report,
    probe_establishment,
    probe_establishments,
    reconcile_fsa_liveness,
    reconcile_in_memory,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reconcile FSA liveness and link superseded FHRSIDs.")
    parser.add_argument("--bq_path", default=DEFAULT_BQ_PATH, help="Full BigQuery table path.")
    parser.add_argument("--dry-run", action="store_true", help="Preview probe results without modifying BigQuery.")
    parser.add_argument("--execute", action="store_true", help="Write probe results to BigQuery.")
    parser.add_argument("--only-duplicates", action="store_true", help="Check name+postcode duplicate groups.")
    parser.add_argument(
        "--only-non-standard-ratings",
        action="store_true",
        help="Only check active rows with non-standard ratingvalue.",
    )
    parser.add_argument("--fhrsids", default=None, help="Optional comma-separated FHRSIDs.")
    parser.add_argument("--max-workers", type=int, default=1, help="Concurrent probe threads.")
    parser.add_argument("--sleep-seconds", type=float, default=0.2, help="Sleep seconds when sequential.")
    args = parser.parse_args(argv)

    fhrsids_list: Optional[List[str]] = None
    if args.fhrsids:
        fhrsids_list = [x.strip() for x in args.fhrsids.split(",") if x.strip()]

    reconcile_fsa_liveness(
        bq_path=args.bq_path,
        execute=bool(args.execute),
        only_duplicates=bool(args.only_duplicates),
        only_non_standard_ratings=bool(args.only_non_standard_ratings),
        fhrsids=fhrsids_list,
        max_workers=int(args.max_workers),
        sleep_seconds=float(args.sleep_seconds),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
