"""Thin CLI entrypoint for FSA liveness reconciliation."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from app.services.fsa_liveness import DEFAULT_BQ_PATH, reconcile_fsa_liveness


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reconcile FSA liveness and link superseded FHRSIDs.")
    parser.add_argument("--bq_path", default=DEFAULT_BQ_PATH, help="Full BigQuery table path.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Preview probe results without modifying BigQuery.")
    mode_group.add_argument("--execute", action="store_true", help="Write probe results to BigQuery.")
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

    fhrsids_list: list[str] | None = None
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
