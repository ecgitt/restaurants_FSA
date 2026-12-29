"""Thin CLI entrypoint for BQML training (delegates to ``app.services.bqml_training``)."""
from __future__ import annotations

import argparse

from app.services.bqml_training import (  # noqa: F401
    LINEAR_MODEL_SUFFIX,
    PREFLIGHT_BQ_TIMEOUT_SECONDS,
    _materialize_model_weight_tables,
    build_create_model_sql,
    build_training_select,
    companion_linear_model_name,
    run_jit_preflight,
    train_model,
    training_job_status,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BQML Restaurant Preference Model")
    parser.add_argument("--project_id", default="filipegracio-ai-learning", help="GCP Project ID")
    parser.add_argument("--dataset_id", default="filipegracio_fsa_restaurants", help="BigQuery Dataset ID")
    parser.add_argument("--table_id", default="fsa_master", help="Source Table ID")
    parser.add_argument("--model_name", default="restaurant_preference_model", help="Target Model Name")
    parser.add_argument(
        "--model-family",
        choices=["boosted_tree", "linear_reg"],
        default="boosted_tree",
        help="BQML model family to train (boosted_tree or linear_reg)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate query without executing training")
    parser.add_argument("--run_async", action="store_true", help="Run model training asynchronously")
    parser.add_argument("--force-maps", action="store_true", help="Force re-query Google Maps for labeled rows")
    parser.add_argument("--maps-max-age-days", type=int, default=None, help="Refresh Maps older than N days")
    parser.add_argument("--maps-cutoff-date", type=str, default=None, help="Refresh Maps before YYYY-MM-DD")
    parser.add_argument("--force-gemini", action="store_true", help="Force regenerate Gemini profiles")
    parser.add_argument("--gemini-max-age-days", type=int, default=None, help="Refresh Gemini older than N days")
    parser.add_argument("--gemini-cutoff-date", type=str, default=None, help="Refresh Gemini before YYYY-MM-DD")
    parser.add_argument(
        "--refresh-missing-stage2-pillars",
        action="store_true",
        help="Regenerate Gemini profiles for Stage-2 labeled rows missing Pillar 7 discriminators",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip JIT Maps/Gemini preflight checks and train directly on existing profiles",
    )
    args = parser.parse_args()

    train_model(
        args.project_id,
        args.dataset_id,
        args.table_id,
        args.model_name,
        dry_run=args.dry_run,
        run_async=args.run_async,
        model_family=args.model_family,
        force_maps=args.force_maps,
        maps_max_age_days=args.maps_max_age_days,
        maps_cutoff_date=args.maps_cutoff_date,
        force_gemini=args.force_gemini,
        gemini_max_age_days=args.gemini_max_age_days,
        gemini_cutoff_date=args.gemini_cutoff_date,
        refresh_missing_stage2_pillars=args.refresh_missing_stage2_pillars,
        skip_preflight=args.skip_preflight,
    )
