"""Compatibility re-export facade for split BigQuery service modules."""
from app.services.bq_ingest import (
    MASTER_BQ_SCHEMA,
    ORIGINAL_COLUMNS_TO_KEEP,
    BigQueryExecutionError,
    append_to_bigquery,
    load_fhrsids_from_bq,
    load_filtered_data_from_bq,
    write_to_bigquery,
)
from app.services.diagnostics import (
    FEATURE_IMPORTANCE_TABLE_ID,
    LINEAR_MODEL_NAME,
    LINEAR_WEIGHTS_TABLE_ID,
    ensure_model_feature_importance,
    ensure_model_linear_weights,
    fetch_system_diagnostics,
)
from app.services.fsa_liveness import (
    candidates_for_liveness_check,
    link_superseded,
    mark_fhrsids_delisted,
    touch_seen_fhrsids,
)
from app.services.gemini_enrichment import (
    GEMINI_BQ_TIMEOUT_SECONDS,
    GEMINI_ENRICHMENT_BATCH_SIZE,
    execute_gemini_enrichment,
    log_insight_conformance,
)
from app.services.review_store import (
    _validate_and_prepare_review_updates,
    bulk_update_reviews,
)

__all__ = [
    "FEATURE_IMPORTANCE_TABLE_ID",
    "GEMINI_BQ_TIMEOUT_SECONDS",
    "GEMINI_ENRICHMENT_BATCH_SIZE",
    "LINEAR_MODEL_NAME",
    "LINEAR_WEIGHTS_TABLE_ID",
    "MASTER_BQ_SCHEMA",
    "ORIGINAL_COLUMNS_TO_KEEP",
    "BigQueryExecutionError",
    "_validate_and_prepare_review_updates",
    "append_to_bigquery",
    "bulk_update_reviews",
    "candidates_for_liveness_check",
    "ensure_model_feature_importance",
    "ensure_model_linear_weights",
    "execute_gemini_enrichment",
    "fetch_system_diagnostics",
    "link_superseded",
    "load_fhrsids_from_bq",
    "load_filtered_data_from_bq",
    "log_insight_conformance",
    "mark_fhrsids_delisted",
    "touch_seen_fhrsids",
    "write_to_bigquery",
]
