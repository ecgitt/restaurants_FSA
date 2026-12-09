"""Compatibility re-export facade for split BigQuery service modules."""
from app.services.bq_ingest import (  # noqa: F401
    MASTER_BQ_SCHEMA,
    ORIGINAL_COLUMNS_TO_KEEP,
    BigQueryExecutionError,
    append_to_bigquery,
    load_fhrsids_from_bq,
    load_filtered_data_from_bq,
    write_to_bigquery,
)
from app.services.diagnostics import (  # noqa: F401
    FEATURE_IMPORTANCE_TABLE_ID,
    LINEAR_MODEL_NAME,
    LINEAR_WEIGHTS_TABLE_ID,
    ensure_model_feature_importance,
    ensure_model_linear_weights,
    fetch_system_diagnostics,
)
from app.services.fsa_liveness import (  # noqa: F401
    candidates_for_liveness_check,
    link_superseded,
    mark_fhrsids_delisted,
    touch_seen_fhrsids,
)
from app.services.gemini_enrichment import (  # noqa: F401
    GEMINI_BQ_TIMEOUT_SECONDS,
    GEMINI_ENRICHMENT_BATCH_SIZE,
    execute_gemini_enrichment,
    log_insight_conformance,
)
from app.services.review_store import (  # noqa: F401
    _validate_and_prepare_review_updates,
    bulk_update_reviews,
)
