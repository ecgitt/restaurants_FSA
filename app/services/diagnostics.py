"""BQML model metadata, feature importance materialization, and pipeline diagnostics."""
from __future__ import annotations

import logging
from typing import Any

from google.cloud import bigquery

from app.core.bq_client import make_bq_client, to_utc_datetime, wait_for_job

logger = logging.getLogger(__name__)

FEATURE_IMPORTANCE_TABLE_ID = "model_feature_importance"
LINEAR_MODEL_NAME = "restaurant_preference_model_linear"
LINEAR_WEIGHTS_TABLE_ID = "model_linear_weights"


def _sql_quote(val: Any) -> str:
    return f"'{str(val).replace(chr(39), chr(39) * 2)}'"


def ensure_model_feature_importance(
    project_id: str,
    dataset_id: str,
    model_name: str = "restaurant_preference_model",
    model_trained_at: Any = None,
    vertex_version: str | None = None,
    client: bigquery.Client | None = None,
) -> list[dict[str, Any]]:
    """Return latest model feature importance, caching in ``model_feature_importance``."""
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    fi_table_ref = f"{project_id}.{dataset_id}.{FEATURE_IMPORTANCE_TABLE_ID}"
    model_ref = f"{project_id}.{dataset_id}.{model_name}"
    expected_dt = to_utc_datetime(model_trained_at)

    read_sql = f"""
    SELECT
      model_name,
      model_trained_at,
      vertex_version,
      feature,
      importance_weight,
      importance_gain,
      importance_cover,
      gain_pct,
      computed_at
    FROM `{fi_table_ref}`
    ORDER BY importance_gain DESC
    """  # noqa: S608
    try:
        existing_rows = [dict(r) for r in wait_for_job(bq_client.query(read_sql), timeout=30.0)]
        if existing_rows:
            stored_dt = to_utc_datetime(existing_rows[0].get("model_trained_at"))
            if expected_dt is None or (
                stored_dt is not None and abs((expected_dt - stored_dt).total_seconds()) < 2.0
            ):
                return existing_rows
    except Exception as exc:
        logger.debug("Feature importance cache miss for %s: %s", fi_table_ref, exc)

    trained_iso = (
        expected_dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        if expected_dt
        else "1970-01-01 00:00:00+00:00"
    )
    materialize_sql = f"""
    CREATE OR REPLACE TABLE `{fi_table_ref}` AS
    SELECT
      {_sql_quote(model_name)} AS model_name,
      TIMESTAMP('{trained_iso}') AS model_trained_at,
      {_sql_quote(vertex_version or "")} AS vertex_version,
      CAST(feature AS STRING) AS feature,
      CAST(importance_weight AS INT64) AS importance_weight,
      CAST(importance_gain AS FLOAT64) AS importance_gain,
      CAST(importance_cover AS FLOAT64) AS importance_cover,
      ROUND(100.0 * SAFE_DIVIDE(importance_gain, SUM(importance_gain) OVER ()), 2) AS gain_pct,
      CURRENT_TIMESTAMP() AS computed_at
    FROM ML.FEATURE_IMPORTANCE(MODEL `{model_ref}`)
    ORDER BY importance_gain DESC
    """  # noqa: S608
    try:
        wait_for_job(bq_client.query(materialize_sql), timeout=60.0)
        return [dict(r) for r in wait_for_job(bq_client.query(read_sql), timeout=30.0)]
    except Exception as e:
        logger.warning("Could not materialize or read model feature importance for %s: %s", model_ref, e)
        return []


def ensure_model_linear_weights(
    project_id: str,
    dataset_id: str,
    linear_model_name: str = LINEAR_MODEL_NAME,
    model_trained_at: Any = None,
    client: bigquery.Client | None = None,
) -> list[dict[str, Any]]:
    """Return companion linear model weights (``ML.WEIGHTS``), caching in ``model_linear_weights``."""
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    lw_table_ref = f"{project_id}.{dataset_id}.{LINEAR_WEIGHTS_TABLE_ID}"
    model_ref = f"{project_id}.{dataset_id}.{linear_model_name}"
    expected_dt = to_utc_datetime(model_trained_at)

    read_sql = f"""
    SELECT
      model_name,
      model_trained_at,
      feature,
      feature_type,
      standardized_weight,
      raw_weight,
      category_count,
      category_spread,
      importance_magnitude,
      top_categories,
      computed_at
    FROM `{lw_table_ref}`
    ORDER BY IF(feature_type = 'intercept', 1, 0) ASC, importance_magnitude DESC
    """  # noqa: S608
    try:
        existing_rows = [dict(r) for r in wait_for_job(bq_client.query(read_sql), timeout=30.0)]
        if existing_rows:
            stored_dt = to_utc_datetime(existing_rows[0].get("model_trained_at"))
            if expected_dt is None or (
                stored_dt is not None and abs((expected_dt - stored_dt).total_seconds()) < 2.0
            ):
                return existing_rows
    except Exception as exc:
        logger.debug("Linear weights cache miss for %s: %s", lw_table_ref, exc)

    trained_iso = (
        expected_dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        if expected_dt
        else "1970-01-01 00:00:00+00:00"
    )
    materialize_sql = f"""
    CREATE OR REPLACE TABLE `{lw_table_ref}` AS
    WITH std_w AS (
      SELECT * FROM ML.WEIGHTS(MODEL `{model_ref}`, STRUCT(TRUE AS standardize))
    ),
    raw_w AS (
      SELECT * FROM ML.WEIGHTS(MODEL `{model_ref}`, STRUCT(FALSE AS standardize))
    )
    SELECT
      {_sql_quote(linear_model_name)} AS model_name,
      TIMESTAMP('{trained_iso}') AS model_trained_at,
      CAST(s.processed_input AS STRING) AS feature,
      CASE
        WHEN s.processed_input = '__INTERCEPT__' THEN 'intercept'
        WHEN ARRAY_LENGTH(s.category_weights) > 0 THEN 'categorical'
        ELSE 'numeric'
      END AS feature_type,
      ROUND(CAST(s.weight AS FLOAT64), 4) AS standardized_weight,
      ROUND(CAST(r.weight AS FLOAT64), 4) AS raw_weight,
      CAST(ARRAY_LENGTH(s.category_weights) AS INT64) AS category_count,
      ROUND(
        (
          SELECT MAX(cw.weight) - MIN(cw.weight)
          FROM UNNEST(s.category_weights) AS cw
          WHERE cw.category != '_null_filler'
        ),
        4
      ) AS category_spread,
      ROUND(
        COALESCE(
          ABS(CAST(s.weight AS FLOAT64)),
          (
            SELECT MAX(cw.weight) - MIN(cw.weight)
            FROM UNNEST(s.category_weights) AS cw
            WHERE cw.category != '_null_filler'
          ),
          0.0
        ),
        4
      ) AS importance_magnitude,
      (
        SELECT STRING_AGG(
          CONCAT(
            ranked.category,
            ' (',
            IF(ranked.weight >= 0, '+', ''),
            CAST(ROUND(ranked.weight, 2) AS STRING),
            ')'
          ),
          ', '
          ORDER BY ranked.weight DESC
        )
        FROM (
          SELECT
            cw.category,
            cw.weight,
            ROW_NUMBER() OVER (ORDER BY cw.weight DESC) AS rn_desc,
            ROW_NUMBER() OVER (ORDER BY cw.weight ASC) AS rn_asc
          FROM UNNEST(s.category_weights) AS cw
          WHERE cw.category != '_null_filler'
        ) AS ranked
        WHERE ranked.rn_desc <= 2 OR ranked.rn_asc <= 2
      ) AS top_categories,
      CURRENT_TIMESTAMP() AS computed_at
    FROM std_w AS s
    LEFT JOIN raw_w AS r
      USING (processed_input)
    ORDER BY IF(s.processed_input = '__INTERCEPT__', 1, 0) ASC, importance_magnitude DESC
    """  # noqa: S608
    try:
        wait_for_job(bq_client.query(materialize_sql), timeout=60.0)
        return [dict(r) for r in wait_for_job(bq_client.query(read_sql), timeout=30.0)]
    except Exception as e:
        logger.warning("Could not materialize or read linear model weights for %s: %s", model_ref, e)
        return []


def _extract_regression_run_metrics(model: Any) -> tuple[str | None, float | None, float | None, int | None]:
    props = getattr(model, "_properties", {}) or {}
    runs = props.get("trainingRuns") or getattr(model, "training_runs", None) or []
    if not runs:
        return None, None, None, None
    latest_run = runs[-1] if isinstance(runs[-1], dict) else {}
    vertex_ver = latest_run.get("vertexAiModelVersion")
    reg_metrics = (latest_run.get("evaluationMetrics") or {}).get("regressionMetrics") or {}
    mae = float(reg_metrics["meanAbsoluteError"]) if "meanAbsoluteError" in reg_metrics else None
    r_squared = float(reg_metrics["rSquared"]) if "rSquared" in reg_metrics else None
    results = latest_run.get("results") or []
    return vertex_ver, mae, r_squared, (len(results) if results else None)


def _populate_primary_model_diag(client: bigquery.Client, model_ref: str, diag: dict[str, Any]) -> None:
    try:
        model = client.get_model(model_ref)
        diag["model_trained_at"] = getattr(model, "created", None)
        diag["model_type"] = getattr(model, "model_type", None)
        feature_cols = getattr(model, "feature_columns", None)
        if feature_cols is not None:
            diag["feature_count"] = len(feature_cols)
        vertex_ver, mae, r_sq, iters = _extract_regression_run_metrics(model)
        diag["vertex_version"] = vertex_ver
        if mae is not None:
            diag["mae"] = mae
        if r_sq is not None:
            diag["r_squared"] = r_sq
        if iters is not None:
            diag["iterations"] = iters
    except Exception as e:
        logger.warning("Could not read model metadata for %s: %s", model_ref, e)


def _populate_linear_model_diag(client: bigquery.Client, linear_model_ref: str, diag: dict[str, Any]) -> None:
    try:
        linear_model = client.get_model(linear_model_ref)
        linear_type = getattr(linear_model, "model_type", None)
        if linear_type not in ("LINEAR_REGRESSION", "LINEAR_REG"):
            return
        diag["linear_model_trained_at"] = getattr(linear_model, "created", None)
        diag["linear_model_type"] = linear_type
        lin_cols = getattr(linear_model, "feature_columns", None)
        if lin_cols is not None:
            diag["linear_feature_count"] = len(lin_cols)
        _, mae, r_sq, _ = _extract_regression_run_metrics(linear_model)
        if mae is not None:
            diag["linear_mae"] = mae
        if r_sq is not None:
            diag["linear_r_squared"] = r_sq
    except Exception as e:
        logger.warning("Could not read companion linear model metadata for %s: %s", linear_model_ref, e)


def _build_drift_summary_sql(table_ref: str, diag: dict[str, Any]) -> str:
    tree_dt = to_utc_datetime(diag.get("model_trained_at"))
    linear_dt = to_utc_datetime(diag.get("linear_model_trained_at"))
    candidate_dts = [dt for dt in (tree_dt, linear_dt) if dt is not None]
    trained_dt = max(candidate_dts) if candidate_dts else None
    if trained_dt is not None:
        cutoff_expr = f"TIMESTAMP('{trained_dt.strftime('%Y-%m-%d %H:%M:%S+00:00')}')"
        current_pred_cond = f"predicted_at >= {cutoff_expr}"
        stale_pred_cond = f"(predicted_at IS NULL OR predicted_at < {cutoff_expr})"
    else:
        current_pred_cond = "predicted_at IS NOT NULL"
        stale_pred_cond = "FALSE"

    return f"""
    SELECT
      COUNT(*) AS total_rows,
      COUNTIF(in_scope IS TRUE) AS in_scope_rows,
      COUNTIF(in_scope IS NULL) AS untriaged_rows,
      COUNTIF(in_scope IS TRUE AND user_rating IS NOT NULL) AS labeled_rows,
      CAST(MAX(first_seen) AS STRING) AS latest_first_seen,
      COUNTIF(in_scope IS TRUE AND predicted_user_rating IS NOT NULL AND {current_pred_cond}) AS current_predictions,
      COUNTIF(in_scope IS TRUE AND predicted_user_rating IS NOT NULL AND {stale_pred_cond}) AS stale_predictions,
      COUNTIF(in_scope IS TRUE AND predicted_user_rating IS NULL) AS unscored_in_scope,
      COUNTIF(in_scope IS TRUE AND gemini_insights_structured IS NOT NULL AND TRIM(gemini_insights_structured) != '') AS gemini_profiled_in_scope,
      MIN(IF(in_scope IS TRUE, gemini_profiled_at, NULL)) AS oldest_gemini_at,
      MAX(IF(in_scope IS TRUE, gemini_profiled_at, NULL)) AS newest_gemini_at,
      COUNTIF(in_scope IS TRUE AND maps_found IS NOT NULL) AS maps_checked_in_scope,
      MIN(IF(in_scope IS TRUE, maps_lookup_at, NULL)) AS oldest_maps_at,
      MAX(IF(in_scope IS TRUE, maps_lookup_at, NULL)) AS newest_maps_at
    FROM `{table_ref}`
    WHERE fsa_status IS DISTINCT FROM 'delisted'
    """  # noqa: S608


def fetch_system_diagnostics(
    project_id: str,
    dataset_id: str,
    table_id: str,
    model_name: str = "restaurant_preference_model",
    linear_model_name: str | None = None,
    *,
    client: bigquery.Client | None = None,
) -> dict[str, Any]:
    """Fetch live model training metadata, table summary, drift, and weights."""
    resolved_linear_name = linear_model_name or (
        model_name if model_name.endswith("_linear") else f"{model_name}_linear"
    )
    diag: dict[str, Any] = {
        "model_name": model_name,
        "model_trained_at": None,
        "vertex_version": None,
        "model_type": None,
        "feature_count": None,
        "mae": None,
        "r_squared": None,
        "iterations": None,
        "linear_model_name": resolved_linear_name,
        "linear_model_trained_at": None,
        "linear_model_type": None,
        "linear_feature_count": None,
        "linear_mae": None,
        "linear_r_squared": None,
        "table_modified_at": None,
        "table_total_rows": None,
        "feature_importance": [],
        "linear_weights": [],
    }
    try:
        bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    except Exception as e:
        diag["error"] = str(e)
        return diag

    model_ref = f"{project_id}.{dataset_id}.{model_name}"
    linear_model_ref = f"{project_id}.{dataset_id}.{resolved_linear_name}"
    table_ref = f"{project_id}.{dataset_id}.{table_id}"

    _populate_primary_model_diag(bq_client, model_ref, diag)
    _populate_linear_model_diag(bq_client, linear_model_ref, diag)

    try:
        table = bq_client.get_table(table_ref)
        diag["table_modified_at"] = getattr(table, "modified", None)
        diag["table_total_rows"] = getattr(table, "num_rows", None)
    except Exception as e:
        logger.warning("Could not read table metadata for %s: %s", table_ref, e)

    try:
        rows = list(wait_for_job(bq_client.query(_build_drift_summary_sql(table_ref, diag)), timeout=30.0))
        if rows:
            diag.update(dict(rows[0]))
    except Exception as e:
        logger.warning("Could not run diagnostics summary query on %s: %s", table_ref, e)

    if diag.get("model_trained_at") is not None:
        diag["feature_importance"] = ensure_model_feature_importance(
            project_id=project_id,
            dataset_id=dataset_id,
            model_name=model_name,
            model_trained_at=diag.get("model_trained_at"),
            vertex_version=diag.get("vertex_version"),
            client=bq_client,
        )

    if diag.get("linear_model_trained_at") is not None:
        diag["linear_weights"] = ensure_model_linear_weights(
            project_id=project_id,
            dataset_id=dataset_id,
            linear_model_name=resolved_linear_name,
            model_trained_at=diag.get("linear_model_trained_at"),
            client=bq_client,
        )

    return diag
