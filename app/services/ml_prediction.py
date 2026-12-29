"""Two-Stage Hurdle prediction pipeline using Hybrid BQML ``ML.PREDICT``."""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from google.cloud import bigquery

from app.core.bq_client import make_bq_client, wait_for_job
from app.core.model_features import (
    feature_select_list,
    feature_source_clause,
    is_stage1_gated_sql,
    stage1_deterministic_score_sql,
)
from app.core.profile_freshness import (
    GEMINI_PROFILE_MAX_AGE_DAYS,
    max_allowed_enrichment_failures,
    needs_gemini_profile,
    needs_maps_lookup,
)
from app.services.gemini_enrichment import (
    GEMINI_ENRICHMENT_BATCH_SIZE,
    execute_gemini_enrichment,
)
from app.services.maps_enrichment import enrich_restaurants_by_fhrsid
from app.services.postcode_enrichment import enrich_postcodes

logger = logging.getLogger(__name__)

PREDICTION_BQ_TIMEOUT_SECONDS = 180.0
HYBRID_TREE_WEIGHT = 0.5
HYBRID_LINEAR_WEIGHT = 0.5
LINEAR_MODEL_SUFFIX = "_linear"


def build_prediction_input_select(
    project_id: str,
    dataset_id: str,
    table_ref: str,
    id_list_str: str | None = None,
) -> str:
    """Build the ``ML.PREDICT`` input SELECT (byte-identical features to training)."""
    where_clause = (
        f"WHERE m.fhrsid IN ({id_list_str}) "
        "AND m.gemini_insights_structured IS NOT NULL "
        "AND m.fsa_status IS DISTINCT FROM 'delisted'"
        if id_list_str
        else (
            "WHERE (m.in_scope = TRUE OR m.in_scope IS NULL) "
            "AND m.gemini_insights_structured IS NOT NULL "
            "AND m.fsa_status IS DISTINCT FROM 'delisted'"
        )
    )
    return f'''          SELECT
            m.fhrsid,
            {is_stage1_gated_sql('m', 'b')} AS _is_stage1_gated,
            {stage1_deterministic_score_sql('m')} AS _stage1_capped_score,
{feature_select_list(model_family='boosted_tree')}
{feature_source_clause(project_id, dataset_id, table_ref)}
          {where_clause}'''


def build_hybrid_merge_query(
    project_id: str,
    dataset_id: str,
    table_ref: str,
    model_ref: str,
    linear_model_ref: str,
    id_list_str: str | None = None,
) -> str:
    """Construct Hybrid Ensemble ``MERGE`` combining Boosted Tree and Companion Linear."""
    return f'''
    MERGE `{table_ref}` T
    USING (
      WITH input_features AS (
{build_prediction_input_select(project_id, dataset_id, table_ref, id_list_str)}
      ),
      tree_preds AS (
        SELECT
          fhrsid,
          _is_stage1_gated,
          _stage1_capped_score,
          predicted_user_rating AS tree_pred
        FROM ML.PREDICT(MODEL `{model_ref}`, TABLE input_features)
      ),
      lin_preds AS (
        SELECT
          fhrsid,
          predicted_user_rating AS lin_pred
        FROM ML.PREDICT(MODEL `{linear_model_ref}`, TABLE input_features)
      )
      SELECT
        t.fhrsid,
        t._is_stage1_gated,
        t._stage1_capped_score,
        t.tree_pred,
        l.lin_pred,
        ({HYBRID_TREE_WEIGHT} * t.tree_pred + {HYBRID_LINEAR_WEIGHT} * l.lin_pred) AS predicted_user_rating
      FROM tree_preds AS t
      JOIN lin_preds AS l USING (fhrsid)
    ) S
    ON T.fhrsid = S.fhrsid
    WHEN MATCHED THEN
      UPDATE SET
        predicted_user_rating = IF(
          S._is_stage1_gated,
          S._stage1_capped_score,
          ROUND(LEAST(6.0, GREATEST(1.0, S.predicted_user_rating)), 2)
        ),
        tree_pred = IF(
          S._is_stage1_gated,
          S._stage1_capped_score,
          ROUND(LEAST(6.0, GREATEST(1.0, COALESCE(S.tree_pred, S.lin_pred, 3.5))), 2)
        ),
        lin_pred = IF(
          S._is_stage1_gated,
          S._stage1_capped_score,
          ROUND(LEAST(6.0, GREATEST(1.0, COALESCE(S.lin_pred, S.tree_pred, 3.5))), 2)
        ),
        predicted_at = CURRENT_TIMESTAMP()
    '''  # noqa: S608


def build_find_query(
    project_id: str,
    dataset_id: str,
    table_id: str,
    target_fhrsids: list[str] | None = None,
    limit: int = 50,
) -> str:
    """Build the query selecting target rows and freshness audit columns."""
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    projection = f'''
            SELECT m.fhrsid, m.postcode, m.maps_lookup_at, m.gemini_profiled_at,
                   m.gemini_insights_structured IS NOT NULL AS has_profile,
                   (SELECT MIN(d.postcode)
                    FROM `{project_id}.{dataset_id}.uk_postcode_demographics` AS d
                    WHERE REPLACE(UPPER(m.postcode), ' ', '') = REPLACE(UPPER(d.postcode), ' ', '')
                   ) AS d_postcode
            FROM `{table_ref}` AS m'''  # noqa: S608

    if target_fhrsids:
        escaped_target_ids = [fid.replace("'", "''") for fid in target_fhrsids]
        target_ids_str = ", ".join([f"'{fid}'" for fid in escaped_target_ids])
        return f'''{projection}
            WHERE m.fhrsid IN ({target_ids_str})
              AND m.fsa_status IS DISTINCT FROM 'delisted'
        '''
    return f'''{projection}
            WHERE (m.in_scope = TRUE OR m.in_scope IS NULL) AND m.user_rating IS NULL AND (m.predicted_user_rating IS NULL OR m.gemini_insights_structured IS NULL) AND m.BusinessName IS NOT NULL AND m.fsa_status IS DISTINCT FROM 'delisted'
            LIMIT {limit}
        '''


def split_enrichment_targets(
    rows,
    force_maps: bool = False,
    force_gemini: bool = False,
    *,
    maps_max_age_days: int | None = None,
    maps_cutoff_date: Any | None = None,
    gemini_max_age_days: int | None = GEMINI_PROFILE_MAX_AGE_DAYS,
    gemini_cutoff_date: Any | None = None,
) -> dict:
    """Classify which target rows need Maps, Gemini, or Postcode enrichment."""
    fhrsids = [str(row.fhrsid) for row in rows]
    maps_missing = [
        str(row.fhrsid)
        for row in rows
        if needs_maps_lookup(
            getattr(row, "maps_lookup_at", None),
            force=force_maps,
            max_age_days=maps_max_age_days,
            cutoff_date=maps_cutoff_date,
        )
    ]
    gemini_missing = [
        str(row.fhrsid)
        for row in rows
        if needs_gemini_profile(
            row.has_profile,
            getattr(row, "gemini_profiled_at", None),
            force=force_gemini,
            max_age_days=gemini_max_age_days,
            cutoff_date=gemini_cutoff_date,
        )
    ]
    postcodes_missing = [
        str(row.fhrsid)
        for row in rows
        if getattr(row, "d_postcode", None) is None and getattr(row, "postcode", None) is not None
    ]

    return {
        "fhrsids": fhrsids,
        "maps": maps_missing,
        "gemini": gemini_missing,
        "postcodes": postcodes_missing,
        "never_profiled": sum(1 for row in rows if not row.has_profile),
        "never_looked_up_maps": sum(1 for row in rows if getattr(row, "maps_lookup_at", None) is None),
    }


def _run_maps_step(
    maps_missing: list[str],
    total_target: int,
    never_maps: int,
    *,
    table_ref: str,
    force_maps: bool,
    maps_max_age_days: int | None,
    maps_cutoff_date: Any | None,
    progress_callback: Callable[[str], None] | None,
    client: bigquery.Client | None = None,
) -> str | None:
    if not maps_missing:
        if progress_callback:
            progress_callback(
                f"🗺️ Google Maps data: all {total_target} target restaurant(s) are already fresh (0 to regenerate)."
            )
        return None

    refreshed_maps = len(maps_missing) - min(never_maps, len(maps_missing))
    logger.info(
        "Running maps enrichment for %d restaurants (%d never looked up, %d stale/forced).",
        len(maps_missing),
        never_maps,
        refreshed_maps,
    )
    if progress_callback:
        progress_callback(
            f"🗺️ Regenerating Google Maps data for {len(maps_missing)} restaurant(s) "
            f"({never_maps} missing, {refreshed_maps} stale/forced)..."
        )
    maps_force_regen = bool(force_maps or maps_max_age_days is not None or maps_cutoff_date is not None)
    maps_kwargs: dict[str, Any] = {
        "limit": len(maps_missing),
        "force_regen": maps_force_regen,
        "bq_path": table_ref,
    }
    if client is not None:
        maps_kwargs["client"] = client
    if progress_callback is not None:
        maps_kwargs["progress_callback"] = progress_callback
    try:
        updated_maps = enrich_restaurants_by_fhrsid(maps_missing, **maps_kwargs)
    except Exception as e:
        logger.error("Maps Auto-enrichment failed: %s", e)
        return f"Pre-prediction Maps enrichment failed: {e}"

    if isinstance(updated_maps, int):
        allowed_maps = max_allowed_enrichment_failures(len(maps_missing))
        shortfall = len(maps_missing) - updated_maps
        if shortfall > allowed_maps:
            msg = (
                f"Pre-prediction Maps enrichment updated only {updated_maps}/{len(maps_missing)} "
                f"restaurants ({shortfall} unrefreshed, allowed <= {allowed_maps})."
            )
            logger.error(msg)
            return msg
    return None


def _run_gemini_step(
    project_id: str,
    dataset_id: str,
    table_id: str,
    gemini_missing: list[str],
    total_target: int,
    never_profiled: int,
    progress_callback: Callable[[str], None] | None,
    *,
    client: bigquery.Client | None = None,
) -> str | None:
    if not gemini_missing:
        if progress_callback:
            progress_callback(
                f"✨ Gemini profiles: all {total_target} target restaurant(s) are already fresh (0 to regenerate)."
            )
        return None

    refreshed = len(gemini_missing) - min(never_profiled, len(gemini_missing))
    gemini_batches = (len(gemini_missing) + GEMINI_ENRICHMENT_BATCH_SIZE - 1) // GEMINI_ENRICHMENT_BATCH_SIZE
    logger.info(
        "Running Gemini enrichment for %d restaurants (%d never profiled, %d stale/forced).",
        len(gemini_missing),
        never_profiled,
        refreshed,
    )
    if progress_callback:
        progress_callback(
            f"✨ Regenerating Gemini profiles for {len(gemini_missing)} restaurant(s) "
            f"across {gemini_batches} batch(es) ({never_profiled} missing, {refreshed} stale/forced)..."
        )
    gemini_kwargs: dict[str, Any] = {"fhrsids": gemini_missing}
    if client is not None:
        gemini_kwargs["client"] = client
    if progress_callback is not None:
        gemini_kwargs["progress_callback"] = progress_callback
    try:
        gemini_ok = execute_gemini_enrichment(project_id, dataset_id, table_id, **gemini_kwargs)
    except Exception as e:
        logger.error("Gemini Auto-enrichment failed: %s", e)
        return f"Pre-prediction Gemini enrichment failed: {e}"
    if gemini_ok is False:
        msg = f"Pre-prediction Gemini enrichment failed or timed out for {len(gemini_missing)} restaurant(s)."
        logger.error(msg)
        return msg
    return None


def _run_postcodes_step(
    project_id: str,
    dataset_id: str,
    table_id: str,
    postcodes_missing: list[str],
    progress_callback: Callable[[str], None] | None,
    *,
    client: bigquery.Client | None = None,
) -> str | None:
    if not postcodes_missing:
        return None
    logger.info("Running Postcode Demographics enrichment for %d restaurants.", len(postcodes_missing))
    if progress_callback:
        progress_callback(
            f"📮 Enriching UK postcode demographics for {len(postcodes_missing)} restaurant(s)..."
        )
    try:
        pc_kwargs: dict[str, Any] = {
            "project_id": project_id,
            "dataset_id": dataset_id,
            "master_table": table_id,
        }
        if client is not None:
            pc_kwargs["client"] = client
        enrich_postcodes(**pc_kwargs)
    except Exception as e:
        logger.error("Postcode Demographics Auto-enrichment failed: %s", e)
        return f"Pre-prediction Postcode enrichment failed: {e}"
    return None


def generate_predictions(
    project_id: str,
    dataset_id: str,
    table_id: str,
    model_name: str,
    limit: int = 50,
    target_fhrsids: list[str] | None = None,
    force_maps: bool = False,
    force_gemini: bool = False,
    *,
    maps_max_age_days: int | None = None,
    maps_cutoff_date: Any | None = None,
    gemini_max_age_days: int | None = GEMINI_PROFILE_MAX_AGE_DAYS,
    gemini_cutoff_date: Any | None = None,
    progress_callback: Callable[[str], None] | None = None,
    client: bigquery.Client | None = None,
) -> tuple[bool, str]:
    """Run JIT Maps/Gemini/Postcode enrichment followed by Hybrid BQML scoring."""
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    model_ref = f"{project_id}.{dataset_id}.{model_name}"

    if progress_callback:
        progress_callback("🔎 Auditing freshness of target prediction batch...")

    find_query = build_find_query(project_id, dataset_id, table_id, target_fhrsids=target_fhrsids, limit=limit)
    try:
        rows = list(wait_for_job(bq_client.query(find_query), timeout=PREDICTION_BQ_TIMEOUT_SECONDS))
        split = split_enrichment_targets(
            rows,
            force_maps=force_maps,
            force_gemini=force_gemini,
            maps_max_age_days=maps_max_age_days,
            maps_cutoff_date=maps_cutoff_date,
            gemini_max_age_days=gemini_max_age_days,
            gemini_cutoff_date=gemini_cutoff_date,
        )
    except Exception as e:
        logger.error("Error finding target batch: %s", e)
        return False, f"Failed to identify target batch: {e}"

    fhrsids = split["fhrsids"]
    if not fhrsids:
        return True, "No pending restaurants require predictions."

    if progress_callback:
        gem_batches = (
            len(split["gemini"]) + GEMINI_ENRICHMENT_BATCH_SIZE - 1
        ) // GEMINI_ENRICHMENT_BATCH_SIZE
        progress_callback(
            f"📋 Audit complete ({len(fhrsids)} target restaurant(s)): "
            f"{len(split['maps'])} Maps lookups · "
            f"{len(split['gemini'])} Gemini profiles ({gem_batches} batch(es) of {GEMINI_ENRICHMENT_BATCH_SIZE}) · "
            f"{len(split['postcodes'])} Postcode lookups."
        )

    maps_err = _run_maps_step(
        split["maps"],
        len(fhrsids),
        split["never_looked_up_maps"],
        table_ref=table_ref,
        force_maps=force_maps,
        maps_max_age_days=maps_max_age_days,
        maps_cutoff_date=maps_cutoff_date,
        progress_callback=progress_callback,
        client=client,
    )
    if maps_err:
        return False, maps_err

    gemini_err = _run_gemini_step(
        project_id,
        dataset_id,
        table_id,
        split["gemini"],
        len(fhrsids),
        split["never_profiled"],
        progress_callback,
        client=client,
    )
    if gemini_err:
        return False, gemini_err

    pc_err = _run_postcodes_step(
        project_id,
        dataset_id,
        table_id,
        split["postcodes"],
        progress_callback,
        client=client,
    )
    if pc_err:
        return False, pc_err

    if progress_callback:
        progress_callback(f"⚡ Scoring {len(fhrsids)} restaurant(s) via BigQuery ML.PREDICT...")

    escaped_ids = [fid.replace("'", "''") for fid in fhrsids]
    id_list_str = ", ".join([f"'{fid}'" for fid in escaped_ids])
    linear_model_name = (
        model_name if model_name.endswith(LINEAR_MODEL_SUFFIX) else f"{model_name}{LINEAR_MODEL_SUFFIX}"
    )
    predict_query = build_hybrid_merge_query(
        project_id,
        dataset_id,
        table_ref,
        model_ref,
        f"{project_id}.{dataset_id}.{linear_model_name}",
        id_list_str,
    )

    try:
        job = bq_client.query(predict_query)
        wait_for_job(job, timeout=PREDICTION_BQ_TIMEOUT_SECONDS)
        updated_rows = job.num_dml_affected_rows
        if progress_callback:
            progress_callback(f"✅ Scored and updated {updated_rows} restaurant(s) in BigQuery.")
        return True, f"Successfully predicted ratings for {updated_rows} restaurants."
    except Exception as e:
        logger.error("Prediction failed: %s", e)
        return False, f"Prediction failed: {e}"


def rescore_all_in_scope_predictions(
    project_id: str,
    dataset_id: str,
    table_id: str,
    model_name: str = "restaurant_preference_model",
    client: bigquery.Client | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> int:
    """Execute pure-BQML ``build_hybrid_merge_query`` across all profiled in-scope rows."""
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    base_model_name = (
        model_name[: -len(LINEAR_MODEL_SUFFIX)] if model_name.endswith(LINEAR_MODEL_SUFFIX) else model_name
    )
    model_ref = f"{project_id}.{dataset_id}.{base_model_name}"
    linear_model_ref = f"{project_id}.{dataset_id}.{base_model_name}{LINEAR_MODEL_SUFFIX}"

    if progress_callback:
        progress_callback("⚡ Rescoring all profiled in-scope restaurants via Hybrid BQML ML.PREDICT...")

    merge_sql = build_hybrid_merge_query(
        project_id=project_id,
        dataset_id=dataset_id,
        table_ref=table_ref,
        model_ref=model_ref,
        linear_model_ref=linear_model_ref,
        id_list_str=None,
    )
    job = bq_client.query(merge_sql)
    wait_for_job(job, timeout=PREDICTION_BQ_TIMEOUT_SECONDS)
    raw_affected = getattr(job, "num_dml_affected_rows", 0)
    updated_rows = int(raw_affected) if isinstance(raw_affected, (int, float)) else 0
    logger.info("Rescored %d in-scope restaurants against %s + %s.", updated_rows, model_ref, linear_model_ref)
    if progress_callback:
        progress_callback(
            f"✅ Rescored {updated_rows:,} restaurant(s) in BigQuery (`predicted_user_rating`, `tree_pred`, `lin_pred`)."
        )
    return updated_rows
