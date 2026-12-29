"""BQML hybrid preference model training, JIT preflight, and weight caching."""
from __future__ import annotations

import datetime
import logging
from collections.abc import Callable
from typing import Any

from google.cloud import bigquery
from google.cloud.exceptions import GoogleCloudError

from app.core.bq_client import (
    DEFAULT_MODEL_NAME,
    DEFAULT_TABLE_ID,
    make_bq_client,
    wait_for_job,
)
from app.core.model_features import (
    COMPACT_LINEAR_FEATURE_ALIASES,
    TREE_FEATURE_ALIASES,
    brand_dedup_order_sql,
    feature_select_list,
    feature_source_clause,
    linear_stage2_replication_sql,
    normalized_brand_key_sql,
    stage2_training_where_clause,
    tree_top_tier_replication_sql,
)
from app.core.profile_freshness import (
    PreFlightEnrichmentError,
    max_allowed_enrichment_failures,
    needs_gemini_profile,
    needs_maps_lookup,
    verify_post_enrichment_rows,
)
from app.services.diagnostics import (
    ensure_model_feature_importance,
    ensure_model_linear_weights,
)
from app.services.gemini_enrichment import (
    GEMINI_ENRICHMENT_BATCH_SIZE,
    execute_gemini_enrichment,
)
from app.services.maps_enrichment import enrich_restaurants_by_fhrsid
from app.services.postcode_enrichment import enrich_postcodes

logger = logging.getLogger(__name__)

PREFLIGHT_BQ_TIMEOUT_SECONDS = 60.0
LINEAR_MODEL_SUFFIX = "_linear"


def companion_linear_model_name(model_name: str) -> str:
    """Return the companion linear regression model name for a primary model name."""
    if model_name.endswith(LINEAR_MODEL_SUFFIX):
        return model_name
    return f"{model_name}{LINEAR_MODEL_SUFFIX}"


def build_training_select(
    project_id: str,
    dataset_id: str,
    source_table: str,
    extra_predicate: str = "",
    model_family: str = "boosted_tree",
    replicate: bool = True,
) -> str:
    """Construct the deduplicated Stage-2 feature SELECT shared by training and evaluation.

    Uses `ROW_NUMBER() ... WHERE dedup._brand_rn = 1` (never `QUALIFY`, which
    BQML `CREATE MODEL` rejects) so visited always beats desk and active always
    beats delisted for duplicate/superseded brands. Helper columns (`_brand_rn`,
    `_rating_source`, `_rep`) are never projected into the model input schema.
    """
    if model_family == "boosted_tree":
        aliases = TREE_FEATURE_ALIASES
        visited_only = True
        rep_sql = tree_top_tier_replication_sql("dedup")
    elif model_family == "linear_reg":
        aliases = COMPACT_LINEAR_FEATURE_ALIASES
        visited_only = False
        rep_sql = linear_stage2_replication_sql("dedup")
    else:
        raise ValueError(f"Unsupported model_family: {model_family!r}")

    outer_cols = ",\n".join(f"  dedup.{alias}" for alias in aliases)
    brand_partition = (
        f"COALESCE(NULLIF({normalized_brand_key_sql('m')}, ''), CONCAT('__fhrsid_', m.fhrsid))"
    )
    rep_join = (
        f"\nCROSS JOIN UNNEST(GENERATE_ARRAY(1, {rep_sql})) AS _rep"
        if replicate
        else ""
    )
    return f"""
SELECT
{outer_cols}
FROM (
  SELECT
{feature_select_list(model_family=model_family)},
  m.rating_source AS _rating_source,
  ROW_NUMBER() OVER (
    PARTITION BY {brand_partition}
    ORDER BY {brand_dedup_order_sql('m')}
  ) AS _brand_rn
  {feature_source_clause(project_id, dataset_id, source_table)}
  WHERE
    {stage2_training_where_clause('m', 'b', visited_only=visited_only)}
    {extra_predicate}
) AS dedup{rep_join}
WHERE dedup._brand_rn = 1
"""  # noqa: S608


def build_create_model_sql(
    project_id: str,
    dataset_id: str,
    source_table: str,
    full_model_name: str,
    model_family: str = "boosted_tree",
    extra_predicate: str = "",
    register_vertex: bool = True,
) -> str:
    """Construct the ``CREATE OR REPLACE MODEL`` DDL for Option 1 Hybrid training."""
    registry_opt = ",\n      model_registry='vertex_ai'" if register_vertex else ""
    if model_family == "linear_reg":
        options = (
            "model_type='LINEAR_REG',\n"
            "      input_label_cols=['user_rating'],\n"
            "      l2_reg=0.1,\n"
            f"      data_split_method='NO_SPLIT'{registry_opt}"
        )
    elif model_family == "boosted_tree":
        options = (
            "model_type='BOOSTED_TREE_REGRESSOR',\n"
            "      input_label_cols=['user_rating'],\n"
            "      max_tree_depth=2,\n"
            "      min_tree_child_weight=5,\n"
            "      learn_rate=0.08,\n"
            "      subsample=1.0,\n"
            "      colsample_bytree=1.0,\n"
            "      l2_reg=10.0,\n"
            "      num_parallel_tree=1,\n"
            "      max_iterations=30,\n"
            f"      data_split_method='NO_SPLIT'{registry_opt}"
        )
    else:
        raise ValueError(f"Unsupported model_family: {model_family!r}")

    return f"""
    CREATE OR REPLACE MODEL `{full_model_name}`
    OPTIONS(
      {options}
    ) AS
    {build_training_select(project_id, dataset_id, source_table, extra_predicate=extra_predicate, model_family=model_family)}
    """


def _preflight_audit_sql(project_id: str, dataset_id: str, source_table: str) -> str:
    return f"""
        SELECT m.fhrsid, m.postcode, m.maps_lookup_at, m.gemini_profiled_at,
               m.gemini_insights_structured IS NOT NULL AS has_profile,
               m.pillar_dining_pace IS NOT NULL AS has_stage2_pillars,
               (SELECT MIN(d.postcode)
                FROM `{project_id}.{dataset_id}.uk_postcode_demographics` AS d
                WHERE REPLACE(UPPER(m.postcode), ' ', '') = REPLACE(UPPER(d.postcode), ' ', '')
               ) AS d_postcode
        FROM `{source_table}` AS m
        WHERE (m.in_scope = TRUE OR m.in_scope IS NULL)
          AND m.user_rating IS NOT NULL
          AND m.fsa_status IS DISTINCT FROM 'delisted'
          AND (m.pillar_is_sit_down IS TRUE OR m.pillar_is_sit_down IS NULL)
          AND (m.pillar_establishment_type = 'RESTAURANT_DINING' OR m.pillar_establishment_type IS NULL)
          AND (
            SELECT COUNT(DISTINCT b_src.fhrsid)
            FROM `{source_table}` AS b_src
            WHERE {normalized_brand_key_sql('b_src')} = {normalized_brand_key_sql('m')}
              AND {normalized_brand_key_sql('b_src')} != ''
              AND COALESCE(b_src.fsa_status, 'active') = 'active'
          ) < 5
    """  # noqa: S608


def _run_maps_preflight(
    maps_missing: list[str],
    total_rows: int,
    *,
    table_ref: str,
    force_maps: bool,
    maps_max_age_days: int | None,
    maps_cutoff_date: Any | None,
    progress_callback: Callable[[str], None] | None,
    client: bigquery.Client | None = None,
) -> None:
    if not maps_missing:
        if progress_callback:
            progress_callback(
                f"🗺️ Google Maps data: all {total_rows} labeled restaurant(s) are already fresh (0 to regenerate)."
            )
        return

    logger.info("JIT: Found %d labeled restaurants needing Maps data.", len(maps_missing))
    if progress_callback:
        progress_callback(
            f"🗺️ Regenerating Google Maps data for {len(maps_missing)} labeled restaurant(s)..."
        )
    maps_force_regen = bool(
        force_maps or maps_max_age_days is not None or maps_cutoff_date is not None
    )
    maps_kwargs: dict[str, Any] = {"limit": len(maps_missing), "bq_path": table_ref}
    if maps_force_regen:
        maps_kwargs["force_regen"] = True
    if client is not None:
        maps_kwargs["client"] = client
    if progress_callback is not None:
        maps_kwargs["progress_callback"] = progress_callback
    try:
        updated_maps = enrich_restaurants_by_fhrsid(maps_missing, **maps_kwargs)
    except PreFlightEnrichmentError:
        raise
    except Exception as e:
        raise PreFlightEnrichmentError(f"Maps enrichment failed before model training: {e}") from e

    if isinstance(updated_maps, int):
        allowed_maps = max_allowed_enrichment_failures(len(maps_missing))
        shortfall = len(maps_missing) - updated_maps
        if shortfall > allowed_maps:
            raise PreFlightEnrichmentError(
                f"Maps enrichment updated only {updated_maps}/{len(maps_missing)} "
                f"restaurants ({shortfall} unrefreshed, allowed <= {allowed_maps})."
            )


def _run_gemini_preflight(
    project_id: str,
    dataset_id: str,
    table_id: str,
    gemini_missing: list[str],
    total_rows: int,
    progress_callback: Callable[[str], None] | None,
    *,
    client: bigquery.Client | None = None,
) -> None:
    if not gemini_missing:
        if progress_callback:
            progress_callback(
                f"✨ Gemini profiles: all {total_rows} labeled restaurant(s) are already fresh (0 to regenerate)."
            )
        return

    logger.info("JIT: Found %d labeled restaurants needing Gemini insights.", len(gemini_missing))
    if progress_callback:
        progress_callback(
            f"✨ Regenerating Gemini profiles for {len(gemini_missing)} labeled restaurant(s)..."
        )
    gemini_kwargs: dict[str, Any] = {"fhrsids": gemini_missing}
    if client is not None:
        gemini_kwargs["client"] = client
    if progress_callback is not None:
        gemini_kwargs["progress_callback"] = progress_callback
    try:
        gemini_ok = execute_gemini_enrichment(project_id, dataset_id, table_id, **gemini_kwargs)
    except PreFlightEnrichmentError:
        raise
    except Exception as e:
        raise PreFlightEnrichmentError(f"Gemini enrichment failed before model training: {e}") from e
    if gemini_ok is False:
        raise PreFlightEnrichmentError(
            f"Gemini enrichment failed or timed out for {len(gemini_missing)} "
            "labeled restaurant(s); aborting model training."
        )


def _run_postcode_preflight(
    project_id: str,
    dataset_id: str,
    table_id: str,
    postcode_missing: list[str],
    progress_callback: Callable[[str], None] | None,
    *,
    client: bigquery.Client | None = None,
) -> None:
    if not postcode_missing:
        return
    logger.info("JIT: Found labeled restaurants missing postcode demographics.")
    if progress_callback:
        progress_callback(
            f"📮 Enriching UK postcode demographics for {len(postcode_missing)} restaurant(s)..."
        )
    try:
        pc_kwargs: dict[str, Any] = {
            "project_id": project_id,
            "dataset_id": dataset_id,
            "master_table": table_id,
        }
        if client is not None:
            pc_kwargs["client"] = client
        enriched = enrich_postcodes(**pc_kwargs)
        if isinstance(enriched, int) and enriched > 0:
            logger.info("JIT: Enriched %d new postcodes with demographic data.", enriched)
    except PreFlightEnrichmentError:
        raise
    except Exception as e:
        raise PreFlightEnrichmentError(
            f"Postcode demographics enrichment failed before model training: {e}"
        ) from e


def run_jit_preflight(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    table_id: str,
    *,
    force_maps: bool = False,
    maps_max_age_days: int | None = None,
    maps_cutoff_date: Any | None = None,
    force_gemini: bool = False,
    gemini_max_age_days: int | None = None,
    gemini_cutoff_date: Any | None = None,
    refresh_missing_stage2_pillars: bool = False,
    progress_callback: Callable[[str], None] | None = None,
    enrichment_client: bigquery.Client | None = None,
) -> None:
    """Fill in or refresh labeled Stage-2 candidate rows before training on them."""
    source_table = f"{project_id}.{dataset_id}.{table_id}"
    started_at = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=2)

    logger.info("Executing pre-flight JIT check for labeled Stage-2 training examples...")
    if progress_callback:
        progress_callback("🔎 Auditing freshness of labeled Stage-2 training set in BigQuery...")

    check_query = _preflight_audit_sql(project_id, dataset_id, source_table)
    try:
        rows = list(wait_for_job(client.query(check_query), timeout=PREFLIGHT_BQ_TIMEOUT_SECONDS))
    except Exception as e:
        raise PreFlightEnrichmentError(f"Pre-flight BigQuery freshness audit failed or timed out: {e}") from e

    maps_missing = [
        str(row.fhrsid)
        for row in rows
        if needs_maps_lookup(
            row.maps_lookup_at,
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
            row.gemini_profiled_at,
            force=force_gemini,
            max_age_days=gemini_max_age_days,
            cutoff_date=gemini_cutoff_date,
        )
        or (refresh_missing_stage2_pillars and not getattr(row, "has_stage2_pillars", False))
    ]
    postcode_missing = [
        str(row.fhrsid)
        for row in rows
        if getattr(row, "d_postcode", None) is None and getattr(row, "postcode", None) is not None
    ]

    if progress_callback:
        gemini_batches = (len(gemini_missing) + GEMINI_ENRICHMENT_BATCH_SIZE - 1) // GEMINI_ENRICHMENT_BATCH_SIZE
        progress_callback(
            f"📋 Audit complete ({len(rows)} labeled restaurant(s)): "
            f"{len(maps_missing)} Maps lookups · "
            f"{len(gemini_missing)} Gemini profiles ({gemini_batches} batch(es) of {GEMINI_ENRICHMENT_BATCH_SIZE}) · "
            f"{len(postcode_missing)} Postcode lookups."
        )

    _run_maps_preflight(
        maps_missing,
        len(rows),
        table_ref=source_table,
        force_maps=force_maps,
        maps_max_age_days=maps_max_age_days,
        maps_cutoff_date=maps_cutoff_date,
        progress_callback=progress_callback,
        client=enrichment_client,
    )
    _run_gemini_preflight(
        project_id,
        dataset_id,
        table_id,
        gemini_missing,
        len(rows),
        progress_callback,
        client=enrichment_client,
    )
    _run_postcode_preflight(
        project_id,
        dataset_id,
        table_id,
        postcode_missing,
        progress_callback,
        client=enrichment_client,
    )

    if maps_missing or gemini_missing:
        if progress_callback:
            progress_callback("✅ Verifying regenerated profile freshness in BigQuery...")
        try:
            post_rows = list(wait_for_job(client.query(check_query), timeout=PREFLIGHT_BQ_TIMEOUT_SECONDS))
        except StopIteration:
            post_rows = []
        except Exception as e:
            raise PreFlightEnrichmentError(f"Post-enrichment BigQuery verification failed or timed out: {e}") from e

        if post_rows:
            verify_post_enrichment_rows(
                post_rows,
                maps_targeted_fhrsids=maps_missing,
                gemini_targeted_fhrsids=gemini_missing,
                started_at=started_at,
                maps_max_age_days=maps_max_age_days,
                maps_cutoff_date=maps_cutoff_date,
                force_maps=force_maps,
                gemini_max_age_days=gemini_max_age_days,
                gemini_cutoff_date=gemini_cutoff_date,
                force_gemini=force_gemini or refresh_missing_stage2_pillars,
            )


def _materialize_model_weight_tables(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    model_name: str,
    train_companion_linear: bool,
) -> None:
    """Refresh ``model_feature_importance`` and ``model_linear_weights`` after sync training."""
    trained_at: Any = None
    vertex_version: str | None = None
    try:
        model_meta = client.get_model(f"{project_id}.{dataset_id}.{model_name}")
        trained_at = getattr(model_meta, "modified", None) or getattr(model_meta, "created", None)
        labels = getattr(model_meta, "labels", None) or {}
        if isinstance(labels, dict):
            vertex_version = labels.get("vertex_model_version") or getattr(model_meta, "version_id", None)
    except Exception as exc:
        logger.debug("Could not inspect trained model metadata for %s: %s", model_name, exc)

    if trained_at is None:
        trained_at = datetime.datetime.now(datetime.UTC)

    try:
        ensure_model_feature_importance(
            project_id,
            dataset_id,
            model_name=model_name,
            model_trained_at=trained_at,
            vertex_version=vertex_version,
            client=client,
        )
    except Exception as exc:
        logger.warning("Feature importance materialization skipped: %s", exc)

    if train_companion_linear:
        linear_name = companion_linear_model_name(model_name)
        try:
            ensure_model_linear_weights(
                project_id,
                dataset_id,
                linear_model_name=linear_name,
                model_trained_at=trained_at,
                client=client,
            )
        except Exception as exc:
            logger.warning("Linear weights materialization skipped: %s", exc)


def train_model(
    project_id: str,
    dataset_id: str,
    table_id: str,
    model_name: str,
    dry_run: bool = False,
    run_async: bool = False,
    *,
    model_family: str = "boosted_tree",
    train_companion_linear: bool = True,
    force_maps: bool = False,
    maps_max_age_days: int | None = None,
    maps_cutoff_date: Any | None = None,
    force_gemini: bool = False,
    gemini_max_age_days: int | None = None,
    gemini_cutoff_date: Any | None = None,
    refresh_missing_stage2_pillars: bool = False,
    skip_preflight: bool = False,
    progress_callback: Callable[[str], None] | None = None,
    client: bigquery.Client | None = None,
):
    """Construct and execute a BQML model training query."""
    table_id = table_id.strip()
    model_name = model_name.strip()
    if model_family == "linear_reg" and (
        not model_name.lower().endswith(LINEAR_MODEL_SUFFIX)
        or model_name.lower() == LINEAR_MODEL_SUFFIX
    ):
        raise ValueError(
            f"model_family='linear_reg' requires model_name ending with {LINEAR_MODEL_SUFFIX!r} "
            f"(got {model_name!r}) to avoid overwriting the primary boosted-tree model."
        )
    if model_family == "boosted_tree" and model_name.lower().endswith(LINEAR_MODEL_SUFFIX):
        raise ValueError(
            f"model_family='boosted_tree' must not use a {LINEAR_MODEL_SUFFIX!r} model_name "
            f"(got {model_name!r}) to avoid overwriting the companion linear model."
        )
    live_model_names = {
        DEFAULT_MODEL_NAME.lower(),
        companion_linear_model_name(DEFAULT_MODEL_NAME).lower(),
    }
    if table_id.lower() != DEFAULT_TABLE_ID.lower() and model_name.lower() in live_model_names:
        raise ValueError(
            f"Refusing to train live model name {model_name!r} on non-default table {table_id!r}; "
            "pass a separate model_name."
        )

    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    full_model_name = f"{project_id}.{dataset_id}.{model_name}"
    source_table = f"{project_id}.{dataset_id}.{table_id}"

    if not dry_run and not skip_preflight:
        run_jit_preflight(
            bq_client,
            project_id,
            dataset_id,
            table_id,
            force_maps=force_maps,
            maps_max_age_days=maps_max_age_days,
            maps_cutoff_date=maps_cutoff_date,
            force_gemini=force_gemini,
            gemini_max_age_days=gemini_max_age_days,
            gemini_cutoff_date=gemini_cutoff_date,
            refresh_missing_stage2_pillars=refresh_missing_stage2_pillars,
            progress_callback=progress_callback,
            enrichment_client=client,
        )

    tree_query = build_create_model_sql(
        project_id, dataset_id, source_table, full_model_name, model_family=model_family
    )
    should_train_companion = train_companion_linear and model_family == "boosted_tree"
    if should_train_companion:
        linear_model_name = companion_linear_model_name(model_name)
        linear_query = build_create_model_sql(
            project_id,
            dataset_id,
            source_table,
            f"{project_id}.{dataset_id}.{linear_model_name}",
            model_family="linear_reg",
            register_vertex=False,
        )
        query = f"{linear_query.strip()};\n{tree_query.strip()}"
    else:
        query = tree_query

    if dry_run:
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        query_job = bq_client.query(query, job_config=job_config)
        logger.info("This query will process %s bytes.", query_job.total_bytes_processed)
        return query_job.total_bytes_processed

    if progress_callback:
        progress_callback(f"🚀 Submitting BQML {model_family} training job...")
    try:
        query_job = bq_client.query(query)
        if run_async:
            logger.info("Started async model training. Job ID: %s", query_job.job_id)
            return query_job.job_id

        query_job.result()
        logger.info("Model %s trained successfully.", full_model_name)
        from app.services.ml_prediction import rescore_all_in_scope_predictions

        rescore_all_in_scope_predictions(
            project_id=project_id,
            dataset_id=dataset_id,
            table_id=table_id,
            model_name=model_name,
            client=bq_client,
            progress_callback=progress_callback,
        )
        if table_id == DEFAULT_TABLE_ID and model_name == DEFAULT_MODEL_NAME:
            _materialize_model_weight_tables(
                bq_client,
                project_id,
                dataset_id,
                model_name,
                train_companion_linear=should_train_companion,
            )
        return query_job.job_id
    except GoogleCloudError as e:
        logger.error("BigQuery execution failed: %s", e)
        raise
    except Exception as e:
        logger.error("An unexpected error occurred: %s", e)
        raise


def training_job_status(
    project_id: str,
    dataset_id: str,
    job_id: str,
    *,
    client: bigquery.Client | None = None,
) -> dict:
    """Look up a training job started earlier by ``train_model(run_async=True)``."""
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    location = bq_client.get_dataset(f"{project_id}.{dataset_id}").location
    job = bq_client.get_job(job_id, location=location)
    failure = job.error_result or {}
    return {"state": job.state, "error": failure.get("message") or None}
