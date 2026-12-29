"""Leak-free K-fold brand-grouped BigQuery ML evaluation harness.

Trains throwaway `eval_holdout_f*` models (never `restaurant_preference_model*`,
never registered in Vertex AI) across `modulus` deterministic brand-grouped
folds (`FARM_FINGERPRINT(brand_key) MOD modulus`), scores the **exact same
deduplicated visited Stage-2 brands** out of fold for every model, and computes
pooled ranking and error metrics in pure Python using exact average ranks:

- `hybrid_ensemble`: 50/50 blend of Option 1's boosted tree and compact linear
- `boosted_tree`: visited-only top-weighted depth-2 tree (13 clean features)
- `linear_reg`: Stage-2 4:1 compact 5-feature linear model
- `match_score`: fitted 1-feature linear baseline on `match_score`
- `mean_baseline`: fold training-mean constant baseline

Usage:
    python -m scripts.evaluate_model             # dry-run SQL + byte estimates
    python -m scripts.evaluate_model --execute   # run 5-fold CV, log metrics, clean up
"""
from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from google.cloud import bigquery

from app.core.bq_client import DEFAULT_MODEL_NAME, make_bq_client, wait_for_job
from app.core.model_features import (
    brand_dedup_order_sql,
    feature_select_list,
    feature_source_clause,
    normalized_brand_key_sql,
    stage2_training_where_clause,
)
from app.services.bqml_training import build_create_model_sql
from app.services.ml_prediction import HYBRID_LINEAR_WEIGHT, HYBRID_TREE_WEIGHT

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PROJECT_ID = "filipegracio-ai-learning"
DEFAULT_DATASET_ID = "filipegracio_fsa_restaurants"
DEFAULT_TABLE_ID = "fsa_master"

DEFAULT_HOLDOUT_MODULUS = 5
MODEL_PREFIX = "eval_holdout"


def split_predicate(modulus: int, bucket: int, holdout: bool, alias: str = "m") -> str:
    """Deterministic brand-grouped train/holdout carve appended to WHERE."""
    operator = "=" if holdout else "!="
    brand_expr = normalized_brand_key_sql(alias)
    return (
        f"AND ABS(MOD(FARM_FINGERPRINT({brand_expr}), {modulus})) "
        f"{operator} {bucket}"
    )


def fold_model_names(bucket: int, prefix: str = MODEL_PREFIX) -> dict[str, str]:
    """Return throwaway model names for a single CV fold."""
    base = f"{prefix}_f{bucket}"
    return {
        "tree": f"{base}_boosted_tree",
        "linear": f"{base}_linear_reg",
        "match": f"{base}_match_score",
    }


def _dedup_visited_stage2_subquery(
    project_id: str,
    dataset_id: str,
    source_table: str,
    predicate: str,
    include_meta: bool = False,
) -> str:
    brand_expr = normalized_brand_key_sql("m")
    brand_partition = f"COALESCE(NULLIF({brand_expr}, ''), CONCAT('__fhrsid_', m.fhrsid))"
    meta_cols = (
        f"  m.fhrsid,\n  {brand_expr} AS brand_key,\n  m.businessname,\n"
        if include_meta
        else ""
    )
    return f"""SELECT
{meta_cols}{feature_select_list(model_family='boosted_tree')},
  ROW_NUMBER() OVER (
    PARTITION BY {brand_partition}
    ORDER BY {brand_dedup_order_sql('m')}
  ) AS _brand_rn
{feature_source_clause(project_id, dataset_id, source_table)}
WHERE
  {stage2_training_where_clause('m', 'b', visited_only=True)}
  {predicate}"""


def build_boosted_tree_model_sql(
    project_id: str,
    dataset_id: str,
    source_table: str,
    model_name: str,
    predicate: str,
) -> str:
    """Option 1 boosted tree trained on the fold's training split (no Vertex registry)."""
    full_model_name = f"{project_id}.{dataset_id}.{model_name}"
    return build_create_model_sql(
        project_id,
        dataset_id,
        source_table,
        full_model_name,
        model_family="boosted_tree",
        extra_predicate=predicate,
        register_vertex=False,
    ).strip()


def build_linear_reg_model_sql(
    project_id: str,
    dataset_id: str,
    source_table: str,
    model_name: str,
    predicate: str,
) -> str:
    """Option 1 compact 5-feature linear model trained on the fold's training split."""
    full_model_name = f"{project_id}.{dataset_id}.{model_name}"
    return build_create_model_sql(
        project_id,
        dataset_id,
        source_table,
        full_model_name,
        model_family="linear_reg",
        extra_predicate=predicate,
        register_vertex=False,
    ).strip()


def build_match_score_model_sql(
    project_id: str,
    dataset_id: str,
    source_table: str,
    model_name: str,
    predicate: str,
) -> str:
    """No-ML baseline: `match_score` fitted on deduplicated visited Stage-2 brands."""
    inner = _dedup_visited_stage2_subquery(project_id, dataset_id, source_table, predicate)
    return f"""CREATE OR REPLACE MODEL `{project_id}.{dataset_id}.{model_name}`
OPTIONS(
  model_type='LINEAR_REG',
  input_label_cols=['user_rating'],
  data_split_method='NO_SPLIT'
) AS
SELECT
  dedup.user_rating,
  COALESCE(dedup.match_score, 0.0) AS match_score
FROM (
{inner}
) AS dedup
WHERE dedup._brand_rn = 1"""  # noqa: S608


def build_fold_predictions_sql(
    project_id: str,
    dataset_id: str,
    source_table: str,
    tree_model: str,
    linear_model: str,
    match_model: str,
    train_predicate: str,
    holdout_predicate: str,
) -> str:
    """Score every deduplicated visited Stage-2 holdout brand across all models."""
    holdout_inner = _dedup_visited_stage2_subquery(
        project_id, dataset_id, source_table, holdout_predicate, include_meta=True
    )
    train_inner = _dedup_visited_stage2_subquery(
        project_id, dataset_id, source_table, train_predicate, include_meta=False
    )
    return f"""WITH holdout_rows AS (
  SELECT * EXCEPT(_brand_rn)
  FROM (
{holdout_inner}
  )
  WHERE _brand_rn = 1
),
train_mean AS (
  SELECT AVG(user_rating) AS mu
  FROM (
{train_inner}
  )
  WHERE _brand_rn = 1
),
tree_preds AS (
  SELECT fhrsid, brand_key, businessname, user_rating, match_score,
         predicted_user_rating AS tree_pred
  FROM ML.PREDICT(MODEL `{project_id}.{dataset_id}.{tree_model}`, TABLE holdout_rows)
),
lin_preds AS (
  SELECT fhrsid, predicted_user_rating AS lin_pred
  FROM ML.PREDICT(MODEL `{project_id}.{dataset_id}.{linear_model}`, TABLE holdout_rows)
),
match_preds AS (
  SELECT fhrsid, predicted_user_rating AS match_pred
  FROM ML.PREDICT(
    MODEL `{project_id}.{dataset_id}.{match_model}`,
    (SELECT fhrsid, COALESCE(match_score, 0.0) AS match_score FROM holdout_rows)
  )
)
SELECT
  t.fhrsid,
  t.brand_key,
  t.businessname,
  CAST(t.user_rating AS FLOAT64) AS user_rating,
  CAST(t.match_score AS FLOAT64) AS match_score,
  ROUND(LEAST(6.0, GREATEST(1.0, t.tree_pred)), 4) AS pred_tree,
  ROUND(LEAST(6.0, GREATEST(1.0, l.lin_pred)), 4) AS pred_lin,
  ROUND(LEAST(6.0, GREATEST(1.0, {HYBRID_TREE_WEIGHT} * t.tree_pred + {HYBRID_LINEAR_WEIGHT} * l.lin_pred)), 4) AS pred_ens,
  ROUND(LEAST(6.0, GREATEST(1.0, mp.match_pred)), 4) AS pred_match,
  ROUND(CAST((SELECT mu FROM train_mean) AS FLOAT64), 4) AS train_mean
FROM tree_preds AS t
JOIN lin_preds AS l USING (fhrsid)
JOIN match_preds AS mp USING (fhrsid)
ORDER BY t.fhrsid"""  # noqa: S608


def build_linear_weights_sql(project_id: str, dataset_id: str, linear_model: str) -> str:
    """Standardized weights for fold-0 calibration inspection."""
    return (
        f"SELECT processed_input, ROUND(CAST(weight AS FLOAT64), 4) AS standardized_weight "  # noqa: S608
        f"FROM ML.WEIGHTS(MODEL `{project_id}.{dataset_id}.{linear_model}`, STRUCT(TRUE AS standardize)) "
        f"ORDER BY IF(processed_input = '__INTERCEPT__', 1, 0), ABS(weight) DESC"
    )


def build_feature_importance_sql(project_id: str, dataset_id: str, tree_model: str) -> str:
    """Boosted-tree feature importance for fold-0 inspection."""
    return (
        f"SELECT feature, importance_weight, ROUND(CAST(importance_gain AS FLOAT64), 4) AS importance_gain, "  # noqa: S608
        f"ROUND(100.0 * SAFE_DIVIDE(importance_gain, SUM(importance_gain) OVER ()), 2) AS gain_pct "
        f"FROM ML.FEATURE_IMPORTANCE(MODEL `{project_id}.{dataset_id}.{tree_model}`) "
        f"ORDER BY importance_gain DESC"
    )


def build_drop_model_sql(project_id: str, dataset_id: str, model_name: str) -> str:
    """Safely drop a throwaway `eval_holdout_*` model (refuses production names)."""
    if model_name.lower().startswith(DEFAULT_MODEL_NAME.lower()) or not model_name.startswith(
        MODEL_PREFIX
    ):
        raise ValueError(f"Refusing to drop non-evaluation model {model_name!r}")
    return f"DROP MODEL IF EXISTS `{project_id}.{dataset_id}.{model_name}`"


def build_simple_split_sizes_sql(
    project_id: str,
    dataset_id: str,
    source_table: str,
    modulus: int,
) -> str:
    """Clean deduplicated visited Stage-2 brand count and tier mix per fold bucket."""
    brand_expr = normalized_brand_key_sql("m")
    brand_partition = f"COALESCE(NULLIF({brand_expr}, ''), CONCAT('__fhrsid_', m.fhrsid))"
    return f"""SELECT
  ABS(MOD(FARM_FINGERPRINT(brand_key), {modulus})) AS fold_bucket,
  COUNT(*) AS visited_brands,
  COUNTIF(user_rating >= 5) AS gems_5_6,
  ROUND(AVG(user_rating), 3) AS mean_rating
FROM (
  SELECT
    {brand_expr} AS brand_key,
    CAST(m.user_rating AS FLOAT64) AS user_rating,
    ROW_NUMBER() OVER (
      PARTITION BY {brand_partition}
      ORDER BY {brand_dedup_order_sql('m')}
    ) AS _brand_rn
  {feature_source_clause(project_id, dataset_id, source_table)}
  WHERE {stage2_training_where_clause('m', 'b', visited_only=True)}
)
WHERE _brand_rn = 1
GROUP BY fold_bucket
ORDER BY fold_bucket"""  # noqa: S608


def _dcg(gains: np.ndarray) -> float:
    if len(gains) == 0:
        return 0.0
    return float(np.sum(gains / np.log2(np.arange(2, len(gains) + 2))))


def compute_ranking_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    k: int = 10,
) -> dict[str, float]:
    """Compute exact average-rank Spearman, tie-unbiased expected NDCG@k (exp & top),
    Top-k hits/bad, MAE, and RMSE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError(f"Mismatched or empty metric vectors: {len(yt)} vs {len(yp)}")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Non-finite values in y_true or y_pred")

    k_eff = min(k, len(yt))
    ideal = np.sort(yt)[::-1][:k_eff]
    # Exact tie-unbiased expectation: every tied group shares the average discount/gain of its ranks.
    discounts = 1.0 / np.log2(np.arange(2, len(yt) + 2))
    gains_exp_all = (2.0 ** (yt - 1.0)) - 1.0
    gains_top_all = np.square(np.maximum(0.0, yt - 3.0))
    order = np.argsort(-yp, kind="mergesort")
    yp_sorted = yp[order]
    exp_dcg_exp = 0.0
    exp_dcg_top = 0.0
    exp_hit = 0.0
    exp_sum_y = 0.0
    exp_bad = 0.0
    pos = 0
    while pos < len(order) and pos < k_eff:
        end = pos + 1
        while end < len(order) and yp_sorted[end] == yp_sorted[pos]:
            end += 1
        grp = order[pos:end]
        take = min(end, k_eff) - pos
        grp_disc_sum = float(np.sum(discounts[pos : pos + take]))
        exp_dcg_exp += grp_disc_sum * float(np.mean(gains_exp_all[grp]))
        exp_dcg_top += grp_disc_sum * float(np.mean(gains_top_all[grp]))
        exp_hit += take * float(np.mean(yt[grp] >= 5.0))
        exp_sum_y += take * float(np.mean(yt[grp]))
        exp_bad += take * float(np.mean(yt[grp] <= 3.0))
        pos = end

    idcg_exp = _dcg((2.0 ** (ideal - 1.0)) - 1.0)
    ndcg_exp = 0.0 if idcg_exp == 0.0 else exp_dcg_exp / idcg_exp
    idcg_top = _dcg(np.square(np.maximum(0.0, ideal - 3.0)))
    ndcg_top = 0.0 if idcg_top == 0.0 else exp_dcg_top / idcg_top

    if np.std(yp) < 1e-12 or np.std(yt) < 1e-12:
        spearman = 0.0
    else:
        r_true = pd.Series(yt).rank(method="average")
        r_pred = pd.Series(yp).rank(method="average")
        corr = r_true.corr(r_pred)
        spearman = 0.0 if pd.isna(corr) else float(corr)

    errs = yt - yp
    return {
        "n": len(yt),
        f"ndcg{k}_exp": round(ndcg_exp, 4),
        f"ndcg{k}_top": round(ndcg_top, 4),
        f"hit{k}": round(exp_hit, 2),
        f"top{k}_avg": round(exp_sum_y / k_eff, 3),
        f"top{k}_bad": round(exp_bad, 2),
        "spearman": round(spearman, 4),
        "mae": round(float(np.mean(np.abs(errs))), 4),
        "rmse": round(float(np.sqrt(np.mean(np.square(errs)))), 4),
    }


def summarize_oof_predictions(oof_rows: list[dict[str, Any]], k: int = 10) -> dict[str, dict[str, float]]:
    """Compute identical pooled out-of-fold metrics for every evaluated model."""
    if not oof_rows:
        return {}
    df = pd.DataFrame(oof_rows)
    y_true = df["user_rating"].to_numpy(dtype=float)
    model_cols = {
        "hybrid_ensemble": "pred_ens",
        "boosted_tree": "pred_tree",
        "linear_reg": "pred_lin",
        "match_score": "pred_match",
        "mean_baseline": "train_mean",
    }
    return {
        name: compute_ranking_metrics(y_true, df[col].to_numpy(dtype=float), k=k)
        for name, col in model_cols.items()
    }


def build_all_statements(
    project_id: str,
    dataset_id: str,
    table_id: str,
    modulus: int = DEFAULT_HOLDOUT_MODULUS,
    *,
    keep_models: bool = False,
) -> list[tuple[str, str, bool]]:
    """Return every K-fold CV statement in execution order as `(label, sql, writes)`."""
    source_table = f"{project_id}.{dataset_id}.{table_id}"
    stmts: list[tuple[str, str, bool]] = [
        ("split_sizes", build_simple_split_sizes_sql(project_id, dataset_id, source_table, modulus), False),
    ]
    created_models: list[str] = []
    for bucket in range(modulus):
        train_pred = split_predicate(modulus, bucket, holdout=False)
        hold_pred = split_predicate(modulus, bucket, holdout=True)
        names = fold_model_names(bucket)
        stmts.extend([
            (
                f"f{bucket}_train_boosted_tree",
                build_boosted_tree_model_sql(project_id, dataset_id, source_table, names["tree"], train_pred),
                True,
            ),
            (
                f"f{bucket}_train_linear_reg",
                build_linear_reg_model_sql(project_id, dataset_id, source_table, names["linear"], train_pred),
                True,
            ),
            (
                f"f{bucket}_train_match_score",
                build_match_score_model_sql(project_id, dataset_id, source_table, names["match"], train_pred),
                True,
            ),
            (
                f"f{bucket}_predictions",
                build_fold_predictions_sql(
                    project_id,
                    dataset_id,
                    source_table,
                    names["tree"],
                    names["linear"],
                    names["match"],
                    train_pred,
                    hold_pred,
                ),
                False,
            ),
        ])
        if bucket == 0:
            stmts.extend([
                ("f0_linear_weights", build_linear_weights_sql(project_id, dataset_id, names["linear"]), False),
                ("f0_feature_importance", build_feature_importance_sql(project_id, dataset_id, names["tree"]), False),
            ])
        created_models.extend([names["tree"], names["linear"], names["match"]])

    if not keep_models:
        for model_name in created_models:
            stmts.append(
                (f"drop_{model_name}", build_drop_model_sql(project_id, dataset_id, model_name), True)
            )
    return stmts


def _dry_run_statement(client: bigquery.Client, name: str, sql: str, writes: bool) -> None:
    if not (name == "split_sizes" or (writes and not name.startswith("drop_"))):
        logger.info("[%s] skipped in dry-run (depends on trained fold model)", name)
        return
    try:
        job = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        logger.info("[%s] valid; %.1f MiB", name, job.total_bytes_processed / (1024**2))
    except Exception as exc:
        logger.error("[%s] dry run failed: %s", name, exc)
        raise


def _record_eval_result(name: str, rows: list[dict[str, Any]], out: dict[str, Any]) -> None:
    if name == "split_sizes":
        out["split_sizes"] = rows
        logger.info("[split_sizes] %s", rows)
    elif name.endswith("_predictions"):
        fold = int(name.split("_", 1)[0][1:])
        for r in rows:
            r["fold_bucket"] = fold
        out["oof_predictions"].extend(rows)
        logger.info("[%s] scored %d held-out visited brands", name, len(rows))
    elif name == "f0_linear_weights":
        out["f0_linear_weights"] = rows
        logger.info("[f0_linear_weights] %s", rows)
    elif name == "f0_feature_importance":
        out["f0_feature_importance"] = rows
        logger.info("[f0_feature_importance] %s", rows)
    else:
        logger.info("[%s] done", name)


def _cleanup_eval_models(client: bigquery.Client, stmts: list[tuple[str, str, bool]], errors: list[str]) -> None:
    for name, sql, _ in stmts:
        if not name.startswith("drop_"):
            continue
        try:
            wait_for_job(client.query(sql), timeout=120.0)
        except Exception as exc:
            logger.warning("[%s] cleanup failed: %s", name, exc)
            errors.append(f"{name}: {exc}")


def run_evaluation(
    project_id: str = DEFAULT_PROJECT_ID,
    dataset_id: str = DEFAULT_DATASET_ID,
    table_id: str = DEFAULT_TABLE_ID,
    modulus: int = DEFAULT_HOLDOUT_MODULUS,
    execute: bool = False,
    *,
    keep_models: bool = False,
) -> dict[str, Any]:
    """Dry-run or execute full K-fold brand-grouped BQML cross-validation."""
    if modulus < 2:
        raise ValueError(f"holdout_modulus must be >= 2 (got {modulus})")
    client = make_bq_client(project_id, client_cls=bigquery.Client)
    stmts = build_all_statements(project_id, dataset_id, table_id, modulus, keep_models=keep_models)

    if not execute:
        for name, sql, writes in stmts:
            logger.info("--- %s ---\n%s\n", name, sql)
            _dry_run_statement(client, name, sql, writes)
        return {"dry_run": True, "statements": len(stmts)}

    out: dict[str, Any] = {
        "split_sizes": [],
        "oof_predictions": [],
        "summary": {},
        "f0_linear_weights": [],
        "f0_feature_importance": [],
        "errors": [],
    }
    try:
        for name, sql, _ in stmts:
            if name.startswith("drop_"):
                continue
            rows = [dict(r) for r in wait_for_job(client.query(sql), timeout=900.0)]
            _record_eval_result(name, rows, out)
    finally:
        if not keep_models:
            _cleanup_eval_models(client, stmts, out["errors"])

    seen_brands: set[str] = set()
    for r in out["oof_predictions"]:
        bk = str(r.get("brand_key") or r.get("fhrsid"))
        if bk in seen_brands:
            raise RuntimeError(f"Duplicate brand leaked across CV folds: {bk!r}")
        seen_brands.add(bk)

    out["summary"] = summarize_oof_predictions(out["oof_predictions"], k=10)
    logger.info("=== POOLED %d-FOLD OOF SUMMARY (n=%d) ===", modulus, len(out["oof_predictions"]))
    for model_name, metrics in out["summary"].items():
        logger.info("  %-18s %s", model_name, metrics)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project_id", default=DEFAULT_PROJECT_ID)
    parser.add_argument("--dataset_id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--table_id", default=DEFAULT_TABLE_ID)
    parser.add_argument("--holdout_modulus", type=int, default=DEFAULT_HOLDOUT_MODULUS)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--keep-models", action="store_true")
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    result = run_evaluation(
        args.project_id,
        args.dataset_id,
        args.table_id,
        args.holdout_modulus,
        args.execute,
        keep_models=args.keep_models,
    )
    if args.report and result:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, default=str)
        logger.info("Report written to %s", args.report)
