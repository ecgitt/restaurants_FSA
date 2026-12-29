"""The single definition of Option 1's clean model features and Stage-2 SQL helpers.

Two places read this list: the `CREATE MODEL ... AS SELECT` in
`app/services/bqml_training.py` and the `ML.PREDICT` subquery in
`app/services/ml_prediction.py`. Both call `feature_select_list()`, and
`app/core/test_model_features.py` enforces byte-identical train/serve parity.

Option 1 (Clean Top-Weighted Hybrid) uses:
* **Boosted tree (`model_family='boosted_tree'`):** 13 clean culinary, craft,
  price, and Google Maps features (no borough, `imd_rank`, FSA `ratingvalue`,
  `is_awaiting_inspection`, `business_status`, raw `maps_reviews`, or
  `branch_count_in_fsa`), trained on deduplicated visited Stage-2 brands with
  top-tier weights (`3x` on `5-6`, `2x` on `4`, `1x` on `2-3`).
* **Compact linear (`model_family='linear_reg'`):** 5 core features
  (`match_score`, `maps_rating`, `pillar_cooking_quality`,
  `pillar_community_score`, `pillar_anti_hype`), trained on deduplicated
  Stage-2 visited (`4x`) plus Stage-2 desk (`1x`).

Missing Google Maps review counts stay `NULL` in both `log_maps_reviews` and
`enclave_vs_hype_ratio` so unenriched listings cannot get inflated enclave
ratios (previously 23% of unrated Stage-2 rows jumped to `4.0-5.0` ratios).

**Changing these lists changes the models' input schema**; retrain both BQML
models alongside deploying prediction SQL changes.
"""

from app.core.pillar_schema import PILLAR_FIELDS, PillarField, sql_extract

_PILLARS_BY_COLUMN: dict[str, PillarField] = {
    field.column: field for field in PILLAR_FIELDS if field.is_feature
}

# Passthrough columns from `fsa_master` used by Option 1's boosted tree.
# `user_rating` is the label named in `input_label_cols`; BQML requires it at
# training and ignores it at prediction.
TREE_MASTER_COLUMNS: tuple[str, ...] = (
    'user_rating',
    'price_level',
    'maps_rating',
)

TREE_ENGINEERED_FEATURE_ALIASES: tuple[str, ...] = (
    'log_maps_reviews',
    'enclave_vs_hype_ratio',
)

TREE_PILLAR_FEATURE_ALIASES: tuple[str, ...] = (
    'match_score',
    'pillar_value_rating',
    'pillar_community_score',
    'pillar_linguistic_score',
    'pillar_geo_specificity',
    'pillar_culinary_score',
    'pillar_dining_pace',
    'pillar_cooking_quality',
    'pillar_anti_hype',
)

# Label + 13 clean features (also the superset projected at ML.PREDICT time).
TREE_FEATURE_ALIASES: tuple[str, ...] = (
    TREE_MASTER_COLUMNS
    + TREE_ENGINEERED_FEATURE_ALIASES
    + TREE_PILLAR_FEATURE_ALIASES
)

# Label + 5 core features for the Stage-2 companion linear model.
COMPACT_LINEAR_FEATURE_ALIASES: tuple[str, ...] = (
    'user_rating',
    'match_score',
    'maps_rating',
    'pillar_cooking_quality',
    'pillar_community_score',
    'pillar_anti_hype',
)

# Canonical alias names kept for callers expecting the superset.
MASTER_COLUMNS: tuple[str, ...] = TREE_MASTER_COLUMNS
ENGINEERED_FEATURE_ALIASES: tuple[str, ...] = TREE_ENGINEERED_FEATURE_ALIASES
PILLAR_FEATURE_ALIASES: tuple[str, ...] = TREE_PILLAR_FEATURE_ALIASES
FEATURE_ALIASES: tuple[str, ...] = TREE_FEATURE_ALIASES

PROFILE_COLUMN = 'gemini_insights_structured'
_INDENT = '  '


def normalized_brand_key_sql(master: str = 'm') -> str:
    """Alphanumeric-normalised `businessname` key used for branch counting,
    training deduplication, and brand-grouped cross-validation splits."""
    raw_lower = f"LOWER(TRIM(COALESCE({master}.businessname, '')))"
    stripped = (
        f"REGEXP_REPLACE(REGEXP_REPLACE({raw_lower}, "
        r"r'\([^)]*\)|\b(at|in)\s+the\b.*|\b(ltd|limited|plc|uk|llp|inc|restaurant|restaurants|cafe|deli|bombay|soho|victoria|waterloo|kingston|battersea)\b', "
        "''), r'[^a-z0-9]', '')"
    )
    fallback = f"REGEXP_REPLACE({raw_lower}, r'[^a-z0-9]', '')"
    return f"COALESCE(NULLIF({stripped}, ''), {fallback})"


def is_stage1_gated_sql(master: str = 'm', branch: str = 'b') -> str:
    """Boolean SQL predicate identifying structural non-candidates (Stage 1 of
    the Two-Stage Hurdle): out-of-scope rows, takeaways/counters, non-restaurant
    establishment types, or chains with >= 5 branches in `fsa_master`."""
    return (
        f"(COALESCE({master}.in_scope, TRUE) IS FALSE "
        f"OR COALESCE({master}.pillar_is_sit_down, FALSE) IS FALSE "
        f"OR COALESCE({master}.pillar_establishment_type, '') != 'RESTAURANT_DINING' "
        f"OR COALESCE({branch}.branch_count_in_fsa, 1) >= 5)"
    )


def stage1_deterministic_score_sql(master: str = 'm') -> str:
    """Deterministic Stage-1 cap in `[1.0, 2.0]` for structural non-candidates."""
    return (
        f"ROUND(LEAST(2.0, GREATEST(1.0, 1.0 + COALESCE({master}.match_score, 0.0) / 100.0)), 2)"
    )


def stage2_training_where_clause(
    master: str = 'm',
    branch: str = 'b',
    *,
    visited_only: bool = False,
) -> str:
    """Stage-2 training filter: profiled sit-down `RESTAURANT_DINING` rows with
    `< 5` branches in `fsa_master`, optionally restricted to `visited` ratings."""
    visited_clause = f"\n  AND {master}.rating_source = 'visited'" if visited_only else ""
    return (
        f"{master}.user_rating IS NOT NULL "
        f"AND {master}.in_scope IS TRUE "
        f"AND {master}.pillar_is_sit_down IS TRUE "
        f"AND {master}.pillar_establishment_type = 'RESTAURANT_DINING' "
        f"AND {master}.gemini_insights_structured IS NOT NULL "
        f"AND COALESCE({branch}.branch_count_in_fsa, 1) < 5{visited_clause}"
    )


def brand_dedup_order_sql(master: str = 'm') -> str:
    """Deterministic tie-breaking order when keeping one row per brand:
    visited always beats desk, active always beats delisted, then newest FHRSID."""
    return (
        f"IF({master}.rating_source = 'visited', 0, 1), "
        f"IF(COALESCE({master}.fsa_status, 'active') = 'active', 0, 1), "
        f"SAFE_CAST({master}.fhrsid AS INT64) DESC NULLS LAST, "
        f"{master}.fhrsid DESC"
    )


def tree_top_tier_replication_sql(alias: str = 'dedup') -> str:
    """Top-weighted replication for Option 1's visited-only boosted tree:
    `3x` on `5-6` stars, `2x` on `4`, `1x` on `1-3`."""
    return (
        f"CASE WHEN {alias}.user_rating >= 5 THEN 3 "
        f"WHEN {alias}.user_rating >= 4 THEN 2 ELSE 1 END"
    )


def linear_stage2_replication_sql(alias: str = 'dedup') -> str:
    """Sample replication for Option 1's compact Stage-2 linear model:
    `4x` for visited Stage-2 brands, `1x` for desk Stage-2 brands."""
    return f"IF({alias}._rating_source = 'visited', 4, 1)"


def _feature_expression(
    alias: str,
    master: str,
    for_format_template: bool,
) -> str:
    if alias in TREE_MASTER_COLUMNS:
        return f"{_INDENT}{master}.{alias}"
    if alias == 'log_maps_reviews':
        return (
            f"{_INDENT}IF({master}.maps_reviews IS NULL, NULL, "
            f"LOG10(GREATEST(SAFE_CAST({master}.maps_reviews AS FLOAT64), 0.0) + 1.0)) "
            f"AS log_maps_reviews"
        )
    if alias == 'enclave_vs_hype_ratio':
        return (
            f"{_INDENT}IF({master}.maps_reviews IS NULL OR {master}.pillar_community_score IS NULL, "
            f"NULL, SAFE_DIVIDE(CAST({master}.pillar_community_score AS FLOAT64), "
            f"LOG10(GREATEST(SAFE_CAST({master}.maps_reviews AS FLOAT64), 30.0) + 50.0))) "
            f"AS enclave_vs_hype_ratio"
        )
    field = _PILLARS_BY_COLUMN[alias]
    profile_ref = f"{master}.{PROFILE_COLUMN}"
    extracted = sql_extract(field, profile_ref, for_format_template)
    if field.required:
        return f"{_INDENT}{extracted} AS {field.column}"
    return f"{_INDENT}COALESCE({extracted}, 3) AS {field.column}"


def feature_select_list(
    master: str = 'm',
    branch: str = 'b',
    for_format_template: bool = False,
    model_family: str = 'boosted_tree',
) -> str:
    """The shared `SELECT` fragment, without a trailing comma.

    `model_family='boosted_tree'` (default, also used by `ml_prediction.py`)
    emits Option 1's label + 13 clean features. `model_family='linear_reg'`
    emits the exact 5-feature compact subset using byte-identical expressions.
    """
    del branch  # Retained for caller readability alongside `feature_source_clause`.
    if model_family == 'boosted_tree':
        aliases = TREE_FEATURE_ALIASES
    elif model_family == 'linear_reg':
        aliases = COMPACT_LINEAR_FEATURE_ALIASES
    else:
        raise ValueError(f"Unsupported model_family: {model_family!r}")
    return ",\n".join(
        _feature_expression(alias, master, for_format_template) for alias in aliases
    )


def feature_source_clause(
    project_id: str,
    dataset_id: str,
    source_table: str,
    master: str = 'm',
    branch: str = 'b',
) -> str:
    """The `FROM`/`LEFT JOIN` clause shared by training, evaluation, and prediction.

    Computes `branch_count_in_fsa` per normalised brand key (`GROUP BY brand_key`),
    which is 1:1 per brand key and cannot fan out. The unused demographics join
    was removed with `imd_rank` in Option 1.
    """
    del project_id, dataset_id  # Preserved for clean call-site symmetry across services.
    brand_key_inner = normalized_brand_key_sql('b_src')
    brand_key_outer = normalized_brand_key_sql(master)
    return f"""FROM `{source_table}` AS {master}
LEFT JOIN (
  SELECT {brand_key_inner} AS brand_key,
         COUNT(DISTINCT b_src.fhrsid) AS branch_count_in_fsa
  FROM `{source_table}` AS b_src
  WHERE {brand_key_inner} != ''
    AND COALESCE(b_src.fsa_status, 'active') = 'active'
  GROUP BY brand_key
) AS {branch}
  ON {brand_key_outer} = {branch}.brand_key"""  # noqa: S608
