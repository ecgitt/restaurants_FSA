"""Validated human rating and scope-triage write store for ``fsa_master``."""
from __future__ import annotations

import logging
import uuid
from typing import Any

import numpy as np
import pandas as pd
from google.cloud import bigquery

from app.core.bq_client import make_bq_client, wait_for_job
from app.services.bq_ingest import write_to_bigquery
from app.services.gemini_enrichment import (
    GEMINI_BQ_TIMEOUT_SECONDS,
    SCRIPT_BULK_UPDATE_MERGE,
)

logger = logging.getLogger(__name__)


def _normalize_optional_bool(val: Any) -> Any:
    """Coerce an optional bool-like input into ``True``, ``False``, or ``pd.NA``.

    Raises ``ValueError`` for unrecognized strings or types so malformed triage
    values cannot silently turn into ``True`` or ``False``.
    """
    if isinstance(val, (list, tuple, dict, set)):
        raise ValueError(f"Invalid in_scope value {val!r}; expected true/false.")
    if pd.isna(val):
        return pd.NA
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "":
            return pd.NA
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ValueError(f"Invalid in_scope value {val!r}; expected true/false.")
    if isinstance(val, (int, float, np.integer, np.floating)) and val in (0, 1):
        return bool(val)
    raise ValueError(f"Invalid in_scope value {val!r}; expected true/false.")


def _normalize_rating_sources(series: pd.Series) -> tuple[list[Any] | None, str]:
    normalized: list[Any] = []
    for val in series:
        if pd.isna(val) or str(val).strip() == "":
            return None, "Blank rating_source is not allowed (would erase stored rating_source)."
        src = str(val).strip().lower()
        if src not in {"desk", "visited"}:
            return None, f"Invalid rating_source {val!r}; expected 'desk' or 'visited'."
        normalized.append(src)
    return normalized, ""


def _parse_validated_ratings(
    df: pd.DataFrame,
) -> tuple[list[Any] | None, bool, str]:
    parsed_ratings: list[Any] = []
    has_rated_rows = False
    for idx, val in enumerate(df["user_rating"]):
        if pd.isna(val):
            return None, False, "Blank user_rating is not allowed (would erase stored rating)."
        if isinstance(val, bool):
            return None, False, f"Invalid user_rating {val!r}; expected integer 1 to 6."
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None, False, f"Invalid user_rating {val!r}; expected integer 1 to 6."
        if not num.is_integer() or int(num) < 1 or int(num) > 6:
            return None, False, f"user_rating {val!r} out of allowed 1 to 6 integer range."
        has_rated_rows = True
        parsed_ratings.append(int(num))
        if "rating_source" not in df.columns or pd.isna(df["rating_source"].iloc[idx]):
            return None, False, "rating_source ('desk' or 'visited') is required whenever user_rating is set."
    return parsed_ratings, has_rated_rows, ""


def _normalize_in_scope_column(series: pd.Series) -> tuple[pd.Series | None, str]:
    try:
        values = [_normalize_optional_bool(val) for val in series]
    except ValueError as exc:
        return None, str(exc)
    normalized = pd.Series(values, index=series.index, dtype="boolean")
    if normalized.isna().any():
        return None, "Blank in_scope is not allowed (would erase stored in_scope)."
    return normalized, ""


def _apply_validated_ratings(
    df: pd.DataFrame, updatable_cols: list[str]
) -> str:
    parsed_ratings, has_rated_rows, err_msg = _parse_validated_ratings(df)
    if parsed_ratings is None:
        return err_msg
    df["user_rating"] = pd.Series(parsed_ratings, index=df.index, dtype="Int64")
    if not has_rated_rows:
        return ""
    if "in_scope" not in df.columns:
        df["in_scope"] = pd.Series(
            [True if pd.notna(r) else pd.NA for r in df["user_rating"]],
            index=df.index,
            dtype="boolean",
        )
        updatable_cols.append("in_scope")
    else:
        df["in_scope"] = pd.Series(
            [
                True if (pd.notna(r) and pd.isna(s)) else s
                for r, s in zip(df["user_rating"], df["in_scope"], strict=True)
            ],
            index=df.index,
            dtype="boolean",
        )
    return ""


def _validate_and_prepare_review_updates(
    df_updates: pd.DataFrame,
) -> tuple[pd.DataFrame | None, list[str] | None, str]:
    """Validate and normalize DataFrame rows for ``bulk_update_reviews``."""
    if df_updates.empty:
        return None, None, "DataFrame is empty."

    df = df_updates.copy()
    df.columns = [str(col).lower() for col in df.columns]
    if "fhrsid" not in df.columns:
        return None, None, "Missing required column 'fhrsid'."

    df["fhrsid"] = df["fhrsid"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["fhrsid"], keep="last")
    df = df[df["fhrsid"].notna() & (df["fhrsid"] != "") & (df["fhrsid"].str.lower() != "nan")]
    if df.empty:
        return None, None, "No valid fhrsid values provided."

    possible_cols = ["user_rating", "in_scope", "rating_source"]
    updatable_cols = [c for c in possible_cols if c in df.columns]
    if not updatable_cols:
        return None, None, f"No updatable columns provided in DataFrame. Expected at least one of {possible_cols}"

    if "rating_source" in df.columns:
        normalized_sources, err_msg = _normalize_rating_sources(df["rating_source"])
        if normalized_sources is None:
            return None, None, err_msg
        df["rating_source"] = normalized_sources

    if "in_scope" in df.columns:
        normalized_scope, err_msg = _normalize_in_scope_column(df["in_scope"])
        if normalized_scope is None:
            return None, None, err_msg
        df["in_scope"] = normalized_scope

    if "user_rating" in df.columns:
        err_msg = _apply_validated_ratings(df, updatable_cols)
        if err_msg:
            return None, None, err_msg

    ordered_cols = [c for c in ["user_rating", "in_scope", "rating_source"] if c in updatable_cols]
    return df, ordered_cols, ""


def bulk_update_reviews(
    project_id: str,
    dataset_id: str,
    target_table_id: str,
    df_updates: pd.DataFrame,
    *,
    client: bigquery.Client | None = None,
) -> tuple[bool, str]:
    """Perform a validated bulk update of ``in_scope``, ``user_rating``, and/or ``rating_source``."""
    df_clean, updatable_cols, err_msg = _validate_and_prepare_review_updates(df_updates)
    if df_clean is None or updatable_cols is None:
        return False, err_msg

    required_cols = ["fhrsid", *updatable_cols]
    temp_table_id = f"temp_update_reviews_{uuid.uuid4().hex[:12]}"
    schema_types = {"in_scope": "BOOLEAN", "user_rating": "INT64", "rating_source": "STRING"}
    temp_schema = [bigquery.SchemaField("fhrsid", "STRING")] + [
        bigquery.SchemaField(col, schema_types[col]) for col in updatable_cols
    ]

    write_kwargs: dict[str, Any] = {"client": client} if client is not None else {}
    if not write_to_bigquery(
        df_clean,
        project_id,
        dataset_id,
        temp_table_id,
        required_cols,
        temp_schema,
        **write_kwargs,
    ):
        return False, "Failed to upload temporary table to BigQuery."

    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    try:
        clauses = [f"T.{col} = S.{col}" for col in updatable_cols]
        query = SCRIPT_BULK_UPDATE_MERGE.format(
            project_id=project_id,
            dataset_id=dataset_id,
            target_table=target_table_id,
            source_table_temp=temp_table_id,
            update_set_clause=", ".join(clauses),
        )
        job = bq_client.query(query)
        wait_for_job(job, timeout=GEMINI_BQ_TIMEOUT_SECONDS)
        affected = job.num_dml_affected_rows
        expected = len(df_clean)
        if isinstance(affected, bool) or not isinstance(affected, int) or affected < expected:
            return (
                False,
                f"Updated only {affected} of {expected} requested row(s); check that every fhrsid exists.",
            )
        return True, f"{affected} rows updated."
    except Exception as e:
        logger.error("Error during bulk update: %s", e)
        return False, f"Error executing update: {e}"
    finally:
        try:
            bq_client.delete_table(f"{project_id}.{dataset_id}.{temp_table_id}", not_found_ok=True)
        except Exception as e:
            logger.warning("Could not drop temp table %s: %s", temp_table_id, e)
