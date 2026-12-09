"""Validated human rating and scope-triage write store for ``fsa_master``."""
from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

from google.cloud import bigquery
import pandas as pd

from app.core.bq_client import make_bq_client, wait_for_job
from app.services.bq_ingest import write_to_bigquery
from app.services.gemini_enrichment import GEMINI_BQ_TIMEOUT_SECONDS, SCRIPT_BULK_UPDATE_MERGE

logger = logging.getLogger(__name__)


def _normalize_optional_bool(val: Any) -> Any:
    """Coerce an optional bool-like input into ``True``, ``False``, or ``pd.NA``."""
    if pd.isna(val):
        return pd.NA
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return bool(val)


def _normalize_rating_sources(series: pd.Series) -> Tuple[Optional[List[Any]], str]:
    normalized: List[Any] = []
    for val in series:
        if pd.isna(val) or str(val).strip() == "":
            normalized.append(pd.NA)
            continue
        src = str(val).strip().lower()
        if src not in {"desk", "visited"}:
            return None, f"Invalid rating_source {val!r}; expected 'desk' or 'visited'."
        normalized.append(src)
    return normalized, ""


def _parse_validated_ratings(
    df: pd.DataFrame,
) -> Tuple[Optional[List[Any]], bool, str]:
    parsed_ratings: List[Any] = []
    has_rated_rows = False
    for idx, val in enumerate(df["user_rating"]):
        if pd.isna(val):
            parsed_ratings.append(pd.NA)
            continue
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


def _validate_and_prepare_review_updates(
    df_updates: pd.DataFrame,
) -> Tuple[Optional[pd.DataFrame], Optional[List[str]], str]:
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
        df["in_scope"] = pd.Series(
            [_normalize_optional_bool(val) for val in df["in_scope"]],
            index=df.index,
            dtype="boolean",
        )

    if "user_rating" in df.columns:
        parsed_ratings, has_rated_rows, err_msg = _parse_validated_ratings(df)
        if parsed_ratings is None:
            return None, None, err_msg
        df["user_rating"] = pd.Series(parsed_ratings, index=df.index, dtype="Int64")
        if has_rated_rows:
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

    ordered_cols = [c for c in ["user_rating", "in_scope", "rating_source"] if c in updatable_cols]
    return df, ordered_cols, ""


def bulk_update_reviews(
    project_id: str,
    dataset_id: str,
    target_table_id: str,
    df_updates: pd.DataFrame,
    *,
    client: Optional[bigquery.Client] = None,
) -> Tuple[bool, str]:
    """Perform a validated bulk update of ``in_scope``, ``user_rating``, and/or ``rating_source``."""
    df_clean, updatable_cols, err_msg = _validate_and_prepare_review_updates(df_updates)
    if df_clean is None or updatable_cols is None:
        return False, err_msg

    required_cols = ["fhrsid"] + updatable_cols
    temp_table_id = f"temp_update_reviews_{uuid.uuid4().hex[:12]}"
    schema_types = {"in_scope": "BOOLEAN", "user_rating": "INT64", "rating_source": "STRING"}
    temp_schema = [bigquery.SchemaField("fhrsid", "STRING")] + [
        bigquery.SchemaField(col, schema_types[col]) for col in updatable_cols
    ]

    write_kwargs: Dict[str, Any] = {"client": client} if client is not None else {}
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
        return True, f"{job.num_dml_affected_rows} rows updated."
    except Exception as e:
        logger.error("Error during bulk update: %s", e)
        return False, f"Error executing update: {e}"
    finally:
        try:
            bq_client.delete_table(f"{project_id}.{dataset_id}.{temp_table_id}", not_found_ok=True)
        except Exception as e:
            logger.warning("Could not drop temp table %s: %s", temp_table_id, e)
