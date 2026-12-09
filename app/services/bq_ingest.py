"""BigQuery schema definition, ingest readers, and table writers."""
from __future__ import annotations

import datetime
import logging
import re
from typing import Any

import pandas as pd
from google.cloud import bigquery

from app.core.bq_client import make_bq_client
from app.core.pillar_schema import NON_JSON_COLUMNS, PILLAR_FIELDS

logger = logging.getLogger(__name__)

ORIGINAL_COLUMNS_TO_KEEP = [
    "FHRSID",
    "BusinessName",
    "AddressLine1",
    "AddressLine2",
    "AddressLine3",
    "PostCode",
    "LocalAuthorityName",
    "RatingValue",
    "NewRatingPending",
    "latitude",
    "longitude",
    "first_seen",
    "gemini_insights_structured",
]


class BigQueryExecutionError(Exception):
    """Raised when a BigQuery read/load operation fails."""


def _sql_quote(val: Any) -> str:
    return f"'{str(val).replace(chr(39), chr(39) * 2)}'"


def _normalize_column_name(column_name: str) -> str:
    name = column_name.replace(" ", "_").replace(".", "").replace("@", "").replace("-", "_").lower()
    if name and not name[0].isalnum() and name[0] != "_":
        name = name[1:]
    name = re.sub(r"[^a-z0-9_]+", "_", name).strip("_")
    return name or "unnamed_column"


def _build_filtered_where_clauses(
    days_filter: int | None,
    excluded_locations: list[str] | None,
    postcode_areas: list[str] | None,
    first_seen_start_date: str | None,
    local_authority_filter: list[str] | None,
    in_scope_filter: list[str] | None,
    include_delisted: bool,
) -> list[str]:
    clauses: list[str] = ["1=1"]
    if not include_delisted:
        clauses.append("fsa_status IS DISTINCT FROM 'delisted'")
    if days_filter is not None:
        clauses.append(f"DATE_DIFF(CURRENT_DATE(), first_seen, DAY) < {days_filter}")
    if first_seen_start_date:
        clauses.append(f"first_seen >= {_sql_quote(first_seen_start_date)}")
    if in_scope_filter:
        scope_map = {
            "in_scope": "in_scope = TRUE",
            "out_of_scope": "in_scope = FALSE",
            "unprocessed": "in_scope IS NULL",
        }
        scope_clauses = [scope_map[key] for key in ("in_scope", "out_of_scope", "unprocessed") if key in in_scope_filter]
        if scope_clauses:
            clauses.append(f"({' OR '.join(scope_clauses)})")
    if local_authority_filter:
        escaped = [_sql_quote(a) for a in local_authority_filter]
        clauses.append(f"localauthorityname IN ({', '.join(escaped)})")
    if excluded_locations:
        escaped = [_sql_quote(loc) for loc in excluded_locations]
        clauses.append(f"localauthorityname NOT IN ({', '.join(escaped)})")
    if postcode_areas:
        escaped = [_sql_quote(p) for p in postcode_areas]
        clauses.append(f"SPLIT(postcode, ' ')[SAFE_OFFSET(0)] IN ({', '.join(escaped)})")
    return clauses


def _stringify_date_fields(record: dict[str, Any]) -> dict[str, Any]:
    for key in ("first_seen", "last_seen", "delisted_at", "predicted_at"):
        if record.get(key) is not None:
            record[key] = str(record[key])
    return record


def load_fhrsids_from_bq(
    project_id: str,
    dataset_id: str,
    table_id: str,
    *,
    client: bigquery.Client | None = None,
) -> set[str]:
    """Load just the existing FHRSIDs from a master table for ingest deduplication."""
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    try:
        bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
        results = bq_client.query(f"SELECT fhrsid FROM `{table_ref}`").result()  # noqa: S608
        return {str(row.fhrsid) for row in results if row.fhrsid is not None}
    except Exception as e:
        logger.error("Error loading FHRSIDs from %s: %s", table_ref, e)
        raise BigQueryExecutionError(f"Could not load FHRSIDs from {table_ref}: {e}") from e


def load_filtered_data_from_bq(
    project_id: str,
    dataset_id: str,
    table_id: str,
    days_filter: int | None = None,
    excluded_locations: list[str] | None = None,
    postcode_areas: list[str] | None = None,
    first_seen_start_date: str | None = None,
    local_authority_filter: list[str] | None = None,
    in_scope_filter: list[str] | None = None,
    include_delisted: bool = False,
    *,
    client: bigquery.Client | None = None,
) -> list[dict[str, Any]]:
    """Load filtered restaurant data from BigQuery."""
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    where_clauses = _build_filtered_where_clauses(
        days_filter,
        excluded_locations,
        postcode_areas,
        first_seen_start_date,
        local_authority_filter,
        in_scope_filter,
        include_delisted,
    )
    query = f"SELECT * FROM `{table_ref}` WHERE {' AND '.join(where_clauses)}"  # noqa: S608
    try:
        bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
        results = bq_client.query(query).result()
        return [_stringify_date_fields(dict(row)) for row in results]
    except Exception as e:
        logger.error("Error loading filtered data from %s: %s", table_ref, e)
        raise BigQueryExecutionError(f"Could not load data from {table_ref}: {e}") from e


def write_to_bigquery(
    df: pd.DataFrame,
    project_id: str,
    dataset_id: str,
    table_id: str,
    columns_to_select: list[str],
    bq_schema: list[bigquery.SchemaField],
    *,
    client: bigquery.Client | None = None,
) -> bool:
    """Write a Pandas DataFrame to a BigQuery table with ``WRITE_TRUNCATE``."""
    for col in columns_to_select:
        if col not in df.columns:
            df[col] = pd.NA
    df_sub = df[columns_to_select].copy()
    df_sub.columns = [_normalize_column_name(c) for c in df_sub.columns]
    nrp = _normalize_column_name("NewRatingPending")
    if nrp in df_sub.columns:
        df_sub[nrp] = df_sub[nrp].astype(str).str.lower().map({"true": True, "false": False}).fillna(pd.NA)
    if "fhrsid" in df_sub.columns and df_sub["fhrsid"].dtype != "object":
        df_sub["fhrsid"] = df_sub["fhrsid"].astype(str)

    try:
        bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
        table_ref = f"{project_id}.{dataset_id}.{table_id}"
        if table_id.startswith("temp_"):
            try:
                tbl = bigquery.Table(table_ref, schema=bq_schema)
                tbl.expires = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1)
                bq_client.create_table(tbl, exists_ok=True)
            except Exception as exp_exc:
                logger.debug("Could not pre-set expiry on temp table %s: %s", table_ref, exp_exc)
        job_config = bigquery.LoadJobConfig(
            schema=bq_schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            column_name_character_map="V2",
        )
        bq_client.load_table_from_dataframe(df_sub, table_ref, job_config=job_config).result()
        return True
    except Exception as e:
        logger.error("Error writing to BigQuery: %s", e)
        return False


def _coerce_append_dates(df_sub: pd.DataFrame) -> None:
    if "first_seen" in df_sub.columns:
        df_sub["first_seen"] = pd.to_datetime(df_sub["first_seen"], errors="coerce").dt.date
    if "last_seen" in df_sub.columns:
        if "first_seen" in df_sub.columns:
            df_sub["last_seen"] = df_sub["last_seen"].where(df_sub["last_seen"].notna(), df_sub["first_seen"])
        df_sub["last_seen"] = pd.to_datetime(df_sub["last_seen"], errors="coerce").dt.date
    if "delisted_at" in df_sub.columns:
        df_sub["delisted_at"] = pd.to_datetime(df_sub["delisted_at"], errors="coerce").dt.date


def _coerce_append_fhrsid(df_sub: pd.DataFrame, bq_schema: list[bigquery.SchemaField]) -> None:
    if "fhrsid" not in df_sub.columns:
        return
    ftype = next((f.field_type for f in bq_schema if f.name == "fhrsid"), None)
    if ftype in ("INTEGER", "INT64", "NUMERIC"):
        df_sub["fhrsid"] = pd.to_numeric(df_sub["fhrsid"], errors="coerce")
    elif ftype == "STRING":
        df_sub["fhrsid"] = df_sub["fhrsid"].astype(str)


def _prepare_append_dataframe(df: pd.DataFrame, bq_schema: list[bigquery.SchemaField]) -> pd.DataFrame:
    schema_cols = [f.name for f in bq_schema]
    work = df.copy()
    for col in schema_cols:
        if col not in work.columns:
            work[col] = pd.NA
    df_sub = work[schema_cols].copy()

    for geo in ("latitude", "longitude"):
        if geo in df_sub.columns:
            df_sub[geo] = pd.to_numeric(df_sub[geo], errors="coerce")
    if "newratingpending" in df_sub.columns:
        df_sub["newratingpending"] = (
            df_sub["newratingpending"].astype(str).str.lower().map({"true": True, "false": False}).astype("boolean")
        )
    _coerce_append_dates(df_sub)
    if "fsa_status" in df_sub.columns:
        df_sub["fsa_status"] = df_sub["fsa_status"].where(df_sub["fsa_status"].notna(), "active")
    _coerce_append_fhrsid(df_sub, bq_schema)
    return df_sub


def append_to_bigquery(
    df: pd.DataFrame,
    project_id: str,
    dataset_id: str,
    table_id: str,
    bq_schema: list[bigquery.SchemaField],
    *,
    client: bigquery.Client | None = None,
) -> bool:
    """Append a Pandas DataFrame to an existing BigQuery table."""
    df_sub = _prepare_append_dataframe(df, bq_schema)
    try:
        bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
        job_config = bigquery.LoadJobConfig(
            schema=bq_schema,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
            column_name_character_map="V2",
        )
        bq_client.load_table_from_dataframe(
            df_sub, f"{project_id}.{dataset_id}.{table_id}", job_config=job_config
        ).result()
        return True
    except Exception as e:
        logger.error("Error appending to BigQuery: %s", e)
        return False


MASTER_BQ_SCHEMA = [
    bigquery.SchemaField("fhrsid", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("businessname", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("addressline1", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("addressline2", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("addressline3", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("postcode", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("localauthorityname", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("ratingvalue", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("newratingpending", "BOOLEAN", mode="NULLABLE"),
    bigquery.SchemaField("first_seen", "DATE", mode="NULLABLE"),
    bigquery.SchemaField("user_rating", "INT64", mode="NULLABLE"),
    bigquery.SchemaField("user_rating_10pt_backup", "INT64", mode="NULLABLE"),
    bigquery.SchemaField("user_rating_7pt_backup", "INT64", mode="NULLABLE"),
    bigquery.SchemaField("predicted_user_rating", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("tree_pred", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("lin_pred", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("predicted_at", "TIMESTAMP", mode="NULLABLE"),
    bigquery.SchemaField("gemini_insights_structured", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("price_level", "INT64", mode="NULLABLE"),
    bigquery.SchemaField("maps_rating", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("maps_reviews", "INT64", mode="NULLABLE"),
    bigquery.SchemaField("latitude", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("longitude", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("maps_url", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("business_status", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("website_url", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("maps_types", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("in_scope", "BOOLEAN", mode="NULLABLE"),
    bigquery.SchemaField("rating_source", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("last_seen", "DATE", mode="NULLABLE"),
    bigquery.SchemaField("fsa_status", "STRING", mode="NULLABLE"),
    bigquery.SchemaField("delisted_at", "DATE", mode="NULLABLE"),
    bigquery.SchemaField("superseded_by", "STRING", mode="NULLABLE"),
]

_PILLAR_BQ_TYPES = {
    "INT64": "INT64",
    "BOOL": "BOOLEAN",
    "STRING": "STRING",
    "TIMESTAMP": "TIMESTAMP",
}

MASTER_BQ_SCHEMA += [
    bigquery.SchemaField(name, _PILLAR_BQ_TYPES[bq_type], mode="NULLABLE")
    for name, bq_type in ([(f.column, f.bq_type) for f in PILLAR_FIELDS] + list(NON_JSON_COLUMNS))
]
