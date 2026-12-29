"""Domain-isolated BigQuery client factory and job/identifier utilities.

Authentication is split cleanly by execution surface:
- Inside Cloud Run (`CLOUD_RUN_JOB` or `K_SERVICE`), BigQuery uses the service
  account attached to the container.
- Locally on Cloudtop / developer shells, BigQuery authenticates exclusively
  with an explicit ``@filipegracio.altostrat.com`` account via ``gcloud``,
  never touching ambient Application Default Credentials or corp identities.
"""
from __future__ import annotations

import datetime
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any

from google.cloud import bigquery
from google.oauth2 import credentials as oauth2_credentials

DEFAULT_PROJECT_ID = "filipegracio-ai-learning"
DEFAULT_DATASET_ID = "filipegracio_fsa_restaurants"
DEFAULT_TABLE_ID = "fsa_master"
DEFAULT_MODEL_NAME = "restaurant_preference_model"
DEFAULT_ACCOUNT = "admin@filipegracio.altostrat.com"
ALLOWED_ACCOUNT_DOMAIN = "@filipegracio.altostrat.com"
DEFAULT_JOB_TIMEOUT_SECONDS = 240.0
logger = logging.getLogger(__name__)

_FORBIDDEN_PROJECT_ID = "filipegracio-" + "genai"
_IDENT_RE = re.compile(r"^[A-Za-z0-9_]+$")
_IDENT_HYPHEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TABLE_PATH_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+$")

# Captured at import time so `@patch('...bigquery.Client')` in offline unit tests
# replaces `bigquery.Client` and cleanly bypasses `gcloud` subprocess calls.
_REAL_BIGQUERY_CLIENT = bigquery.Client

_TOKEN_TTL_SECONDS = 300.0
_TOKEN_CACHE: dict[str, tuple[float, str]] = {}
_TOKEN_LOCK = threading.Lock()


def validate_bq_identifier(
    value: str, *, allow_hyphen: bool = False, label: str = "identifier"
) -> str:
    """Validate a BigQuery project, dataset, table, or model identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid BigQuery {label}: expected a non-empty string.")
    cleaned = value.strip()
    pattern = _IDENT_HYPHEN_RE if allow_hyphen else _IDENT_RE
    if not pattern.match(cleaned):
        raise ValueError(f"Invalid BigQuery {label}: {cleaned!r}")
    if cleaned.lower() == _FORBIDDEN_PROJECT_ID:
        raise ValueError(f"Forbidden BigQuery {label}: {cleaned!r}")
    return cleaned


def validate_bq_table_path(table_path: str) -> str:
    """Validate a dotted ``project.dataset.table`` reference."""
    if not isinstance(table_path, str) or not table_path.strip():
        raise ValueError("Invalid BigQuery table path: expected a non-empty string.")
    cleaned = table_path.strip()
    if not _TABLE_PATH_RE.match(cleaned):
        raise ValueError(f"Invalid BigQuery table path: {cleaned!r}")
    project_id = cleaned.split(".", 1)[0]
    if project_id.lower() == _FORBIDDEN_PROJECT_ID:
        raise ValueError(f"Forbidden BigQuery project in table path: {cleaned!r}")
    return cleaned


def to_utc_datetime(val: Any) -> datetime.datetime | None:
    """Normalize a datetime or ISO-8601 string to timezone-aware UTC."""
    if val is None:
        return None
    if isinstance(val, datetime.datetime):
        return (
            val.replace(tzinfo=datetime.UTC)
            if val.tzinfo is None
            else val.astimezone(datetime.UTC)
        )
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        try:
            parsed = datetime.datetime.fromisoformat(stripped.replace("Z", "+00:00"))
            return (
                parsed.replace(tzinfo=datetime.UTC)
                if parsed.tzinfo is None
                else parsed.astimezone(datetime.UTC)
            )
        except ValueError:
            return None
    return None


def wait_for_job(job: Any, timeout: float = DEFAULT_JOB_TIMEOUT_SECONDS) -> Any:
    """Wait for a BigQuery job with bounded timeout, cancelling on failure."""
    try:
        return job.result(timeout=timeout)
    except Exception:
        try:
            job.cancel()
        except Exception as cancel_exc:
            logger.debug("Ignoring BigQuery job cancel failure during error handling: %s", cancel_exc)
        raise


def resolve_gcp_account(account: str | None = None) -> str:
    """Return an explicit ``@filipegracio.altostrat.com`` account email."""
    resolved = (account or os.environ.get("GCP_ACCOUNT") or DEFAULT_ACCOUNT).strip()
    if not resolved.lower().endswith(ALLOWED_ACCOUNT_DOMAIN):
        raise ValueError(
            f"Refusing non-altostrat GCP account {resolved!r}; "
            f"account must end with {ALLOWED_ACCOUNT_DOMAIN}."
        )
    return resolved


def clear_token_cache() -> None:
    """Clear the cached ``gcloud`` access tokens (primarily for tests)."""
    with _TOKEN_LOCK:
        _TOKEN_CACHE.clear()


def get_gcloud_access_token(account: str) -> str:
    """Return a cached short-lived OAuth access token via ``gcloud``."""
    resolved_account = resolve_gcp_account(account)
    now = time.monotonic()
    with _TOKEN_LOCK:
        cached = _TOKEN_CACHE.get(resolved_account)
        if cached and now - cached[0] < _TOKEN_TTL_SECONDS:
            return cached[1]

    gcloud_bin = shutil.which("gcloud")
    if not gcloud_bin:
        raise RuntimeError(
            "gcloud CLI is required for local BigQuery authentication under "
            f"{resolved_account} outside Cloud Run."
        )

    env = os.environ.copy()
    metrics_env = env.get("CLOUDSDK_METRICS_ENVIRONMENT", "")
    if "datacloud.jetski" not in metrics_env:
        env["CLOUDSDK_METRICS_ENVIRONMENT"] = (
            f"{metrics_env} datacloud.jetski".strip()
        )

    proc = subprocess.run(  # noqa: S603
        [gcloud_bin, "auth", "print-access-token", f"--account={resolved_account}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env=env,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        err_msg = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
        raise RuntimeError(
            f"Failed to obtain gcloud access token for {resolved_account}: {err_msg}"
        )
    token = proc.stdout.strip()
    with _TOKEN_LOCK:
        _TOKEN_CACHE[resolved_account] = (time.monotonic(), token)
    return token


def is_cloud_run_runtime() -> bool:
    """Return True when executing inside a managed Cloud Run service or job."""
    return bool(
        (os.environ.get("CLOUD_RUN_JOB") or "").strip()
        or (os.environ.get("K_SERVICE") or "").strip()
    )


def make_bq_client(
    project_id: str = DEFAULT_PROJECT_ID,
    *,
    account: str | None = None,
    location: str | None = None,
    client_cls: Any = None,
) -> bigquery.Client:
    """Construct a BigQuery client isolated to ``filipegracio-ai-learning``.

    When ``client_cls`` is patched (e.g. via ``@patch("...bigquery.Client")``
    in offline tests), delegates directly after validating ``project_id`` and
    any explicit ``account`` so tests remain fast and hermetic.
    """
    clean_project = validate_bq_identifier(
        project_id, allow_hyphen=True, label="project_id"
    )
    if account is not None or os.environ.get("GCP_ACCOUNT"):
        resolve_gcp_account(account)

    cls = client_cls or bigquery.Client
    loc_kwargs: dict[str, Any] = {"location": location} if location else {}

    if cls is not _REAL_BIGQUERY_CLIENT:
        return cls(project=clean_project, **loc_kwargs)

    if is_cloud_run_runtime():
        return cls(project=clean_project, **loc_kwargs)

    resolved_account = resolve_gcp_account(account)
    token = get_gcloud_access_token(resolved_account)
    creds = oauth2_credentials.Credentials(token=token)
    return cls(project=clean_project, credentials=creds, **loc_kwargs)
