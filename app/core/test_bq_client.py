"""Unit tests for domain-isolated BigQuery client and job utilities."""
from __future__ import annotations

import datetime
from unittest.mock import MagicMock, patch

import pytest

from app.core import bq_client


@pytest.fixture(autouse=True)
def _reset_token_cache():
    bq_client.clear_token_cache()
    yield
    bq_client.clear_token_cache()


def test_validate_bq_identifier_and_table_path():
    assert bq_client.validate_bq_identifier("fsa_master") == "fsa_master"
    assert (
        bq_client.validate_bq_identifier("filipegracio-ai-learning", allow_hyphen=True)
        == "filipegracio-ai-learning"
    )
    assert (
        bq_client.validate_bq_table_path(
            "filipegracio-ai-learning.filipegracio_fsa_restaurants.fsa_master"
        )
        == "filipegracio-ai-learning.filipegracio_fsa_restaurants.fsa_master"
    )

    forbidden_proj = "filipegracio-" + "genai"
    with pytest.raises(ValueError):
        bq_client.validate_bq_identifier(forbidden_proj, allow_hyphen=True)
    with pytest.raises(ValueError):
        bq_client.validate_bq_table_path(f"{forbidden_proj}.ds.tbl")
    with pytest.raises(ValueError):
        bq_client.validate_bq_identifier("bad; DROP TABLE")
    with pytest.raises(ValueError):
        bq_client.validate_bq_table_path("only_two.parts")


def test_resolve_gcp_account_rejects_non_altostrat_domain(monkeypatch):
    monkeypatch.delenv("GCP_ACCOUNT", raising=False)
    assert bq_client.resolve_gcp_account() == "admin@filipegracio.altostrat.com"
    assert (
        bq_client.resolve_gcp_account("ops@filipegracio.altostrat.com")
        == "ops@filipegracio.altostrat.com"
    )

    forbidden_account = "filipegracio@" + "google.com"
    with pytest.raises(ValueError, match="altostrat"):
        bq_client.resolve_gcp_account(forbidden_account)

    monkeypatch.setenv("GCP_ACCOUNT", forbidden_account)
    with pytest.raises(ValueError, match="altostrat"):
        bq_client.resolve_gcp_account()


def test_make_bq_client_rejects_forbidden_project_and_corp_account():
    forbidden_proj = "filipegracio-" + "genai"
    forbidden_account = "filipegracio@" + "google.com"
    mock_cls = MagicMock()

    with pytest.raises(ValueError):
        bq_client.make_bq_client(forbidden_proj, client_cls=mock_cls)
    with pytest.raises(ValueError):
        bq_client.make_bq_client(
            "filipegracio-ai-learning", account=forbidden_account, client_cls=mock_cls
        )
    mock_cls.assert_not_called()


def test_make_bq_client_bypasses_gcloud_for_mock_client_cls():
    mock_cls = MagicMock()
    with patch("app.core.bq_client.get_gcloud_access_token") as mock_tok:
        client = bq_client.make_bq_client("p", client_cls=mock_cls)
    mock_tok.assert_not_called()
    mock_cls.assert_called_once_with(project="p")
    assert client is mock_cls.return_value


def test_make_bq_client_uses_adc_inside_cloud_run(monkeypatch):
    monkeypatch.setenv("CLOUD_RUN_JOB", "fetch-weekly")
    mock_real = MagicMock()
    monkeypatch.setattr(bq_client, "_REAL_BIGQUERY_CLIENT", mock_real)
    with patch("app.core.bq_client.get_gcloud_access_token") as mock_tok:
        bq_client.make_bq_client("filipegracio-ai-learning", client_cls=mock_real)
    mock_tok.assert_not_called()
    mock_real.assert_called_once_with(project="filipegracio-ai-learning")


def test_make_bq_client_uses_cached_gcloud_token_locally(monkeypatch):
    monkeypatch.delenv("CLOUD_RUN_JOB", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("GCP_ACCOUNT", raising=False)
    mock_real = MagicMock()
    monkeypatch.setattr(bq_client, "_REAL_BIGQUERY_CLIENT", mock_real)

    proc = MagicMock(returncode=0, stdout="tok-abc\n", stderr="")
    with (
        patch("app.core.bq_client.shutil.which", return_value="/usr/bin/gcloud"),
        patch("app.core.bq_client.subprocess.run", return_value=proc) as mock_run,
    ):
        bq_client.make_bq_client("filipegracio-ai-learning", client_cls=mock_real)
        bq_client.make_bq_client("filipegracio-ai-learning", client_cls=mock_real)

    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    assert cmd == [
        "/usr/bin/gcloud",
        "auth",
        "print-access-token",
        "--account=admin@filipegracio.altostrat.com",
    ]
    creds = mock_real.call_args.kwargs["credentials"]
    assert creds.token == "tok-abc"


def test_wait_for_job_cancels_on_timeout():
    job = MagicMock()
    job.result.side_effect = TimeoutError("timed out")
    with pytest.raises(TimeoutError):
        bq_client.wait_for_job(job, timeout=5.0)
    job.result.assert_called_once_with(timeout=5.0)
    job.cancel.assert_called_once()


def test_to_utc_datetime():
    naive = datetime.datetime(2026, 12, 9, 12, 0)
    utc = bq_client.to_utc_datetime(naive)
    assert utc == datetime.datetime(2026, 12, 9, 12, 0, tzinfo=datetime.UTC)
    parsed = bq_client.to_utc_datetime("2026-12-09T12:00:00Z")
    assert parsed == utc
    assert bq_client.to_utc_datetime("not-a-date") is None


def test_no_corp_google_account_references():
    import os
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    forbidden = ("filipegracio@" + "google.com", "filipegracio-" + "genai")
    pruned_dirs = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "htmlcov",
        "node_modules",
    }
    exts = {".py", ".md", ".sh", ".yaml", ".yml", ".json", ".toml"}
    offenders: list[str] = []
    scanned = 0
    for root, dirs, files in os.walk(repo_root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in pruned_dirs)
        for name in sorted(files):
            path = Path(root) / name
            if path.is_symlink() or path.suffix not in exts or not path.is_file():
                continue
            scanned += 1
            content = path.read_text(encoding="utf-8", errors="ignore")
            rel = path.relative_to(repo_root)
            for token in forbidden:
                if token in content:
                    offenders.append(f"{rel}: contains {token}")
    assert scanned >= 20, f"Expected to scan >= 20 files, scanned only {scanned}"
    assert not offenders, "Forbidden corp references found:\n" + "\n".join(offenders)
