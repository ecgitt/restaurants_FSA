"""Offline unit tests for scripts/restaurant_cli.py."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts import restaurant_cli


def _base_patch():
    mock_client = MagicMock()
    return mock_client


def test_non_altostrat_account_is_rejected():
    forbidden_account = "filipegracio@" + "google.com"
    with patch("scripts.restaurant_cli.make_bq_client") as mock_make:
        with pytest.raises(ValueError, match="altostrat"):
            restaurant_cli.main(["--account", forbidden_account, "status"])
    mock_make.assert_not_called()


def test_rate_by_fhrsid_calls_bulk_update_reviews(capsys):
    mock_client = _base_patch()
    mock_client.query.return_value.result.return_value = [
        {
            "fhrsid": "12345",
            "businessname": "Sample Kitchen",
            "postcode": "SE5 8TR",
            "localauthorityname": "Southwark",
            "fsa_status": "active",
            "user_rating": 4,
            "rating_source": "desk",
        }
    ]
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch(
            "scripts.restaurant_cli.bulk_update_reviews", return_value=(True, "1 rows updated.")
        ) as mock_bulk,
    ):
        rc = restaurant_cli.main(
            ["--json", "rate", "--fhrsid", "12345", "--rating", "5", "--source", "visited"]
        )

    assert rc == 0
    df = mock_bulk.call_args.args[3]
    assert list(df["fhrsid"]) == ["12345"]
    assert int(df["user_rating"].iloc[0]) == 5
    assert df["rating_source"].iloc[0] == "visited"
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["businessname"] == "Sample Kitchen"
    assert out["old_rating"] == 4
    assert out["old_source"] == "desk"
    assert out["user_rating"] == 5


def test_rate_by_unknown_fhrsid_fails_without_writing(capsys):
    mock_client = _base_patch()
    mock_client.query.return_value.result.return_value = []
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch("scripts.restaurant_cli.bulk_update_reviews") as mock_bulk,
    ):
        rc = restaurant_cli.main(
            ["--json", "rate", "--fhrsid", "999999", "--rating", "5", "--source", "visited"]
        )

    assert rc == 1
    mock_bulk.assert_not_called()
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_rate_by_name_shows_old_and_new_rating(capsys):
    mock_client = _base_patch()
    mock_client.query.return_value.result.return_value = [
        {
            "fhrsid": "12345",
            "businessname": "Silk road",
            "postcode": "SE5 8TR",
            "localauthorityname": "Southwark",
            "fsa_status": "active",
            "user_rating": 4,
            "rating_source": "visited",
        }
    ]
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch(
            "scripts.restaurant_cli.bulk_update_reviews", return_value=(True, "1 rows updated.")
        ),
    ):
        rc = restaurant_cli.main(
            ["rate", "--name", "Silk road", "--rating", "5", "--source", "visited"]
        )

    assert rc == 0
    out = capsys.readouterr().out
    assert "Silk road" in out
    assert "4 (visited) -> 5 (visited)" in out


def test_rate_by_ambiguous_name_exits_nonzero_with_matches(capsys):
    mock_client = _base_patch()
    mock_client.query.return_value.result.return_value = [
        {"fhrsid": "1", "businessname": "Noodle House", "postcode": "SW16 1AA", "localauthorityname": "Lambeth"},
        {"fhrsid": "2", "businessname": "Noodle House Two", "postcode": "SW16 2BB", "localauthorityname": "Lambeth"},
    ]
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch("scripts.restaurant_cli.bulk_update_reviews") as mock_bulk,
    ):
        rc = restaurant_cli.main(
            ["--json", "rate", "--name", "Noodle", "--rating", "4", "--source", "desk"]
        )

    assert rc == 1
    mock_bulk.assert_not_called()
    out = json.loads(capsys.readouterr().out)
    assert len(out["matches"]) == 2


def test_triage_deduplicates_fhrsids():
    mock_client = _base_patch()
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch(
            "scripts.restaurant_cli.bulk_update_reviews", return_value=(True, "2 rows updated.")
        ) as mock_bulk,
    ):
        rc = restaurant_cli.main(
            ["triage", "--fhrsid", "10", "--fhrsids", "10,20", "--in-scope", "false"]
        )

    assert rc == 0
    df = mock_bulk.call_args.args[3]
    assert list(df["fhrsid"]) == ["10", "20"]
    assert list(df["in_scope"]) == [False, False]


def test_score_dry_run_uses_shared_freshness_counters_without_mutations(capsys):
    mock_client = _base_patch()
    mock_client.query.return_value.result.return_value = [
        SimpleNamespace(
            fhrsid="1",
            postcode="SW16 2BG",
            maps_lookup_at=None,
            gemini_profiled_at=None,
            has_profile=False,
            d_postcode="SW16 2BG",
        ),
        SimpleNamespace(
            fhrsid="2",
            postcode="SW16 2BG",
            maps_lookup_at="2026-12-01T00:00:00Z",
            gemini_profiled_at="2026-12-01T00:00:00Z",
            has_profile=True,
            d_postcode="SW16 2BG",
        ),
    ]
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch("scripts.restaurant_cli.generate_predictions") as mock_gen,
    ):
        rc = restaurant_cli.main(["score", "--limit", "5", "--dry-run", "--json"])

    assert rc == 0
    mock_gen.assert_not_called()
    out = json.loads(capsys.readouterr().out)
    assert out["target_rows"] == 2
    assert out["gemini_calls"] == 1
    assert out["maps_calls"] == 1


def test_score_executes_generate_predictions():
    mock_client = _base_patch()
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch(
            "scripts.restaurant_cli.generate_predictions",
            return_value=(True, "Successfully predicted ratings for 3 restaurants."),
        ) as mock_gen,
    ):
        rc = restaurant_cli.main(["score", "--limit", "10", "--include-stale"])

    assert rc == 0
    assert mock_gen.call_args.kwargs["limit"] == 10
    assert mock_gen.call_args.kwargs["gemini_max_age_days"] == 180
    assert mock_gen.call_args.kwargs["maps_max_age_days"] == 60


def test_rescore_polls_optional_job_and_materializes_weights():
    mock_client = _base_patch()
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch(
            "scripts.restaurant_cli.training_job_status",
            side_effect=[{"state": "RUNNING", "error": None}, {"state": "DONE", "error": None}],
        ) as mock_status,
        patch("scripts.restaurant_cli.time.sleep") as mock_sleep,
        patch(
            "scripts.restaurant_cli.rescore_all_in_scope_predictions", return_value=42
        ) as mock_rescore,
        patch("scripts.restaurant_cli._materialize_model_weight_tables") as mock_mat,
    ):
        rc = restaurant_cli.main(
            ["rescore", "--poll-job-id", "job-123", "--poll-interval-s", "0.1"]
        )

    assert rc == 0
    assert mock_status.call_count == 2
    mock_sleep.assert_called_once()
    mock_rescore.assert_called_once()
    mock_mat.assert_called_once()


def test_status_prints_diagnostics_json(capsys):
    mock_client = _base_patch()
    diag = {"model_name": "m", "total_rows": 100, "unscored_in_scope": 4}
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch("scripts.restaurant_cli.fetch_system_diagnostics", return_value=diag),
    ):
        rc = restaurant_cli.main(["status", "--json"])

    assert rc == 0
    assert json.loads(capsys.readouterr().out)["total_rows"] == 100


def test_queue_filters_and_sorts_active_learning_modes(capsys):
    mock_client = _base_patch()
    rows = [
        {
            "fhrsid": "1",
            "businessname": "Alpha",
            "postcode": "SW16 2BG",
            "localauthorityname": "Lambeth",
            "in_scope": True,
            "user_rating": None,
            "rating_source": None,
            "predicted_user_rating": 4.2,
            "tree_pred": 4.9,
            "lin_pred": 3.5,
            "maps_rating": 4.3,
            "maps_reviews": 120,
            "pillar_is_sit_down": True,
            "pillar_establishment_type": "RESTAURANT_DINING",
            "gemini_profiled_at": "2026-12-01",
            "latitude": 51.4309,
            "longitude": -0.1257,
        },
        {
            "fhrsid": "2",
            "businessname": "Needs Source",
            "postcode": "SW16 2BG",
            "localauthorityname": "Lambeth",
            "in_scope": True,
            "user_rating": 5,
            "rating_source": None,
            "predicted_user_rating": 4.5,
            "tree_pred": 4.6,
            "lin_pred": 4.4,
            "maps_rating": 4.5,
            "maps_reviews": 80,
            "pillar_is_sit_down": True,
            "pillar_establishment_type": "RESTAURANT_DINING",
            "gemini_profiled_at": "2026-12-01",
            "latitude": 51.4309,
            "longitude": -0.1257,
        },
    ]
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch("scripts.restaurant_cli.load_filtered_data_from_bq", return_value=rows),
    ):
        rc_desk = restaurant_cli.main(["queue", "--mode", "desk-voi", "--json"])
        out_desk = json.loads(capsys.readouterr().out)
        rc_src = restaurant_cli.main(["queue", "--mode", "needs-source", "--json"])
        out_src = json.loads(capsys.readouterr().out)

    assert rc_desk == 0
    assert [i["fhrsid"] for i in out_desk["items"]] == ["1"]
    assert rc_src == 0
    assert [i["fhrsid"] for i in out_src["items"]] == ["2"]


def test_rate_rejects_blank_name_or_fhrsid_without_querying(capsys):
    mock_client = _base_patch()
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch("scripts.restaurant_cli.bulk_update_reviews") as mock_bulk,
    ):
        rc_name = restaurant_cli.main(
            ["--json", "rate", "--name", "", "--rating", "5", "--source", "visited"]
        )
        out_name = json.loads(capsys.readouterr().out)
        rc_fid = restaurant_cli.main(
            ["--json", "rate", "--fhrsid", "   ", "--rating", "5", "--source", "visited"]
        )
        out_fid = json.loads(capsys.readouterr().out)

    assert rc_name == 1
    assert out_name["ok"] is False
    assert rc_fid == 1
    assert out_fid["ok"] is False
    mock_client.query.assert_not_called()
    mock_bulk.assert_not_called()


def test_rescore_skips_weight_materialization_for_non_default_table_or_model(capsys):
    mock_client = _base_patch()
    with (
        patch("scripts.restaurant_cli.make_bq_client", return_value=mock_client),
        patch(
            "scripts.restaurant_cli.rescore_all_in_scope_predictions", return_value=5
        ) as mock_rescore,
        patch("scripts.restaurant_cli._materialize_model_weight_tables") as mock_mat,
    ):
        rc = restaurant_cli.main(
            ["--json", "rescore", "--table", "fsa_copy", "--model", "eval_m"]
        )
        out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert out["materialized_weight_tables"] is False
    mock_rescore.assert_called_once()
    mock_mat.assert_not_called()
