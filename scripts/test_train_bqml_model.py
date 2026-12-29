"""Tests for the training script's just-in-time enrichment pre-flight.

The training run is the third place that decides "does this row need a Maps
lookup?", and it has always made that decision with its own hand-copied
predicate. These pin it to the same rule as `ml_prediction.py` and
`maps_enrichment.py`, because a row is either enriched or it is not and three
functions disagreeing about it is how money gets spent twice.

Every test that exercises the pre-flight passes `dry_run=False`, and that is
load-bearing rather than incidental: a dry run does not reach the pre-flight at
all. `TestADryRunSpendsNothing` is why.
"""
from typing import ClassVar
from unittest.mock import MagicMock, patch

from app.services.bqml_training import train_model


class DummyRow:
    def __init__(self, fhrsid, maps_rating=4.5, maps_lookup_at='2026-01-01 00:00:00+00:00',
                 gemini_insights_structured='{"match_score": 80}',
                 postcode='SW16 1AA', d_postcode='SW16 1AA',
                 gemini_profiled_at='2026-01-01 00:00:00+00:00',
                 has_stage2_pillars=True):
        self.fhrsid = fhrsid
        self.maps_rating = maps_rating
        self.maps_lookup_at = maps_lookup_at
        self.gemini_insights_structured = gemini_insights_structured
        self.has_profile = gemini_insights_structured is not None
        self.gemini_profiled_at = gemini_profiled_at
        self.postcode = postcode
        self.d_postcode = d_postcode
        self.has_stage2_pillars = has_stage2_pillars


def _mock_client(rows):
    client = MagicMock()
    check_job = MagicMock()
    check_job.result.return_value = rows
    client.query.side_effect = [check_job] + [MagicMock() for _ in range(4)]
    return client


@patch('app.services.bqml_training.enrich_restaurants_by_fhrsid')
@patch('app.services.bqml_training.bigquery.Client')
def test_a_permanent_maps_miss_does_not_repay_for_places(mock_bq, mock_enrich):
    """Phase 5 nulled the ratings of 243 rows Places has permanently failed on.

    Under the old `maps_rating is None` guard every training run would re-query
    all of them, and the training run is the one thing here that is scheduled.
    """
    mock_bq.return_value = _mock_client([DummyRow('1', maps_rating=None)])

    train_model('p', 'd', 't', 'm', dry_run=False)

    mock_enrich.assert_not_called()


@patch('app.services.bqml_training.enrich_restaurants_by_fhrsid')
@patch('app.services.bqml_training.bigquery.Client')
def test_a_never_looked_up_restaurant_still_gets_enriched(mock_bq, mock_enrich):
    """The guard must not become a blanket off switch."""
    mock_bq.return_value = _mock_client(
        [DummyRow('2', maps_rating=None, maps_lookup_at=None)])

    train_model('p', 'd', 't', 'm', dry_run=False)

    mock_enrich.assert_called_once()


@patch('app.services.bqml_training.bigquery.Client')
def test_the_preflight_selects_the_columns_its_guards_read(mock_bq):
    """A guard on a column the query does not select raises AttributeError,
    which the bare `except` around the pre-flight would downgrade to a warning
    and silently skip all enrichment."""
    client = _mock_client([])
    mock_bq.return_value = client

    train_model('p', 'd', 't', 'm', dry_run=False)

    check_query = client.query.call_args_list[0].args[0]
    assert 'maps_lookup_at' in check_query
    assert 'AS has_profile' in check_query


@patch('app.services.bqml_training.bigquery.Client')
def test_the_preflight_counts_restaurants_and_not_joined_rows(mock_bq):
    """Same fan-out as D-31 and D-32: joining `uk_postcode_demographics`
    returns a row per duplicate normalised postcode. Here it only inflates the
    enrichment lists -- duplicate ids collapse in the `IN (...)` both callees
    build -- so nothing is bought twice, but "N labelled rows need a profile"
    is a number someone reads before deciding to spend."""
    client = _mock_client([])
    mock_bq.return_value = client

    train_model('p', 'd', 't', 'm', dry_run=False)

    check_query = client.query.call_args_list[0].args[0]
    assert 'uk_postcode_demographics' in check_query
    assert 'JOIN' not in check_query.upper()
    assert 'AS d_postcode' in check_query


@patch('app.services.bqml_training.execute_gemini_enrichment')
@patch('app.services.bqml_training.bigquery.Client')
def test_training_never_refreshes_a_profile_it_already_has(mock_bq, mock_gemini):
    """By default (when no staleness threshold is passed), CLI training fills
    gaps only, however old the profile is."""
    mock_bq.return_value = _mock_client(
        [DummyRow('1', gemini_profiled_at='2019-01-01 00:00:00+00:00')])

    train_model('p', 'd', 't', 'm', dry_run=False)

    mock_gemini.assert_not_called()


@patch('app.services.bqml_training.execute_gemini_enrichment')
@patch('app.services.bqml_training.bigquery.Client')
def test_training_refreshes_stale_or_forced_gemini_profiles_when_configured(mock_bq, mock_gemini):
    """When the user configures `gemini_max_age_days`, `gemini_cutoff_date`, or
    `force_gemini` for training, old profiles are regenerated before training."""
    old_row = DummyRow('1', gemini_profiled_at='2020-01-01 00:00:00+00:00')
    fresh_row = DummyRow('2', gemini_profiled_at='2099-01-01 00:00:00+00:00')
    mock_bq.return_value = _mock_client([old_row, fresh_row])

    train_model('p', 'd', 't', 'm', dry_run=False, gemini_max_age_days=180)

    mock_gemini.assert_called_once()
    assert mock_gemini.call_args.kwargs['fhrsids'] == ['1']


@patch('app.services.bqml_training.enrich_restaurants_by_fhrsid')
@patch('app.services.bqml_training.bigquery.Client')
def test_training_refreshes_stale_maps_lookups_with_force_regen_when_configured(mock_bq, mock_maps):
    """When `maps_max_age_days` or `maps_cutoff_date` is passed to `train_model`,
    stale Maps lookups (including previous misses) are re-queried with `force_regen=True`."""
    old_miss = DummyRow('1', maps_rating=None, maps_lookup_at='2020-01-01 00:00:00+00:00')
    fresh_hit = DummyRow('2', maps_rating=4.6, maps_lookup_at='2099-01-01 00:00:00+00:00')
    mock_bq.return_value = _mock_client([old_miss, fresh_hit])

    train_model('p', 'd', 't', 'm', dry_run=False, maps_cutoff_date='2025-01-01')

    mock_maps.assert_called_once_with(['1'], limit=1, force_regen=True, bq_path='p.d.t')


@patch('app.services.bqml_training.execute_gemini_enrichment')
@patch('app.services.bqml_training.bigquery.Client')
def test_an_unprofiled_labelled_row_is_still_filled_in(mock_bq, mock_gemini):
    """The gap-filling half. These are labelled rows: a missing profile means
    the model trains on NULL features for a row a human actually rated."""
    mock_bq.return_value = _mock_client(
        [DummyRow('1', gemini_insights_structured=None, gemini_profiled_at=None)])

    train_model('p', 'd', 't', 'm', dry_run=False)

    mock_gemini.assert_called_once()
    assert mock_gemini.call_args.kwargs['fhrsids'] == ['1']


class TestADryRunSpendsNothing:
    """`--dry-run` is documented as "validate BQML training SQL without
    spending", and until D15 that was false.

    The pre-flight ran unconditionally, before the flag was ever consulted, so
    a dry run could issue grounded `AI.GENERATE` calls for every labelled row
    with no profile — the expensive half of the pipeline, from the flag whose
    whole purpose is to avoid spending. Worse, it is the flag a person reaches
    for precisely when they are unsure what a run will do.
    """

    _ALL_MISSING: ClassVar[dict[str, None]] = {
        'maps_rating': None,
        'maps_lookup_at': None,
        'gemini_insights_structured': None,
        'gemini_profiled_at': None,
        'd_postcode': None,
    }

    @patch('app.services.bqml_training.enrich_postcodes')
    @patch('app.services.bqml_training.execute_gemini_enrichment')
    @patch('app.services.bqml_training.enrich_restaurants_by_fhrsid')
    @patch('app.services.bqml_training.bigquery.Client')
    def test_a_dry_run_triggers_no_enrichment_of_any_kind(
        self, mock_bq, mock_maps, mock_gemini, mock_postcodes
    ):
        """The row is missing everything, so a run that reaches the pre-flight
        calls all three enrichers. A dry run must call none."""
        mock_bq.return_value = _mock_client([DummyRow('1', **self._ALL_MISSING)])

        train_model('p', 'd', 't', 'm', dry_run=True)

        mock_maps.assert_not_called()
        mock_gemini.assert_not_called()
        mock_postcodes.assert_not_called()

    @patch('app.services.bqml_training.enrich_postcodes')
    @patch('app.services.bqml_training.execute_gemini_enrichment')
    @patch('app.services.bqml_training.enrich_restaurants_by_fhrsid')
    @patch('app.services.bqml_training.bigquery.Client')
    def test_the_same_row_does_get_enriched_on_a_real_run(
        self, mock_bq, mock_maps, mock_gemini, mock_postcodes
    ):
        """The other half: the guard must be the flag, not a blanket off
        switch. Without this the test above passes on a broken pre-flight."""
        mock_bq.return_value = _mock_client([DummyRow('1', **self._ALL_MISSING)])

        train_model('p', 'd', 't', 'm', dry_run=False)

        mock_maps.assert_called_once()
        mock_gemini.assert_called_once()
        mock_postcodes.assert_called_once()

    @patch('app.services.bqml_training.bigquery.Client')
    def test_a_dry_run_submits_nothing_to_bigquery_for_real(self, mock_bq):
        """Stronger than "no enrichment", and the same standard
        `migrate_pillar_columns.py` already holds itself to: every query a dry
        run submits carries `dry_run=True`. The pre-flight's own SELECT is
        pennies, but "dry" should mean dry rather than cheap."""
        client = _mock_client([DummyRow('1', **self._ALL_MISSING)])
        mock_bq.return_value = client

        train_model('p', 'd', 't', 'm', dry_run=True)

        assert client.query.called, "dry run issued no query at all"
        for call in client.query.call_args_list:
            config = call.kwargs.get('job_config')
            assert config is not None, f"submitted without a job_config: {call.args[0]}"
            assert config.dry_run, f"submitted for real: {call.args[0]}"

    @patch('app.services.bqml_training.bigquery.Client')
    def test_a_dry_run_still_validates_the_training_sql(self, mock_bq):
        """Skipping the pre-flight must not turn the dry run into a no-op.
        Validating the generated SQL is the entire point of the flag, and the
        feature list it interpolates changes often enough to be worth it."""
        client = _mock_client([])
        mock_bq.return_value = client

        train_model('p', 'd', 't', 'm', dry_run=True)

        submitted = [c.args[0] for c in client.query.call_args_list]
        assert any('CREATE OR REPLACE MODEL' in q for q in submitted)

    @patch('app.services.bqml_training.ensure_model_linear_weights')
    @patch('app.services.bqml_training.ensure_model_feature_importance')
    @patch('app.services.ml_prediction.rescore_all_in_scope_predictions', return_value=10)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_sync_training_materializes_feature_importance_and_linear_weights(
        self, mock_bq, _mock_rescore, mock_fi, mock_lw
    ):
        client = MagicMock()
        train_job = MagicMock(job_id='sync-ok')
        client.query.return_value = train_job
        mock_bq.return_value = client

        job_id = train_model('p', 'd', 'fsa_master', 'restaurant_preference_model', skip_preflight=True)

        assert job_id == 'sync-ok'
        mock_fi.assert_called_once()
        mock_lw.assert_called_once()
        assert mock_lw.call_args.kwargs['linear_model_name'] == 'restaurant_preference_model_linear'

    @patch('app.services.bqml_training._materialize_model_weight_tables')
    @patch('app.services.bqml_training.enrich_postcodes')
    @patch('app.services.bqml_training.execute_gemini_enrichment')
    @patch('app.services.bqml_training.enrich_restaurants_by_fhrsid')
    @patch('app.services.bqml_training.bigquery.Client')
    def test_skip_preflight_bypasses_all_enrichment_and_trains_directly(
        self, mock_bq, mock_maps, mock_gemini, mock_postcodes, mock_materialize
    ):
        """When `skip_preflight=True`, even a real training run (`dry_run=False`)
        must not query or regenerate Maps, Gemini, or Postcode profiles."""
        client = MagicMock()
        train_job = MagicMock()
        train_job.job_id = 'trained-zero-api'
        rescore_job = MagicMock()
        rescore_job.num_dml_affected_rows = 500
        client.query.side_effect = [train_job, rescore_job]
        mock_bq.return_value = client

        job_id = train_model('p', 'd', 't', 'm', dry_run=False, skip_preflight=True)

        assert job_id == 'trained-zero-api'
        mock_maps.assert_not_called()
        mock_gemini.assert_not_called()
        mock_postcodes.assert_not_called()
        mock_materialize.assert_not_called()
        assert client.query.call_count == 2
        assert 'CREATE OR REPLACE MODEL' in client.query.call_args_list[0].args[0]
        assert 'MERGE `p.d.t` T' in client.query.call_args_list[1].args[0]


class TestTheDryRunHandsBackItsAnswer:
    """`--dry-run`'s result is the byte estimate, and until D-28 it was logged
    and thrown away. The UI's validate button has nothing else to report."""

    @patch('app.services.bqml_training.bigquery.Client')
    def test_it_returns_the_bytes_the_query_would_process(self, mock_bq):
        client = _mock_client([])
        client.query.side_effect = None
        job = MagicMock()
        job.total_bytes_processed = 1234567
        client.query.return_value = job
        mock_bq.return_value = client

        assert train_model('p', 'd', 't', 'm', dry_run=True) == 1234567


class TestReadingBackAnAsyncJob:
    """`run_async=True` returns a job id in a second for a job that takes ten
    to fifteen minutes. Nothing read the other end of that until D-28."""

    def _status(self, state='DONE', error_result=None, location='EU'):
        from app.services.bqml_training import training_job_status

        client = MagicMock()
        client.get_dataset.return_value.location = location
        job = MagicMock()
        job.state = state
        job.error_result = error_result
        client.get_job.return_value = job

        with patch('app.services.bqml_training.bigquery.Client', return_value=client):
            return training_job_status('p', 'd', 'job-1'), client

    def test_a_running_job_reports_running(self):
        status, _ = self._status(state='RUNNING')

        assert status == {'state': 'RUNNING', 'error': None}

    def test_a_failed_job_is_done_and_carries_its_error(self):
        """The distinction the UI hangs on: BigQuery marks a failed query DONE,
        so "finished" and "succeeded" are different questions."""
        status, _ = self._status(
            error_result={'reason': 'invalidQuery',
                          'message': 'Unrecognized name: pillar_typo'})

        assert status['state'] == 'DONE'
        assert 'pillar_typo' in status['error']

    def test_the_job_is_looked_up_in_the_dataset_location(self):
        """`jobs.get` needs the location for anything outside the US, and this
        dataset is in the EU. Asking without it is a 404 on a job that exists."""
        _, client = self._status(location='EU')

        client.get_dataset.assert_called_once_with('p.d')
        assert client.get_job.call_args.kwargs['location'] == 'EU'


class TestStrictPreFlightGateAndOrdering:
    """Model training must only execute after Maps and Gemini profiles have
    regenerated, and must abort rather than train on stale profiles if
    regeneration fails, times out, or leaves >5% of target rows unrefreshed."""

    @patch('app.services.bqml_training.execute_gemini_enrichment')
    @patch('app.services.bqml_training.enrich_restaurants_by_fhrsid')
    @patch('app.services.bqml_training.bigquery.Client')
    def test_maps_regeneration_always_runs_before_gemini_regeneration(
        self, mock_bq, mock_maps, mock_gemini
    ):
        call_order = []
        mock_maps.side_effect = lambda *a, **kw: (call_order.append('maps'), 1)[1]
        mock_gemini.side_effect = lambda *a, **kw: (call_order.append('gemini'), True)[1]
        mock_bq.return_value = _mock_client(
            [DummyRow('1', maps_lookup_at=None, gemini_insights_structured=None, gemini_profiled_at=None)]
        )

        train_model('p', 'd', 't', 'm', dry_run=False)

        assert call_order == ['maps', 'gemini']

    @patch('app.services.bqml_training.execute_gemini_enrichment', return_value=False)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_failed_gemini_enrichment_aborts_training_before_create_model(
        self, mock_bq, mock_gemini
    ):
        import pytest

        from app.core.profile_freshness import PreFlightEnrichmentError

        client = _mock_client(
            [DummyRow('1', gemini_insights_structured=None, gemini_profiled_at=None)]
        )
        mock_bq.return_value = client

        with pytest.raises(PreFlightEnrichmentError, match="Gemini enrichment failed"):
            train_model('p', 'd', 't', 'm', dry_run=False)

        submitted = [c.args[0] for c in client.query.call_args_list]
        assert not any('CREATE OR REPLACE MODEL' in q for q in submitted)

    @patch('app.services.bqml_training.enrich_restaurants_by_fhrsid', return_value=0)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_failed_maps_enrichment_aborts_training_before_create_model(
        self, mock_bq, mock_maps
    ):
        import pytest

        from app.core.profile_freshness import PreFlightEnrichmentError

        client = _mock_client([DummyRow('1', maps_lookup_at=None)])
        mock_bq.return_value = client

        with pytest.raises(PreFlightEnrichmentError, match="Maps enrichment updated only 0/1"):
            train_model('p', 'd', 't', 'm', dry_run=False)

        submitted = [c.args[0] for c in client.query.call_args_list]
        assert not any('CREATE OR REPLACE MODEL' in q for q in submitted)

    @patch('app.services.bqml_training.execute_gemini_enrichment', return_value=True)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_post_enrichment_verification_aborts_when_over_5_percent_remain_stale(
        self, mock_bq, mock_gemini
    ):
        import pytest

        from app.core.profile_freshness import PreFlightEnrichmentError

        # 20 rows missing profiles initially; after enrichment, 2 are still missing (10% > 5%)
        initial_rows = [
            DummyRow(str(i), gemini_insights_structured=None, gemini_profiled_at=None)
            for i in range(20)
        ]
        post_rows = [
            DummyRow(
                str(i),
                gemini_insights_structured=None if i < 2 else '{"match_score": 80}',
                gemini_profiled_at=None if i < 2 else '2099-01-01 00:00:00+00:00',
            )
            for i in range(20)
        ]
        client = MagicMock()
        check_job_1 = MagicMock()
        check_job_1.result.return_value = initial_rows
        check_job_2 = MagicMock()
        check_job_2.result.return_value = post_rows
        client.query.side_effect = [check_job_1, check_job_2, MagicMock()]
        mock_bq.return_value = client

        with pytest.raises(PreFlightEnrichmentError, match="2/20 targeted restaurants remain"):
            train_model('p', 'd', 't', 'm', dry_run=False)

        submitted = [c.args[0] for c in client.query.call_args_list]
        assert not any('CREATE OR REPLACE MODEL' in q for q in submitted)

    @patch('app.services.bqml_training.execute_gemini_enrichment', return_value=True)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_post_enrichment_verification_passes_when_within_5_percent_tolerance(
        self, mock_bq, mock_gemini
    ):
        # 20 rows missing profiles initially; after enrichment, only 1 is still missing (5% <= 5%)
        initial_rows = [
            DummyRow(str(i), gemini_insights_structured=None, gemini_profiled_at=None)
            for i in range(20)
        ]
        post_rows = [
            DummyRow(
                str(i),
                gemini_insights_structured=None if i == 0 else '{"match_score": 80}',
                gemini_profiled_at=None if i == 0 else '2099-01-01 00:00:00+00:00',
            )
            for i in range(20)
        ]
        client = MagicMock()
        check_job_1 = MagicMock()
        check_job_1.result.return_value = initial_rows
        check_job_2 = MagicMock()
        check_job_2.result.return_value = post_rows
        train_job = MagicMock()
        train_job.job_id = 'trained-ok'
        client.query.side_effect = [check_job_1, check_job_2, train_job, MagicMock()]
        mock_bq.return_value = client

        job_id = train_model('p', 'd', 't', 'm', dry_run=False)

        assert job_id == 'trained-ok'
        submitted = [c.args[0] for c in client.query.call_args_list]
        assert any('CREATE OR REPLACE MODEL' in q for q in submitted)

    @patch('app.services.bqml_training.ensure_model_linear_weights')
    @patch('app.services.bqml_training.ensure_model_feature_importance')
    @patch('app.services.ml_prediction.rescore_all_in_scope_predictions', return_value=10)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_sync_training_materializes_feature_importance_and_linear_weights(
        self, mock_bq, _mock_rescore, mock_fi, mock_lw
    ):
        client = MagicMock()
        train_job = MagicMock(job_id='sync-ok')
        client.query.return_value = train_job
        mock_bq.return_value = client

        job_id = train_model('p', 'd', 'fsa_master', 'restaurant_preference_model', skip_preflight=True)

        assert job_id == 'sync-ok'
        mock_fi.assert_called_once()
        mock_lw.assert_called_once()
        assert mock_lw.call_args.kwargs['linear_model_name'] == 'restaurant_preference_model_linear'


class TestStage2TrainingAndModelFamilies:
    """Tests for Option 1: visited-only top-weighted depth-2 boosted tree,
    Stage-2 4:1 compact 5-feature linear model, deterministic brand dedup
    (without QUALIFY), and companion linear orchestration."""

    def test_training_select_deduplicates_brands_and_weights_visited_top_tiers(self):
        from app.services.bqml_training import build_training_select

        sql = build_training_select('p', 'd', 'p.d.t', model_family='boosted_tree')
        assert 'm.pillar_is_sit_down IS TRUE' in sql
        assert "m.pillar_establishment_type = 'RESTAURANT_DINING'" in sql
        assert 'm.gemini_insights_structured IS NOT NULL' in sql
        assert "m.rating_source = 'visited'" in sql
        assert 'COALESCE(b.branch_count_in_fsa, 1) < 5' in sql
        assert 'CASE WHEN dedup.user_rating >= 5 THEN 3 WHEN dedup.user_rating >= 4 THEN 2 ELSE 1 END' in sql
        assert 'WHERE dedup._brand_rn = 1' in sql
        assert 'QUALIFY' not in sql.upper()
        outer_select = sql.split('FROM (', 1)[0]
        assert '_brand_rn' not in outer_select
        assert '_rating_source' not in outer_select
        assert '_rep' not in outer_select
        assert 'localauthorityname' not in sql
        assert 'imd_rank' not in sql

    def test_linear_reg_training_select_uses_compact_5_features_and_4_1_weights(self):
        from app.services.bqml_training import build_training_select

        sql = build_training_select('p', 'd', 'p.d.t', model_family='linear_reg')
        assert 'localauthorityname' not in sql
        assert 'imd_rank' not in sql
        assert 'm.pillar_is_sit_down IS TRUE' in sql
        assert "m.pillar_establishment_type = 'RESTAURANT_DINING'" in sql
        where_sql = sql.split('WHERE', 1)[1].split(') AS dedup', 1)[0]
        assert "m.rating_source = 'visited'" not in where_sql  # includes Stage-2 desk too
        assert "IF(dedup._rating_source = 'visited', 4, 1)" in sql
        assert 'WHERE dedup._brand_rn = 1' in sql
        assert 'QUALIFY' not in sql.upper()
        outer_select = sql.split('FROM (', 1)[0]
        for col in (
            'dedup.user_rating',
            'dedup.match_score',
            'dedup.maps_rating',
            'dedup.pillar_cooking_quality',
            'dedup.pillar_community_score',
            'dedup.pillar_anti_hype',
        ):
            assert col in outer_select
        assert 'price_level' not in outer_select
        assert '_rating_source' not in outer_select
        assert '_brand_rn' not in outer_select

    def test_boosted_tree_options_use_option1_shallow_regularized_hyperparameters(self):
        from app.services.bqml_training import build_create_model_sql

        sql = build_create_model_sql('p', 'd', 'p.d.t', 'p.d.m', model_family='boosted_tree')
        assert "model_type='BOOSTED_TREE_REGRESSOR'" in sql
        assert 'max_tree_depth=2' in sql
        assert 'min_tree_child_weight=5' in sql
        assert 'learn_rate=0.08' in sql
        assert 'subsample=1.0' in sql
        assert 'colsample_bytree=1.0' in sql
        assert 'l2_reg=10.0' in sql
        assert 'max_iterations=30' in sql
        assert 'localauthorityname' not in sql
        assert 'imd_rank' not in sql

    def test_linear_reg_options_use_option1_l2_regularization(self):
        from app.services.bqml_training import build_create_model_sql

        sql = build_create_model_sql('p', 'd', 'p.d.t', 'p.d.m_lin', model_family='linear_reg')
        assert "model_type='LINEAR_REG'" in sql
        assert 'l2_reg=0.1' in sql
        assert "data_split_method='NO_SPLIT'" in sql
        assert 'localauthorityname' not in sql
        assert 'imd_rank' not in sql

    @patch('app.services.bqml_training.bigquery.Client')
    def test_train_model_trains_companion_linear_model_by_default(self, mock_bq):
        client = _mock_client([])
        mock_bq.return_value = client

        train_model('p', 'd', 'fsa_master', 'restaurant_preference_model', dry_run=False)

        submitted = [c.args[0] for c in client.query.call_args_list]
        assert any('CREATE OR REPLACE MODEL `p.d.restaurant_preference_model_linear`' in q for q in submitted)
        assert any('CREATE OR REPLACE MODEL `p.d.restaurant_preference_model`' in q for q in submitted)
        assert any('MERGE `p.d.fsa_master` T' in q and 'ML.PREDICT(MODEL `p.d.restaurant_preference_model`' in q for q in submitted)

    @patch('app.services.bqml_training.execute_gemini_enrichment', return_value=True)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_refresh_missing_stage2_pillars_triggers_gemini_for_unpopulated_rows(
        self, mock_bq, mock_gemini
    ):
        row_missing = DummyRow('10', gemini_profiled_at='2026-01-01 00:00:00+00:00')
        row_missing.has_stage2_pillars = False
        row_present = DummyRow('11', gemini_profiled_at='2026-01-01 00:00:00+00:00')
        row_present.has_stage2_pillars = True

        post_row_10 = DummyRow('10', gemini_profiled_at='2099-01-01 00:00:00+00:00')
        post_row_10.has_stage2_pillars = True

        client = MagicMock()
        check_1 = MagicMock()
        check_1.result.return_value = [row_missing, row_present]
        check_2 = MagicMock()
        check_2.result.return_value = [post_row_10, row_present]
        client.query.side_effect = [check_1, check_2, MagicMock(), MagicMock()]
        mock_bq.return_value = client

        train_model('p', 'd', 't', 'm', dry_run=False, refresh_missing_stage2_pillars=True)

        mock_gemini.assert_called_once()
        assert mock_gemini.call_args.kwargs['fhrsids'] == ['10']

    @patch('app.services.bqml_training.bigquery.Client')
    def test_training_select_keeps_delisted_ratings_while_preflight_excludes_delisted(self, mock_bq):
        from app.services.bqml_training import build_training_select, run_jit_preflight

        tree_sql = build_training_select('p', 'd', 'p.d.t', model_family='boosted_tree')
        lin_sql = build_training_select('p', 'd', 'p.d.t', model_family='linear_reg')
        assert "IS DISTINCT FROM 'delisted'" not in tree_sql
        assert "IS DISTINCT FROM 'delisted'" not in lin_sql
        assert "!= 'delisted'" not in tree_sql
        assert "!= 'delisted'" not in lin_sql

        client = _mock_client([])
        run_jit_preflight(client, 'p', 'd', 't')
        preflight_sql = client.query.call_args_list[0].args[0]
        assert "m.fsa_status IS DISTINCT FROM 'delisted'" in preflight_sql


class TestTableAndLiveModelGuards:
    """Training on a copy or passing linear_reg must never overwrite live tables or models."""

    @patch('app.services.bqml_training.enrich_restaurants_by_fhrsid', return_value=1)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_training_preflight_passes_source_table_to_maps(self, mock_bq, mock_maps):
        mock_bq.return_value = _mock_client([DummyRow('1', maps_lookup_at=None)])

        train_model('p', 'd', 'fsa_copy', 'eval_m', dry_run=False)

        assert mock_maps.call_args.kwargs['bq_path'] == 'p.d.fsa_copy'

    @patch('app.services.bqml_training.bigquery.Client')
    def test_linear_reg_refuses_primary_model_name(self, mock_bq):
        import pytest

        with pytest.raises(ValueError, match='_linear'):
            train_model(
                'p',
                'd',
                'fsa_master',
                'restaurant_preference_model',
                model_family='linear_reg',
            )
        mock_bq.assert_not_called()

    @patch('app.services.bqml_training.bigquery.Client')
    def test_non_default_table_refuses_live_model_names(self, mock_bq):
        import pytest

        cases = [
            ('restaurant_preference_model', 'boosted_tree'),
            ('restaurant_preference_model_linear', 'linear_reg'),
            ('restaurant_preference_model ', 'boosted_tree'),
            ('RESTAURANT_PREFERENCE_MODEL', 'boosted_tree'),
        ]
        for model_name, model_family in cases:
            for dry_run in (False, True):
                with pytest.raises(ValueError, match='Refusing to train live model name'):
                    train_model(
                        'p',
                        'd',
                        'fsa_copy',
                        model_name,
                        model_family=model_family,
                        dry_run=dry_run,
                    )
        mock_bq.assert_not_called()

    @patch('app.services.bqml_training.bigquery.Client')
    def test_boosted_tree_refuses_linear_suffix_model_names(self, mock_bq):
        import pytest

        for model_name in ('restaurant_preference_model_linear', 'eval_m_linear', 'eval_m_LINEAR'):
            with pytest.raises(ValueError, match='_linear'):
                train_model('p', 'd', 'fsa_master', model_name, model_family='boosted_tree')
        mock_bq.assert_not_called()

    @patch('app.services.bqml_training.bigquery.Client')
    def test_linear_reg_refuses_bare_linear_suffix(self, mock_bq):
        import pytest

        with pytest.raises(ValueError, match='_linear'):
            train_model('p', 'd', 'fsa_copy', '_linear', model_family='linear_reg')
        mock_bq.assert_not_called()

    @patch('app.services.bqml_training._materialize_model_weight_tables')
    @patch('app.services.ml_prediction.rescore_all_in_scope_predictions', return_value=0)
    @patch('app.services.bqml_training.bigquery.Client')
    def test_non_default_table_or_model_skips_weight_table_materialization(
        self, mock_bq, _mock_rescore, mock_materialize
    ):
        client = MagicMock()
        client.query.return_value = MagicMock(job_id='copy-job')
        mock_bq.return_value = client

        train_model('p', 'd', 'fsa_copy', 'eval_m', dry_run=False, skip_preflight=True)
        train_model('p', 'd', 'fsa_master', 'eval_m', dry_run=False, skip_preflight=True)
        train_model('p', 'd', 'fsa_copy', 'eval_m_linear', model_family='linear_reg', dry_run=False, skip_preflight=True)

        mock_materialize.assert_not_called()




