"""Guards on the SQL templates.

These are format strings executed against production. A placeholder that is
renamed on one side only, or a stray brace in the prompt text, fails at
`.format()` time inside a BigQuery call -- not here, where it is cheap.
"""

import inspect
import json
import string
import threading
import time
import unittest
from unittest.mock import (
    MagicMock,
    patch,
)

import pytest

from app.core.pillar_schema import PILLAR_FIELDS, sql_json_object_regex
from app.services.gemini_enrichment import (
    GEMINI_BQ_TIMEOUT_SECONDS,
    GEMINI_ENRICHMENT_BATCH_SIZE,
    GEMINI_ENRICHMENT_MAX_CONCURRENCY,
    MODEL_PARAMS_JSON,
    SCRIPT_BULK_UPDATE_MERGE,
    SCRIPT_GENERATE_INSIGHTS,
    SCRIPT_IDENTIFY_RECENTS,
    SCRIPT_MERGE_INSIGHTS,
    execute_gemini_enrichment,
)


def _placeholders(template):
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


EXPECTED_PLACEHOLDERS = {
    SCRIPT_IDENTIFY_RECENTS: {
        'project_id', 'dataset_id', 'source_table', 'target_table_recents', 'filter_condition',
    },
    SCRIPT_GENERATE_INSIGHTS: {
        'project_id', 'dataset_id', 'source_table_recents', 'target_table_insights',
        'connection_id', 'model_endpoint', 'model_params_json',
    },
    SCRIPT_MERGE_INSIGHTS: {
        'project_id', 'dataset_id', 'source_table_insights', 'target_table_master',
    },
    SCRIPT_BULK_UPDATE_MERGE: {
        'project_id', 'dataset_id', 'target_table', 'source_table_temp', 'update_set_clause',
    },
}


@pytest.mark.parametrize(
    "template,expected", EXPECTED_PLACEHOLDERS.items(), ids=range(len(EXPECTED_PLACEHOLDERS))
)
def test_templates_take_exactly_the_documented_placeholders(template, expected):
    assert _placeholders(template) == expected


@pytest.mark.parametrize("template", EXPECTED_PLACEHOLDERS)
def test_templates_render(template):
    """An unescaped brace in the prompt would raise here rather than mid-query.

    The JSON-unwrap regex is the one place a brace is meant to survive
    rendering, so it is stripped before the check rather than exempting the
    whole template -- a stray brace elsewhere in the merge still fails.
    """
    rendered = template.format(**dict.fromkeys(_placeholders(template), 'x'))
    assert '{' not in rendered.replace("'''", "").replace(sql_json_object_regex(), "")


def test_the_prompt_survives_a_null_field():
    """Concatenating a NULL in BigQuery yields NULL, so one missing column makes
    the whole prompt NULL and AI.GENERATE returns nothing. The address lines
    were already guarded; `postcode` and `businessname` were not, which is why
    7 labelled rows had never been profiled despite being retried on every
    training and prediction run. See D-16."""
    string_columns = (
        'businessname', 'postcode', 'addressline1', 'addressline2', 'addressline3',
        'localauthorityname', 'maps_types', 'business_status', 'website_url', 'maps_url',
    )
    for column in string_columns:
        assert f"COALESCE({column}, '')" in SCRIPT_GENERATE_INSIGHTS, column
    numeric_columns = ('latitude', 'longitude', 'maps_rating', 'maps_reviews', 'price_level')
    for column in numeric_columns:
        assert f"COALESCE(CAST({column} AS STRING), '')" in SCRIPT_GENERATE_INSIGHTS, column
    # Ensure no bare column reference survives alongside the guarded one.
    for column in string_columns + numeric_columns:
        assert f",{column}," not in SCRIPT_GENERATE_INSIGHTS.replace(' ', ''), column


def test_scratch_tables_expire():
    """Both scratch tables live in the production dataset; neither may outlive its run."""
    for template in (SCRIPT_IDENTIFY_RECENTS, SCRIPT_GENERATE_INSIGHTS):
        assert 'expiration_timestamp' in template


def test_model_params_are_valid_json():
    """The string is interpolated into a raw BigQuery literal, so nothing validates it downstream."""
    params = json.loads(MODEL_PARAMS_JSON)
    gen_cfg = params['generationConfig']
    assert gen_cfg['maxOutputTokens'] > 0
    assert gen_cfg['thinkingConfig'] == {'thinkingLevel': 'HIGH'}
    assert 'temperature' not in gen_cfg
    assert 'topP' not in gen_cfg
    safety = {item['category']: item['threshold'] for item in params['safetySettings']}
    assert len(safety) == 4
    assert all(threshold == 'OFF' for threshold in safety.values())
    assert GEMINI_ENRICHMENT_BATCH_SIZE == 10
    assert GEMINI_BQ_TIMEOUT_SECONDS == 300.0


def test_model_params_enable_google_search_and_maps_grounding():
    """Both Google Search and Google Maps grounding tools must be enabled in model_params."""
    params = json.loads(MODEL_PARAMS_JSON)
    tools = params.get('tools', [])
    assert {'googleSearch': {}} in tools
    assert {'googleMaps': {}} in tools
    sys_text = params['systemInstruction']['parts'][0]['text']
    assert 'GROUNDING & RESEARCH PROTOCOL' in sys_text
    assert 'Anti-Hallucination & Sparse-Evidence Rule' in sys_text
    assert 'Integer (1-5)' in sys_text


def test_prompt_softly_leans_away_from_takeaway_primary_without_hard_caps():
    """Soft takeaway-primary lean preserves humble sit-down dining rooms while steering
    `dining_pace_score` and `match_score` away from takeaway counters with secondary seats."""
    params = json.loads(MODEL_PARAMS_JSON)
    sys_text = params['systemInstruction']['parts'][0]['text']
    assert 'Takeaway-Primary / Counter-Order Lean' in sys_text
    assert 'deducting 8-15 points' in sys_text
    assert 'Do NOT penalize humble, no-frills proper sit-down dining rooms' in sys_text
    assert 'cap `match_score` at `<= 60`' not in sys_text
    assert GEMINI_ENRICHMENT_MAX_CONCURRENCY == 3


def test_parallel_batch_enrichment_runs_ai_generate_concurrently_and_serializes_merge():
    """Multi-batch enrichment runs AI.GENERATE concurrently while serializing BigQuery MERGE."""
    state_lock = threading.Lock()
    in_flight_generate = 0
    max_in_flight_generate = 0
    in_flight_merge = 0
    max_in_flight_merge = 0
    generate_barrier = threading.Barrier(3, timeout=5.0)

    def fake_query(sql: str):
        job = MagicMock()
        job.num_dml_affected_rows = 2

        def fake_result(timeout=None):
            nonlocal in_flight_generate, max_in_flight_generate, in_flight_merge, max_in_flight_merge
            if 'AI.GENERATE' in sql:
                with state_lock:
                    in_flight_generate += 1
                    max_in_flight_generate = max(max_in_flight_generate, in_flight_generate)
                generate_barrier.wait()
                with state_lock:
                    in_flight_generate -= 1
                return []
            if 'MERGE `' in sql:
                with state_lock:
                    in_flight_merge += 1
                    max_in_flight_merge = max(max_in_flight_merge, in_flight_merge)
                time.sleep(0.05)
                with state_lock:
                    in_flight_merge -= 1
                return []
            return []

        job.result.side_effect = fake_result
        return job

    mock_client = MagicMock()
    mock_client.query.side_effect = fake_query

    ok = execute_gemini_enrichment(
        project_id='p',
        dataset_id='d',
        master_table_id='t',
        fhrsids=['1', '2', '3', '4', '5', '6'],
        batch_size=2,
        max_concurrency=3,
        client=mock_client,
    )
    assert ok is True
    assert max_in_flight_generate == 3
    assert max_in_flight_merge == 1
    assert mock_client.delete_table.call_count == 6


def test_keyboard_interrupt_cancels_queued_gemini_batches():
    """Ctrl-C during concurrent enrichment must stop queued batches from starting."""
    lock = threading.Lock()
    started = 0
    first_done = False

    def fake_query(sql: str):
        nonlocal started
        job = MagicMock()
        job.num_dml_affected_rows = 1

        def fake_result(timeout=None):
            nonlocal started
            if 'AI.GENERATE' in sql:
                with lock:
                    started += 1
                time.sleep(0.08)
            return []

        job.result.side_effect = fake_result
        return job

    def interrupt_on_first_merge(msg: str) -> None:
        nonlocal first_done
        if 'merged:' in msg and not first_done:
            first_done = True
            raise KeyboardInterrupt("simulated Ctrl-C")

    mock_client = MagicMock()
    mock_client.query.side_effect = fake_query
    ids = [str(i) for i in range(20)]

    with pytest.raises(KeyboardInterrupt):
        execute_gemini_enrichment(
            project_id='p',
            dataset_id='d',
            master_table_id='t',
            fhrsids=ids,
            batch_size=1,
            max_concurrency=2,
            progress_callback=interrupt_on_first_merge,
            client=mock_client,
        )

    assert started <= 4, f"Expected queued batches to be cancelled, but {started}/20 started"


def test_model_params_carry_no_triple_quote():
    """It is embedded in r-triple-quotes -- a triple quote inside would terminate the literal early."""
    assert "'''" not in MODEL_PARAMS_JSON


class TestMergeWritesTypedColumns:
    """Phase 6 dual-write. Every new profile must land in the typed columns as
    well as the JSON blob, or the Phase 5 backfill starts decaying the moment
    the next enrichment run finishes."""

    def test_every_canonical_column_is_assigned(self):
        for field in PILLAR_FIELDS:
            assert f"T.{field.column} =" in SCRIPT_MERGE_INSIGHTS, field.column

    def test_it_reads_the_scratch_table_not_the_master(self):
        """The raw payload is on S; T's own column is not written until this
        same statement, so extracting from T would read the previous run."""
        assert 'T.gemini_insights_structured, ' not in SCRIPT_MERGE_INSIGHTS
        assert SCRIPT_MERGE_INSIGHTS.count('S.gemini_insights') >= len(PILLAR_FIELDS)

    def test_it_no_longer_nulls_the_retired_v1_column(self):
        """`T.gemini_insights = NULL` was how the V2 merge cleared the V1 text
        as it superseded it. The column is dropped, so the assignment is now a
        reference to a column that does not exist -- and a MERGE that fails is
        a MERGE that loses a profile already paid for.
        """
        assert 'T.gemini_insights = NULL' not in SCRIPT_MERGE_INSIGHTS

    def test_the_raw_payload_is_still_kept(self):
        """`gemini_insights_structured` stays the audit trail: it is the only
        way to re-derive a column after a schema change, and the one row whose
        profile is unparseable exists only there."""
        assert 'T.gemini_insights_structured = S.gemini_insights' in SCRIPT_MERGE_INSIGHTS

    def test_it_stamps_the_profile_time(self):
        """Without this, Phase 7's staleness sweep re-profiles every row the
        merge just paid for."""
        assert 'T.gemini_profiled_at = CURRENT_TIMESTAMP()' in SCRIPT_MERGE_INSIGHTS

    def test_missing_scores_are_not_defaulted(self):
        assert 'IFNULL' not in SCRIPT_MERGE_INSIGHTS
        assert 'COALESCE' not in SCRIPT_MERGE_INSIGHTS

    def test_it_reads_the_nested_paths(self):
        assert '$.1_value_and_volume.rating' in SCRIPT_MERGE_INSIGHTS
        assert '1_value_and_volume_rating' not in SCRIPT_MERGE_INSIGHTS

    def test_a_failed_generation_is_not_recorded_as_a_profile(self):
        """AI.GENERATE returns NULL when its prompt is NULL. Merging that would
        stamp gemini_profiled_at on a row with no profile, which reads as fresh
        to a staleness sweep and as missing to the JIT guard -- the row is then
        retried forever and never refreshed. Observed live on 7 rows."""
        assert 'WHEN MATCHED AND S.gemini_insights IS NOT NULL THEN' in SCRIPT_MERGE_INSIGHTS

    def test_the_braces_in_the_unwrap_regex_are_escaped(self):
        """The template goes through `.format()`. A single brace here raises
        KeyError mid-enrichment, after the AI.GENERATE call has been paid for."""
        assert sql_json_object_regex(for_format_template=True) in SCRIPT_MERGE_INSIGHTS
        assert sql_json_object_regex() not in SCRIPT_MERGE_INSIGHTS

    def test_untriaged_in_scope_auto_resolves_from_pillar_6_without_overwriting_triage(self):
        """When `T.in_scope` is NULL, `SCRIPT_MERGE_INSIGHTS` auto-resolves it
        from Pillar 6 (`is_sit_down_restaurant IS TRUE AND type = 'RESTAURANT_DINING'`)
        while preserving any existing human triage (`T.in_scope IS NOT NULL`)."""
        assert 'T.in_scope = IF(' in SCRIPT_MERGE_INSIGHTS
        assert 'T.in_scope IS NOT NULL' in SCRIPT_MERGE_INSIGHTS
        assert "'RESTAURANT_DINING'" in SCRIPT_MERGE_INSIGHTS


class TestBqUtilsGeminiSelection(unittest.TestCase):

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_execute_gemini_enrichment_with_fhrsids(self, mock_client_cls):
        """Test that passing fhrsids modifies the generated SQL correctly."""
        mock_client = mock_client_cls.return_value
        mock_job = MagicMock()
        mock_client.query.return_value = mock_job

        fhrsids = ['123', '456']
        project_id = 'test-proj'
        dataset_id = 'test-ds'
        master_table = 'master'

        # Execute with fhrsids
        # Need to import execute_gemini_enrichment locally or ensure it is available in module scope
        from app.services.gemini_enrichment import execute_gemini_enrichment

        execute_gemini_enrichment(
            project_id=project_id,
            dataset_id=dataset_id,
            master_table_id=master_table,
            fhrsids=fhrsids
        )

        # Verify the first query (IDENTIFY_RECENTS)
        call_args = mock_client.query.call_args_list[0]
        query_executed = call_args[0][0]

        self.assertIn("CAST(fhrsid AS STRING) IN ('123', '456')", query_executed)
        self.assertNotIn("DATE_DIFF", query_executed)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_execute_gemini_enrichment_default(self, mock_client_cls):
        """Test default behavior uses date/status filters."""
        mock_client = mock_client_cls.return_value
        mock_job = MagicMock()
        mock_client.query.return_value = mock_job

        from app.services.gemini_enrichment import execute_gemini_enrichment

        execute_gemini_enrichment(
            project_id='test-proj',
            dataset_id='test-ds',
            master_table_id='master',
            days_recent=30,
        )

        call_args = mock_client.query.call_args_list[0]
        query_executed = call_args[0][0]

        self.assertIn("DATE_DIFF", query_executed)
        self.assertNotIn("fhrsid IN", query_executed)


class TestTheDefaultFilterAsksWhetherItIsARestaurant(unittest.TestCase):
    """The untargeted branch picked its rows by `manual_review`, a free-text
    column with a typo in it ('prending', 2 rows) whose dominant value is
    'rejected' on 9,348 rows that are `in_scope = TRUE`. It answered "has a
    human typed something here", which is not the question worth spending a
    Gemini call on. `in_scope` answers "is this a sit-down restaurant".
    """

    def _filter(self, mock_client_cls, **kwargs):
        from app.services.gemini_enrichment import execute_gemini_enrichment
        mock_client = mock_client_cls.return_value
        execute_gemini_enrichment(
            project_id='test-proj', dataset_id='test-ds', master_table_id='master', **kwargs)
        return mock_client.query.call_args_list[0][0][0]

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_it_no_longer_reads_manual_review(self, mock_client_cls):
        self.assertNotIn('manual_review', self._filter(mock_client_cls))

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_a_known_cafe_is_not_profiled(self, mock_client_cls):
        """`in_scope IS FALSE` is a decision already made, by triage or by the
        profiler itself. Paying to re-profile it is the whole cost defect in
        miniature. 7 of the 153 rows in the current 33-day window are these."""
        self.assertIn('in_scope IS NOT FALSE', self._filter(mock_client_cls))

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_an_untriaged_row_is_still_profiled(self, mock_client_cls):
        """`IS NOT FALSE`, not `IS TRUE`. Every row arrives with `in_scope`
        NULL and stays that way until something judges it -- and profiling is
        usually what does the judging. `IS TRUE` would mean new restaurants
        are never profiled, which is the entire point of the pipeline."""
        sql = self._filter(mock_client_cls)
        self.assertNotIn('in_scope = TRUE', sql)
        self.assertNotIn('in_scope IS TRUE', sql)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_the_date_window_still_applies(self, mock_client_cls):
        """The scope predicate replaces the status one; it does not widen the
        run to the whole table. 11,268 rows at once is not a filter."""
        self.assertIn('DATE_DIFF', self._filter(mock_client_cls, days_recent=30))


class TestGeminiEnrichmentTempTables(unittest.TestCase):
    """The scratch tables live in the production dataset under fixed names."""

    def _run(self, mock_client_cls):
        from app.services.gemini_enrichment import execute_gemini_enrichment
        mock_client = mock_client_cls.return_value
        execute_gemini_enrichment(
            project_id='test-proj', dataset_id='test-ds', master_table_id='master',
            fhrsids=['123'],
        )
        return mock_client, [c[0][0] for c in mock_client.query.call_args_list]

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_temp_tables_are_unique_per_run(self, mock_client_cls):
        """Two concurrent runs sharing `recents` would profile each other's rows.

        Run B's CREATE OR REPLACE lands between run A's create and read, so A
        pays Gemini for B's selection and merges the result over its own.
        """
        _, first = self._run(mock_client_cls)
        mock_client_cls.reset_mock()
        _, second = self._run(mock_client_cls)

        self.assertNotIn('`test-proj.test-ds.recents`', first[0])
        self.assertNotEqual(first[0], second[0])

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_temp_tables_expire(self, mock_client_cls):
        """A run that dies between create and drop must not leak a table forever."""
        _, queries = self._run(mock_client_cls)

        self.assertIn('expiration_timestamp', queries[0])
        self.assertIn('expiration_timestamp', queries[1])

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_temp_tables_are_dropped_after_a_successful_run(self, mock_client_cls):
        mock_client, _ = self._run(mock_client_cls)

        deleted = [c[0][0] for c in mock_client.delete_table.call_args_list]
        self.assertEqual(len(deleted), 2)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_temp_tables_are_dropped_when_the_run_fails(self, mock_client_cls):
        from app.services.gemini_enrichment import execute_gemini_enrichment
        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.result.side_effect = [None, Exception("AI.GENERATE failed")]

        ok = execute_gemini_enrichment(
            project_id='test-proj', dataset_id='test-ds', master_table_id='master',
            fhrsids=['123'],
        )

        self.assertFalse(ok)
        self.assertTrue(mock_client.delete_table.called)


class TestInsightConformanceCheck(unittest.TestCase):
    """Detection, not prevention -- the Phase 3 decision (D-08).

    Five pillar features read zero for the life of the model and nothing in the
    repo said so. The check exists to make that impossible to repeat, which
    means it has to be loud when paths go missing and harmless when it itself
    goes wrong.
    """

    def _conformance_row(self, **overrides):
        from app.core.pillar_schema import PILLAR_FIELDS
        row = {'profiles': 10, 'unparseable': 0}
        row.update({f'missing_{f.column}': 0 for f in PILLAR_FIELDS})
        row.update(overrides)
        return row

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_it_runs_before_the_merge_not_after(self, mock_client_cls):
        """Checking after the merge would describe the whole accumulated column
        rather than the profiles this run just paid for."""
        from app.services.gemini_enrichment import execute_gemini_enrichment
        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.result.return_value = [self._conformance_row()]

        execute_gemini_enrichment(
            project_id='p', dataset_id='d', master_table_id='master', fhrsids=['1'],
        )

        queries = [c[0][0] for c in mock_client.query.call_args_list]
        conformance = [i for i, q in enumerate(queries) if 'COUNTIF' in q and 'missing_' in q]
        merges = [i for i, q in enumerate(queries) if q.strip().startswith('MERGE')]
        self.assertTrue(conformance, "no conformance query was issued")
        self.assertLess(conformance[0], merges[0])

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_a_failing_check_does_not_fail_the_run(self, mock_client_cls):
        """The profiles are already paid for by this point; losing them to a
        broken diagnostic would be a worse bug than the one it detects."""
        from app.services.gemini_enrichment import log_insight_conformance
        mock_client = mock_client_cls.return_value
        mock_client.query.side_effect = Exception("conformance query exploded")

        self.assertIsNone(log_insight_conformance(mock_client, 'p', 'd', 'scratch'))

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_missing_paths_are_logged_as_a_warning(self, mock_client_cls):
        from app.services.gemini_enrichment import log_insight_conformance
        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.result.return_value = [
            self._conformance_row(missing_pillar_value_rating=3, unparseable=1)
        ]

        with self.assertLogs('app.services.gemini_enrichment', level='WARNING') as captured:
            log_insight_conformance(mock_client, 'p', 'd', 'scratch')

        message = "\n".join(captured.output)
        self.assertIn('pillar_value_rating=3', message)
        self.assertIn('unparseable=1', message)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_a_clean_run_does_not_warn(self, mock_client_cls):
        """A check that cries wolf on every run stops being read."""
        from app.services.gemini_enrichment import log_insight_conformance
        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.result.return_value = [self._conformance_row()]

        with self.assertLogs('app.services.gemini_enrichment', level='INFO') as captured:
            log_insight_conformance(mock_client, 'p', 'd', 'scratch')

        self.assertNotIn('WARNING', "\n".join(captured.output))

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_the_check_reads_the_scratch_table_not_the_master(self, mock_client_cls):
        from app.services.gemini_enrichment import log_insight_conformance
        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.result.return_value = [self._conformance_row()]

        log_insight_conformance(mock_client, 'p', 'd', 'genairesults_temp_abc')

        sql = mock_client.query.call_args[0][0]
        self.assertIn('`p.d.genairesults_temp_abc`', sql)
        self.assertNotIn('fsa_master', sql)


class TestGeminiChunkingTimeoutsAndMergeGate(unittest.TestCase):

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_large_fhrsids_list_is_chunked_into_bounded_batches_with_progress(self, mock_client_cls):
        from app.services.gemini_enrichment import execute_gemini_enrichment

        mock_client = mock_client_cls.return_value
        mock_job = MagicMock()
        mock_client.query.return_value = mock_job

        progress_msgs = []
        fhrsids = [str(i) for i in range(60)]
        ok = execute_gemini_enrichment(
            project_id='p',
            dataset_id='d',
            master_table_id='t',
            fhrsids=fhrsids,
            batch_size=25,
            max_concurrency=1,
            progress_callback=progress_msgs.append,
        )

        self.assertTrue(ok)
        # 60 rows / 25 per batch = 3 batches -> 3 start messages + 3 merge completion messages = 6 messages, and 6 temp tables dropped
        self.assertEqual(len(progress_msgs), 6)
        self.assertIn("batch 1/3 (25 restaurant(s), rows 1–25 of 60)", progress_msgs[0])  # noqa: RUF001
        self.assertIn("Gemini batch 1/3 merged:", progress_msgs[1])
        self.assertIn("batch 3/3 (10 restaurant(s), rows 51–60 of 60)", progress_msgs[4])  # noqa: RUF001
        self.assertIn("Gemini batch 3/3 merged:", progress_msgs[5])
        self.assertEqual(mock_client.delete_table.call_count, 6)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_stalled_gemini_query_times_out_and_cancels_bigquery_job(self, mock_client_cls):
        from app.services.gemini_enrichment import execute_gemini_enrichment

        mock_client = mock_client_cls.return_value
        recents_job_1 = MagicMock()
        stalled_insights_1 = MagicMock()
        stalled_insights_1.result.side_effect = TimeoutError("AI.GENERATE timed out after 180s")
        recents_job_2 = MagicMock()
        stalled_insights_2 = MagicMock()
        stalled_insights_2.result.side_effect = TimeoutError("AI.GENERATE timed out on retry")
        mock_client.query.side_effect = [
            recents_job_1, stalled_insights_1,
            recents_job_2, stalled_insights_2,
        ]

        ok = execute_gemini_enrichment(
            project_id='p',
            dataset_id='d',
            master_table_id='t',
            fhrsids=['1'],
            query_timeout=180.0,
        )

        self.assertFalse(ok)
        recents_job_1.result.assert_called_once_with(timeout=180.0)
        stalled_insights_1.result.assert_called_once_with(timeout=180.0)
        stalled_insights_1.cancel.assert_called_once()
        stalled_insights_2.cancel.assert_called_once()
        self.assertEqual(mock_client.delete_table.call_count, 4)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_timeout_bisects_batch_and_retries_single_row_once(self, mock_client_cls):
        """A timed-out 4-row batch splits 4 -> 2 + 2 -> (2 succeeds) and (1 fails twice + 1 succeeds)."""
        from app.services.gemini_enrichment import execute_gemini_enrichment

        mock_client = mock_client_cls.return_value

        def make_ok_jobs():
            conf = MagicMock()
            conf.result.return_value = []
            merge = MagicMock()
            merge.num_dml_affected_rows = 1
            return [MagicMock(), MagicMock(), conf, merge]

        # Batch of 4 times out on insights
        r4 = MagicMock()
        t4 = MagicMock()
        t4.result.side_effect = TimeoutError("4-row timeout")
        # Left half (2 rows) succeeds (merge 2)
        c2 = MagicMock()
        c2.result.return_value = []
        m2 = MagicMock()
        m2.num_dml_affected_rows = 2
        left_ok = [MagicMock(), MagicMock(), c2, m2]
        # Right half (2 rows) times out on insights -> splits into ['2'] and ['3']
        r2 = MagicMock()
        t2 = MagicMock()
        t2.result.side_effect = TimeoutError("2-row timeout")
        # Single ['2'] times out once, then succeeds on retry
        r_s2_a = MagicMock()
        t_s2_a = MagicMock()
        t_s2_a.result.side_effect = TimeoutError("single transient timeout")
        s2_retry_ok = make_ok_jobs()
        # Single ['3'] succeeds
        s3_ok = make_ok_jobs()

        mock_client.query.side_effect = [r4, t4, *left_ok, r2, t2, r_s2_a, t_s2_a, *s2_retry_ok, *s3_ok]

        ok = execute_gemini_enrichment(
            project_id='p',
            dataset_id='d',
            master_table_id='t',
            fhrsids=['0', '1', '2', '3'],
            batch_size=4,
            query_timeout=300.0,
        )

        self.assertTrue(ok)
        t4.cancel.assert_called_once()
        t2.cancel.assert_called_once()
        t_s2_a.cancel.assert_called_once()

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_failed_batch_continues_and_respects_5_percent_gate(self, mock_client_cls):
        """An unrecoverable single-row timeout does not abort remaining batches; 1/20 passes while 2/20 fails."""
        from app.services.gemini_enrichment import execute_gemini_enrichment

        def run_case(fail_count):
            mock_client = mock_client_cls.return_value
            mock_client.reset_mock()
            jobs = []
            # 20 rows, batch_size=1 -> 20 single-row batches.
            # Failed rows fail twice (initial + 1 retry), succeeding rows take 4 queries.
            for idx in range(20):
                if idx < fail_count:
                    for _ in range(2):
                        rj = MagicMock()
                        tj = MagicMock()
                        tj.result.side_effect = TimeoutError(f"row {idx} timeout")
                        jobs.extend([rj, tj])
                else:
                    conf = MagicMock()
                    conf.result.return_value = []
                    merge = MagicMock()
                    merge.num_dml_affected_rows = 1
                    jobs.extend([MagicMock(), MagicMock(), conf, merge])
            mock_client.query.side_effect = jobs
            return execute_gemini_enrichment(
                project_id='p',
                dataset_id='d',
                master_table_id='t',
                fhrsids=[str(i) for i in range(20)],
                batch_size=1,
                max_concurrency=1,
            )

        self.assertTrue(run_case(1))
        self.assertFalse(run_case(2))

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_merge_shortfall_exceeding_5_percent_returns_false(self, mock_client_cls):
        from app.services.gemini_enrichment import execute_gemini_enrichment

        mock_client = mock_client_cls.return_value
        recents_job = MagicMock()
        insights_job = MagicMock()
        conformance_job = MagicMock()
        conformance_job.result.return_value = []
        merge_job = MagicMock()
        # 20 targeted, only 18 merged (2 failed > 1 allowed) -> returns False
        merge_job.num_dml_affected_rows = 18
        mock_client.query.side_effect = [recents_job, insights_job, conformance_job, merge_job]

        ok = execute_gemini_enrichment(
            project_id='p',
            dataset_id='d',
            master_table_id='t',
            fhrsids=[str(i) for i in range(20)],
            batch_size=20,
        )
        self.assertFalse(ok)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_merge_shortfall_within_5_percent_tolerance_returns_true(self, mock_client_cls):
        from app.services.gemini_enrichment import execute_gemini_enrichment

        mock_client = mock_client_cls.return_value
        recents_job = MagicMock()
        insights_job = MagicMock()
        conformance_job = MagicMock()
        conformance_job.result.return_value = []
        merge_job = MagicMock()
        # 20 targeted, 19 merged (1 failed <= 1 allowed) -> returns True
        merge_job.num_dml_affected_rows = 19
        mock_client.query.side_effect = [recents_job, insights_job, conformance_job, merge_job]

        ok = execute_gemini_enrichment(
            project_id='p',
            dataset_id='d',
            master_table_id='t',
            fhrsids=[str(i) for i in range(20)],
            batch_size=20,
        )
        self.assertTrue(ok)


def test_gemini_enrichment_default_model_endpoint():
    """Verify that execute_gemini_enrichment defaults to gemini-4-hydrogen."""
    sig = inspect.signature(execute_gemini_enrichment)
    assert sig.parameters["model_endpoint"].default == "gemini-4-hydrogen"


@patch("app.services.gemini_enrichment.bigquery.Client")
def test_gemini_enrichment_query_generates_gemini_4_hydrogen_high_endpoint(mock_client_cls):
    """Verify gemini-4-hydrogen HIGH config, global endpoint, and grounding tools."""
    mock_client = mock_client_cls.return_value
    mock_job = MagicMock()
    mock_client.query.return_value = mock_job

    success = execute_gemini_enrichment(
        project_id="test-proj",
        dataset_id="test-dataset",
        master_table_id="test-master",
        fhrsids=["123"],
    )
    assert success is True
    call_args_list = mock_client.query.call_args_list
    assert len(call_args_list) >= 2
    insights_query = call_args_list[1][0][0]
    assert "locations/global/publishers/google/models/gemini-4-hydrogen" in insights_query
    assert '"thinkingLevel": "HIGH"' in insights_query
    assert '"temperature"' not in insights_query
    assert '"topP"' not in insights_query
    assert '"googleSearch": {}' in insights_query
    assert '"googleMaps": {}' in insights_query


def test_stop_event_set_during_recents_skips_paid_ai_generate_and_merge():
    import threading

    from app.services.gemini_enrichment import _execute_single_gemini_batch

    stop_event = threading.Event()
    client = MagicMock()

    def _query_side_effect(_sql):
        stop_event.set()
        return MagicMock()

    client.query.side_effect = _query_side_effect

    merged, tracked = _execute_single_gemini_batch(
        client,
        "p",
        "d",
        "t",
        "eu.gemini",
        "gemini-4-hydrogen",
        ["123"],
        60.0,
        stop_event=stop_event,
    )

    assert (merged, tracked) == (0, False)
    assert client.query.call_count == 1
    assert "CREATE OR REPLACE TABLE" in client.query.call_args_list[0].args[0]
