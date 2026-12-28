"""Guards on the SQL templates.

These are format strings executed against production. A placeholder that is
renamed on one side only, or a stray brace in the prompt text, fails at
`.format()` time inside a BigQuery call -- not here, where it is cheap.
"""
import json
import string
import threading
import time
from unittest.mock import MagicMock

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

