import inspect
from unittest.mock import MagicMock, patch

from app.services.gemini_enrichment import execute_gemini_enrichment


def test_bq_utils_default_model_endpoint():
    """Verify that execute_gemini_enrichment defaults to gemini-3.8-flash."""
    sig = inspect.signature(execute_gemini_enrichment)
    assert sig.parameters["model_endpoint"].default == "gemini-3.8-flash"


@patch("app.services.gemini_enrichment.bigquery.Client")
def test_bq_utils_query_generates_gemini_3_8_flash_endpoint(mock_client_cls):
    """Verify that execute_gemini_enrichment injects gemini-3.8-flash into the BQ query."""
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
    assert "publishers/google/models/gemini-3.8-flash" in insights_query
    assert '"googleSearch": {}' in insights_query
    assert '"googleMaps": {}' in insights_query
