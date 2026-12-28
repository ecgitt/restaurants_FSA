import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from google.cloud import bigquery

from app.services.bq_ingest import (
    ORIGINAL_COLUMNS_TO_KEEP,
    BigQueryExecutionError,
    _normalize_column_name,
    append_to_bigquery,
    load_fhrsids_from_bq,
    load_filtered_data_from_bq,
    write_to_bigquery,
)

NEW_BQ_SCHEMA = [
    bigquery.SchemaField(_normalize_column_name('fhrsid'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('businessname'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('addressline1'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('addressline2'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('addressline3'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('postcode'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('localauthorityname'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('ratingvalue'), 'STRING', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('newratingpending'), 'BOOLEAN', mode='NULLABLE'),
    bigquery.SchemaField(_normalize_column_name('first_seen'), 'DATE', mode='NULLABLE'),
]


class MockIdRow:
    def __init__(self, fhrsid):
        self.fhrsid = fhrsid


@patch('google.cloud.bigquery.Client')
def test_load_fhrsids_from_bq_selects_only_the_id_column(mock_client_cls):
    """Deduping the weekly ingest needs the IDs and nothing else.

    `SELECT *` here materialises every column of every row -- including the
    Gemini JSON blobs -- to build a set of strings.
    """
    mock_client = mock_client_cls.return_value
    mock_client.query.return_value.result.return_value = [MockIdRow('1'), MockIdRow('2')]

    result = load_fhrsids_from_bq('test-proj', 'test-dset', 'test-tbl')

    assert result == {'1', '2'}
    mock_client.query.assert_called_once_with(
        "SELECT fhrsid FROM `test-proj.test-dset.test-tbl`"
    )


@patch('google.cloud.bigquery.Client')
def test_load_fhrsids_from_bq_skips_null_ids(mock_client_cls):
    mock_client = mock_client_cls.return_value
    mock_client.query.return_value.result.return_value = [MockIdRow('1'), MockIdRow(None)]

    assert load_fhrsids_from_bq('p', 'd', 't') == {'1'}


@patch('google.cloud.bigquery.Client')
def test_load_fhrsids_from_bq_raises_instead_of_returning_empty(mock_client_cls):
    """A failed read must not read as 'the table is empty'.

    The caller appends everything the FSA API returned that is not in this set,
    so swallowing the error would duplicate the entire fetch.
    """
    mock_client = mock_client_cls.return_value
    mock_client.query.side_effect = Exception("credentials expired")

    with pytest.raises(BigQueryExecutionError):
        load_fhrsids_from_bq('p', 'd', 't')


@patch('builtins.print') # Patched print
@patch('google.cloud.bigquery.Client')
def test_write_to_bigquery_logic_with_fixed_schema(mock_bq_client_constructor, mock_print):
    mock_bq_client_instance = mock_bq_client_constructor.return_value
    mock_load_job = MagicMock()
    mock_bq_client_instance.load_table_from_dataframe.return_value = mock_load_job
    mock_load_job.result.return_value = None

    # Prepare input data according to ORIGINAL_COLUMNS_TO_KEEP
    data = {
        'FHRSID': ["1", "2"],
        'BusinessName': ['Cafe Foo', 'Bar Boo'],
        'AddressLine1': ['1 Street', '2 Avenue'],
        'AddressLine2': ['Town', 'City'],
        'AddressLine3': ['', ''],
        'PostCode': ['PC1 1PC', 'PC2 2PC'],
        'LocalAuthorityName': ['Council A', 'Council B'],
        'RatingValue': ['5', '3'], # API often gives strings
        'NewRatingPending': ['false', 'true'], # API often gives strings for boolean
        'first_seen': ['2023-01-01', '2023-01-02']
    }
    # Ensure all columns from ORIGINAL_COLUMNS_TO_KEEP are present for robust test
    for col in ORIGINAL_COLUMNS_TO_KEEP:
        if col not in data:
            data[col] = [None] * len(data['FHRSID'])

    df = pd.DataFrame(data)
    # Ensure FHRSID is string as it would be from data_processing layer
    df['FHRSID'] = df['FHRSID'].astype(str)
    # NewRatingPending is also often a string from APIs
    df['NewRatingPending'] = df['NewRatingPending'].astype(str)


    project_id = "test-project"
    dataset_id = "test-dataset"
    table_id = "test-table"

    # Call write_to_bigquery (no columns_to_select or bq_schema arguments)
    result = write_to_bigquery(
        df=df.copy(),
        project_id=project_id,
        dataset_id=dataset_id,
        table_id=table_id,
        columns_to_select=ORIGINAL_COLUMNS_TO_KEEP, # Added columns_to_select
        bq_schema=NEW_BQ_SCHEMA # Added bq_schema
    )

    assert result is True, "write_to_bigquery should return True on success"
    mock_bq_client_instance.load_table_from_dataframe.assert_called_once()

    loaded_df_call_args = mock_bq_client_instance.load_table_from_dataframe.call_args
    assert loaded_df_call_args is not None, "load_table_from_dataframe was not called"

    loaded_df = loaded_df_call_args[0][0]
    job_config_passed = loaded_df_call_args[1]['job_config']

    # Assertions on loaded_df (sanitized column names, types)
    sanitized_original_cols = sorted(_normalize_column_name(col) for col in ORIGINAL_COLUMNS_TO_KEEP)
    assert sorted(loaded_df.columns) == sanitized_original_cols

    # Check FHRSID type (should be string as per NEW_BQ_SCHEMA)
    sanitized_fhrsid_col = _normalize_column_name('FHRSID')
    assert pd.api.types.is_string_dtype(loaded_df[sanitized_fhrsid_col]), \
        f"{sanitized_fhrsid_col} column in loaded_df should be string, got {loaded_df[sanitized_fhrsid_col].dtype}"
    assert loaded_df[sanitized_fhrsid_col].tolist() == ["1", "2"]

    # Check NewRatingPending type (should be boolean after processing)
    sanitized_nrp_col = _normalize_column_name('NewRatingPending')
    assert pd.api.types.is_bool_dtype(loaded_df[sanitized_nrp_col]) or loaded_df[sanitized_nrp_col].dtype == 'boolean', \
        f"{sanitized_nrp_col} column should be boolean, got {loaded_df[sanitized_nrp_col].dtype}"
    # Using .fillna(False) because pd.NA might be actual value for boolean if original was None/empty
    # and direct list comparison might fail. Expected: [False, True]
    # Handle potential pd.NA if conversion from None/"other" string results in it
    expected_bool_series = pd.Series([False, True], name=sanitized_nrp_col).astype('boolean')
    pd.testing.assert_series_equal(loaded_df[sanitized_nrp_col].astype('boolean'), expected_bool_series, check_dtype=False)


    # Assertions on job_config
    assert job_config_passed.schema == NEW_BQ_SCHEMA
    assert job_config_passed.write_disposition == bigquery.WriteDisposition.WRITE_TRUNCATE


class TestAppendToBigQuery(unittest.TestCase): # Changed to use unittest.TestCase for easier class-based structure
    @patch('builtins.print') # Patched print
    @patch('google.cloud.bigquery.Client')
    def test_append_successful(self, mock_bq_client, mock_print):
        mock_job = MagicMock()
        mock_bq_client.return_value.load_table_from_dataframe.return_value = mock_job
        mock_job.result.return_value = None

        # Prepare data according to NEW_BQ_SCHEMA (sanitized names)
        sanitized_schema_names = [field.name for field in NEW_BQ_SCHEMA]
        data = {
            'fhrsid': ["1", "2"],
            'businessname': ['Restaurant A', 'Restaurant B'],
            'addressline1': ['Main St', 'High St'],
            'addressline2': ['Anytown', 'Othertown'],
            'addressline3': ['', ''],
            'postcode': ['A1 1AA', 'B2 2BB'],
            'localauthorityname': ['Council X', 'Council Y'],
            'ratingvalue': ['5', '4'], # Kept as string, type conversion handled by BQ or later if needed by schema
            'newratingpending': [False, True], # Boolean directly for sanitized input
            'first_seen': ['2023-03-01', '2023-03-02']
        }
        # Ensure all columns from NEW_BQ_SCHEMA are present
        for col_name in sanitized_schema_names:
            if col_name not in data:
                data[col_name] = [None] * len(data['fhrsid']) # Ensure same length

        df = pd.DataFrame(data)
        # Ensure correct dtypes as per NEW_BQ_SCHEMA expectations for fhrsid (string) and newratingpending (bool)
        # The append_to_bigquery function itself has specific dtype handling for these.
        df['fhrsid'] = df['fhrsid'].astype(str)
        df['newratingpending'] = df['newratingpending'].astype(bool)


        project_id = "test-project"
        dataset_id = "test-dataset"
        table_id = "test-table"

        # Call append_to_bigquery (no schema argument)
        result = append_to_bigquery(df.copy(), project_id, dataset_id, table_id, bq_schema=NEW_BQ_SCHEMA)

        self.assertTrue(result)
        mock_bq_client.return_value.load_table_from_dataframe.assert_called_once()

        args_list = mock_bq_client.return_value.load_table_from_dataframe.call_args_list
        self.assertEqual(len(args_list), 1)

        called_df = args_list[0][0][0]
        job_config = args_list[0][1]['job_config']

        self.assertEqual(job_config.write_disposition, bigquery.WriteDisposition.WRITE_APPEND)
        self.assertEqual(job_config.schema, NEW_BQ_SCHEMA) # Assert schema is NEW_BQ_SCHEMA

        # Assert types in the DataFrame passed to BQ
        # fhrsid should be string as per NEW_BQ_SCHEMA and internal function logic
        self.assertTrue(pd.api.types.is_string_dtype(called_df[_normalize_column_name('FHRSID')]))
        # newratingpending should be boolean
        self.assertTrue(pd.api.types.is_bool_dtype(called_df[_normalize_column_name('NewRatingPending')]))

        # Check that only columns in NEW_BQ_SCHEMA are present
        self.assertEqual(set(called_df.columns), set(sanitized_schema_names))

    @patch('builtins.print') # Patched print
    @patch('google.cloud.bigquery.Client')
    def test_append_failure_on_load(self, mock_bq_client, mock_print):
        mock_bq_client.return_value.load_table_from_dataframe.side_effect = Exception("BQ API error")

        # Prepare minimal DataFrame matching NEW_BQ_SCHEMA structure
        sanitized_schema_names = [field.name for field in NEW_BQ_SCHEMA]
        data = {name: [None] for name in sanitized_schema_names} # Minimal data
        data['fhrsid'] = ["1"] # Ensure fhrsid is present and string
        data['newratingpending'] = [False] # Ensure newratingpending is present and bool
        df = pd.DataFrame(data)
        df['fhrsid'] = df['fhrsid'].astype(str)
        df['newratingpending'] = df['newratingpending'].astype(bool)


        result = append_to_bigquery(df.copy(), "p", "d", "t", bq_schema=NEW_BQ_SCHEMA)
        self.assertFalse(result)

    @patch('builtins.print') # Patched print
    @patch('google.cloud.bigquery.Client')
    def test_append_empty_dataframe(self, mock_bq_client, mock_print):
        sanitized_schema_names = [field.name for field in NEW_BQ_SCHEMA]
        empty_df = pd.DataFrame(columns=sanitized_schema_names)
        # Ensure dtypes for critical columns if df was not empty, important for BQ client
        empty_df['fhrsid'] = empty_df['fhrsid'].astype(str) if 'fhrsid' in empty_df else pd.Series(dtype=str)
        empty_df['newratingpending'] = empty_df['newratingpending'].astype(bool) if 'newratingpending' in empty_df else pd.Series(dtype=bool)


        project_id = "test-project"
        dataset_id = "test-dataset"
        table_id = "test-table"

        result = append_to_bigquery(empty_df.copy(), project_id, dataset_id, table_id, bq_schema=NEW_BQ_SCHEMA)

        self.assertTrue(result)
        mock_bq_client.return_value.load_table_from_dataframe.assert_called_once()

    @patch('builtins.print') # Patched print
    @patch('google.cloud.bigquery.Client')
    def test_column_subsetting_and_ordering_for_append(self, mock_bq_client, mock_print):
        mock_job = MagicMock()
        mock_bq_client.return_value.load_table_from_dataframe.return_value = mock_job
        mock_job.result.return_value = None

        # Data with extra field and unsorted columns
        data = {
            'businessname': ['Alice Cafe'],
            'fhrsid': ["100"],
            'extra_field': ['skip_me'],
            'newratingpending': [True],
            # Fill other required fields from NEW_BQ_SCHEMA with None or defaults
        }
        sanitized_schema_names = [field.name for field in NEW_BQ_SCHEMA]
        for col_name in sanitized_schema_names:
            if col_name not in data:
                data[col_name] = [None]

        df = pd.DataFrame(data)
        # Ensure dtypes for specific columns
        df['fhrsid'] = df['fhrsid'].astype(str)
        df['newratingpending'] = df['newratingpending'].astype(bool)


        append_to_bigquery(df.copy(), "p", "d", "t", bq_schema=NEW_BQ_SCHEMA)

        called_df = mock_bq_client.return_value.load_table_from_dataframe.call_args[0][0]

        self.assertNotIn('extra_field', called_df.columns)
        # Assert that columns in called_df are exactly those in NEW_BQ_SCHEMA (sanitized names)
        self.assertEqual(set(called_df.columns), set(sanitized_schema_names))
        # Assert order of columns in called_df matches NEW_BQ_SCHEMA
        self.assertEqual(list(called_df.columns), sanitized_schema_names)


    @patch('builtins.print') # Patched print
    @patch('google.cloud.bigquery.Client')
    def test_append_to_bigquery_fhrsid_string_handling(self, mock_bq_client_constructor, mock_print):
        mock_bq_client_instance = mock_bq_client_constructor.return_value
        mock_load_job = MagicMock()
        mock_bq_client_instance.load_table_from_dataframe.return_value = mock_load_job
        mock_load_job.result.return_value = None

        # Data for fhrsid (should be string as per NEW_BQ_SCHEMA)
        # append_to_bigquery will ensure it's string if schema says string
        sanitized_schema_names = [field.name for field in NEW_BQ_SCHEMA]
        num_records = 4 # Define the number of records for consistent array lengths

        # Initialize data with arrays of consistent length
        data = {name: [None] * num_records for name in sanitized_schema_names}

        # Update specific columns with test data
        data.update({
            'fhrsid': [123, "456", 789.0, None],
            'businessname': ['v1', 'v2', 'v3', 'v4'],
            'newratingpending': [False, True, False, True]
        })
        sample_df = pd.DataFrame(data)

        # Ensure all columns from NEW_BQ_SCHEMA are present; this step might be redundant now
        # but kept for safety, ensuring all schema columns are in the DataFrame.
        for col_name in sanitized_schema_names:
            if col_name not in sample_df.columns:
                 sample_df[col_name] = pd.Series([pd.NA] * num_records, dtype=object)


        result = append_to_bigquery(sample_df.copy(), "p", "d", "t", bq_schema=NEW_BQ_SCHEMA)

        self.assertTrue(result, "append_to_bigquery should return True on success")

        mock_bq_client_instance.load_table_from_dataframe.assert_called_once()
        args, _kwargs = mock_bq_client_instance.load_table_from_dataframe.call_args
        loaded_df = args[0]

        fhrsid_sanitized = _normalize_column_name('FHRSID')
        self.assertTrue(pd.api.types.is_string_dtype(loaded_df[fhrsid_sanitized]) or loaded_df[fhrsid_sanitized].dtype == 'object',
                        f"{fhrsid_sanitized} column should be string type, but was {loaded_df[fhrsid_sanitized].dtype}")

        # Recreate series for comparison based on actual internal astype(str) behavior for various inputs
        # Ensure all elements in the expected series are explicitly strings, including 'None' for None.
        expected_list = ["123", "456", "789.0"]

        # Convert the actual series to a list of Python strings for comparison
        actual_list = loaded_df[fhrsid_sanitized].tolist()

        self.assertEqual(actual_list[:3], expected_list)


class TestManualReviewIsGone(unittest.TestCase):
    """A free-text status column, superseded by `in_scope` + `user_rating`.

    Nothing wrote it but the ingest default, nothing read it but a filter
    parameter no caller passed, and the UI only displayed it.
    """

    def test_the_load_schema_does_not_name_it(self):
        from app.services.bq_ingest import MASTER_BQ_SCHEMA
        self.assertNotIn('manual_review', [f.name for f in MASTER_BQ_SCHEMA])

    def test_the_ingest_does_not_carry_it(self):
        self.assertNotIn('manual_review', ORIGINAL_COLUMNS_TO_KEEP)

    def test_neither_filter_takes_a_review_status(self):
        import inspect

        from app.services.bq_ingest import load_filtered_data_from_bq
        from app.services.gemini_enrichment import execute_gemini_enrichment
        for fn in (execute_gemini_enrichment, load_filtered_data_from_bq):
            self.assertNotIn('review_status_filter', inspect.signature(fn).parameters, fn.__name__)

    def test_the_bulk_writer_cannot_set_it(self):
        """`bulk_update_reviews` accepted it as a writable column. The UI never
        passed one -- it writes `in_scope`, `user_rating` and `rating_source`."""
        import inspect

        from app.services import review_store
        source = inspect.getsource(review_store.bulk_update_reviews)
        self.assertNotIn('manual_review', source)


@patch('google.cloud.bigquery.Client')
def test_load_filtered_data_with_postcode(mock_client_cls):
    """Test SQL generation for postcode area filtering."""
    mock_client = mock_client_cls.return_value
    mock_job = mock_client.query.return_value
    mock_job.result.return_value = []

    load_filtered_data_from_bq(
        'proj', 'ds', 'tbl',
        postcode_areas=['SE1', "E'1"] # Test escaping
    )

    args, _kwargs = mock_client.query.call_args
    query = args[0]

    # Check for correct SPLIT logic and escaping
    # Note: query string formatting might vary slightly, checking for substring presence
    assert "SPLIT(postcode, ' ')[SAFE_OFFSET(0)] IN ('SE1', 'E''1')" in query


@patch('google.cloud.bigquery.Client')
def test_load_filtered_data_with_date(mock_client_cls):
    """Test SQL generation for first_seen_start_date filtering."""
    mock_client = mock_client_cls.return_value
    mock_job = mock_client.query.return_value
    mock_job.result.return_value = []

    load_filtered_data_from_bq(
        'proj', 'ds', 'tbl',
        first_seen_start_date='2023-01-01'
    )

    args, _kwargs = mock_client.query.call_args
    query = args[0]

    assert "AND first_seen >= '2023-01-01'" in query


@patch('google.cloud.bigquery.Client')
def test_load_filtered_data_with_local_authority(mock_client_cls):
    """Test SQL generation for local_authority_filter filtering."""
    mock_client = mock_client_cls.return_value
    mock_job = mock_client.query.return_value
    mock_job.result.return_value = []

    load_filtered_data_from_bq(
        'proj', 'ds', 'tbl',
        local_authority_filter=['Aberdeen City', "King's Lynn"]
    )

    args, _kwargs = mock_client.query.call_args
    query = args[0]

    # Check for inclusion and escaping
    assert "AND localauthorityname IN ('Aberdeen City', 'King''s Lynn')" in query


class TestTheV1TextColumnIsGone(unittest.TestCase):
    """The column is dropped from the live table, so nothing may name it.

    `MASTER_BQ_SCHEMA` is the load schema for the weekly cron's
    `append_to_bigquery`. A column listed here that the table does not have
    fails the scheduled ingest -- silently, once a week, in a Cloud Run Job
    nobody is watching. That is why these assertions are worth having rather
    than trusting a grep at drop time.
    """

    def test_the_load_schema_does_not_name_it(self):
        from app.services.bq_ingest import MASTER_BQ_SCHEMA
        self.assertNotIn('gemini_insights', [f.name for f in MASTER_BQ_SCHEMA])

    def test_the_structured_column_is_untouched(self):
        """`gemini_insights_structured` is the V2 audit trail and stays."""
        from app.services.bq_ingest import MASTER_BQ_SCHEMA
        self.assertIn('gemini_insights_structured', [f.name for f in MASTER_BQ_SCHEMA])

    def test_the_ingest_does_not_carry_it(self):
        """`ORIGINAL_COLUMNS_TO_KEEP` is a flat key copy of the FSA payload.
        The FSA API has never returned this field; the entry only existed to
        reserve a NULL in a column that no longer exists.
        """
        self.assertNotIn('gemini_insights', ORIGINAL_COLUMNS_TO_KEEP)

    def test_the_filter_it_backed_is_gone(self):
        """`gemini_insights_status` filtered on a column that has been NULL on
        every row since the V2 merge started nulling it, and no caller ever
        passed it. Keeping the parameter would mean keeping a WHERE clause
        against a dropped column.
        """
        import inspect

        from app.services.bq_ingest import load_filtered_data_from_bq
        self.assertNotIn('gemini_insights_status',
                         inspect.signature(load_filtered_data_from_bq).parameters)


class TestAFailedReadIsNotAnEmptyResult(unittest.TestCase):
    """D9: three readers returned `[]` both when the table held no matching
    rows and when the query never ran.

    The visible symptom was the UI. `load_data_into_state` already wraps its
    load in `try/except` and shows the exception, but nothing ever reached it
    -- the helper caught the failure, logged it server-side and handed back an
    empty list, so an expired credential rendered as "No data found matching
    criteria." The user's reasonable response to that message is to widen the
    filters, which cannot work.

    An empty result and a failed read are different facts and the caller has
    to be able to tell them apart. These raise; the empty-but-successful case
    keeps returning `[]`, which is the half that stops this becoming noise.
    """

    def _client_that_fails(self, message="403 Request had insufficient authentication scopes"):
        client = MagicMock()
        client.query.side_effect = Exception(message)
        return client

    @patch('app.services.bq_ingest.bigquery.Client')
    def test_a_failed_filtered_load_raises(self, mock_client):
        from app.services.bq_ingest import (
            BigQueryExecutionError,
            load_filtered_data_from_bq,
        )
        mock_client.return_value = self._client_that_fails()

        with self.assertRaises(BigQueryExecutionError):
            load_filtered_data_from_bq('p', 'd', 't')

    @patch('app.services.bq_ingest.bigquery.Client')
    def test_a_load_that_matched_nothing_still_returns_empty(self, mock_client):
        """The converse, and the reason this is a behaviour change rather than
        a blanket `raise`. Nothing matching the filters is a normal answer."""
        from app.services.bq_ingest import load_filtered_data_from_bq
        client = MagicMock()
        client.query.return_value.result.return_value = []
        mock_client.return_value = client

        self.assertEqual(load_filtered_data_from_bq('p', 'd', 't'), [])

    @patch('app.services.bq_ingest.bigquery.Client')
    def test_the_message_carries_the_cause_and_the_table(self, mock_client):
        """The UI prints this string. "Error loading data:" on its own sends
        someone to the logs; naming the table and quoting BigQuery's own
        complaint is the difference between a wrong filter and a dead token."""
        from app.services.bq_ingest import (
            BigQueryExecutionError,
            load_filtered_data_from_bq,
        )
        mock_client.return_value = self._client_that_fails("403 insufficient authentication scopes")

        with self.assertRaises(BigQueryExecutionError) as ctx:
            load_filtered_data_from_bq('proj', 'ds', 'tbl')

        self.assertIn('proj.ds.tbl', str(ctx.exception))
        self.assertIn('403', str(ctx.exception))

    @patch('app.services.bq_ingest.bigquery.Client')
    def test_the_original_exception_is_chained(self, mock_client):
        """`raise ... from e` keeps the traceback. Without it the BigQuery
        stack -- the part that says which credential and which scope -- is
        replaced by ours."""
        from app.services.bq_ingest import (
            BigQueryExecutionError,
            load_filtered_data_from_bq,
        )
        mock_client.return_value = self._client_that_fails()

        with self.assertRaises(BigQueryExecutionError) as ctx:
            load_filtered_data_from_bq('p', 'd', 't')

        self.assertIsNotNone(ctx.exception.__cause__)
