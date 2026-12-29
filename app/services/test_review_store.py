import unittest
from unittest.mock import MagicMock, patch

import pandas as pd


class TestBulkUpdateTempTableCleanup(unittest.TestCase):

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery', return_value=True)
    def test_temp_table_is_dropped_when_the_merge_fails(self, mock_write, mock_client_cls):
        """The delete sat after the MERGE inside the try, so a failed MERGE leaked it."""
        from app.services.review_store import bulk_update_reviews
        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.result.side_effect = Exception("merge failed")

        success, _ = bulk_update_reviews(
            'p', 'd', 't', pd.DataFrame({'fhrsid': ['1'], 'in_scope': [True]})
        )

        self.assertFalse(success)
        self.assertTrue(mock_client.delete_table.called)


class TestBulkUpdateReviews(unittest.TestCase):

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery')
    def test_bulk_update_reviews_logic(self, mock_write, mock_client_cls):
        from app.services.review_store import bulk_update_reviews
        # Setup mocks
        mock_client = mock_client_cls.return_value
        mock_query_job = MagicMock()
        mock_client.query.return_value = mock_query_job
        mock_query_job.result.return_value = None
        mock_query_job.num_dml_affected_rows = 5

        mock_write.return_value = True

        # Simulate UI input
        selected_fhrsids = ["1", "2", "3"]
        project_id = "test-project"
        dataset_id = "test-dataset"
        table_id = "test-table"

        # Logic to be implemented in UI or helper
        # Create DataFrame
        df_update = pd.DataFrame({
            'fhrsid': selected_fhrsids,
            'in_scope': [True] * len(selected_fhrsids)
        })

        # Call existing service function
        success, message = bulk_update_reviews(project_id, dataset_id, table_id, df_update)

        # Assertions
        self.assertTrue(success)
        self.assertIn("5 rows updated", message)

        # Verify write_to_bigquery called with correct DataFrame
        mock_write.assert_called_once()
        args, kwargs = mock_write.call_args
        df_passed = kwargs.get('df') if 'df' in kwargs else args[0]

        self.assertEqual(len(df_passed), 3)
        self.assertEqual(list(df_passed['fhrsid']), selected_fhrsids)
        self.assertEqual(list(df_passed['in_scope']), [True] * 3)

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery')
    def test_bulk_update_reviews_logic_with_user_rating(self, mock_write, mock_client_cls):
        from app.services.review_store import bulk_update_reviews
        mock_client = mock_client_cls.return_value
        mock_query_job = MagicMock()
        mock_client.query.return_value = mock_query_job
        mock_query_job.result.return_value = None
        mock_query_job.num_dml_affected_rows = 5

        mock_write.return_value = True

        selected_fhrsids = ['1', '2', '3']
        user_rating = 5
        project_id = 'test-project'
        dataset_id = 'test-dataset'
        table_id = 'test-table'

        df_update = pd.DataFrame({
            'fhrsid': selected_fhrsids,
            'user_rating': [user_rating] * len(selected_fhrsids),
            'rating_source': ['visited'] * len(selected_fhrsids),
        })

        success, _message = bulk_update_reviews(project_id, dataset_id, table_id, df_update)

        self.assertTrue(success)
        mock_write.assert_called_once()
        args, kwargs = mock_write.call_args
        df_passed = kwargs.get('df') if 'df' in kwargs else args[0]

        self.assertIn('user_rating', df_passed.columns)
        self.assertIn('in_scope', df_passed.columns)
        self.assertEqual(list(df_passed['in_scope']), [True, True, True])
        temp_table_arg = args[3]
        self.assertTrue(temp_table_arg.startswith('temp_update_reviews_'))
        self.assertEqual(len(temp_table_arg), len('temp_update_reviews_') + 12)

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery')
    def test_bulk_update_reviews_rejects_invalid_ratings_and_missing_source(self, mock_write, mock_bq):
        from app.services.review_store import bulk_update_reviews

        for bad_df in [
            pd.DataFrame({'fhrsid': ['1'], 'user_rating': [0], 'rating_source': ['desk']}),
            pd.DataFrame({'fhrsid': ['1'], 'user_rating': [7], 'rating_source': ['desk']}),
            pd.DataFrame({'fhrsid': ['1'], 'user_rating': [8], 'rating_source': ['visited']}),
            pd.DataFrame({'fhrsid': ['1'], 'user_rating': [4.5], 'rating_source': ['desk']}),
            pd.DataFrame({'fhrsid': ['1'], 'user_rating': [True], 'rating_source': ['desk']}),
            pd.DataFrame({'fhrsid': ['1'], 'user_rating': [4]}),  # missing rating_source
            pd.DataFrame({'fhrsid': ['1'], 'user_rating': [4], 'rating_source': ['google']}),
            pd.DataFrame({'fhrsid': ['1'], 'rating_source': ['unknown']}),
        ]:
            success, msg = bulk_update_reviews('p', 'd', 't', bad_df)
            self.assertFalse(success, msg)
        mock_write.assert_not_called()
        mock_bq.assert_not_called()

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery', return_value=True)
    def test_bulk_update_reviews_preserves_explicit_in_scope_false_when_rating(self, mock_write, mock_client_cls):
        from app.services.review_store import bulk_update_reviews

        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.num_dml_affected_rows = 1
        df_update = pd.DataFrame({
            'fhrsid': ['1'],
            'user_rating': [2],
            'rating_source': ['desk'],
            'in_scope': [False],
        })
        success, _ = bulk_update_reviews('p', 'd', 't', df_update)
        self.assertTrue(success)
        df_passed = mock_write.call_args.args[0]
        self.assertEqual(list(df_passed['in_scope']), [False])

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery')
    def test_bulk_update_reviews_rejects_blank_values_in_batch(self, mock_write, mock_bq):
        from app.services.review_store import bulk_update_reviews

        for bad_df in [
            pd.DataFrame({'fhrsid': ['1', '2'], 'user_rating': [5, None], 'rating_source': ['visited', 'visited']}),
            pd.DataFrame({'fhrsid': ['1', '2'], 'user_rating': [5, 4], 'rating_source': ['visited', '']}),
            pd.DataFrame({'fhrsid': ['1', '2'], 'user_rating': [5, 4], 'rating_source': ['visited', None]}),
            pd.DataFrame({'fhrsid': ['1', '2'], 'in_scope': [True, None]}),
            pd.DataFrame({'fhrsid': ['1'], 'in_scope': ['']}),
            pd.DataFrame({'fhrsid': ['1'], 'in_scope': ['   ']}),
            pd.DataFrame({'fhrsid': ['1'], 'in_scope': ['maybe']}),
            pd.DataFrame({'fhrsid': ['1'], 'in_scope': ['null']}),
            pd.DataFrame({'fhrsid': ['1'], 'in_scope': ['n/a']}),
            pd.DataFrame({'fhrsid': ['1', '2'], 'in_scope': [True, '']}),
            pd.DataFrame({'fhrsid': ['1', '2'], 'in_scope': [False, '   ']}),
            pd.DataFrame({'fhrsid': ['1'], 'in_scope': [['true']]}),
        ]:
            success, msg = bulk_update_reviews('p', 'd', 't', bad_df)
            self.assertFalse(success, f"expected rejection for {bad_df.to_dict('list')}: {msg}")
        mock_write.assert_not_called()
        mock_bq.assert_not_called()

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery', return_value=True)
    def test_bulk_update_reviews_accepts_valid_in_scope_representations(self, mock_write, mock_client_cls):
        import numpy as np

        from app.services.review_store import bulk_update_reviews

        mock_client = mock_client_cls.return_value
        mock_client.query.return_value.num_dml_affected_rows = 3
        df_update = pd.DataFrame({
            'fhrsid': ['1', '2', '3'],
            'in_scope': [np.bool_(False), 'yes', '0'],
        })
        success, msg = bulk_update_reviews('p', 'd', 't', df_update)
        self.assertTrue(success, msg)
        df_passed = mock_write.call_args.args[0]
        self.assertEqual(list(df_passed['in_scope']), [False, True, False])

    @patch('app.services.review_store.bigquery.Client')
    @patch('app.services.review_store.write_to_bigquery', return_value=True)
    def test_bulk_update_reviews_fails_on_zero_or_partial_row_updates(self, mock_write, mock_client_cls):
        from app.services.review_store import bulk_update_reviews

        mock_client = mock_client_cls.return_value
        for affected in (0, 1, None, True, False):
            mock_client.query.return_value.num_dml_affected_rows = affected
            df_update = pd.DataFrame({
                'fhrsid': ['1', '2'],
                'user_rating': [5, 4],
                'rating_source': ['visited', 'desk'],
            })
            success, msg = bulk_update_reviews('p', 'd', 't', df_update)
            self.assertFalse(success, f"expected failure for affected={affected!r}")
            self.assertIn('2', msg)
        for affected in (True, False):
            mock_client.query.return_value.num_dml_affected_rows = affected
            df_one = pd.DataFrame({
                'fhrsid': ['1'],
                'user_rating': [5],
                'rating_source': ['visited'],
            })
            success, msg = bulk_update_reviews('p', 'd', 't', df_one)
            self.assertFalse(success, f"expected failure for 1-row affected={affected!r}")
            self.assertIn('1', msg)
