import unittest
from unittest.mock import MagicMock, patch

from app.services.bq_ingest import load_filtered_data_from_bq


class TestFsaLivenessBqUtils(unittest.TestCase):
    """Tests for `touch_seen_fhrsids`, `candidates_for_liveness_check`,
    `mark_fhrsids_delisted`, `link_superseded`, and `include_delisted` in
    `load_filtered_data_from_bq` / `execute_gemini_enrichment`."""

    @patch('app.services.fsa_liveness.bigquery.Client')
    def test_touch_seen_fhrsids_updates_last_seen_and_reactivates_delisted(self, mock_client_cls):
        from app.services.fsa_liveness import touch_seen_fhrsids

        mock_client = mock_client_cls.return_value
        job = MagicMock()
        job.num_dml_affected_rows = 2
        mock_client.query.return_value = job

        updated = touch_seen_fhrsids("p", "d", "t", ["101", "102"], today="2026-10-12")
        self.assertEqual(updated, 2)
        sql = mock_client.query.call_args.args[0]
        self.assertIn("last_seen = @today", sql)
        self.assertIn("fsa_status = 'active'", sql)
        self.assertIn("delisted_at = NULL", sql)

    @patch('app.services.fsa_liveness.bigquery.Client')
    def test_mark_fhrsids_delisted_sets_delisted_status_and_timestamp(self, mock_client_cls):
        from app.services.fsa_liveness import mark_fhrsids_delisted

        mock_client = mock_client_cls.return_value
        job = MagicMock()
        job.num_dml_affected_rows = 1
        mock_client.query.return_value = job

        updated = mark_fhrsids_delisted("p", "d", "t", ["1599285"], today="2026-10-12")
        self.assertEqual(updated, 1)
        sql = mock_client.query.call_args.args[0]
        self.assertIn("fsa_status = 'delisted'", sql)
        self.assertIn("delisted_at = COALESCE(T.delisted_at, @today)", sql)

    @patch('app.services.fsa_liveness.bigquery.Client')
    def test_candidates_for_liveness_check_queries_unseen_active_rows_in_bbox(self, mock_client_cls):
        from app.services.fsa_liveness import candidates_for_liveness_check

        mock_client = mock_client_cls.return_value
        job = MagicMock()
        row1 = MagicMock()
        row1.fhrsid = "1599285"
        job.result.return_value = [row1]
        mock_client.query.return_value = job

        ids = candidates_for_liveness_check(
            "p", "d", "t",
            area_bbox=(51.4, 51.6, -0.2, 0.0),
            today="2026-10-12",
        )
        self.assertEqual(ids, ["1599285"])
        sql = mock_client.query.call_args.args[0]
        self.assertIn("fsa_status IS DISTINCT FROM 'delisted'", sql)
        self.assertIn("ratingvalue NOT IN ('1', '2', '3', '4', '5')", sql)
        self.assertIn("latitude BETWEEN @min_lat AND @max_lat", sql)

    @patch('app.services.fsa_liveness.bigquery.Client')
    def test_touch_seen_fhrsids_refreshes_ratingvalue_when_rating_updates_provided(self, mock_client_cls):
        from app.services.fsa_liveness import touch_seen_fhrsids

        mock_client = mock_client_cls.return_value
        job = MagicMock()
        job.num_dml_affected_rows = 1
        mock_client.query.return_value = job

        updated = touch_seen_fhrsids(
            "p", "d", "t",
            ["150858"],
            today="2026-10-16",
            rating_updates={"150858": {"ratingvalue": "4", "newratingpending": False, "latitude": 51.4184, "longitude": -0.083}},
        )
        self.assertEqual(updated, 1)
        loaded_rows = mock_client.load_table_from_json.call_args.args[0]
        self.assertEqual(loaded_rows, [{
            "fhrsid": "150858",
            "ratingvalue": "4",
            "newratingpending": False,
            "latitude": 51.4184,
            "longitude": -0.083,
        }])
        temp_table = mock_client.create_table.call_args.args[0]
        self.assertIsNotNone(temp_table.expires)
        mock_client.delete_table.assert_called_once()
        sql = mock_client.query.call_args.args[0]
        self.assertIn("ratingvalue = COALESCE(S.ratingvalue, T.ratingvalue)", sql)
        self.assertIn("newratingpending = COALESCE(S.newratingpending, T.newratingpending)", sql)
        self.assertIn("latitude = COALESCE(T.latitude, S.latitude)", sql)
        self.assertIn("longitude = COALESCE(T.longitude, S.longitude)", sql)

    @patch('app.services.fsa_liveness.bigquery.Client')
    def test_link_superseded_enforces_delisted_to_active_100m_and_blank_only_visited_first(self, mock_client_cls):
        from app.services.fsa_liveness import link_superseded

        mock_client = mock_client_cls.return_value
        job_link = MagicMock()
        job_link.num_dml_affected_rows = 3
        job_carry = MagicMock()
        job_carry.num_dml_affected_rows = 2
        mock_client.query.side_effect = [job_link, job_carry]

        linked = link_superseded("p", "d", "t", new_ids=["1906200", "1871661"])
        self.assertEqual(linked, 3)
        self.assertEqual(mock_client.query.call_count, 2)

        link_sql = mock_client.query.call_args_list[0].args[0]
        carry_sql = mock_client.query.call_args_list[1].args[0]

        self.assertIn("D.fsa_status = 'delisted'", link_sql)
        self.assertIn("A.fsa_status = 'active'", link_sql)
        self.assertIn("ST_DISTANCE", link_sql)
        self.assertIn("<= 100.0", link_sql)
        self.assertIn("COALESCE(T.user_rating, S.d_best_rated.user_rating)", carry_sql)
        self.assertIn("= 'visited'", carry_sql)
        self.assertIn("COALESCE(T.in_scope, S.d_in_scope)", carry_sql)
        self.assertNotIn("S.d_rated_first_seen > T.first_seen", carry_sql)
        self.assertIn("D.superseded_by IN (", carry_sql)
        self.assertIn("SELECT DISTINCT superseded_by", carry_sql)

    @patch('app.services.fsa_liveness.bigquery.Client')
    def test_link_superseded_runs_all_link_chunks_before_carry_over(self, mock_client_cls):
        from app.services.fsa_liveness import _SCOPE_CHUNK_SIZE, link_superseded

        mock_client = mock_client_cls.return_value
        job = MagicMock()
        job.num_dml_affected_rows = 1
        mock_client.query.return_value = job

        ids = [str(i) for i in range(_SCOPE_CHUNK_SIZE + 1)]
        linked = link_superseded("p", "d", "t", new_ids=ids)
        self.assertEqual(linked, 2)
        sqls = [c.args[0] for c in mock_client.query.call_args_list]
        self.assertEqual(len(sqls), 4)
        self.assertIn("UPDATE SET T.superseded_by = S.active_fhrsid", sqls[0])
        self.assertIn("UPDATE SET T.superseded_by = S.active_fhrsid", sqls[1])
        self.assertIn("d_best_rated", sqls[2])
        self.assertIn("d_best_rated", sqls[3])

    @patch('app.services.bq_ingest.bigquery.Client')
    def test_load_filtered_data_from_bq_excludes_delisted_by_default_and_includes_when_requested(self, mock_client_cls):

        mock_client = mock_client_cls.return_value
        mock_job = MagicMock()
        mock_job.result.return_value = []
        mock_client.query.return_value = mock_job

        load_filtered_data_from_bq("p", "d", "t", include_delisted=False)
        sql_default = mock_client.query.call_args_list[0].args[0]
        self.assertIn("fsa_status IS DISTINCT FROM 'delisted'", sql_default)

        load_filtered_data_from_bq("p", "d", "t", include_delisted=True)
        sql_included = mock_client.query.call_args_list[1].args[0]
        self.assertNotIn("fsa_status IS DISTINCT FROM 'delisted'", sql_included)

    @patch('app.services.gemini_enrichment.bigquery.Client')
    def test_execute_gemini_enrichment_excludes_delisted_rows(self, mock_client_cls):
        from app.services.gemini_enrichment import execute_gemini_enrichment

        mock_client = mock_client_cls.return_value
        execute_gemini_enrichment("p", "d", "t", fhrsids=["123"])
        sql_targeted = mock_client.query.call_args_list[0].args[0]
        self.assertIn("fsa_status IS DISTINCT FROM 'delisted'", sql_targeted)
