from unittest.mock import MagicMock, patch

from app.services.maps_enrichment import enrich_restaurants_by_fhrsid


class DummyRow:
    def __init__(self, fhrsid='123', BusinessName='Taste of Sichuan',
                 PostCode='SW16 1AA', AddressLine1='1 High St'):
        self.fhrsid = fhrsid
        self.BusinessName = BusinessName
        self.PostCode = PostCode
        self.AddressLine1 = AddressLine1


def _mock_client(rows):
    client = MagicMock()
    select_job = MagicMock()
    select_job.result.return_value = rows
    client.query.side_effect = [select_job, MagicMock()]
    return client


def _merge_query(client):
    """The second query issued is the MERGE."""
    return client.query.call_args_list[1].args[0]


def _response(payload, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = payload
    return resp


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_places_miss_does_not_erase_existing_coordinates(mock_bq, mock_post, _sleep):
    """A Places miss must not clear latitude/longitude.

    The miss payload carries latitude=None, and the MERGE used to assign it
    unconditionally. Harmless while nothing else populated those columns, but
    destructive once FSA coordinates are stored at ingest.
    """
    client = _mock_client([DummyRow()])
    mock_bq.return_value = client
    mock_post.return_value = _response({})

    enrich_restaurants_by_fhrsid(fhrsids=['123'])

    merge = _merge_query(client)
    assert 'latitude=IFNULL(S.latitude, T.latitude)' in merge
    assert 'longitude=IFNULL(S.longitude, T.longitude)' in merge


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_places_hit_still_writes_coordinates(mock_bq, mock_post, _sleep):
    client = _mock_client([DummyRow()])
    mock_bq.return_value = client
    mock_post.return_value = _response({
        "places": [{
            "rating": 4.7,
            "userRatingCount": 2723,
            "location": {"latitude": 51.42, "longitude": -0.12},
            "types": ["restaurant"],
        }]
    })

    enrich_restaurants_by_fhrsid(fhrsids=['123'])

    loaded_rows = client.load_table_from_json.call_args.args[0]
    assert loaded_rows[0]['latitude'] == 51.42
    assert loaded_rows[0]['longitude'] == -0.12
    assert client.delete_table.called


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_places_free_price_level_zero_and_special_chars_preserved(mock_bq, mock_post, _sleep):
    """PRICE_LEVEL_FREE (0) must not be coerced to NULL, and quotes/backslashes must load safely."""
    client = _mock_client([DummyRow(fhrsid="123", BusinessName="O'Brien's \\ Grill")])
    mock_bq.return_value = client
    mock_post.return_value = _response({
        "places": [{
            "priceLevel": "PRICE_LEVEL_FREE",
            "rating": 4.4,
            "userRatingCount": 88,
            "googleMapsUri": "https://maps.google.com/?q=O'Brien's\\Grill",
            "websiteUri": "https://obriens.example/\\menu",
            "types": ["restaurant"],
        }]
    })

    enrich_restaurants_by_fhrsid(fhrsids=['123'])

    loaded_rows = client.load_table_from_json.call_args.args[0]
    assert loaded_rows[0]['price_level'] == 0
    assert loaded_rows[0]['maps_url'] == "https://maps.google.com/?q=O'Brien's\\Grill"
    assert loaded_rows[0]['website_url'] == "https://obriens.example/\\menu"
    temp_table = client.create_table.call_args.args[0]
    assert temp_table.expires is not None
    client.delete_table.assert_called_once()


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_hit_without_location_preserves_coordinates(mock_bq, mock_post, _sleep):
    """Places can return a match with no location; that is not a reason to clear ours."""
    client = _mock_client([DummyRow()])
    mock_bq.return_value = client
    mock_post.return_value = _response({"places": [{"rating": 4.1, "userRatingCount": 10}]})

    enrich_restaurants_by_fhrsid(fhrsids=['123'])

    merge = _merge_query(client)
    assert 'latitude=IFNULL(S.latitude, T.latitude)' in merge


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_a_permanent_miss_is_not_re_queried(mock_bq, mock_post, _sleep):
    """The do-not-retry guard reads `maps_lookup_at`, not `maps_rating`.

    `maps_rating = -1` used to carry two meanings at once: "Places has nothing
    for this" and "do not spend another lookup on it". Phase 5 retired the
    sentinel and nulled those 243 ratings, so a guard on `maps_rating IS NULL`
    now reads every permanent miss as never-tried and re-queries it forever --
    the paid version of D1.
    """
    client = _mock_client([])
    mock_bq.return_value = client

    enrich_restaurants_by_fhrsid(fhrsids=[])

    select_query = client.query.call_args_list[0].args[0]
    assert 'maps_lookup_at IS NULL' in select_query
    assert 'maps_rating IS NULL' not in select_query


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_force_regen_still_overrides_the_guard(mock_bq, mock_post, _sleep):
    """Re-checking a stale lookup on purpose must stay possible."""
    client = _mock_client([])
    mock_bq.return_value = client

    enrich_restaurants_by_fhrsid(fhrsids=[], force_regen=True)

    assert 'maps_lookup_at IS NULL' not in client.query.call_args_list[0].args[0]


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_a_miss_records_the_lookup_instead_of_a_sentinel(mock_bq, mock_post, _sleep):
    """The merge writes the flags the guard now reads, and no more `-1`.

    Without this the guard change is a one-way door: Phase 5 cleaned the
    existing sentinels, but the next Places miss would write a fresh one and
    leave `maps_lookup_at` NULL, putting the row straight back in the queue.
    """
    client = _mock_client([DummyRow()])
    mock_bq.return_value = client
    mock_post.return_value = _response({})

    enrich_restaurants_by_fhrsid(fhrsids=['123'])

    merge = _merge_query(client)
    assert 'maps_found' in merge
    assert 'maps_lookup_at' in merge
    assert '-1' not in merge


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_places_http_call_passes_explicit_timeout(mock_bq, mock_post, _sleep):
    client = _mock_client([DummyRow()])
    mock_bq.return_value = client
    mock_post.return_value = _response({})

    enrich_restaurants_by_fhrsid(fhrsids=['123'])

    assert mock_post.call_args.kwargs.get('timeout') == 10
    assert client.query.call_count == 2


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_stalled_bigquery_select_cancels_job_and_raises(mock_bq, mock_post, _sleep):
    import pytest

    from app.core.profile_freshness import PreFlightEnrichmentError

    client = MagicMock()
    stalled_job = MagicMock()
    stalled_job.result.side_effect = TimeoutError("BigQuery SELECT timed out")
    client.query.return_value = stalled_job
    mock_bq.return_value = client

    with pytest.raises(PreFlightEnrichmentError, match="Maps BigQuery SELECT failed or timed out"):
        enrich_restaurants_by_fhrsid(fhrsids=['123'])

    stalled_job.cancel.assert_called_once()
    mock_post.assert_not_called()


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_places_http_failures_exceeding_5_percent_raise_preflight_error(mock_bq, mock_post, _sleep):
    import pytest

    from app.core.profile_freshness import PreFlightEnrichmentError

    # 1 row targeted, 1 fails (100% > 5%) -> raises
    client = _mock_client([DummyRow('1')])
    mock_bq.return_value = client
    mock_post.side_effect = TimeoutError("socket hung")

    with pytest.raises(PreFlightEnrichmentError, match="Maps Places API failed"):
        enrich_restaurants_by_fhrsid(fhrsids=['1'])


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_places_http_failure_within_5_percent_tolerance_succeeds(mock_bq, mock_post, _sleep):
    # 20 rows targeted, 1 fails (5% <= 5% allowed=1), 19 succeed -> returns 19
    rows = [DummyRow(str(i)) for i in range(20)]
    client = _mock_client(rows)
    mock_bq.return_value = client
    mock_post.side_effect = [TimeoutError("transient")] + [_response({}) for _ in range(19)]

    updated = enrich_restaurants_by_fhrsid(fhrsids=[str(i) for i in range(20)])
    assert updated == 19


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_progress_callback_emits_every_10_rows_and_flushes_every_50_rows(mock_bq, mock_post, _sleep):
    rows = [DummyRow(str(i), BusinessName=f"Resto {i}") for i in range(120)]
    client = MagicMock()
    select_job = MagicMock()
    select_job.result.return_value = rows
    # 1 SELECT + 3 MERGE batches (50 + 50 + 20)
    client.query.side_effect = [select_job, MagicMock(), MagicMock(), MagicMock()]
    mock_bq.return_value = client
    mock_post.return_value = _response({"places": [{"rating": 4.6, "userRatingCount": 42}]})

    msgs = []
    updated = enrich_restaurants_by_fhrsid(
        fhrsids=[str(i) for i in range(120)],
        progress_callback=msgs.append,
    )

    assert updated == 120
    # 1 SELECT + 3 MERGE queries
    assert client.query.call_count == 4
    lookup_msgs = [m for m in msgs if "Maps lookup " in m]
    merge_msgs = [m for m in msgs if "Merged Maps batch to BigQuery" in m]
    # 120 / 10 = 12 lookup progress messages
    assert len(lookup_msgs) == 12
    assert "Maps lookup 10/120" in lookup_msgs[0]
    assert "Resto 9 (4.6★)" in lookup_msgs[0]
    assert "Maps lookup 120/120 (100%)" in lookup_msgs[-1]
    # 3 incremental MERGE confirmations (50/120, 100/120, 120/120)
    assert len(merge_msgs) == 3
    assert "(50/120 complete)" in merge_msgs[0]
    assert "(100/120 complete)" in merge_msgs[1]
    assert "(120/120 complete)" in merge_msgs[2]


@patch('app.services.maps_enrichment.bigquery.Client')
def test_select_query_excludes_delisted_rows(mock_bq):
    client = _mock_client([])
    mock_bq.return_value = client

    enrich_restaurants_by_fhrsid(fhrsids=['1599285'], force_regen=True)

    select_sql = client.query.call_args_list[0].args[0]
    assert "fsa_status IS DISTINCT FROM 'delisted'" in select_sql


@patch('app.services.maps_enrichment.time.sleep')
@patch('app.services.maps_enrichment.requests.post')
@patch('app.services.maps_enrichment.bigquery.Client')
def test_explicit_bq_path_targets_copy_instead_of_default_table(mock_bq, mock_post, _sleep):
    client = _mock_client([DummyRow()])
    mock_bq.return_value = client
    mock_post.return_value = _response({})

    enrich_restaurants_by_fhrsid(fhrsids=['123'], bq_path='p.d.fsa_copy')

    select_sql = client.query.call_args_list[0].args[0]
    merge_sql = _merge_query(client)
    assert '`p.d.fsa_copy`' in select_sql
    assert '`p.d.fsa_copy`' in merge_sql
    assert 'fsa_master' not in select_sql
    assert 'fsa_master' not in merge_sql


@patch('app.services.maps_enrichment.bigquery.Client')
def test_empty_bq_path_is_rejected_without_falling_back_to_live_table(mock_bq):
    import pytest

    with pytest.raises(ValueError):
        enrich_restaurants_by_fhrsid(fhrsids=['123'], bq_path='')
    mock_bq.assert_not_called()


