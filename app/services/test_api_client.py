import unittest
from unittest.mock import MagicMock, patch

import requests

from app.services.api_client import (
    FSA_API_HEADERS,
    FSA_API_TIMEOUT,
    FSAAPIError,
    fetch_api_data,
)


class TestApiClient(unittest.TestCase):
    @patch("app.services.api_client.requests.get")
    def test_fetch_api_data_success_sends_timeout_and_headers(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": "success"}
        mock_get.return_value = mock_response

        result = fetch_api_data(0.0, 0.0, 10)
        self.assertEqual(result, {"data": "success"})
        self.assertEqual(mock_get.call_args.kwargs["timeout"], FSA_API_TIMEOUT)
        self.assertEqual(mock_get.call_args.kwargs["headers"], FSA_API_HEADERS)

    @patch("app.services.api_client.time.sleep")
    @patch("app.services.api_client.requests.get")
    def test_fetch_api_data_retries_transient_500_then_succeeds(self, mock_get, mock_sleep):
        fail_resp = MagicMock(status_code=503)
        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = {"data": "recovered"}
        mock_get.side_effect = [fail_resp, ok_resp]

        result = fetch_api_data(0.0, 0.0, 10)
        self.assertEqual(result, {"data": "recovered"})
        self.assertEqual(mock_get.call_count, 2)
        mock_sleep.assert_called_once_with(1.0)

    @patch("app.services.api_client.time.sleep")
    @patch("app.services.api_client.requests.get")
    def test_fetch_api_data_error_status_raises_after_retries(self, mock_get, mock_sleep):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_get.return_value = mock_response

        with self.assertRaises(FSAAPIError):
            fetch_api_data(0.0, 0.0, 10)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("app.services.api_client.time.sleep")
    @patch("app.services.api_client.requests.get")
    def test_fetch_api_data_404_fails_without_retry(self, mock_get, mock_sleep):
        mock_get.return_value = MagicMock(status_code=404)

        with self.assertRaises(FSAAPIError):
            fetch_api_data(0.0, 0.0, 10)
        self.assertEqual(mock_get.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("app.services.api_client.time.sleep")
    @patch("app.services.api_client.requests.get")
    def test_fetch_api_data_exception_raises_after_retries(self, mock_get, mock_sleep):
        mock_get.side_effect = requests.exceptions.RequestException("Connection Error")

        with self.assertRaises(FSAAPIError):
            fetch_api_data(0.0, 0.0, 10)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)


if __name__ == "__main__":
    unittest.main()
