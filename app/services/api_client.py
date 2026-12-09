import logging
import time
from typing import Any, Dict, Tuple

import requests

logger = logging.getLogger(__name__)

FSA_API_TIMEOUT: Tuple[float, float] = (10.0, 30.0)
FSA_API_MAX_ATTEMPTS = 3
FSA_API_HEADERS = {
    "x-api-version": "2",
    "User-Agent": "restaurants-fsa/1.0",
}
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class FSAAPIError(RuntimeError):
    """Raised when the UK FSA API fails after bounded retries."""


def fetch_api_data(
    longitude: float,
    latitude: float,
    max_results: int,
    page: int = 1,
) -> Dict[str, Any]:
    """Fetch one page of establishments from the UK Food Standards Agency API."""
    api_url = (
        f"https://api1-ratings.food.gov.uk/enhanced-search/en-GB/"
        f"%5e/%5e/DISTANCE/1/England/{longitude}/{latitude}/{page}/{max_results}/json"
    )
    last_error: str = "unknown error"
    for attempt in range(1, FSA_API_MAX_ATTEMPTS + 1):
        try:
            response = requests.get(
                api_url,
                headers=FSA_API_HEADERS,
                timeout=FSA_API_TIMEOUT,
            )
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise FSAAPIError(
                        f"Invalid JSON from FSA API (page={page}): {exc}"
                    ) from exc

            last_error = f"HTTP {response.status_code}"
            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < FSA_API_MAX_ATTEMPTS:
                backoff = float(2 ** (attempt - 1))
                logger.warning(
                    "FSA API returned %s on attempt %d/%d (page=%d); retrying in %.1fs.",
                    response.status_code,
                    attempt,
                    FSA_API_MAX_ATTEMPTS,
                    page,
                    backoff,
                )
                time.sleep(backoff)
                continue
            logger.error("Error: Could not fetch data from the API. Status Code: %s", response.status_code)
            raise FSAAPIError(
                f"FSA API failed for ({longitude}, {latitude}) page={page}: {last_error}"
            )
        except requests.exceptions.RequestException as exc:
            last_error = str(exc)
            if attempt < FSA_API_MAX_ATTEMPTS:
                backoff = float(2 ** (attempt - 1))
                logger.warning(
                    "FSA API request error on attempt %d/%d (page=%d): %s; retrying in %.1fs.",
                    attempt,
                    FSA_API_MAX_ATTEMPTS,
                    page,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                continue
            logger.error("Error: An exception occurred while making the API request: %s", exc)
            raise FSAAPIError(
                f"FSA API request exception for ({longitude}, {latitude}) page={page}: {exc}"
            ) from exc

    raise FSAAPIError(f"FSA API failed after {FSA_API_MAX_ATTEMPTS} attempts: {last_error}")
