"""Thin CLI entrypoint for Google Maps Places enrichment (delegates to ``app.services.maps_enrichment``)."""
from app.services.maps_enrichment import (  # noqa: F401
    DEFAULT_BQ_PATH,
    MAPS_BQ_TIMEOUT_SECONDS,
    MAPS_HTTP_TIMEOUT_SECONDS,
    MAPS_MERGE_BATCH_SIZE,
    MAPS_PROGRESS_EVERY,
    PL_MAP,
    enrich_restaurants_by_fhrsid,
)

if __name__ == "__main__":
    enrich_restaurants_by_fhrsid()
