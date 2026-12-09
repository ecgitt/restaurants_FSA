"""Backward-compatible pure scoring re-exports (delegates to ``app.core.priority_scoring``)."""
from app.core.priority_scoring import (
    LONDON_OUTCODE_CENTROIDS,
    UNKNOWN_LOCATION_PROXIMITY_SCORE,
    UNKNOWN_OUTCODE,
    _per_distinct_value,
    _round_like_python,
    calculate_restaurant_priority,
    compute_active_learning_voi_scores,
    compute_plausible_conflict_score,
    extract_outcode,
    first_present,
    get_outcode_coordinates,
    haversine_distance_km,
    lookup_outcode_coordinates,
)

__all__ = [
    "LONDON_OUTCODE_CENTROIDS",
    "UNKNOWN_LOCATION_PROXIMITY_SCORE",
    "UNKNOWN_OUTCODE",
    "_per_distinct_value",
    "_round_like_python",
    "calculate_restaurant_priority",
    "compute_active_learning_voi_scores",
    "compute_plausible_conflict_score",
    "extract_outcode",
    "first_present",
    "get_outcode_coordinates",
    "haversine_distance_km",
    "lookup_outcode_coordinates",
]
