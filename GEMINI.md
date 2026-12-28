# Restaurants FSA Pipeline Guide

## Project overview
Headless UK restaurant discovery, enrichment, and BQML preference-scoring pipeline powered by the UK Food Standards Agency (FSA) API, Google Places (New), BigQuery, and BigQuery `AI.GENERATE` (`gemini-4-hydrogen` HIGH in `locations/global`, 10-row batches with 300 s timeout and adaptive bisection).

All GCP operations target **`filipegracio-ai-learning`** (`filipegracio_fsa_restaurants.fsa_master`) under the **`@filipegracio.altostrat.com`** domain (`admin@filipegracio.altostrat.com` locally; Cloud Run service account in GCP).

## Architecture and runtime surfaces
1. **Weekly FSA ingest & liveness (`app/cron/fetch_weekly.py`):** Scheduled Mondays via Cloud Scheduler (`trigger-fetch-weekly` in `europe-west2`) invoking the `fetch-weekly` Cloud Run Job. Pages FSA establishments, inserts new FHRSIDs, stamps `last_seen`, probes missing active venues for `404` delistings, links superseded IDs within 100 m, and carries over user ratings and enrichment metadata.
2. **Operator CLI & Jetski skill (`scripts/restaurant_cli.py`, `skills/restaurant-ops/SKILL.md`):** Headless replacement for the retired Streamlit UI (`rate`, `triage`, `score` with `--dry-run` preview, `rescore`, `status`, and `queue`).
3. **Meal shortlisting & menu archaeology skills (`skills/restaurant-pareto-shortlist/`, `skills/restaurant-uniqueness-explorer/`):** Stage-1 Pareto frontier planning (`Visit VoI` vs. predicted rating `> 3.0`, live Google Places hours check, zero FSA score display) and parallel dish archaeology.
4. **Core services (`app/core/`, `app/services/`):**
   - `app/core/bq_client.py`: Domain-isolated BigQuery client (`make_bq_client`, `wait_for_job`, `validate_bq_identifier`).
   - `app/core/pillar_schema.py` & `app/core/model_features.py`: Single source of truth for the 6 evaluation pillars and structural train/serve feature parity.
   - `app/core/profile_freshness.py` & `app/core/priority_scoring.py`: Shared freshness/staleness predicate (`180d` Gemini, `60d` Maps, 5% tolerance gate) and priority / Active Learning VoI scoring.
   - `app/services/ml_prediction.py` and `app/services/bqml_training.py`: Hybrid Ensemble `ML.PREDICT` (Boosted Tree + Companion Linear) scoring and training.
   - `app/services/gemini_enrichment.py`, `maps_enrichment.py`, and `postcode_enrichment.py`: Profile, Google Places, and demographics lookups (Gemini batches bisect on timeout).
   - `app/services/review_store.py` and `diagnostics.py`: Validated rating and triage writes, and the `status` report.

## Setup, commands, and testing
All Python tooling lives in `.venv` managed by `uv`:
```bash
source .venv/bin/activate
uv sync

# Offline unit & regression suite (run by Cloud Build)
.venv/bin/pytest -q

# Operator CLI quick checks (never change restaurant data; `status` may refresh two model-report tables)
.venv/bin/python scripts/restaurant_cli.py status
.venv/bin/python scripts/restaurant_cli.py score --limit 5 --dry-run

# Export pinned runtime dependencies after changing pyproject.toml
uv export --no-dev --no-hashes --no-emit-project -o requirements.txt
```

See [docs/architecture_decisions.md](docs/architecture_decisions.md) for historical pipeline invariants (`D-01`–`D-33`).

## Cloud Build deployment
> [!IMPORTANT]
> Pushing to `main` triggers Cloud Build (`restaurants-fsa-github` in `europe-west2`), which runs `pytest`, builds the container image, and updates the `fetch-weekly` Cloud Run Job. Only push green, verified commits.
