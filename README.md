# Restaurants FSA Explorer

Headless UK restaurant discovery, enrichment, and BigQuery ML preference pipeline built around the UK Food Standards Agency (FSA) API, Google Places (New), BigQuery `AI.GENERATE`, and BigQuery ML.

For architecture, domain isolation rules (`@filipegracio.altostrat.com` / `filipegracio-ai-learning`), and development conventions, see [GEMINI.md](GEMINI.md) and [docs/architecture_decisions.md](docs/architecture_decisions.md).

## Quick start
```bash
source .venv/bin/activate
uv sync

# Run offline test suite
.venv/bin/pytest -q

# Operator CLI (status & scoring cost preview; neither changes restaurant data)
.venv/bin/python scripts/restaurant_cli.py status
.venv/bin/python scripts/restaurant_cli.py score --limit 5 --dry-run
```
