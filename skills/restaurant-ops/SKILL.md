---
name: restaurant-ops
description: >-
  Operates BigQuery restaurant ratings, triage, Active Learning queues, JIT arrival
  scoring (with mandatory dry-run cost preview), BQML rescoring, and diagnostics via
  scripts/restaurant_cli.py. Use when recording ratings or running pipeline operations.
---

# Restaurant pipeline operations (`restaurant-ops`)

Thin wrapper around [restaurant_cli.py](file:///usr/local/google/home/filipegracio/Personal/restaurants_FSA/scripts/restaurant_cli.py) for all day-to-day operations previously hosted in the retired Streamlit UI.

## Safety and auth rules

1. **Domain isolation:** Run strictly against project `filipegracio-ai-learning` (`filipegracio_fsa_restaurants.fsa_master`) using `@filipegracio.altostrat.com` (`admin@filipegracio.altostrat.com` default). The CLI refuses any other domain or project.
2. **Mandatory `--dry-run` preview before `score`:** Always run `score --dry-run` first and check Gemini and Maps call counts before spending Vertex AI or Places quota.
3. **Human rating provenance (`1–6`):** Valid ratings are integers `1..6` and require `--source visited` or `--source desk` (automatically setting `in_scope = TRUE` unless `--in-scope false` is passed).
4. **Always run with `.venv/bin/python`:** Invoke from the repository root using `.venv/bin/python scripts/restaurant_cli.py ...`.

## Common commands

```bash
# 1. Pipeline health, model metrics, and backlog counts (may refresh two model-report tables)
.venv/bin/python scripts/restaurant_cli.py status

# 2. Preview cost before scoring new Monday arrivals or missing rows (read-only)
.venv/bin/python scripts/restaurant_cli.py score --limit 50 --dry-run

# 3. Execute JIT Maps + Gemini + Hybrid ML.PREDICT scoring after previewing cost
.venv/bin/python scripts/restaurant_cli.py score --limit 50

# 4. Inspect Active Learning desk/visit queues (desk-voi | confirm-desk | needs-source)
.venv/bin/python scripts/restaurant_cli.py queue --mode desk-voi --limit 20

# 5. Record a human rating (by FHRSID or unique active name match) or triage scope
.venv/bin/python scripts/restaurant_cli.py rate --fhrsid 123456 --rating 5 --source visited
.venv/bin/python scripts/restaurant_cli.py triage --fhrsids 123456,234567 --in-scope false

# 6. Wait for async BQML training (optional) and rescore all active in-scope rows
.venv/bin/python scripts/restaurant_cli.py rescore --poll-job-id <bq_job_id>
```
