---
name: restaurant-pareto-shortlist
description: >-
  Builds an interactive Pareto frontier plot of Value of Visiting versus Predicted Rating
  (> 3.0) and a live-verified shortlist for an upcoming meal window. Use when choosing
  restaurants to visit, exploring Visit VoI trade-offs, or generating a Pareto plot.
---

# Restaurant Pareto frontier and meal shortlist

Produces a single commentable shortlist artifact with an embedded interactive **Pareto frontier** (`generative_ui` HTML widget) plotting **Value of Visiting (`Visit VoI`, `0–100`)** against **Predicted Rating (`> 3.0` on the 1–6 scale)**, verified against live Google Places status and target-day opening hours.

## Core guidelines

1. **Omit FSA hygiene ratings by default:** Exclude FSA hygiene scores from shortlist tables, rankings, prose, and SQL filters unless Filipe explicitly asks for them; FSA is used purely as the establishment discovery directory.
2. **Use the shared `Visit VoI` calculation:** Compute `visit_voi_score` via `app.core.priority_scoring.calculate_restaurant_priority` passing active rows plus historical `visited` rows (so delisted visited brands still anchor feature-space uncertainty), then filter candidates strictly to active unrated rows (`COALESCE(fsa_status, 'active') = 'active'`) deduplicated against all historical `visited` rows.
3. **Verify status and hours via live Google Places API:** Check `businessStatus` and `regularOpeningHours` directly against Google Places (`places:searchText`) for the target day and meal window rather than trusting web-search snippets. Drop `CLOSED_PERMANENTLY` / `CLOSED_TEMPORARILY` venues, surface non-200 HTTP errors, and label split evening openings (such as `17:00`).
4. **Keep the Pareto widget responsive and theme-native:** Render [pareto_template.html](references/pareto_template.html) using semantic CSS tokens (`bg-transparent`, `--foreground`, `--primary`, `--chart-2`, `--chart-3`) with live Layer 1 and Layer 2 frontier recalculation (filtered by `--max-dist` before ranking the frontier), **Target-day open vs. All `> 3.0`** scope, a **Min predicted score dial** (slider, numeric input, and `3.3+`–`4.0+` presets; sweet spot `>= 3.8`, `VoI >= 60`), **max distance slider**, **Maps ★ filter pills** (`Any` / `4.0+` / `4.4+`), and a live searchable, sortable **Matching restaurants** table across all active venues above the threshold.

## Workflow

### Step 1: Confirm target meal window
When planning a specific upcoming meal without explicit times, inspect Google Calendar via the `calendar_google_calendar` MCP tool (`list_events` for the target date range, including the family calendar) so target-day hours match the real slot.

### Step 2: Run the Pareto builder script
Run [build_pareto_shortlist.py](file:///usr/local/google/home/filipegracio/Personal/restaurants_FSA/skills/restaurant-pareto-shortlist/scripts/build_pareto_shortlist.py) from the repository root using `.venv/bin/python`:

```bash
.venv/bin/python skills/restaurant-pareto-shortlist/scripts/build_pareto_shortlist.py \
  --day sunday --start 16:30 --end 19:20 --min-pred 3.0 --max-dist 14 \
  --out-dir <artifact_scratch_dir>
```

What the script does:
- Queries `filipegracio-ai-learning.filipegracio_fsa_restaurants.fsa_master` via `admin@filipegracio.altostrat.com` (`--label datacloud:jetski`).
- Computes exact active-row `visit_voi_score` and Haversine/outcode distances from Streatham (`51.4309, -0.1257`, overrideable via `--anchor-lat` / `--anchor-lon`).
- Deduplicates against all `visited` venues and duplicate Maps URLs / normalized `(name, area)` pairs.
- Verifies live Google Places status, target-day opening hours, Maps CIDs, and live ratings in parallel for top `Visit VoI`, top `Predicted Rating`, and frontier candidates (pass `--places-cache <json>` to reuse same-day checks, or `--skip-places` for offline BigQuery-only runs).
- Renders `<out-dir>/pareto_frontier_rendered.html` (and validates inline JS via `node --check` when available) plus `<out-dir>/shortlist_summary.json` (containing strict Layer 1 and Layer 2 Pareto frontiers and ranked Top `N` lists).

### Step 3: Deliver artifacts via `write_file`
1. Read `<out-dir>/pareto_frontier_rendered.html` and save it into the conversation artifact directory as `<artifact_dir>/pareto_frontier.html` using `write_file` (`UserFacing: true`, `RequestFeedback: false`). Never skip `write_file` on HTML artifacts.
2. Write a single commentable `<artifact_dir>/restaurant_shortlist.md` (`UserFacing: true`, `RequestFeedback: false`) opening with `> **Where to reply:** Comment inline in this artifact (press C).` and embedding the interactive infographic directly at the top:
   ```markdown
   <agent-embed src="file:///<artifact_dir>/pareto_frontier.html"></agent-embed>
   ```
3. Below the embed, include concise Pareto frontier takeaways, a compact comparison table (clickable Google Maps links, `Visit VoI`, `Pred / Match`, `Maps ★`, target-day hours — no FSA column), anchored recommendations, and numbered `#1..#N` profiles for inline `C` comments. Keep BigQuery read-only unless explicitly asked to write ratings or notes.

### Step 4: Hand off finalists to Stage 2
Once Filipe selects `2–4` finalists via inline comments, invoke `restaurant-uniqueness-explorer` for parallel deep English and native-language menu archaeology ("What to skip" and "What would I order?") and an optional 1-page dining PDF attached to the Calendar invite.
