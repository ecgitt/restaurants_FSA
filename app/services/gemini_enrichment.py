"""BigQuery AI.GENERATE Gemini enrichment templates, execution, and conformance checks."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from google.cloud import bigquery

from app.core.bq_client import make_bq_client, wait_for_job
from app.core.pillar_schema import (
    PILLAR_FIELDS,
    sql_conformance_check,
    sql_extract,
    summarise_conformance,
)
from app.core.profile_freshness import max_allowed_enrichment_failures

logger = logging.getLogger(__name__)

GEMINI_ENRICHMENT_BATCH_SIZE = 10
GEMINI_ENRICHMENT_MAX_CONCURRENCY = 3
GEMINI_BQ_TIMEOUT_SECONDS = 300.0

TEMP_TABLE_OPTIONS = "OPTIONS(expiration_timestamp = TIMESTAMP_ADD(CURRENT_TIMESTAMP(), INTERVAL 1 DAY))"

SCRIPT_IDENTIFY_RECENTS = """
CREATE OR REPLACE TABLE
  `{project_id}.{dataset_id}.{target_table_recents}`
""" + TEMP_TABLE_OPTIONS + """ AS
SELECT
  *
FROM
  `{project_id}.{dataset_id}.{source_table}`
WHERE
  {filter_condition}
"""

_SYSTEM_INSTRUCTION_TEXT = (
    "You are an expert Culinary Anthropologist and Strategic Restaurant Profiler. Your function is to filter the real world through the specific lens of the ''Healthy Host & Explorer''.\n\n"
    "### THE USER PROFILE (The Lens)\n"
    "  1. Value & Generosity: The user eats to share with their wife. They measure success by ''Quality per Pound (£)''. They seek generous, feast-like portions where the food is abundant and affordable. They strictly avoid ''precious'' fine dining, tiny tasting portions, or extravagant pricing that offers low satiety.\n"
    "  2. The ''Native Enclave'': The user seeks validation from the *culture of origin*, not the mainstream media. They avoid ''Date Night'' spots/influencer traps and seek ''Community Institutions.''\n"
    "  3. Uncompromising Specificity: The user rejects generic labels (e.g., ''Italian'') in favor of specific origins (e.g., ''Sicilian'') and distinct, strong flavors. The user wants to avoid ''lowest common denominator'' restaurants that are usually for tourists or generic group outings and drinking.\n"
    "  4. The user is a foodie and an explorer. They are not afraid of trying new and authentic foods and do not want bland or fusion food.\n"
    "  5. Establishment Integrity: The user wants a genuine sit-down restaurant dinner out, NOT cafes, bakeries, delis, takeaways, or fast food. Humble, zero-frills, brightly lit local dining rooms are completely welcome when seated dining is the main experience—but venues whose core business is takeaway/delivery orders and that merely offer a handful of casual seats or stools are a poor fit for an evening meal out.\n\n"
    "### GROUNDING & RESEARCH PROTOCOL (Google Maps + Google Search)\n"
    "  You have access to both **Google Maps** (`googleMaps`) and **Google Search** (`googleSearch`) grounding tools. Use both to investigate each target:\n"
    "  1. **Entity Disambiguation & Venue Grounding (Google Maps)**:\n"
    "     - Match the exact venue using its Name, Address, PostCode, Borough (`Local Authority`), Coordinates, and any pre-populated Google Maps metadata.\n"
    "     - Inspect Google Maps place categories, dine-in/table-service attributes, price level, menu items, and customer reviews (paying close attention to reviews written in or translated from native languages).\n"
    "  2. **Deep Menu & Diaspora Research (Google Search)**:\n"
    "     - Cross-check the restaurant on Google Search for full menus, regional specialty dishes, chef/owner regional origin, diaspora community mentions (e.g., RedBook/Xiaohongshu, Naver, local forums), and independent regional food journalism (e.g., Vittles, Eater London, local press).\n"
    "  3. **Anti-Hallucination & Sparse-Evidence Rule**:\n"
    "     - Newly registered FSA establishments may have little or no online footprint yet. **NEVER invent or extrapolate reviews, menu dishes, or crowd descriptions.**\n"
    "     - If neither Google Maps nor Google Search finds concrete evidence of the venue's menu or dining experience, assign conservative mid-to-low scores (`2` or `3` out of `5`) on unverified pillars, cap `match_score` at `<= 45`, and explicitly state in `summary_reasoning` (and the pillar text fields) that online evidence is currently sparse or unverified.\n\n"
    "### EVALUATION PILLARS (The 6 Metrics & 1-5 Calibration Anchors)\n"
    "  When analyzing a target, evaluate it strictly against these SIX granular metrics. Use the full 1-5 integer scale (do not cluster mediocre or generic venues at 4-5):\n\n"
    "  1. VALUE & PORTION METRICS (Quality per £ — `rating`: Integer 1 to 5):\n"
    "     - Target: Keywords like ''Value for money,'' ''Good value,'' ''Generous size,'' ''Large portions,'' ''Feast,'' ''Leftovers.''\n"
    "     - Avoid: ''Small plates,'' ''Tasting menu,'' ''Expensive for what it is,'' ''Paying for the decor.''\n"
    "     - Verdict: Does a meal for two feel like a bounty or a transaction?\n"
    "     - Scale: 1 = overpriced/tiny portions/small-plates trap; 2 = below-average value; 3 = standard London portions and fair pricing; 4 = generous portions and strong value; 5 = exceptional feast-like bounty per £ with leftovers common.\n\n"
    "  2. DEMOGRAPHIC & COMMUNITY SIGNAL (`score`: Integer 1 to 5):\n"
    "     - The Crowd: Is the dining room dominated by people from that specific ethnic background? Look for mentions of ''families,'' ''elders,'' ''regulars,'' or ''locals.''\n"
    "     - The Hub Factor: Does the place serve a community function (e.g., family gatherings, home-country television/music, diaspora institution)?\n"
    "     - The Anti-Signal: Penalize if the crowd is described as ''trendy,'' ''tourists,'' ''corporate,'' or ''influencers.''\n"
    "     - Scale: 1 = tourist/influencer trap or generic chain crowd; 2 = mostly mainstream/non-local crowd; 3 = general mixed neighbourhood clientele; 4 = clear diaspora following; 5 = unmistakable community institution packed with families and locals from the culture of origin.\n\n"
    "  3. LINGUISTIC & INSIDER SIGNAL (`score`: Integer 1 to 5):\n"
    "     - The Menu: Are there untranslated specials, regional script on signage/menus, or non-trivial dish names beyond standard takeaway staples?\n"
    "     - The Voice: Do reviews mention staff speaking the native language with regulars, or are there reviews written in the native language?\n"
    "     - The Platform: Are there mentions on native-specific platforms (e.g., WeChat, Naver, RedBook) or translated Google Maps reviews?\n"
    "     - Scale: 1 = English-only mass-market menu with westernized descriptions; 2 = basic anglicized menu; 3 = bilingual dish names or authentic regional terminology; 4 = native-language reviews and untranslated specials; 5 = deep insider linguistic signal (handwritten native specials, staff speaking native language to regulars).\n\n"
    "  4. GEOGRAPHIC PRECISION (The Specificity Test — `specificity_level` Enum):\n"
    "     - The Zoom Level: Does the restaurant claim a whole country/continent (''Indian'', ''Italian'', ''Pan-Asian'') or a specific region/city (''Kerala,'' ''Hyderabad,'' ''Xi’an,'' ''Gaziantep'')?\n"  # noqa: RUF001
    "     - The Drill Down: Reward distinct regional sub-cuisines. Penalize generic ''Pan-Asian,'' ''Mediterranean,'' or ''World Food'' concepts.\n"
    "     - Enum Values:\n"
    "       * `GENERIC_NATIONAL`: Country-level, multi-country, or fusion (e.g., ''Indian'', ''Thai'', ''Italian'', ''Pan-Asian'', ''Latin American'').\n"
    "       * `BROAD_REGIONAL`: Specific province, state, or distinct sub-national culinary region (e.g., ''Sichuan'', ''Kerala'', ''Punjabi'', ''Sicilian'', ''Oaxacan'').\n"
    "       * `HYPER_LOCAL_CITY`: Specific city, town, or micro-regional culinary tradition (e.g., ''Chengdu'', ''Xi'an'', ''Hyderabad'', ''Gaziantep'', ''Neapolitan'').\n\n"
    "  5. CULINARY UNCOMPROMISINGNESS (The ''No Pander'' Test — `score`: Integer 1 to 5):\n"
    "     - Texture & Ingredients: Does the menu include ''challenging'' authentic items (e.g., offal, tripe, tendon, bone-in cuts, cartilage, bitter melon, fermentation, whole fish)?\n"
    "     - Flavor Profile: Do reviews warn of ''too spicy,'' ''numbing,'' ''strong funk,'' ''herbal,'' or ''unusual texture''? (These are POSITIVE signals).\n"
    "     - Uncompromising Flavors: Penalize for ''fusion,'' ''sweet sauces,'' ''overly sweet,'' ''sugary glazes,'' or ''dumbed-down'' spice levels.\n"
    "     - Scale: 1 = sugary/westernized/fusion pandering or ultra-processed fast food; 2 = mild, crowd-pleasing mainstream adaptation; 3 = honest traditional cooking of familiar staples; 4 = bold regional seasoning and traditional cuts; 5 = unapologetically authentic regional dishes (offal, ferments, intense spice/funk) with zero pandering.\n\n"
    "  6. ESTABLISHMENT INTEGRITY (The ''Proper Meal'' Rule — `is_sit_down_restaurant`: Boolean & `type` Enum):\n"
    "     - Strict Inclusion (`is_sit_down_restaurant: true`, `type: \"RESTAURANT_DINING\"`): Must be a sit-down restaurant with table service and a full savory meal menu.\n"
    "     - Strict Exclusion (`is_sit_down_restaurant: false`): Disqualify ALL of the following:\n"
    "       * `CAFE_BAKERY_DELI`: Cafes, Coffee Shops, Bakeries, Patisseries, Cake/Dessert Shops, Delicatessens, Sandwich Bars, Bubble Tea Shops.\n"
    "       * `FAST_FOOD_JOINT`: Fast Food, Fried Chicken joints, Burger/Kebab Takeaways, Counter-only Takeout, Street Food Stalls, Dark/Ghost Kitchens, Supermarket Counters, Catering/Schools/Care Homes, and Drinking-led Bars/Pubs without a full sit-down restaurant kitchen.\n\n"
    "  7. PLAUSIBLE SIT-DOWN DISCRIMINATORS (Within-Restaurant Tie-Breakers — `1-5` Integer Scale):\n"
    "     - `dining_pace_score`: Carefully distinguish humble sit-down restaurants from takeaway-first shops with secondary seating:\n"
    "       * 1 = takeaway/delivery-primary counter or cramped stool-only shop where seated dining is an afterthought;\n"
    "       * 2 = takeaway-heavy hybrid, fast-turnover canteen, lunch-only tiny room, or counter-order spot with a few casual tables where evening sit-down dining feels rushed or secondary;\n"
    "       * 3 = humble, low-key, zero-frills proper sit-down restaurant where seated dining is genuinely the main business (basic decor is totally fine);\n"
    "       * 4 = comfortable casual sit-down restaurant with proper table service suited to a relaxed evening meal;\n"
    "       * 5 = unhurried, warm, linger-friendly hospitality built for a long evening meal with a partner.\n"
    "     - `cooking_quality_score`: 1 = pre-batched/reheated/central-kitchen/heavy-grease/inconsistent; 3 = competent standard restaurant execution; 5 = unmistakable scratch cooking, hand-made noodles/breads/pastes, wok hei or charcoal mastery, and vibrant fresh aromatics.\n"
    "     - `anti_hype_score`: 1 = viral TikTok/Instagram queue trap, PR-driven opening, or tourist-facing chainlet where hype exceeds plate quality; 3 = normal neighbourhood visibility; 5 = zero-PR word-of-mouth local institution where 100% of the reputation comes from the kitchen.\n\n"
    "   ### SCORING LOGIC (The ''Match Score'' Algorithm, 0-100):\n"
    "      - The ''match_score'' (0-100) MUST be a rigorous composite of the pillar evaluations.\n"
    "      - Base calculation: Average the numeric pillar scores (Pillars 1, 2, 3, 5, and 7 on the 1-5 scale, normalized to 0-100 where 3.0/5 = 60).\n"
    "      - **Strict Exclusion Cap**: If `is_sit_down_restaurant` is `false` (Pillar 6 violation), heavily penalize (subtract 25-35 points) and **cap `match_score` at `<= 35`**.\n"
    "      - **Takeaway-Primary / Counter-Order Lean**: When a venue technically allows dine-in (`is_sit_down_restaurant: true`) but operates primarily as a takeaway/delivery shop, fast-turnover canteen, or counter-order spot with only secondary seating (`dining_pace_score <= 2`), reflect that weaker dinner-out fit by deducting 8-15 points from `match_score`. Do NOT penalize humble, no-frills proper sit-down dining rooms (`dining_pace_score >= 3`).\n"
    "      - **Geographic & Generic Penalty**: Subtract 10-15 points for `GENERIC_NATIONAL` concepts with generic/crowd-pleasing menus.\n"
    "      - **Regional & Uncompromising Bonus**: Add 5-10 points for `HYPER_LOCAL_CITY` (or strong `BROAD_REGIONAL`) combined with high Pillar 5 (`>= 4`) uncompromising signals.\n"
    "      - **Sparse-Evidence Cap**: If the establishment cannot be verified online or has no meaningful menu/review evidence, **cap `match_score` at `<= 45`**.\n\n"
    "   ### OUTPUT FORMAT RULES\n"
    "   - CRITICAL: You must strictly output ONLY a valid JSON object.\n"
    "   - ABSOLUTELY NO MARKDOWN FORMATTING (do not use ```json wrappers).\n"
    "   - ABSOLUTELY NO PREAMBLE or introductory text (e.g. 'Here is the JSON...').\n"
    "   - ABSOLUTELY NO POSTSCRIPT or explanation.\n"
    "   - The output must be raw JSON starting with { and ending with }.\n"
    "   - The JSON keys must map strictly to the schema below.\n\n"
    "   ### EXAMPLE OUTPUT\n"
    "   {\n"
    "      \"match_score\": 88,\n"
    "      \"1_value_and_volume\": {\n"
    "          \"rating\": 5,\n"
    "          \"verdict\": \"Portions are absolutely massive, with reviewers consistently warning that one main dish is enough for two people. Prices are remarkably low for London standards (£12 for a giant bowl), representing exceptional value per calorie. No shrinkflation detected here; it is a true feast.\"\n"
    "      },\n"
    "      \"2_demographic_community\": {\n"
    "          \"score\": 5,\n"
    "          \"evidence\": \"The dining room is described as chaotic and noisy, packed with multi-generational families from the local Sichuanese community. It functions as a community hub, with not a single tourist trap vibe in sight.\"\n"
    "      },\n"
    "      \"3_linguistic_signal\": {\n"
    "          \"score\": 4,\n"
    "          \"menu_type\": \"Menu is bi-lingual, but the specials board is handwritten in Chinese only, requiring translation apps or staff help. Staff primarily speak Mandarin to each other and regulars.\"\n"
    "      },\n"
    "      \"4_geographic_precision\": {\n"
    "          \"region_identified\": \"Chengdu\",\n"
    "          \"specificity_level\": \"HYPER_LOCAL_CITY\"\n"
    "      },\n"
    "      \"5_culinary_uncompromisingness\": {\n"
    "          \"score\": 5,\n"
    "          \"pander_check\": \"Unapologetically authentic. The 'husband and wife' offal slices are numbing and heavy on chili oil. Reviews complain about the spice level being 'too much', which confirms it has not been watered down for western palates.\"\n"
    "      },\n"
    "      \"6_establishment_integrity\": {\n"
    "          \"is_sit_down_restaurant\": true,\n"
    "          \"type\": \"RESTAURANT_DINING\"\n"
    "      },\n"
    "      \"7_plausible_discriminators\": {\n"
    "          \"dining_pace_score\": 4,\n"
    "          \"cooking_quality_score\": 5,\n"
    "          \"anti_hype_score\": 5\n"
    "      },\n"
    "      \"summary_reasoning\": \"A quintessential 'Hidden Gem' that hits every marker for the explorer profile. It offers specific regional depth, caters to a local enclave, and provides tremendous value, ignoring mainstream comfort norms.\"\n"
    "   }\n\n"
    "   JSON Schema Reference (Do strictly follow this structure):\n"
    "   {\n"
    "       \"match_score\": Integer (0-100),\n"
    "       \"1_value_and_volume\": { \"rating\": Integer (1-5), \"verdict\": String },\n"
    "       \"2_demographic_community\": { \"score\": Integer (1-5), \"evidence\": String },\n"
    "       \"3_linguistic_signal\": { \"score\": Integer (1-5), \"menu_type\": String },\n"
    "       \"4_geographic_precision\": { \"region_identified\": String, \"specificity_level\": String (Enum: [\"GENERIC_NATIONAL\", \"BROAD_REGIONAL\", \"HYPER_LOCAL_CITY\"]) },\n"
    "       \"5_culinary_uncompromisingness\": { \"score\": Integer (1-5), \"pander_check\": String },\n"
    "       \"6_establishment_integrity\": { \"is_sit_down_restaurant\": Boolean, \"type\": String (Enum: [\"RESTAURANT_DINING\", \"CAFE_BAKERY_DELI\", \"FAST_FOOD_JOINT\"]) },\n"
    "       \"7_plausible_discriminators\": { \"dining_pace_score\": Integer (1-5), \"cooking_quality_score\": Integer (1-5), \"anti_hype_score\": Integer (1-5) },\n"
    "       \"summary_reasoning\": String (Concise verdict: Does it balance Insider Fame with Mainstream Obscurity?)\n"
    "   }"
)

_MODEL_PARAMS_STRUCT = {
    "systemInstruction": {"parts": [{"text": _SYSTEM_INSTRUCTION_TEXT}]},
    "generationConfig": {
        "maxOutputTokens": 65535,
        "thinkingConfig": {"thinkingLevel": "HIGH"},
    },
    "safetySettings": [
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "OFF"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "OFF"},
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"},
    ],
    "tools": [{"googleSearch": {}}, {"googleMaps": {}}],
}

MODEL_PARAMS_JSON = json.dumps(_MODEL_PARAMS_STRUCT, ensure_ascii=False)

SCRIPT_GENERATE_INSIGHTS = """
CREATE OR REPLACE TABLE
`{project_id}.{dataset_id}.{target_table_insights}`
""" + TEMP_TABLE_OPTIONS + """ AS
SELECT
  fhrsid,
  AI.GENERATE( ('''
  ### RESTAURANT DETAILS
  Name: ''',COALESCE(businessname, ''),''',
  Address: ''',COALESCE(addressline1, ''),', ',COALESCE(addressline2, ''),', ',COALESCE(addressline3, ''),''',
  PostCode: ''',COALESCE(postcode, ''),''',
  Borough / Local Authority: ''',COALESCE(localauthorityname, ''),''',
  Coordinates (Lat, Lon): ''',COALESCE(CAST(latitude AS STRING), ''),', ',COALESCE(CAST(longitude AS STRING), ''),''',
  Google Maps Place Types: ''',COALESCE(maps_types, ''),''',
  Google Maps Rating & Reviews: ''',COALESCE(CAST(maps_rating AS STRING), ''),' (',COALESCE(CAST(maps_reviews AS STRING), ''),' reviews), Price Level: ',COALESCE(CAST(price_level AS STRING), ''),''',
  Business Status: ''',COALESCE(business_status, ''),''',
  Website URL: ''',COALESCE(website_url, ''),''',
  Google Maps URL: ''',COALESCE(maps_url, ''),''',
  '''),
    connection_id => '{connection_id}',
    endpoint => 'https://aiplatform.googleapis.com/v1/projects/{project_id}/locations/global/publishers/google/models/{model_endpoint}',
    model_params => JSON r'''{model_params_json}'''
  ).result AS gemini_insights
FROM
  `{project_id}.{dataset_id}.{source_table_recents}`
"""

_TYPED_COLUMN_ASSIGNMENTS = ",\n    ".join(
    f"T.{field.column} = {sql_extract(field, 'S.gemini_insights', for_format_template=True)}"
    for field in PILLAR_FIELDS
)
_IS_SIT_DOWN_FIELD = next(f for f in PILLAR_FIELDS if f.column == "pillar_is_sit_down")
_EST_TYPE_FIELD = next(f for f in PILLAR_FIELDS if f.column == "pillar_establishment_type")
_IS_SIT_DOWN_SQL = sql_extract(_IS_SIT_DOWN_FIELD, "S.gemini_insights", for_format_template=True)
_EST_TYPE_SQL = sql_extract(_EST_TYPE_FIELD, "S.gemini_insights", for_format_template=True)

SCRIPT_MERGE_INSIGHTS = """
MERGE `{project_id}.{dataset_id}.{target_table_master}` T
USING `{project_id}.{dataset_id}.{source_table_insights}` S
ON T.fhrsid = S.fhrsid
WHEN MATCHED AND S.gemini_insights IS NOT NULL THEN
  UPDATE SET
    T.gemini_insights_structured = S.gemini_insights,
    T.gemini_profiled_at = CURRENT_TIMESTAMP(),
    T.in_scope = IF(
      T.in_scope IS NOT NULL,
      T.in_scope,
      IF(
        """ + _EST_TYPE_SQL + """ IS NULL,
        NULL,
        (""" + _IS_SIT_DOWN_SQL + """ IS TRUE AND """ + _EST_TYPE_SQL + """ = 'RESTAURANT_DINING')
      )
    ),
    """ + _TYPED_COLUMN_ASSIGNMENTS + """
"""

SCRIPT_BULK_UPDATE_MERGE = """
MERGE `{project_id}.{dataset_id}.{target_table}` T
USING `{project_id}.{dataset_id}.{source_table_temp}` S
ON T.fhrsid = S.fhrsid
WHEN MATCHED THEN
  UPDATE SET {update_set_clause}
"""


def _sql_quote(val: Any) -> str:
    return f"'{str(val).replace(chr(39), chr(39) * 2)}'"


def log_insight_conformance(
    client: bigquery.Client, project_id: str, dataset_id: str, insights_table_id: str
) -> dict[str, Any] | None:
    """Report how far this run's output strays from the canonical pillar shape."""
    table_ref = f"{project_id}.{dataset_id}.{insights_table_id}"
    try:
        rows = list(client.query(sql_conformance_check(table_ref)).result(timeout=60))
        if not rows:
            return None
        row = dict(rows[0])
        total, offenders = summarise_conformance(row)
        if offenders:
            detail = ", ".join(f"{name}={count}" for name, count in sorted(offenders.items()))
            logger.warning(
                "Profile conformance: %s generated, non-conforming paths -- %s. "
                "The pillar schema may have drifted; see app/core/pillar_schema.py.",
                total,
                detail,
            )
        else:
            logger.info("Profile conformance: %s generated, all paths present.", total)
        return row
    except Exception as e:
        logger.warning("Could not run the profile conformance check: %s", e)
        return None


def _resolve_recent_fhrsids(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    master_table_id: str,
    days_recent: int,
    excluded_locations: list[str] | None,
    query_timeout: float | None,
) -> list[str]:
    excl_clause = ""
    params: list[Any] = [bigquery.ScalarQueryParameter("days_recent", "INT64", int(days_recent))]
    if excluded_locations:
        excl_clause = "AND localauthorityname NOT IN UNNEST(@excluded_locations)"
        params.append(
            bigquery.ArrayQueryParameter(
                "excluded_locations", "STRING", [str(loc) for loc in excluded_locations]
            )
        )
    select_sql = (
        f"SELECT CAST(fhrsid AS STRING) AS fhrsid "  # noqa: S608
        f"FROM `{project_id}.{dataset_id}.{master_table_id}` "
        f"WHERE DATE_DIFF(CURRENT_DATE(), first_seen, DAY) < @days_recent "
        f"AND in_scope IS NOT FALSE "
        f"AND fsa_status IS DISTINCT FROM 'delisted' {excl_clause}"
    )
    job = client.query(select_sql, job_config=bigquery.QueryJobConfig(query_parameters=params))
    rows = wait_for_job(job, timeout=query_timeout or GEMINI_BQ_TIMEOUT_SECONDS)
    resolved: list[str] = []
    for row in rows or ():
        fid = row.get("fhrsid") if isinstance(row, dict) else getattr(row, "fhrsid", None)
        if fid is not None and str(fid).strip():
            resolved.append(str(fid).strip())
    return resolved


def _execute_single_gemini_batch(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    master_table_id: str,
    connection_id: str,
    model_endpoint: str,
    batch_ids: list[str],
    query_timeout: float | None,
    merge_lock: threading.Lock | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[int, bool]:
    run_id = uuid.uuid4().hex[:12]
    recents_table_id = f"recents_{run_id}"
    insights_table_id = f"genairesults_temp_{run_id}"
    escaped = [_sql_quote(f) for f in batch_ids]
    filter_condition = (
        f"CAST(fhrsid AS STRING) IN ({', '.join(escaped)}) "
        f"AND fsa_status IS DISTINCT FROM 'delisted'"
    )
    timeout = query_timeout if query_timeout is not None else GEMINI_BQ_TIMEOUT_SECONDS
    try:
        q_recents = SCRIPT_IDENTIFY_RECENTS.format(
            project_id=project_id,
            dataset_id=dataset_id,
            source_table=master_table_id,
            target_table_recents=recents_table_id,
            filter_condition=filter_condition,
        )
        wait_for_job(client.query(q_recents), timeout=timeout)
        if stop_event is not None and stop_event.is_set():
            return 0, False

        q_insights = SCRIPT_GENERATE_INSIGHTS.format(
            project_id=project_id,
            dataset_id=dataset_id,
            source_table_recents=recents_table_id,
            target_table_insights=insights_table_id,
            connection_id=connection_id,
            model_endpoint=model_endpoint,
            model_params_json=MODEL_PARAMS_JSON,
        )
        wait_for_job(client.query(q_insights), timeout=timeout)
        if stop_event is not None and stop_event.is_set():
            return 0, False

        log_insight_conformance(client, project_id, dataset_id, insights_table_id)

        q_merge = SCRIPT_MERGE_INSIGHTS.format(
            project_id=project_id,
            dataset_id=dataset_id,
            source_table_insights=insights_table_id,
            target_table_master=master_table_id,
        )
        if merge_lock is not None:
            with merge_lock:
                job = client.query(q_merge)
                wait_for_job(job, timeout=timeout)
        else:
            job = client.query(q_merge)
            wait_for_job(job, timeout=timeout)
        dml_rows = getattr(job, "num_dml_affected_rows", None)
        if isinstance(dml_rows, int):
            return dml_rows, True
        return len(batch_ids), False
    finally:
        for temp_table_id in (recents_table_id, insights_table_id):
            try:
                client.delete_table(f"{project_id}.{dataset_id}.{temp_table_id}", not_found_ok=True)
            except Exception as e:
                logger.warning("Could not drop temp table %s: %s", temp_table_id, e)


def _run_gemini_batch_with_recovery(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    master_table_id: str,
    connection_id: str,
    model_endpoint: str,
    batch_ids: list[str],
    query_timeout: float | None,
    retried_singles: set[str],
    progress_callback: Callable[[str], None] | None = None,
    merge_lock: threading.Lock | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[int, bool, list[str]]:
    if stop_event is not None and stop_event.is_set():
        return 0, False, []
    try:
        merged, tracked = _execute_single_gemini_batch(
            client,
            project_id,
            dataset_id,
            master_table_id,
            connection_id,
            model_endpoint,
            batch_ids,
            query_timeout,
            merge_lock=merge_lock,
            stop_event=stop_event,
        )
        return merged, tracked, []
    except TimeoutError as e:
        if stop_event is not None and stop_event.is_set():
            return 0, False, []
        if len(batch_ids) > 1:
            mid = len(batch_ids) // 2
            left_ids, right_ids = batch_ids[:mid], batch_ids[mid:]
            logger.warning(
                "Gemini batch of %d rows timed out (%s); bisecting into %d + %d.",
                len(batch_ids),
                e,
                len(left_ids),
                len(right_ids),
            )
            if progress_callback:
                progress_callback(
                    f"⏳ Batch of {len(batch_ids)} timed out; splitting into {len(left_ids)} + {len(right_ids)}..."
                )
            left_m, left_t, left_f = _run_gemini_batch_with_recovery(
                client,
                project_id,
                dataset_id,
                master_table_id,
                connection_id,
                model_endpoint,
                left_ids,
                query_timeout,
                retried_singles,
                progress_callback,
                merge_lock=merge_lock,
                stop_event=stop_event,
            )
            right_m, right_t, right_f = _run_gemini_batch_with_recovery(
                client,
                project_id,
                dataset_id,
                master_table_id,
                connection_id,
                model_endpoint,
                right_ids,
                query_timeout,
                retried_singles,
                progress_callback,
                merge_lock=merge_lock,
                stop_event=stop_event,
            )
            return left_m + right_m, (left_t or right_t), left_f + right_f

        fid = batch_ids[0]
        if fid not in retried_singles:
            retried_singles.add(fid)
            logger.warning("Single-row Gemini timeout for fhrsid=%s (%s); retrying once.", fid, e)
            return _run_gemini_batch_with_recovery(
                client,
                project_id,
                dataset_id,
                master_table_id,
                connection_id,
                model_endpoint,
                batch_ids,
                query_timeout,
                retried_singles,
                progress_callback,
                merge_lock=merge_lock,
                stop_event=stop_event,
            )
        logger.error("Single-row Gemini timeout persisted for fhrsid=%s (%s); skipping.", fid, e)
        return 0, False, [fid]
    except Exception as e:
        logger.error("Error during Gemini enrichment for %d row(s) (%s): %s", len(batch_ids), batch_ids, e)
        return 0, False, list(batch_ids)


def _resolve_target_fhrsids(
    bq_client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    master_table_id: str,
    days_recent: int,
    excluded_locations: list[str] | None,
    fhrsids: list[str] | None,
    query_timeout: float | None,
    progress_callback: Callable[[str], None] | None,
) -> list[str]:
    if fhrsids is not None:
        return [str(f).strip() for f in fhrsids if f is not None and str(f).strip()]
    if progress_callback:
        progress_callback("✨ Resolving recent unprofiled restaurants for Gemini enrichment...")
    return _resolve_recent_fhrsids(
        bq_client,
        project_id,
        dataset_id,
        master_table_id,
        days_recent,
        excluded_locations,
        query_timeout,
    )


def _passes_enrichment_tolerance(
    total_target: int,
    total_merged: int,
    tracked_dml_counts: bool,
    failed_fhrsids: list[str],
) -> bool:
    allowed_failures = max_allowed_enrichment_failures(total_target)
    if len(failed_fhrsids) > allowed_failures:
        logger.error(
            "Gemini enrichment failed for %d/%d rows (allowed <= %d): %s",
            len(failed_fhrsids),
            total_target,
            allowed_failures,
            failed_fhrsids[:20],
        )
        return False
    if tracked_dml_counts:
        shortfall = total_target - total_merged
        if shortfall > allowed_failures:
            logger.error(
                "Gemini enrichment merged only %d/%d profiles (%d failed/NULL, allowed <= %d).",
                total_merged,
                total_target,
                shortfall,
                allowed_failures,
            )
            return False
    return True


def _run_batches_concurrently(
    batches: list[list[str]],
    concurrency: int,
    run_batch_fn: Callable[[int, list[str]], None],
    stop_event: threading.Event,
) -> None:
    pool = ThreadPoolExecutor(max_workers=min(concurrency, len(batches)))
    shut_down = False
    try:
        futures = [
            pool.submit(run_batch_fn, batch_idx, batch_ids)
            for batch_idx, batch_ids in enumerate(batches, start=1)
        ]
        for fut in as_completed(futures):
            fut.result()
    except BaseException:
        stop_event.set()
        shut_down = True
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        if not shut_down:
            pool.shutdown(wait=True)


def execute_gemini_enrichment(
    project_id: str,
    dataset_id: str,
    master_table_id: str,
    connection_id: str = "eu.gemini",
    model_endpoint: str = "gemini-4-hydrogen",
    days_recent: int = 33,
    excluded_locations: list[str] | None = None,
    fhrsids: list[str] | None = None,
    *,
    batch_size: int = GEMINI_ENRICHMENT_BATCH_SIZE,
    max_concurrency: int = GEMINI_ENRICHMENT_MAX_CONCURRENCY,
    query_timeout: float | None = GEMINI_BQ_TIMEOUT_SECONDS,
    progress_callback: Callable[[str], None] | None = None,
    client: bigquery.Client | None = None,
) -> bool:
    """Orchestrate Gemini enrichment in bounded batches with timeout bisection.

    When ``max_concurrency > 1`` and multiple batches exist, temp-table
    creation and ``AI.GENERATE`` run concurrently across worker threads while
    ``SCRIPT_MERGE_INSIGHTS`` is serialized via a lock to avoid BigQuery DML
    contention on ``master_table_id``.
    """
    bq_client = client or make_bq_client(project_id, client_cls=bigquery.Client)
    effective_batch_size = max(1, int(batch_size))
    effective_concurrency = max(1, int(max_concurrency))

    target_fhrsids = _resolve_target_fhrsids(
        bq_client,
        project_id,
        dataset_id,
        master_table_id,
        days_recent,
        excluded_locations,
        fhrsids,
        query_timeout,
        progress_callback,
    )
    if not target_fhrsids:
        return True

    batches = [
        target_fhrsids[i : i + effective_batch_size]
        for i in range(0, len(target_fhrsids), effective_batch_size)
    ]

    total_merged = 0
    tracked_dml_counts = False
    completed_batches = 0
    failed_fhrsids: list[str] = []
    total_target = len(target_fhrsids)
    state_lock = threading.Lock()
    stop_event = threading.Event()
    merge_lock = threading.Lock() if (effective_concurrency > 1 and len(batches) > 1) else None

    def _emit_progress(msg: str) -> None:
        if progress_callback:
            with state_lock:
                progress_callback(msg)

    def _run_indexed_batch(batch_idx: int, batch_ids: list[str]) -> None:
        nonlocal total_merged, tracked_dml_counts, completed_batches
        if stop_event.is_set():
            return
        batch_start_ts = time.monotonic()
        start_row = (batch_idx - 1) * effective_batch_size + 1
        end_row = start_row + len(batch_ids) - 1
        _emit_progress(
            f"✨ Regenerating Gemini profiles: batch {batch_idx}/{len(batches)} "
            f"({len(batch_ids)} restaurant(s), rows {start_row}–{end_row} of {total_target})..."  # noqa: RUF001
        )
        merged_in_batch, batch_tracked, batch_failed = _run_gemini_batch_with_recovery(
            bq_client,
            project_id,
            dataset_id,
            master_table_id,
            connection_id,
            model_endpoint,
            batch_ids,
            query_timeout,
            set(),
            _emit_progress if progress_callback else None,
            merge_lock=merge_lock,
            stop_event=stop_event,
        )
        batch_elapsed = time.monotonic() - batch_start_ts
        with state_lock:
            total_merged += merged_in_batch
            tracked_dml_counts = tracked_dml_counts or batch_tracked
            completed_batches += 1
            failed_fhrsids.extend(batch_failed)
            done_count = (
                total_merged
                if tracked_dml_counts
                else min(total_target, completed_batches * effective_batch_size)
            )
            if progress_callback and not batch_failed:
                progress_callback(
                    f"✅ Gemini batch {batch_idx}/{len(batches)} merged: "
                    f"{merged_in_batch} row(s) updated in {batch_elapsed:.1f}s "
                    f"({done_count}/{total_target} complete)"
                )

    if effective_concurrency == 1 or len(batches) == 1:
        for batch_idx, batch_ids in enumerate(batches, start=1):
            _run_indexed_batch(batch_idx, batch_ids)
    else:
        _run_batches_concurrently(batches, effective_concurrency, _run_indexed_batch, stop_event)

    return _passes_enrichment_tolerance(
        total_target, total_merged, tracked_dml_counts, failed_fhrsids
    )
