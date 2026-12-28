#!/usr/bin/env python3
"""Headless operator CLI for restaurant rating, triage, scoring, rescoring, and diagnostics."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
from google.cloud import bigquery  # noqa: E402

from app.core.bq_client import (  # noqa: E402
    DEFAULT_ACCOUNT,
    DEFAULT_DATASET_ID,
    DEFAULT_MODEL_NAME,
    DEFAULT_PROJECT_ID,
    DEFAULT_TABLE_ID,
    make_bq_client,
    resolve_gcp_account,
    validate_bq_identifier,
    wait_for_job,
)
from app.core.priority_scoring import calculate_restaurant_priority  # noqa: E402
from app.core.profile_freshness import (  # noqa: E402
    GEMINI_PROFILE_MAX_AGE_DAYS,
    MAPS_LOOKUP_MAX_AGE_DAYS,
    count_needing_gemini_profile,
    count_needing_maps_lookup,
    summarise_gemini_freshness,
    summarise_maps_freshness,
)
from app.services.bq_ingest import load_filtered_data_from_bq  # noqa: E402
from app.services.bqml_training import (  # noqa: E402
    _materialize_model_weight_tables,
    training_job_status,
)
from app.services.diagnostics import fetch_system_diagnostics  # noqa: E402
from app.services.gemini_enrichment import GEMINI_ENRICHMENT_BATCH_SIZE  # noqa: E402
from app.services.ml_prediction import (  # noqa: E402
    build_find_query,
    generate_predictions,
    rescore_all_in_scope_predictions,
)
from app.services.review_store import bulk_update_reviews  # noqa: E402

QUEUE_MODES = ("desk-voi", "confirm-desk", "needs-source")


def _parse_bool_flag(value: str) -> bool:
    cleaned = value.strip().lower()
    if cleaned in ("true", "1", "yes"):
        return True
    if cleaned in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean ('true' or 'false'), got {value!r}.")


def _parse_csv_ids(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    seen: dict[str, None] = {}
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            seen[cleaned] = None
    return list(seen) or None


def _emit(payload: dict[str, Any], as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(text)


def _lookup_active_fhrsid_by_name(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    table_id: str,
    name_query: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    sql = f"""
    SELECT fhrsid, businessname, postcode, localauthorityname, fsa_status, user_rating, rating_source
    FROM `{table_ref}`
    WHERE fsa_status IS DISTINCT FROM 'delisted'
      AND LOWER(businessname) LIKE LOWER(@pattern)
    ORDER BY businessname, postcode
    LIMIT 20
    """  # noqa: S608
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("pattern", "STRING", f"%{name_query.strip()}%")
        ]
    )
    rows = [dict(r) for r in wait_for_job(client.query(sql, job_config=job_config), timeout=30.0)]
    if len(rows) == 1:
        return rows[0], rows
    return None, rows


def _lookup_restaurant_by_fhrsid(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    table_id: str,
    fhrsid: str,
) -> dict[str, Any] | None:
    table_ref = f"{project_id}.{dataset_id}.{table_id}"
    sql = f"""
    SELECT fhrsid, businessname, postcode, localauthorityname, fsa_status, user_rating, rating_source
    FROM `{table_ref}`
    WHERE fhrsid = @fhrsid
    LIMIT 1
    """  # noqa: S608
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("fhrsid", "STRING", fhrsid.strip())]
    )
    rows = [dict(r) for r in wait_for_job(client.query(sql, job_config=job_config), timeout=30.0)]
    return rows[0] if rows else None


def _cmd_rate(args: argparse.Namespace, client: bigquery.Client) -> int:
    if args.name is not None:
        if not args.name.strip():
            msg = "Restaurant --name must not be empty."
            _emit({"ok": False, "error": msg}, args.json, msg)
            return 1
        target, matches = _lookup_active_fhrsid_by_name(
            client, args.project, args.dataset, args.table, args.name
        )
        if not target:
            msg = (
                f"No active restaurant matched {args.name!r}."
                if not matches
                else f"Ambiguous name {args.name!r} matched {len(matches)} active restaurants; pass --fhrsid."
            )
            lines = [msg] + [
                f"  {m.get('fhrsid')}: {m.get('businessname')} ({m.get('postcode') or 'n/a'}, {m.get('localauthorityname') or 'n/a'})"
                for m in matches
            ]
            _emit({"ok": False, "error": msg, "matches": matches}, args.json, "\n".join(lines))
            return 1
        fhrsid = str(target["fhrsid"]).strip()
    else:
        fhrsid = "" if args.fhrsid is None else str(args.fhrsid).strip()
        if not fhrsid:
            msg = "Restaurant --fhrsid must not be empty."
            _emit({"ok": False, "error": msg}, args.json, msg)
            return 1
        target = _lookup_restaurant_by_fhrsid(
            client, args.project, args.dataset, args.table, fhrsid
        )
        if not target:
            msg = f"No restaurant found with fhrsid {fhrsid!r}."
            _emit({"ok": False, "fhrsid": fhrsid, "error": msg}, args.json, msg)
            return 1

    row: dict[str, Any] = {
        "fhrsid": fhrsid,
        "user_rating": args.rating,
        "rating_source": args.source,
    }
    if args.in_scope is not None:
        row["in_scope"] = args.in_scope

    ok, msg = bulk_update_reviews(
        args.project, args.dataset, args.table, pd.DataFrame([row]), client=client
    )
    old_rating = target.get("user_rating")
    old_source = target.get("rating_source")
    businessname = target.get("businessname")
    postcode = target.get("postcode")
    fsa_status = target.get("fsa_status") or "active"
    payload = {
        "ok": ok,
        "fhrsid": fhrsid,
        "businessname": businessname,
        "postcode": postcode,
        "fsa_status": fsa_status,
        "old_rating": old_rating,
        "old_source": old_source,
        "user_rating": args.rating,
        "rating_source": args.source,
        "message": msg,
    }
    old_display = f"{old_rating} ({old_source})" if old_rating is not None else "unrated"
    text = (
        f"rate {fhrsid} | {businessname} ({postcode or 'n/a'}, {fsa_status}) | "
        f"rating: {old_display} -> {args.rating} ({args.source}) | {msg}"
    )
    _emit(payload, args.json, text)
    return 0 if ok else 1


def _cmd_triage(args: argparse.Namespace, client: bigquery.Client) -> int:
    ids: list[str] = []
    for fid in args.fhrsid or []:
        if fid and fid.strip():
            ids.append(fid.strip())
    if args.fhrsids:
        ids.extend(_parse_csv_ids(args.fhrsids) or [])
    deduped = list(dict.fromkeys(ids))
    if not deduped:
        _emit({"ok": False, "error": "Provide --fhrsid or --fhrsids."}, args.json, "Provide --fhrsid or --fhrsids.")
        return 2

    df = pd.DataFrame({"fhrsid": deduped, "in_scope": [args.in_scope] * len(deduped)})
    ok, msg = bulk_update_reviews(args.project, args.dataset, args.table, df, client=client)
    payload = {"ok": ok, "fhrsids": deduped, "in_scope": args.in_scope, "message": msg}
    _emit(payload, args.json, f"triage ({len(deduped)} row(s), in_scope={args.in_scope}): {msg}")
    return 0 if ok else 1


def _build_freshness_preview(rows: Sequence[Any], args: argparse.Namespace) -> dict[str, Any]:
    preview_rows: list[dict[str, Any]] = []
    for r in rows:
        row_dict = dict(r) if isinstance(r, dict) else {
            k: getattr(r, k, None)
            for k in (
                "fhrsid",
                "postcode",
                "maps_lookup_at",
                "gemini_profiled_at",
                "has_profile",
                "d_postcode",
                "gemini_insights_structured",
            )
        }
        if row_dict.get("gemini_insights_structured") is None and row_dict.get("has_profile"):
            row_dict["gemini_insights_structured"] = "present"
        preview_rows.append(row_dict)

    gem_age = GEMINI_PROFILE_MAX_AGE_DAYS if args.include_stale else None
    maps_age = MAPS_LOOKUP_MAX_AGE_DAYS if args.include_stale else None
    gem_kwargs: dict[str, Any] = {"force": args.force_gemini, "max_age_days": gem_age}
    maps_kwargs: dict[str, Any] = {"force": args.force_maps, "max_age_days": maps_age}

    gemini_calls = count_needing_gemini_profile(preview_rows, **gem_kwargs)
    maps_calls = count_needing_maps_lookup(preview_rows, **maps_kwargs)
    gemini_summary = summarise_gemini_freshness(preview_rows, **gem_kwargs)
    maps_summary = summarise_maps_freshness(preview_rows, **maps_kwargs)
    gemini_batches = (gemini_calls + GEMINI_ENRICHMENT_BATCH_SIZE - 1) // GEMINI_ENRICHMENT_BATCH_SIZE
    return {
        "target_rows": len(preview_rows),
        "gemini_calls": gemini_calls,
        "gemini_batches": gemini_batches,
        "gemini_summary": gemini_summary,
        "maps_calls": maps_calls,
        "maps_summary": maps_summary,
        "batch_size": GEMINI_ENRICHMENT_BATCH_SIZE,
    }


def _cmd_score(args: argparse.Namespace, client: bigquery.Client) -> int:
    target_ids = _parse_csv_ids(args.fhrsids)
    gem_age = GEMINI_PROFILE_MAX_AGE_DAYS if args.include_stale else None
    maps_age = MAPS_LOOKUP_MAX_AGE_DAYS if args.include_stale else None

    if args.dry_run:
        find_sql = build_find_query(
            args.project, args.dataset, args.table, target_fhrsids=target_ids, limit=args.limit
        )
        rows = list(wait_for_job(client.query(find_sql), timeout=60.0))
        preview = _build_freshness_preview(rows, args)
        preview["ok"] = True
        preview["dry_run"] = True
        text = (
            f"Dry-run preview: {preview['target_rows']} target restaurant(s) | "
            f"Gemini calls: {preview['gemini_calls']} "
            f"({preview['gemini_summary']['missing']} missing, "
            f"{preview['gemini_summary']['stale']} stale/forced, "
            f"{preview['gemini_summary']['cached']} cached; "
            f"{preview['gemini_batches']} batch(es) of {preview['batch_size']}) | "
            f"Maps calls: {preview['maps_calls']} "
            f"({preview['maps_summary']['missing']} missing, "
            f"{preview['maps_summary']['stale']} stale/forced, "
            f"{preview['maps_summary']['cached']} cached)"
        )
        _emit(preview, args.json, text)
        return 0

    progress: Callable[[str], None] | None = None if args.json else print
    ok, msg = generate_predictions(
        args.project,
        args.dataset,
        args.table,
        args.model,
        limit=args.limit,
        target_fhrsids=target_ids,
        force_maps=args.force_maps,
        force_gemini=args.force_gemini,
        maps_max_age_days=maps_age,
        gemini_max_age_days=gem_age,
        progress_callback=progress,
        client=client,
    )
    _emit({"ok": ok, "message": msg}, args.json, msg)
    return 0 if ok else 1


def _poll_training_job(args: argparse.Namespace, client: bigquery.Client) -> str | None:
    deadline = time.monotonic() + float(args.timeout_s)
    while True:
        status = training_job_status(args.project, args.dataset, args.poll_job_id, client=client)
        state = str(status.get("state") or "").upper()
        if state == "DONE":
            return status.get("error")
        if time.monotonic() >= deadline:
            return f"Timed out waiting for BQML training job {args.poll_job_id} (last state: {state})."
        time.sleep(float(args.poll_interval_s))


def _cmd_rescore(args: argparse.Namespace, client: bigquery.Client) -> int:
    if args.poll_job_id:
        err = _poll_training_job(args, client)
        if err:
            _emit({"ok": False, "job_id": args.poll_job_id, "error": err}, args.json, f"Training job failed: {err}")
            return 1

    progress: Callable[[str], None] | None = None if args.json else print
    updated = rescore_all_in_scope_predictions(
        project_id=args.project,
        dataset_id=args.dataset,
        table_id=args.table,
        model_name=args.model,
        client=client,
        progress_callback=progress,
    )
    materialized = (
        args.table.strip() == DEFAULT_TABLE_ID
        and args.model.strip() == DEFAULT_MODEL_NAME
    )
    if materialized:
        _materialize_model_weight_tables(
            client,
            args.project,
            args.dataset,
            args.model,
            train_companion_linear=True,
        )
    payload = {
        "ok": True,
        "model": args.model,
        "updated_rows": updated,
        "materialized_weight_tables": materialized,
    }
    suffix = " and materialized weight tables." if materialized else "."
    _emit(payload, args.json, f"Rescored {updated} in-scope row(s){suffix}")
    return 0


def _cmd_status(args: argparse.Namespace, client: bigquery.Client) -> int:
    diag = fetch_system_diagnostics(
        args.project, args.dataset, args.table, model_name=args.model, client=client
    )
    if diag.get("error"):
        _emit(diag, args.json, f"Status check failed: {diag['error']}")
        return 1

    lines = [
        f"Project: {args.project} | Dataset: {args.dataset}.{args.table}",
        f"Tree model ({diag.get('model_name')}): trained={diag.get('model_trained_at')} mae={diag.get('mae')} r2={diag.get('r_squared')}",
        f"Linear model ({diag.get('linear_model_name')}): trained={diag.get('linear_model_trained_at')} mae={diag.get('linear_mae')} r2={diag.get('linear_r_squared')}",
        (
            f"Active rows: {diag.get('total_rows')} | In-scope: {diag.get('in_scope_rows')} | "
            f"Untriaged: {diag.get('untriaged_rows')} | Labeled: {diag.get('labeled_rows')}"
        ),
        (
            f"Predictions: current={diag.get('current_predictions')} | stale={diag.get('stale_predictions')} | "
            f"unscored={diag.get('unscored_in_scope')} | latest_first_seen={diag.get('latest_first_seen')}"
        ),
        (
            f"Enrichment (in-scope): gemini={diag.get('gemini_profiled_in_scope')} "
            f"[{diag.get('oldest_gemini_at')} .. {diag.get('newest_gemini_at')}] | "
            f"maps={diag.get('maps_checked_in_scope')} "
            f"[{diag.get('oldest_maps_at')} .. {diag.get('newest_maps_at')}]"
        ),
    ]
    _emit(diag, args.json, "\n".join(lines))
    return 0


def _filter_and_sort_queue(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    work = df.copy()
    if mode == "needs-source":
        mask = work["user_rating"].notna() & work["rating_source"].isna()
        return work[mask].sort_values(by=["businessname"], ascending=True, na_position="last")
    if mode == "desk-voi":
        mask = work["user_rating"].isna() & (
            pd.to_numeric(work["desk_voi_score"], errors="coerce").fillna(0.0) > 0.0
        )
        return work[mask].sort_values(
            by=["desk_voi_score", "conflict_score", "priority_score"],
            ascending=False,
            na_position="last",
        )
    rating_num = pd.to_numeric(work["user_rating"], errors="coerce").fillna(0.0)
    src = work["rating_source"].fillna("").astype(str).str.strip().str.lower()
    visit_voi = pd.to_numeric(work["visit_voi_score"], errors="coerce").fillna(0.0)
    mask = (rating_num >= 4.0) & (src != "visited") & (visit_voi > 0.0)
    return work[mask].sort_values(
        by=["visit_voi_score", "priority_score"],
        ascending=False,
        na_position="last",
    )


def _cmd_queue(args: argparse.Namespace, client: bigquery.Client) -> int:
    rows = load_filtered_data_from_bq(
        args.project, args.dataset, args.table, include_delisted=False, client=client
    )
    if not rows:
        _emit({"ok": True, "mode": args.mode, "count": 0, "items": []}, args.json, "Queue is empty.")
        return 0

    scored = calculate_restaurant_priority(pd.DataFrame(rows))
    queued = _filter_and_sort_queue(scored, args.mode).head(args.limit)
    keep_cols = [
        c
        for c in (
            "fhrsid",
            "businessname",
            "postcode",
            "localauthorityname",
            "user_rating",
            "rating_source",
            "predicted_user_rating",
            "maps_rating",
            "desk_voi_score",
            "visit_voi_score",
            "priority_score",
            "distance_km",
        )
        if c in queued.columns
    ]
    items = queued[keep_cols].where(queued[keep_cols].notna(), None).to_dict("records")
    lines = [f"Queue {args.mode} ({len(items)} shown):"]
    for item in items:
        lines.append(
            f"  {item.get('fhrsid')} | {item.get('businessname')} ({item.get('postcode') or 'n/a'}) | "
            f"pred={item.get('predicted_user_rating')} | desk_voi={item.get('desk_voi_score')} | "
            f"visit_voi={item.get('visit_voi_score')} | dist_km={item.get('distance_km')}"
        )
    _emit({"ok": True, "mode": args.mode, "count": len(items), "items": items}, args.json, "\n".join(lines))
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project", default=argparse.SUPPRESS)
    common.add_argument("--dataset", default=argparse.SUPPRESS)
    common.add_argument("--table", default=argparse.SUPPRESS)
    common.add_argument("--account", default=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(
        description="Restaurants FSA operator CLI (filipegracio-ai-learning)"
    )
    parser.add_argument("--project", default=DEFAULT_PROJECT_ID, help="GCP project ID")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_ID, help="BigQuery dataset ID")
    parser.add_argument("--table", default=DEFAULT_TABLE_ID, help="BigQuery master table ID")
    parser.add_argument("--account", default=DEFAULT_ACCOUNT, help="@filipegracio.altostrat.com account")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    sub = parser.add_subparsers(dest="command", required=True)

    p_rate = sub.add_parser("rate", parents=[common], help="Record or update a 1-6 restaurant rating")
    id_grp = p_rate.add_mutually_exclusive_group(required=True)
    id_grp.add_argument("--fhrsid", help="Target FHRSID")
    id_grp.add_argument("--name", help="Case-insensitive substring match against active BusinessName")
    p_rate.add_argument("--rating", type=int, required=True, choices=range(1, 7), help="Integer rating 1..6")
    p_rate.add_argument("--source", required=True, choices=["visited", "desk"], help="Rating provenance")
    p_rate.add_argument("--in-scope", type=_parse_bool_flag, default=None, help="Optional true|false override")

    p_triage = sub.add_parser("triage", parents=[common], help="Set in_scope for one or more FHRSIDs")
    p_triage.add_argument("--fhrsid", action="append", help="Target FHRSID (repeatable)")
    p_triage.add_argument("--fhrsids", help="Comma-separated FHRSIDs")
    p_triage.add_argument("--in-scope", type=_parse_bool_flag, required=True, help="true|false")

    p_score = sub.add_parser("score", parents=[common], help="Preview or run JIT enrichment + predictions")
    p_score.add_argument("--limit", type=int, default=50, help="Max pending rows to consider")
    p_score.add_argument("--fhrsids", help="Optional comma-separated target FHRSIDs")
    p_score.add_argument("--include-stale", action="store_true", help="Also refresh stale Maps/Gemini rows")
    p_score.add_argument("--force-maps", action="store_true", help="Force Google Places refresh")
    p_score.add_argument("--force-gemini", action="store_true", help="Force Gemini profile refresh")
    p_score.add_argument("--dry-run", action="store_true", help="Preview target counts without API spend")
    p_score.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Primary BQML model name")

    p_rescore = sub.add_parser("rescore", parents=[common], help="Poll training (optional), rescore, and refresh weights")
    p_rescore.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Primary BQML model name")
    p_rescore.add_argument("--poll-job-id", default=None, help="Async training job ID to wait on first")
    p_rescore.add_argument("--poll-interval-s", type=float, default=10.0, help="Poll interval seconds")
    p_rescore.add_argument("--timeout-s", type=float, default=600.0, help="Max poll wait seconds")

    p_status = sub.add_parser("status", parents=[common], help="Show model, drift, and enrichment diagnostics")
    p_status.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Primary BQML model name")

    p_queue = sub.add_parser("queue", parents=[common], help="Inspect Active Learning desk/visit queues")
    p_queue.add_argument("--mode", required=True, choices=list(QUEUE_MODES), help="Queue filter preset")
    p_queue.add_argument("--limit", type=int, default=20, help="Maximum rows to print")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    validate_bq_identifier(args.project, allow_hyphen=True, label="project_id")
    validate_bq_identifier(args.dataset, allow_hyphen=False, label="dataset_id")
    validate_bq_identifier(args.table, allow_hyphen=False, label="table_id")
    account = resolve_gcp_account(args.account)
    client = make_bq_client(args.project, account=account, client_cls=bigquery.Client)

    handlers = {
        "rate": _cmd_rate,
        "triage": _cmd_triage,
        "score": _cmd_score,
        "rescore": _cmd_rescore,
        "status": _cmd_status,
        "queue": _cmd_queue,
    }
    return handlers[args.command](args, client)


if __name__ == "__main__":
    sys.exit(main())
