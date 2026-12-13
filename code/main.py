"""Thin CLI entry point for Step 1 campaign data preparation and workspace schema setup."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path
import sys

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from campaign_prep import (  # noqa: E402
    DEFAULT_WORKSPACE_DB_PATH,
    CampaignPrepError,
    DatasetReader,
    initialize_empty_workspace,
    inspect_workspace_schema,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for Step 1 operations."""
    parser = argparse.ArgumentParser(
        prog="campaign-prep",
        description=(
            "Deterministic Campaign Data Preparation CLI and empty Current Campaign "
            "Workspace SQLite schema initializer."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init-workspace",
        help="Initialize an empty Current Campaign Workspace SQLite database and report schema status.",
    )
    init_parser.add_argument(
        "--workspace-db",
        default=str(DEFAULT_WORKSPACE_DB_PATH),
        help=f"Target SQLite workspace path (default: {DEFAULT_WORKSPACE_DB_PATH.as_posix()}).",
    )
    init_parser.add_argument(
        "--recreate",
        action="store_true",
        help="Remove an existing workspace SQLite file before creating the empty schema.",
    )

    list_parser = subparsers.add_parser(
        "list-campaigns",
        help="List naturally sorted campaign IDs available in the request CSV.",
    )
    list_parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the original dataset directory (default: dataset).",
    )
    list_parser.add_argument(
        "--requests-file",
        default="marketing_requests.csv",
        help="Request CSV filename inside dataset-dir (default: marketing_requests.csv).",
    )

    inspect_parser = subparsers.add_parser(
        "inspect-campaign",
        help="Prepare a campaign data bundle in memory (read-only) and print a summary.",
    )
    inspect_parser.add_argument(
        "--campaign-id",
        required=True,
        help="Campaign identifier to inspect (e.g., campaign_01).",
    )
    inspect_parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the original dataset directory (default: dataset).",
    )
    inspect_parser.add_argument(
        "--requests-file",
        default="marketing_requests.csv",
        help="Request CSV filename inside dataset-dir (default: marketing_requests.csv).",
    )

    return parser


def _cmd_init_workspace(args: argparse.Namespace) -> dict[str, object]:
    initialize_empty_workspace(args.workspace_db, recreate=args.recreate)
    report = inspect_workspace_schema(args.workspace_db)
    return asdict(report)


def _cmd_list_campaigns(args: argparse.Namespace) -> dict[str, object]:
    reader = DatasetReader(args.dataset_dir, requests_filename=args.requests_file)
    campaign_ids = reader.list_campaign_ids()
    return {
        "dataset_dir": str(Path(args.dataset_dir)),
        "requests_file": args.requests_file,
        "campaign_count": len(campaign_ids),
        "campaigns": list(campaign_ids),
    }


def _cmd_inspect_campaign(args: argparse.Namespace) -> dict[str, object]:
    reader = DatasetReader(args.dataset_dir, requests_filename=args.requests_file)
    bundle = reader.prepare_campaign(args.campaign_id)
    campaign_ads = sum(1 for ad in bundle.ads if ad.ad_source == "campaign")
    peer_ads = sum(1 for ad in bundle.ads if ad.ad_source == "peer")
    direct_scopes = sum(1 for scope in bundle.case_scopes if scope.scope_type == "case")
    peer_scopes = sum(1 for scope in bundle.case_scopes if scope.scope_type == "peer")

    return {
        "campaign_id": bundle.campaign_id,
        "request_dataset": bundle.request_dataset,
        "brief": {
            "brand_slug": bundle.brief.brand_slug,
            "title": bundle.brief.title,
            "brief_path": bundle.brief.brief_path,
        },
        "counts": {
            "cases": len(bundle.cases),
            "ads": len(bundle.ads),
            "campaign_ads": campaign_ads,
            "peer_ads": peer_ads,
            "ad_media_assets": len(bundle.ad_media_assets),
            "case_scopes": len(bundle.case_scopes),
            "direct_case_scopes": direct_scopes,
            "peer_case_scopes": peer_scopes,
            "ad_limits": len(bundle.ad_limits),
            "delivery_report": len(bundle.delivery_report),
            "outcome_reports": len(bundle.outcome_reports),
            "secondary_reports": len(bundle.secondary_reports),
            "ab_tests": len(bundle.ab_tests),
            "video_segment_metrics": len(bundle.video_segment_metrics),
            "supporting_data_sources": len(bundle.supporting_data_sources),
        },
        "case_ids": [case.case_id for case in bundle.cases],
        "ad_ids": [ad.ad_id for ad in bundle.ads],
        "supporting_data_sources": [asdict(src) for src in bundle.supporting_data_sources],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI command and emit JSON output to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "init-workspace":
            payload = _cmd_init_workspace(args)
        elif args.command == "list-campaigns":
            payload = _cmd_list_campaigns(args)
        elif args.command == "inspect-campaign":
            payload = _cmd_inspect_campaign(args)
        else:
            parser.error(f"Unsupported command: {args.command}")
            return 2
    except CampaignPrepError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
