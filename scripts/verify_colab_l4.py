"""End-to-end verification probe for Colab L4 single-round execution & session-isolated teardown.

Usage (Windows PowerShell):
  1. Dry-run smoke check (0 GPU cost, <1s):
     python scripts/verify_colab_l4.py --dry-run

  2. Live Colab L4 verification (session-isolated via `-s af-gate4`, preserves other sessions):
     python scripts/verify_colab_l4.py --live --gpu L4 --session-name af-gate4 --estimated-cost 0.15 --budget 2.00
"""

from __future__ import annotations

import argparse
import json
import sys

from auto_frontier.runners.colab_runner import ColabRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Auto-Frontier Colab GPU single-round runner and isolated teardown."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate single-round lifecycle locally without allocating Colab GPU.",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Allocate isolated Colab GPU via google-colab-cli, run 1 probe, and verify teardown.",
    )
    parser.add_argument("--gpu", default="L4", help="Target GPU accelerator (default: L4).")
    parser.add_argument(
        "--session-name",
        default="af-gate4",
        help="Isolated colab-cli session name so unrelated sessions are untouched (default: af-gate4).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional isolated colab-cli state JSON path.",
    )
    parser.add_argument(
        "--estimated-cost",
        type=float,
        default=0.15,
        help="Estimated single-round cost in USD (default: 0.15).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=2.00,
        help="Confirmed remaining budget ceiling in USD (default: 2.00).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runner = ColabRunner(
        estimated_cost_usd=args.estimated_cost,
        remaining_budget_usd=args.budget,
        accelerator=args.gpu,
        session_name=args.session_name,
        config_path=args.config,
        dry_run=args.dry_run,
    )

    payload = {
        "probe": "auto-frontier-stage1-gate4",
        "expected_gpu": args.gpu,
        "session_name": args.session_name,
    }
    with runner as active:
        result = active.run_single_round(payload)

    assert not runner.connected, "Runner must be disconnected after context exit!"
    assert runner.teardown_called, "Runner teardown flag must be True after exit!"

    sessions_after = runner.list_active_sessions_raw()
    summary = {
        "round_result": result,
        "disconnected_on_exit": not runner.connected,
        "teardown_called": runner.teardown_called,
        "active_sessions_check": sessions_after,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
