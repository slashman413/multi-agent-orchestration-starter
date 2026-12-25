"""Configuration and CLI entrypoint for the 5-file multi-agent orchestrator."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

DEFAULT_MODEL = "claude-sonnet-5-6"
CLAUDE_5_MODELS = (
    "claude-sonnet-5-6",
    "claude-opus-5-5",
    "claude-haiku-5-5",
)
DEFAULT_GOAL = "Compare 3 open-source vector DBs"
DEFAULT_LEDGER_PATH = Path("state/ledger.json")
DEFAULT_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


@dataclass(frozen=True)
class OrchestratorConfig:
    """Typed runtime settings for the Planner -> Workers -> Reviewer pipeline."""

    goal: str = DEFAULT_GOAL
    planner_model: str = DEFAULT_MODEL
    worker_model: str = DEFAULT_MODEL
    reviewer_model: str = DEFAULT_MODEL
    max_retries: int = 2
    max_subtasks: int = 3
    ledger_path: Path = DEFAULT_LEDGER_PATH
    offline: bool = True
    inject_failure_index: int | None = None
    api_key: str | None = None
    anthropic_api_url: str = DEFAULT_ANTHROPIC_URL
    timeout_seconds: float = 30.0
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        if not self.goal or not self.goal.strip():
            raise ValueError("goal must be a non-empty string")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.max_subtasks < 1:
            raise ValueError("max_subtasks must be >= 1")
        if self.inject_failure_index is not None and self.inject_failure_index < 0:
            raise ValueError("inject_failure_index must be >= 0 or None")
        if not self.offline and not self.api_key:
            raise ValueError("live mode requires ANTHROPIC_API_KEY")

    @property
    def mode(self) -> str:
        return "mock" if self.offline else "live"

    def model_map(self) -> dict[str, str]:
        return {
            "planner": self.planner_model,
            "worker": self.worker_model,
            "reviewer": self.reviewer_model,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser shared by orchestrator.py and config.py."""
    parser = argparse.ArgumentParser(
        prog="orchestrator.py",
        description=(
            "Minimal 5-file async Python multi-agent orchestrator "
            "(Planner -> parallel Workers -> Reviewer + JSON audit ledger)."
        ),
    )
    parser.add_argument(
        "goal",
        nargs="?",
        default=DEFAULT_GOAL,
        help=f'High-level task goal (default: "{DEFAULT_GOAL}").',
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Override model for all roles (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--planner-model",
        default=None,
        help=f"Model ID for PlannerAgent (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--worker-model",
        default=None,
        help=f"Model ID for WorkerAgent (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--reviewer-model",
        default=None,
        help=f"Model ID for ReviewerAgent (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum reviewer-driven retry attempts per failing subtask (default: 2).",
    )
    parser.add_argument(
        "--max-subtasks",
        type=int,
        default=3,
        help="Maximum subtasks returned by the PlannerAgent (default: 3).",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=DEFAULT_LEDGER_PATH,
        help="Output path for the auditable JSON ledger (default: state/ledger.json).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--mock",
        action="store_true",
        help="Force deterministic offline/mock mode (no network or API key required).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Call the live Anthropic Messages API using ANTHROPIC_API_KEY.",
    )
    parser.add_argument(
        "--demo-retry",
        action="store_true",
        help=(
            "Inject a deliberate attempt-1 failure on Worker #2 in mock mode so you "
            "can watch only the failing subtask retry while passing subtasks stay cached."
        ),
    )
    parser.add_argument(
        "--inject-failure-index",
        type=int,
        default=None,
        help="0-based worker index to fail on attempt 1 in mock mode (e.g. 1 for Worker #2).",
    )
    return parser


def load_config(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> OrchestratorConfig:
    """Resolve CLI arguments and environment variables into an OrchestratorConfig."""
    environ = os.environ if env is None else env
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)

    base_model = args.model or environ.get("ORCHESTRATOR_MODEL") or DEFAULT_MODEL
    planner_model = args.planner_model or environ.get("PLANNER_MODEL") or base_model
    worker_model = args.worker_model or environ.get("WORKER_MODEL") or base_model
    reviewer_model = args.reviewer_model or environ.get("REVIEWER_MODEL") or base_model

    api_key = environ.get("ANTHROPIC_API_KEY") or None
    env_mock = environ.get("ORCHESTRATOR_OFFLINE", "").strip().lower() in {"1", "true", "yes"}

    if args.live:
        offline = False
    elif args.mock or env_mock:
        offline = True
    else:
        # Default safely to offline/mock mode when no API key is configured.
        offline = api_key is None

    inject_idx = args.inject_failure_index
    if inject_idx is None and args.demo_retry:
        inject_idx = 1  # Worker #2 (0-based index 1)

    return OrchestratorConfig(
        goal=args.goal,
        planner_model=planner_model,
        worker_model=worker_model,
        reviewer_model=reviewer_model,
        max_retries=args.max_retries,
        max_subtasks=args.max_subtasks,
        ledger_path=args.ledger,
        offline=offline,
        inject_failure_index=inject_idx,
        api_key=api_key,
        anthropic_api_url=environ.get("ANTHROPIC_API_URL", DEFAULT_ANTHROPIC_URL),
    )


if __name__ == "__main__":
    from orchestrator import run_cli

    raise SystemExit(run_cli())
