"""Async Planner -> parallel Workers -> Reviewer orchestrator with bounded retries."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from agents import (
    ClaudeLLMClient,
    LLMClient,
    MockLLMClient,
    PlannerAgent,
    ReviewerAgent,
    ReviewVerdict,
    Subtask,
    WorkerAgent,
    WorkerResult,
)
from config import OrchestratorConfig, load_config
from tools import AuditLedger, ToolRegistry


@dataclass(frozen=True)
class OrchestrationReport:
    """Structured final outcome returned by MultiAgentOrchestrator.run()."""

    goal: str
    mode: str
    models: dict[str, str]
    subtasks: list[Subtask]
    results: dict[str, WorkerResult]
    reviews: dict[str, ReviewVerdict]
    attempts_by_subtask: dict[str, int]
    cache_hits: int
    retries: int
    passed_count: int
    total_count: int
    verdict: str
    ledger_path: Path

    @property
    def ok(self) -> bool:
        return self.total_count > 0 and self.passed_count == self.total_count


class MultiAgentOrchestrator:
    """Runs Planner -> asyncio.gather Workers -> Reviewer gate with cached retries."""

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        client: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.config = config
        self.tools = tools or ToolRegistry()
        if client is not None:
            self.client = client
        elif config.offline:
            self.client = MockLLMClient(inject_failure_index=config.inject_failure_index)
        else:
            self.client = ClaudeLLMClient(
                api_key=config.api_key or "",
                api_url=config.anthropic_api_url,
                timeout_seconds=config.timeout_seconds,
            )

        # Planner intentionally receives NO ToolRegistry.
        self.planner = PlannerAgent(
            self.client,
            model=config.planner_model,
            max_subtasks=config.max_subtasks,
            max_tokens=config.max_tokens,
        )
        self.worker = WorkerAgent(
            self.client,
            self.tools,
            model=config.worker_model,
            max_tokens=config.max_tokens,
        )
        self.reviewer = ReviewerAgent(
            self.client,
            self.tools,
            model=config.reviewer_model,
            max_tokens=config.max_tokens,
        )

    async def run(self, goal: str | None = None) -> OrchestrationReport:
        active_goal = (goal or self.config.goal).strip()
        ledger = AuditLedger(
            self.config.ledger_path,
            goal=active_goal,
            mode=self.config.mode,
            models=self.config.model_map(),
        )

        # 1. Planner decomposes the goal into strict JSON subtasks.
        subtasks = await self.planner.plan(active_goal)
        ledger.set_subtasks([st.to_dict() for st in subtasks])
        ledger.record("plan_created", subtask_count=len(subtasks))

        passed_results: dict[str, WorkerResult] = {}
        latest_results: dict[str, WorkerResult] = {}
        latest_reviews: dict[str, ReviewVerdict] = {}
        retry_feedback: dict[str, str] = {}
        attempts_by_subtask: dict[str, int] = {st.id: 0 for st in subtasks}
        cache_hits = 0
        retries = 0

        # 2. Bounded retry loop: passing subtasks stay cached; only failures re-run.
        total_rounds = self.config.max_retries + 1
        for attempt in range(1, total_rounds + 1):
            pending: list[Subtask] = []
            for st in subtasks:
                if st.id in passed_results:
                    cache_hits += 1
                    ledger.record("worker_cached", subtask_id=st.id, attempt=attempt)
                else:
                    pending.append(st)

            if not pending:
                break

            for st in pending:
                attempts_by_subtask[st.id] += 1
                ledger.record(
                    "worker_started",
                    subtask_id=st.id,
                    attempt=attempt,
                    has_feedback=st.id in retry_feedback,
                )

            # 3. Parallel workers with isolated context windows via asyncio.gather.
            worker_outputs = await asyncio.gather(
                *(
                    self.worker.run(
                        st,
                        attempt=attempt,
                        prior_feedback=retry_feedback.get(st.id),
                    )
                    for st in pending
                )
            )
            for res in worker_outputs:
                latest_results[res.subtask_id] = res
                ledger.record(
                    "worker_completed",
                    subtask_id=res.subtask_id,
                    attempt=attempt,
                    chars=len(res.content),
                )

            # 4. Reviewer gate evaluates all newly produced outputs concurrently.
            verdicts = await asyncio.gather(
                *(self.reviewer.review(st, res) for st, res in zip(pending, worker_outputs))
            )
            for st, res, verdict in zip(pending, worker_outputs, verdicts):
                latest_reviews[st.id] = verdict
                if verdict.passed:
                    passed_results[st.id] = res
                    retry_feedback.pop(st.id, None)
                    ledger.record(
                        "review_passed",
                        subtask_id=st.id,
                        attempt=attempt,
                        score=verdict.score,
                    )
                else:
                    retry_feedback[st.id] = verdict.feedback
                    ledger.record(
                        "review_failed",
                        subtask_id=st.id,
                        attempt=attempt,
                        score=verdict.score,
                        missing_criteria=verdict.missing_criteria,
                        feedback=verdict.feedback,
                    )
                    if attempt < total_rounds:
                        retries += 1
                        ledger.record(
                            "retry_scheduled",
                            subtask_id=st.id,
                            attempt=attempt + 1,
                            reason=verdict.feedback,
                        )

            if len(passed_results) == len(subtasks):
                break

        passed_count = len(passed_results)
        total_count = len(subtasks)
        summary = ledger.finalize(
            passed=passed_count,
            total=total_count,
            attempts_by_subtask=attempts_by_subtask,
            cache_hits=cache_hits,
            retries=retries,
        )["summary"]
        saved_path = ledger.save()

        return OrchestrationReport(
            goal=active_goal,
            mode=self.config.mode,
            models=self.config.model_map(),
            subtasks=subtasks,
            results=latest_results,
            reviews=latest_reviews,
            attempts_by_subtask=attempts_by_subtask,
            cache_hits=cache_hits,
            retries=retries,
            passed_count=passed_count,
            total_count=total_count,
            verdict=summary["verdict"],
            ledger_path=saved_path,
        )


def format_report(report: OrchestrationReport) -> str:
    """Format a clean terminal summary for live walkthroughs and CI logs."""
    lines = [
        f"Goal:   {report.goal}",
        f"Mode:   {report.mode} | Default model: {report.models['planner']}",
        f"Result: {report.verdict} (retries={report.retries}, cache_hits={report.cache_hits})",
        "",
    ]
    for st in report.subtasks:
        verdict = report.reviews[st.id]
        result = report.results[st.id]
        tag = "PASS" if verdict.passed else "FAIL"
        attempts = report.attempts_by_subtask[st.id]
        lines.append(f"[{tag}] {st.id} — {st.title} (attempts={attempts}, score={verdict.score:.2f})")
        lines.append(result.content)
        lines.append(f"Reviewer: {verdict.feedback}")
        lines.append("")
    lines.append(f"Ledger: {report.ledger_path}")
    return "\n".join(lines)


def run_cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on PASS and 1 on FAIL."""
    config = load_config(argv)
    orchestrator = MultiAgentOrchestrator(config)
    report = asyncio.run(orchestrator.run())
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
