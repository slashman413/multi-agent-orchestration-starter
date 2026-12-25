"""Planner, Worker, and Reviewer agents plus Claude 5 and offline mock LLM clients."""

from __future__ import annotations

import asyncio
import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from config import DEFAULT_ANTHROPIC_URL, DEFAULT_MODEL
from tools import ToolRegistry


@dataclass(frozen=True)
class Subtask:
    """Strict JSON-validated unit of work emitted by PlannerAgent."""

    id: str
    title: str
    instruction: str
    acceptance_criteria: list[str]
    tool_query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkerResult:
    """Output produced by a single WorkerAgent with isolated context."""

    subtask_id: str
    attempt: int
    content: str
    tool_evidence: dict[str, Any]
    cached: bool = False


@dataclass(frozen=True)
class ReviewVerdict:
    """Pass/fail quality gate verdict emitted by ReviewerAgent."""

    subtask_id: str
    attempt: int
    passed: bool
    score: float
    feedback: str
    missing_criteria: list[str]


class LLMClient(Protocol):
    """Minimal async interface shared by MockLLMClient and ClaudeLLMClient."""

    async def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        max_tokens: int = 1024,
    ) -> str: ...


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object even if the model wraps it in markdown fences."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object, got {type(data).__name__}")
    return data


class ClaudeLLMClient:
    """Zero-dependency async client for the Anthropic Messages API (Claude 5 family)."""

    def __init__(
        self,
        api_key: str,
        *,
        api_url: str = DEFAULT_ANTHROPIC_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("ClaudeLLMClient requires a non-empty ANTHROPIC_API_KEY")
        self._api_key = api_key.strip()
        self._api_url = api_url
        self._timeout = timeout_seconds

    def _post_sync(self, payload: dict[str, Any]) -> str:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._api_url,
            data=body,
            method="POST",
            headers={
                "content-type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        blocks = parsed.get("content", [])
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        if not texts:
            raise ValueError(f"Anthropic response contained no text blocks: {parsed}")
        return "\n".join(texts)

    async def complete(
        self,
        *,
        system: str,
        user: str,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
    ) -> str:
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        return await asyncio.to_thread(self._post_sync, payload)


class MockLLMClient:
    """Deterministic offline LLM provider for zero-network demos and pytest suites."""

    def __init__(
        self,
        *,
        inject_failure_index: int | None = None,
        persistent_failure_index: int | None = None,
        simulated_latency: float = 0.0,
    ) -> None:
        self.inject_failure_index = inject_failure_index
        self.persistent_failure_index = persistent_failure_index
        self.simulated_latency = simulated_latency
        self.calls: list[dict[str, str]] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
    ) -> str:
        self.calls.append({"system": system, "user": user, "model": model})
        if self.simulated_latency > 0:
            await asyncio.sleep(self.simulated_latency)

        if "ROLE:PLANNER" in system:
            return self._mock_plan(user)
        if "ROLE:WORKER" in system:
            return self._mock_worker(user)
        if "ROLE:REVIEWER" in system:
            return self._mock_reviewer(user)
        raise ValueError(f"Unrecognized system role prompt: {system[:60]!r}")

    def _mock_plan(self, user: str) -> str:
        payload = json.loads(user)
        goal = str(payload["goal"])
        max_subtasks = int(payload.get("max_subtasks", 3))

        if "vector" in goal.lower():
            candidates = [
                {
                    "id": "subtask-1",
                    "title": "Evaluate Qdrant",
                    "instruction": "Summarize Qdrant architecture, indexing, and production trade-offs.",
                    "acceptance_criteria": ["architecture", "indexing", "trade-offs"],
                    "tool_query": "qdrant",
                },
                {
                    "id": "subtask-2",
                    "title": "Evaluate Milvus",
                    "instruction": "Summarize Milvus architecture, indexing, and production trade-offs.",
                    "acceptance_criteria": ["architecture", "indexing", "trade-offs"],
                    "tool_query": "milvus",
                },
                {
                    "id": "subtask-3",
                    "title": "Evaluate pgvector",
                    "instruction": "Summarize pgvector architecture, indexing, and production trade-offs.",
                    "acceptance_criteria": ["architecture", "indexing", "trade-offs"],
                    "tool_query": "pgvector",
                },
            ]
        else:
            focus_areas = [
                ("Scope & Architecture", ["architecture", "boundaries"]),
                ("Execution & Parallelism", ["indexing", "trade-offs"]),
                ("Verification & Reliability", ["architecture", "trade-offs"]),
            ]
            candidates = [
                {
                    "id": f"subtask-{idx}",
                    "title": f"{label}: {goal[:42]}",
                    "instruction": f"Analyze {label.lower()} for goal: {goal}.",
                    "acceptance_criteria": criteria,
                    "tool_query": f"{goal} ({label})",
                }
                for idx, (label, criteria) in enumerate(focus_areas, start=1)
            ]

        return json.dumps({"subtasks": candidates[:max_subtasks]})

    def _mock_worker(self, user: str) -> str:
        payload = json.loads(user)
        subtask = payload["subtask"]
        attempt = int(payload["attempt"])
        evidence = payload["tool_evidence"]
        prior_feedback = payload.get("prior_feedback")

        num_match = re.search(r"(\d+)$", str(subtask["id"]))
        zero_idx = (int(num_match.group(1)) - 1) if num_match else -1

        fail_persistently = self.persistent_failure_index == zero_idx
        fail_once = (
            self.inject_failure_index == zero_idx
            and attempt == 1
            and not prior_feedback
        )

        name = evidence.get("name", subtask["title"])
        lines = [
            f"### {name} ({evidence.get('license', 'Open-source')})",
            f"- Architecture: {evidence.get('architecture', 'Modular component design.')}",
            f"- Indexing: {evidence.get('indexing', 'Structured retrieval and evaluation.')}",
        ]
        if fail_persistently or fail_once:
            # Deliberately omit the trade-offs criterion so ReviewerAgent rejects attempt 1.
            lines.append("- Note: Draft summary omitted trade-off analysis.")
        else:
            lines.append(
                f"- Trade-offs: {evidence.get('trade-offs', 'Balances clarity and speed.')}"
            )
            lines.append(
                "- Boundaries: Isolated context window with explicit acceptance criteria."
            )
            if prior_feedback:
                lines.append(f"- Revision applied after reviewer feedback: {prior_feedback}")
        return "\n".join(lines)

    def _mock_reviewer(self, user: str) -> str:
        payload = json.loads(user)
        det = payload["deterministic_check"]
        passed = bool(det["passed"])
        missing = list(det["missing"])
        if passed:
            feedback = "All acceptance criteria satisfied with grounded tool evidence."
        else:
            feedback = f"Missing required acceptance criteria: {', '.join(missing) or 'insufficient detail'}."
        return json.dumps(
            {
                "passed": passed,
                "feedback": feedback,
                "missing_criteria": missing,
            }
        )


class PlannerAgent:
    """Decomposes a user goal into strict JSON subtasks. Never executes tools."""

    SYSTEM_PROMPT = (
        "ROLE:PLANNER\n"
        "You are a strict planning agent. Break the goal into independent subtasks. "
        "Never execute tools. Return ONLY a JSON object with key 'subtasks', where each "
        "item has: id, title, instruction, acceptance_criteria (non-empty list of strings), "
        "and tool_query."
    )

    def __init__(
        self,
        client: LLMClient,
        *,
        model: str = DEFAULT_MODEL,
        max_subtasks: int = 3,
        max_tokens: int = 1024,
    ) -> None:
        self._client = client
        self.model = model
        self.max_subtasks = max_subtasks
        self.max_tokens = max_tokens

    async def plan(self, goal: str) -> list[Subtask]:
        user_prompt = json.dumps({"goal": goal, "max_subtasks": self.max_subtasks})
        raw = await self._client.complete(
            system=self.SYSTEM_PROMPT,
            user=user_prompt,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        data = _extract_json_object(raw)
        items = data.get("subtasks")
        if not isinstance(items, list) or not items:
            raise ValueError("Planner output must contain a non-empty 'subtasks' list")

        subtasks: list[Subtask] = []
        seen_ids: set[str] = set()
        for item in items[: self.max_subtasks]:
            if not isinstance(item, dict):
                raise ValueError("Each subtask must be a JSON object")
            subtask_id = str(item.get("id", "")).strip()
            title = str(item.get("title", "")).strip()
            instruction = str(item.get("instruction", "")).strip()
            criteria = item.get("acceptance_criteria")
            tool_query = str(item.get("tool_query", title)).strip()

            if not subtask_id or subtask_id in seen_ids:
                raise ValueError(f"Invalid or duplicate subtask id: {subtask_id!r}")
            if not title or not instruction:
                raise ValueError(f"Subtask {subtask_id!r} missing title or instruction")
            if (
                not isinstance(criteria, list)
                or not criteria
                or not all(isinstance(c, str) and c.strip() for c in criteria)
            ):
                raise ValueError(
                    f"Subtask {subtask_id!r} must have a non-empty list of acceptance_criteria"
                )
            seen_ids.add(subtask_id)
            subtasks.append(
                Subtask(
                    id=subtask_id,
                    title=title,
                    instruction=instruction,
                    acceptance_criteria=[c.strip() for c in criteria],
                    tool_query=tool_query,
                )
            )
        return subtasks


class WorkerAgent:
    """Executes one scoped Subtask inside an isolated context window."""

    SYSTEM_PROMPT = (
        "ROLE:WORKER\n"
        "You are an isolated worker agent. Complete ONLY the single subtask provided, "
        "grounded in the supplied tool_evidence, and satisfy every acceptance criterion."
    )

    def __init__(
        self,
        client: LLMClient,
        tools: ToolRegistry,
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
    ) -> None:
        self._client = client
        self._tools = tools
        self.model = model
        self.max_tokens = max_tokens

    async def run(
        self,
        subtask: Subtask,
        *,
        attempt: int = 1,
        prior_feedback: str | None = None,
    ) -> WorkerResult:
        evidence = self._tools.call(
            "lookup_reference",
            topic=subtask.tool_query or subtask.title,
        )
        # Strict context isolation: only this single subtask + its own evidence enter the prompt.
        user_prompt = json.dumps(
            {
                "subtask": subtask.to_dict(),
                "attempt": attempt,
                "tool_evidence": evidence,
                "prior_feedback": prior_feedback,
            }
        )
        content = await self._client.complete(
            system=self.SYSTEM_PROMPT,
            user=user_prompt,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        return WorkerResult(
            subtask_id=subtask.id,
            attempt=attempt,
            content=content.strip(),
            tool_evidence=evidence,
            cached=False,
        )


class ReviewerAgent:
    """Deterministic + LLM acceptance gate that decides pass vs. targeted retry."""

    SYSTEM_PROMPT = (
        "ROLE:REVIEWER\n"
        "You are a strict reviewer agent. Inspect the worker output against the subtask "
        "acceptance_criteria and deterministic_check. Return ONLY JSON with keys: "
        "passed (bool), feedback (string), missing_criteria (list of strings)."
    )

    def __init__(
        self,
        client: LLMClient,
        tools: ToolRegistry,
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
    ) -> None:
        self._client = client
        self._tools = tools
        self.model = model
        self.max_tokens = max_tokens

    async def review(self, subtask: Subtask, result: WorkerResult) -> ReviewVerdict:
        det_check = self._tools.call(
            "score_criteria",
            text=result.content,
            criteria=subtask.acceptance_criteria,
        )
        user_prompt = json.dumps(
            {
                "subtask": subtask.to_dict(),
                "worker_output": result.content,
                "deterministic_check": det_check,
            }
        )
        raw = await self._client.complete(
            system=self.SYSTEM_PROMPT,
            user=user_prompt,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        parsed = _extract_json_object(raw)

        # Deterministic check acts as a hard floor so a model cannot wave through missing items.
        combined_missing = list(
            dict.fromkeys(
                list(det_check["missing"]) + [str(m) for m in parsed.get("missing_criteria", [])]
            )
        )
        passed = bool(det_check["passed"]) and bool(parsed.get("passed")) and not combined_missing
        feedback = str(parsed.get("feedback", "")).strip() or (
            "Passed acceptance gate." if passed else "Failed acceptance gate."
        )
        return ReviewVerdict(
            subtask_id=subtask.id,
            attempt=result.attempt,
            passed=passed,
            score=float(det_check["score"]),
            feedback=feedback,
            missing_criteria=combined_missing,
        )
