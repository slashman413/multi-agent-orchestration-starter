"""Offline pytest verification suite for the 5-file multi-agent orchestrator."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from agents import ClaudeLLMClient, MockLLMClient, PlannerAgent
from config import CLAUDE_5_MODELS, DEFAULT_MODEL, OrchestratorConfig, load_config
from orchestrator import MultiAgentOrchestrator, run_cli
from tools import ToolRegistry


def test_default_models_use_claude_5_family() -> None:
    assert DEFAULT_MODEL == "claude-sonnet-5-6"
    assert DEFAULT_MODEL in CLAUDE_5_MODELS

    cfg = load_config(["Compare 3 open-source vector DBs"], env={})
    assert cfg.offline is True
    assert cfg.mode == "mock"
    assert cfg.planner_model == "claude-sonnet-5-6"
    assert cfg.worker_model == "claude-sonnet-5-6"
    assert cfg.reviewer_model == "claude-sonnet-5-6"
    assert cfg.max_retries == 2


def test_live_mode_requires_api_key() -> None:
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        load_config(["Compare 3 open-source vector DBs", "--live"], env={})

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ClaudeLLMClient(api_key="")


def test_planner_returns_strict_json_schema_and_has_no_tools() -> None:
    client = MockLLMClient()
    planner = PlannerAgent(client, model=DEFAULT_MODEL, max_subtasks=3)
    assert not hasattr(planner, "_tools")

    subtasks = asyncio.run(planner.plan("Compare 3 open-source vector DBs"))
    assert len(subtasks) == 3
    assert [st.id for st in subtasks] == ["subtask-1", "subtask-2", "subtask-3"]
    for st in subtasks:
        assert st.title
        assert st.instruction
        assert len(st.acceptance_criteria) >= 2


def test_planner_rejects_malformed_schema() -> None:
    class BadPlannerClient:
        async def complete(self, *, system: str, user: str, model: str, max_tokens: int = 1024) -> str:
            return json.dumps({"subtasks": [{"id": "s1", "title": "Only title"}]})

    planner = PlannerAgent(BadPlannerClient())
    with pytest.raises(ValueError, match="missing title or instruction"):
        asyncio.run(planner.plan("Anything"))


def test_workers_run_in_parallel_with_isolated_context(tmp_path: Path) -> None:
    client = MockLLMClient(simulated_latency=0.05)
    cfg = OrchestratorConfig(
        goal="Compare 3 open-source vector DBs",
        ledger_path=tmp_path / "state/ledger.json",
        offline=True,
    )
    orchestrator = MultiAgentOrchestrator(cfg, client=client)

    start = time.perf_counter()
    report = asyncio.run(orchestrator.run())
    elapsed = time.perf_counter() - start

    assert report.ok is True
    assert report.verdict == "PASS (3/3)"
    # 1 planner + 3 parallel workers + 3 parallel reviewers = ~3 latency steps (~0.15s),
    # well under sequential execution of 7 calls (0.35s).
    assert elapsed < 0.32

    worker_calls = [c for c in client.calls if "ROLE:WORKER" in c["system"]]
    assert len(worker_calls) == 3
    for call in worker_calls:
        payload = json.loads(call["user"])
        own_id = payload["subtask"]["id"]
        other_ids = {f"subtask-{i}" for i in (1, 2, 3)} - {own_id}
        for other_id in other_ids:
            assert other_id not in call["user"]


def test_reviewer_bounded_retry_caches_passing_subtasks(tmp_path: Path) -> None:
    cfg = OrchestratorConfig(
        goal="Compare 3 open-source vector DBs",
        ledger_path=tmp_path / "state/ledger.json",
        offline=True,
        max_retries=2,
        inject_failure_index=1,  # Deliberate failure on Worker #2 (subtask-2)
    )
    orchestrator = MultiAgentOrchestrator(cfg)
    report = asyncio.run(orchestrator.run())

    assert report.ok is True
    assert report.verdict == "PASS (3/3)"
    assert report.retries == 1
    assert report.cache_hits == 2
    assert report.attempts_by_subtask == {
        "subtask-1": 1,
        "subtask-2": 2,
        "subtask-3": 1,
    }
    assert "Revision applied after reviewer feedback" in report.results["subtask-2"].content


def test_bounded_retry_stops_at_max_retries_on_persistent_failure(tmp_path: Path) -> None:
    client = MockLLMClient(persistent_failure_index=1)
    cfg = OrchestratorConfig(
        goal="Compare 3 open-source vector DBs",
        ledger_path=tmp_path / "state/ledger.json",
        offline=True,
        max_retries=2,
    )
    orchestrator = MultiAgentOrchestrator(cfg, client=client)
    report = asyncio.run(orchestrator.run())

    assert report.ok is False
    assert report.verdict == "FAIL (2/3)"
    assert report.attempts_by_subtask == {
        "subtask-1": 1,
        "subtask-2": 3,  # initial attempt + 2 bounded retries
        "subtask-3": 1,
    }
    assert report.reviews["subtask-2"].passed is False
    assert "trade-offs" in report.reviews["subtask-2"].missing_criteria


def test_audit_ledger_written_with_timestamps_and_retry_trace(tmp_path: Path) -> None:
    ledger_path = tmp_path / "state/ledger.json"
    cfg = OrchestratorConfig(
        goal="Compare 3 open-source vector DBs",
        ledger_path=ledger_path,
        offline=True,
        inject_failure_index=1,
    )
    report = asyncio.run(MultiAgentOrchestrator(cfg).run())
    assert ledger_path.exists()
    assert report.ledger_path == ledger_path

    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["goal"] == "Compare 3 open-source vector DBs"
    assert data["mode"] == "mock"
    assert data["models"]["planner"] == "claude-sonnet-5-6"
    assert data["summary"]["verdict"] == "PASS (3/3)"
    assert data["summary"]["cache_hits"] == 2
    assert data["summary"]["retries"] == 1

    event_types = [e["event"] for e in data["events"]]
    assert "plan_created" in event_types
    assert "review_failed" in event_types
    assert "retry_scheduled" in event_types
    assert "worker_cached" in event_types
    assert "run_completed" in event_types
    assert all(e["timestamp"].endswith("Z") for e in data["events"])


def test_cli_entrypoint_runs_offline_and_writes_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger_path = tmp_path / "state/ledger.json"
    exit_code = run_cli(
        [
            "Compare 3 open-source vector DBs",
            "--mock",
            "--demo-retry",
            "--ledger",
            str(ledger_path),
        ]
    )
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "PASS (3/3)" in out
    assert "claude-sonnet-5-6" in out
    assert ledger_path.is_file()


def test_tools_registry_lookup_and_scoring() -> None:
    registry = ToolRegistry()
    assert registry.list_tools() == ["lookup_reference", "score_criteria"]

    ref = registry.call("lookup_reference", topic="Qdrant")
    assert ref["found"] is True
    assert ref["license"] == "Apache-2.0"

    score = registry.call(
        "score_criteria",
        text="Qdrant architecture uses Rust with HNSW indexing and clear operational trade-offs for teams.",
        criteria=["architecture", "indexing", "trade-offs"],
    )
    assert score["passed"] is True
    assert score["score"] == 1.0

    with pytest.raises(KeyError):
        registry.call("nonexistent_tool")


def test_claude_client_request_payload_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"content": [{"type": "text", "text": "hello from claude 5"}]}).encode()

    def fake_urlopen(req: object, timeout: float = 30.0) -> FakeResponse:
        captured["url"] = req.full_url  # type: ignore[attr-defined]
        captured["headers"] = dict(req.header_items())  # type: ignore[attr-defined]
        captured["body"] = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ClaudeLLMClient(api_key="test-key-offline")
    reply = asyncio.run(
        client.complete(
            system="ROLE:WORKER",
            user="ping",
            model=DEFAULT_MODEL,
            max_tokens=256,
        )
    )
    assert reply == "hello from claude 5"
    assert captured["body"]["model"] == "claude-sonnet-5-6"  # type: ignore[index]
    assert captured["body"]["max_tokens"] == 256  # type: ignore[index]

