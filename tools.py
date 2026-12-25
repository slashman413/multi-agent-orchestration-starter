"""Deterministic local tools and auditable JSON ledger (state/ledger.json)."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def utc_now_iso() -> str:
    """Return a millisecond-precision UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


REFERENCE_KB: dict[str, dict[str, Any]] = {
    "qdrant": {
        "name": "Qdrant",
        "license": "Apache-2.0",
        "architecture": (
            "Rust-based single-binary or distributed vector search engine with "
            "native payload filtering, gRPC/REST APIs, and memory-mapped storage."
        ),
        "indexing": (
            "Custom HNSW graph index with scalar/binary/product quantization and "
            "filterable payload indexes for low-latency hybrid search."
        ),
        "trade-offs": (
            "Strong tail latency and simple Docker deployment, but requires running a "
            "dedicated vector service separate from your primary relational database."
        ),
    },
    "milvus": {
        "name": "Milvus",
        "license": "Apache-2.0",
        "architecture": (
            "Cloud-native distributed vector database separating stateless query/index "
            "nodes from object storage (S3/MinIO) and metadata stores (etcd)."
        ),
        "indexing": (
            "Supports HNSW, IVF_FLAT, IVF_PQ, DiskANN, and GPU-accelerated CAGRA "
            "indexes for billion-scale workloads."
        ),
        "trade-offs": (
            "Scales cleanly to massive multi-tenant collections, but full cluster mode "
            "adds operational complexity compared to single-node alternatives."
        ),
    },
    "pgvector": {
        "name": "pgvector",
        "license": "PostgreSQL License",
        "architecture": (
            "Open-source PostgreSQL extension storing embeddings alongside relational "
            "tables with full ACID transactions, JOINs, and standard backups."
        ),
        "indexing": (
            "Supports HNSW and IVFFlat approximate nearest-neighbor indexes over "
            "L2, inner product, cosine, and half-precision vector operators."
        ),
        "trade-offs": (
            "Eliminates dual-write sync bugs for small-to-medium datasets, but pure "
            "vector throughput trails specialized engines at tens of millions of rows."
        ),
    },
}


class ToolRegistry:
    """Explicit allow-list of deterministic tools available to Workers and Reviewer."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "lookup_reference": self.lookup_reference,
            "score_criteria": self.score_criteria,
        }

    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}. Available: {self.list_tools()}")
        return self._tools[name](**kwargs)

    def lookup_reference(self, topic: str) -> dict[str, Any]:
        """Return grounded technical facts for a topic without making network calls."""
        normalized = topic.strip().lower()
        for key, record in REFERENCE_KB.items():
            if key in normalized:
                return {"found": True, "topic": topic, **record}

        clean_name = topic.strip() or "Target Subject"
        return {
            "found": False,
            "topic": clean_name,
            "name": clean_name,
            "license": "Open-source / configurable",
            "architecture": (
                f"{clean_name} isolates modular responsibilities with explicit "
                "input/output contracts and inspectable state."
            ),
            "indexing": (
                f"{clean_name} supports structured evaluation metrics and deterministic "
                "verification checkpoints."
            ),
            "trade-offs": (
                f"{clean_name} prioritizes transparency and debuggability over "
                "opaque all-in-one abstractions."
            ),
        }

    def score_criteria(self, text: str, criteria: list[str]) -> dict[str, Any]:
        """Deterministically verify that every acceptance criterion appears in text."""
        lowered = text.lower()
        words = re.findall(r"[a-z0-9]+", lowered)
        matched: list[str] = []
        missing: list[str] = []

        for criterion in criteria:
            tokens = [t for t in re.findall(r"[a-z0-9]+", criterion.lower()) if len(t) > 2]
            if not tokens:
                matched.append(criterion)
                continue
            if all(tok in lowered for tok in tokens):
                matched.append(criterion)
            else:
                missing.append(criterion)

        total = max(len(criteria), 1)
        score = round(len(matched) / total, 2)
        has_substance = len(words) >= 12
        passed = (len(missing) == 0) and has_substance
        return {
            "passed": passed,
            "score": score,
            "matched": matched,
            "missing": missing,
            "word_count": len(words),
            "has_substance": has_substance,
        }


class AuditLedger:
    """Append-only run trace persisted atomically to state/ledger.json."""

    def __init__(
        self,
        path: Path,
        *,
        goal: str,
        mode: str,
        models: dict[str, str],
        run_id: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        self.goal = goal
        self.mode = mode
        self.models = dict(models)
        self.started_at = utc_now_iso()
        self.finished_at: str | None = None
        self.subtasks: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.attempts_by_subtask: dict[str, int] = {}
        self.summary: dict[str, Any] = {}

    def record(
        self,
        event: str,
        *,
        subtask_id: str | None = None,
        attempt: int | None = None,
        **detail: Any,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "event": event,
        }
        if subtask_id is not None:
            entry["subtask_id"] = subtask_id
        if attempt is not None:
            entry["attempt"] = attempt
        if detail:
            entry["detail"] = detail
        self.events.append(entry)
        return entry

    def set_subtasks(self, subtasks: list[dict[str, Any]]) -> None:
        self.subtasks = subtasks

    def finalize(
        self,
        *,
        passed: int,
        total: int,
        attempts_by_subtask: dict[str, int],
        cache_hits: int,
        retries: int,
    ) -> dict[str, Any]:
        self.finished_at = utc_now_iso()
        self.attempts_by_subtask = dict(attempts_by_subtask)
        status_label = "PASS" if passed == total and total > 0 else "FAIL"
        self.summary = {
            "passed": passed,
            "total": total,
            "verdict": f"{status_label} ({passed}/{total})",
            "cache_hits": cache_hits,
            "retries": retries,
        }
        self.record("run_completed", **self.summary)
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "goal": self.goal,
            "mode": self.mode,
            "models": self.models,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "subtasks": self.subtasks,
            "attempts_by_subtask": self.attempts_by_subtask,
            "summary": self.summary,
            "events": self.events,
        }

    def save(self) -> Path:
        """Atomically write the ledger JSON file, creating parent directories if needed."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self.path)
        return self.path
