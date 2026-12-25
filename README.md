# Multi-Agent Orchestration Starter (5 Files, No Heavy Framework)

A minimal, runnable Python starter repo demonstrating the **Planner → Parallel Workers → Reviewer** multi-agent orchestration pattern with bounded retries, subtask caching, and an auditable JSON ledger (`state/ledger.json`) — built with **zero heavy frameworks**.

Designed as the companion repository for `@AI高玩`'s walkthrough on **Multi-Agent Orchestration Project in Python**.

---

## Architecture

```text
User Goal
   │
   ▼
PlannerAgent (agents.py)       ──► Strict JSON subtasks (no tool access)
   │
   ▼  asyncio.gather (isolated context per worker)
WorkerAgent × N (agents.py)    ──► Grounded tool lookup (tools.py)
   │
   ▼
ReviewerAgent (agents.py)      ──► Deterministic + LLM acceptance gate
   │
   ├─ PASS ──► Cache subtask result
   └─ FAIL ──► Retry ONLY failing subtasks (bounded by max_retries=2)
   │
   ▼
state/ledger.json (tools.py)   ──► Timestamped, auditable JSON run trace
```

## 5-File Project Layout

```text
multi-agent-orchestration-starter/
├── config.py             # Typed config, Claude 5 defaults (claude-sonnet-5-6), CLI entrypoint
├── tools.py              # Deterministic local tools + atomic AuditLedger (state/ledger.json)
├── agents.py             # PlannerAgent, WorkerAgent, ReviewerAgent + Claude 5 & offline mock clients
├── orchestrator.py       # Async asyncio.gather pipeline, bounded retry loop, subtask caching & CLI
├── test_orchestrator.py  # Offline pytest suite (zero network / API keys required)
├── README.md
└── LICENSE
```

---

## Quickstart (Offline / Mock Mode — Zero API Keys)

Requires Python 3.10+. No third-party packages are needed to run the orchestrator.

```bash
# 1. Standard end-to-end run (defaults to offline mock mode when ANTHROPIC_API_KEY is unset)
python3 orchestrator.py "Compare 3 open-source vector DBs"

# 2. Demo the Reviewer retry gate (injects an attempt-1 failure on Worker #2 so only Worker #2 retries while #1 & #3 stay cached)
python3 orchestrator.py "Compare 3 open-source vector DBs" --demo-retry

# 3. Inspect the generated audit ledger
cat state/ledger.json
```

You can also invoke via `config.py` as an entrypoint:

```bash
python3 config.py "Compare 3 open-source vector DBs" --demo-retry
```

---

## Running with Live Claude 5 Models

Default model IDs use the **Claude 5 family** (`claude-sonnet-5-6`; also supports `claude-opus-5-5` and `claude-haiku-5-5`).

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python3 orchestrator.py "Compare 3 open-source vector DBs" --live --model claude-sonnet-5-6
```

Per-role overrides are supported via flags (`--planner-model`, `--worker-model`, `--reviewer-model`) or environment variables (`PLANNER_MODEL`, `WORKER_MODEL`, `REVIEWER_MODEL`).

---

## Running Tests

Tests run 100% offline in mock mode with zero network calls or API keys:

```bash
pytest -q
```

---

## License

[MIT](LICENSE)
