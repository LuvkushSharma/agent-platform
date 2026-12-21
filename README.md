# Agent Platform

The customer-facing control plane for building and operating agents and workflows. It owns public authentication and tenant context, then calls internal services such as `workflow-management-service`.

> **Current scope:** a local-only workflow API facade. Agent harnesses, durable runs, schedules, integrations, and production identity are planned slices, not implemented features yet.

## Local topology

```mermaid
flowchart LR
  U[Console in browser] -->|Platform API key| P[Agent Platform API :8001]
  P -->|Internal service token + tenant| W[Workflow Management API :8000]
  W --> D[(Workflow definitions database)]
  W -. execution and timers .-> T[Temporal]
  Worker[Temporal worker] -. polls task queue .-> T
```

The browser uses the platform API. The internal workflow token stays in the backend environment. For now the platform accepts one local demo key mapped to one demo tenant; this is only suitable for local development.

## Start locally

### 1. Start the workflow service

In `workflow-management-service`, configure `.env` with a `WORKFLOW_SERVICE_TOKEN`, then:

```bash
source .venv/bin/activate
python -m alembic upgrade head
python -m uvicorn workflow_management.main:app --reload --port 8000
```

### 2. Start this API

```bash
cd ../agent-platform
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
```

Edit `.env`: set `PLATFORM_DEMO_API_KEY` to any local-only string and set `WORKFLOW_MANAGEMENT_SERVICE_TOKEN` to the **same** value as the workflow service's token. Then run:

```bash
python -m uvicorn agent_platform.main:app --reload --port 8001
```

Open `http://127.0.0.1:8001/docs`. The platform API requires `Authorization: Bearer <PLATFORM_DEMO_API_KEY>`.

## First workflow calls

List workflows:

```bash
curl -H 'Authorization: Bearer local-demo-key' http://127.0.0.1:8001/api/v1/workflows
```

Create a draft with two connected nodes:

```bash
curl -X POST http://127.0.0.1:8001/api/v1/workflows \
  -H 'Authorization: Bearer local-demo-key' \
  -H 'Content-Type: application/json' \
  -d '{"name":"My first workflow","description":"A saved draft","definition":{"schema_version":1,"nodes":[{"id":"start","type":"manual_trigger","config":{}},{"id":"finish","type":"end","config":{}}],"edges":[{"id":"edge-start-finish","source":"start","target":"finish"}]},"editor_state":{}}'
```

Use a key matching your local `.env`. The example key above is illustrative.

## Checks

```bash
python -m pytest
```

## Next implementation slices

1. Replace the local demo key with real user and tenant authentication.
2. Add a console that creates and edits workflow drafts through this API.
3. Add safe workflow activation and execution APIs, then schedules backed by Temporal.
4. Add agent definitions, tool gateway, memory and knowledge integrations, and run traces.
