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

The browser uses the platform API. Internal service credentials stay in the backend environment. Local development supports one environment-configured email/password account and issues a short-lived signed bearer session for the demo tenant. This is not production identity or multi-user account management.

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

Edit `.env`: set a long random `PLATFORM_SESSION_SIGNING_KEY`. `PLATFORM_LOCAL_EMAIL` and `PLATFORM_LOCAL_PASSWORD` remain optional for migration from the original demo login. Set `WORKFLOW_MANAGEMENT_SERVICE_TOKEN` to the same value as the workflow service's token. Then run:

```bash
python -m uvicorn agent_platform.main:app --reload --port 8001
```

Open the console and choose **Sign up** to create a local account and private tenant. The API endpoint is `POST /api/v1/auth/signup`; existing users sign in at `POST /api/v1/auth/login`. Both return an `access_token` for bearer API calls. Account records and scrypt password hashes are stored in `.local/studio.db`; the plain password is never stored. Sessions expire after `PLATFORM_SESSION_TTL_SECONDS` (12 hours by default).

```json
{"email":"developer@example.local","password":"choose-a-password-of-at-least-10-characters"}
```

The old `PLATFORM_DEMO_API_KEY` remains accepted temporarily for local compatibility. Remove it after the console switches to email/password sign-in.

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

1. Add email verification, password recovery and managed user identity beyond local account authentication.
2. Add durable production storage and production secret management.
3. Expand workflow actions and execution policies beyond the current local graph runtime.
4. Add document ingestion progress and richer knowledge source management.

## Local studio integrations

The studio can generate a workflow plan through an OpenAI-compatible chat endpoint and index/search UTF-8 text or Markdown with an OpenAI-compatible embeddings endpoint and Qdrant. Configure these optional values in `.env`:

```dotenv
STUDIO_LLM_BASE_URL=https://openrouter.ai/api/v1
STUDIO_LLM_API_KEY=
STUDIO_LLM_MODEL=openrouter/free
EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_API_KEY=
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b:free
QDRANT_URL=http://127.0.0.1:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=platform_knowledge
MEMORY_BASE_URL=http://127.0.0.1:8002
MEMORY_API_KEY=
MEMORY_WORKER_METRICS_URL=http://127.0.0.1:8003/metrics
```

Chat planning and knowledge indexing return a clear configuration error until their providers are set up. Uploaded document text and chunk text are stored as Qdrant payloads; the local SQLite catalog keeps source details for the document tab. Run output and schedules use Temporal.

For hosted Qdrant, create a cluster, then create a **Database API key** from that cluster's API Keys page. Put the cluster's HTTPS endpoint in `QDRANT_URL` and its database key in `QDRANT_API_KEY` in this service's private `.env`; the Cloud Management key is a different credential and will not work here. The free OpenRouter embedding endpoint is rate-limited and its provider terms allow input collection, so use synthetic or non-confidential documents with it. Configure another embedding provider before indexing sensitive content. Embedding model changes require re-indexing documents because vectors from different models cannot be compared safely.

The executable graph runtime currently supports a manual trigger, `transform` values, nested `condition` groups with `AND`/`OR`, and an end node. Python/Node code, HTTP, and LLM blocks can be saved and configured in the editor; the worker rejects them until their isolated or provider backed activity adapters exist. The code editor never runs customer code inside the API or Temporal worker.

## Agent profiles, Gateway tools and handoffs

Agent profiles are drafts until activated. Each profile can choose `workspace_default`, `openrouter`, or `google`. The `workspace_default` option uses `STUDIO_LLM_BASE_URL`, `STUDIO_LLM_API_KEY`, and `STUDIO_LLM_MODEL`. OpenRouter uses the server-side `OPENROUTER_API_KEY` and optional `OPENROUTER_DEFAULT_MODEL`; Google Gemini uses `GOOGLE_API_KEY`, `GOOGLE_LLM_BASE_URL`, and `GOOGLE_LLM_MODEL`. A profile's optional model name overrides that provider's default. Credentials stay on the backend. `GET /api/v1/gateway/tools` lists `delegate_to_agent`, `search_memory`, and `search_knowledge`, with readiness status. Only IDs explicitly saved in an agent's `config.tools` array are exposed to its model. Memory search uses the run's user, agent and session IDs; knowledge search filters Qdrant results to the authenticated tenant. Tool inputs and outputs appear in the run trace. Agent delegation is limited to four levels and eight handoffs per run, and cycles are rejected. Completed runs and tool steps are stored in the local studio database.

The Gateway page also creates tenant-scoped custom HTTP tools. A tool stores its endpoint, method, description, and JSON Schema input contract. For authenticated APIs, configure an environment variable reference such as `SHIPMENTS_API_KEY` in the tool and set the actual value only in the platform backend `.env`; no secret is accepted from or returned to the browser. Custom endpoints must use HTTPS, except localhost during local development. Redirects are disabled and non-public DNS targets are rejected. Select the tool on an agent profile to make it available to that agent.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/v1/agents/{agent_id}/activate` | Make a profile runnable and available for delegation |
| `POST` | `/api/v1/agents/{agent_id}/archive` | Stop new runs and handoffs |
| `POST` | `/api/v1/agents/{agent_id}/runs` | Run an active agent with `{"message":"..."}` |
| `GET` | `/api/v1/agents/{agent_id}/runs` | List saved runs and their delegation trace |
| `GET` | `/api/v1/agents/{agent_id}/runs/{run_id}` | Read one saved run |

Run an agent only after configuring the server-side model key and activating its profile. This local runtime currently supports text responses and agent-to-agent handoffs; external tools, streaming and durable Temporal agent sessions remain separate implementation slices.

### Agentic Memory console integration

The console's Memory page calls the Agentic Memory service through this API. Keep its tenant API key in this backend's `.env`; do not put it in the browser. From the `agentic-memory` repository, provision one for the local `demo` tenant and copy the one-time value into `MEMORY_API_KEY`:

```bash
python -m agentic_memory.admin create-api-key --tenant-id demo --name "Agent Platform local integration"
```

When multiple local accounts are enabled, set the same long random `MEMORY_GATEWAY_KEY` in this service and Agentic Memory. The platform forwards the tenant claim from each signed session in `X-Tenant-ID`; the private gateway credential authenticates that routing. If it is unset, the memory API key's original single-tenant scope remains in effect.

Run the Agentic Memory API on port `8002` and its extraction worker in a separate terminal. The worker's scrape endpoint uses port `8003` by default so it does not collide with the platform API on `8001`.
