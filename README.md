# Northstar Agent Platform API — Multi-Tenant AI Agent Backend

![Northstar Agent Platform API architecture: authenticated console, tenant-scoped orchestration, internal services, models, and tools](docs/assets/architecture-overview.svg)

**Northstar Agent Platform** is the customer-facing FastAPI backend and control plane for AI agents, workflow automation, custom tools, private knowledge search, and agent memory. It authenticates workspace users, resolves tenant identity on the server, enforces agent tool permissions, and safely orchestrates the internal workflow and memory services.

Use this service when you need a single authenticated API boundary for an AI agent platform instead of exposing model providers, Temporal, vector stores, or internal service credentials to a browser. The [Northstar Studio Console](https://github.com/LuvkushSharma/agent-platform-console) is the companion React workspace.

[Console](https://github.com/LuvkushSharma/agent-platform-console) · [Workflow Management Service](https://github.com/LuvkushSharma/workflow-management-service) · [Agentic Memory](https://github.com/LuvkushSharma/agentic-memory)

## What this API provides

- Signed workspace sessions and tenant-scoped customer APIs.
- Agent profile execution with server-configured model providers, approved Gateway tools, and bounded handoffs.
- A public workflow facade for versioned workflows, runs, schedules, and execution results.
- Knowledge document indexing and search through Pinecone or Qdrant adapters.
- Agentic Memory integration for capturing episodes, retrieving memories, and inspecting background operations.
- Scoped workspace API tokens for server-side integrations.
- Backend-only credential encryption and internal service authentication.

## Architecture

```mermaid
flowchart LR
  U[Browser · Northstar Console :5173] -->|Signed session| P[Agent Platform API :8001]
  P -->|Tenant-scoped workflow request| W[Workflow Management API :8000]
  W -->|Start and inspect| T[Temporal :7233]
  TW[Temporal worker] -->|Poll task queue| T
  TW -->|Agent/model activities| P
  P -->|Qdrant: configured embedding model| E[Embedding provider]
  P -->|Pinecone: integrated embedding or Qdrant vectors| Q[Workspace Knowledge database<br/>Pinecone or Qdrant]
  P -->|Private API key + tenant routing| M[Agentic Memory API :8002]
  MW[Memory extraction worker] -->|LLM and embeddings| E
  MW -->|Episode records and memory vectors| M
  P -->|Approved agent HTTP tools| X[External APIs]
```

### Service responsibilities

| Component | Owns | Local address |
| --- | --- | --- |
| [Console](https://github.com/LuvkushSharma/agent-platform-console) | Workflow editor, agents, Gateway, Knowledge, Memory, runs and settings UI | `http://127.0.0.1:5173` |
| Agent Platform (this repository) | Sign in, tenant context, agent runtime, Gateway tool enforcement, Knowledge API, and the public workflow/memory facade | `http://127.0.0.1:8001` |
| [Workflow Management](https://github.com/LuvkushSharma/workflow-management-service) | Versioned workflow definitions, schedules, Temporal run access, graph validation and workflow activities | `http://127.0.0.1:8000` |
| Temporal | Durable workflow state, timers and execution history | `localhost:7233` (UI `localhost:8233`) |
| [Agentic Memory](https://github.com/LuvkushSharma/agentic-memory) | Tenant-scoped episodes, extracted memories, retrieval and background extraction with SQLite for local records or MongoDB Atlas for hosted records and Pinecone for hosted semantic vectors | `http://127.0.0.1:8002` |
| Pinecone or Qdrant | Tenant-filtered vectors and source text for Knowledge documents | Configured per workspace in Settings |

Knowledge and Memory have different jobs. Knowledge indexes documents you provide and returns source passages through a workspace-selected Pinecone or Qdrant adapter. Memory captures episodes and extracts user- or agent-specific facts over time. Agentic Memory stores records in SQLite during local development or MongoDB Atlas in hosted deployments. It stores hosted semantic vectors in Pinecone; local embeddings remain in SQLite.

## What you can do

- Create a local account and sign in to a private tenant workspace.
- Save, edit, activate, restore and run versioned workflows. Inspect step input/output and open the Temporal UI for a run.
- Add workflow actions for transforms, conditions, child workflows, active agent profiles, workspace AI model calls, HTTPS requests, and Python/Node handlers.
- Create agents with server-configured model providers, explicitly select Gateway tools, run agents, and allow bounded agent-to-agent handoffs.
- Add custom HTTP tools in Gateway with JSON Schema inputs and server-side environment-variable references for credentials.
- Upload or paste text, Markdown or CSV into Knowledge, search indexed passages, and remove a document together with its indexed chunks.
- Capture memory episodes, inspect background extraction, search by semantic, lexical or hybrid retrieval, and remove memories.

## Local setup

This is a local development setup. The account database, service databases and local secret files are not production identity or production storage. Keep `.env` files private and do not publish them.

### 1. Start Temporal

Start Temporal in a terminal. Install the Temporal CLI first if needed:

```bash
mkdir -p workflow-management-service/.local
cd workflow-management-service
temporal server start-dev --db-filename .local/temporal.db
```

Temporal's local UI is at [http://localhost:8233](http://localhost:8233).

### 2. Start the workflow API and worker

In `workflow-management-service`, copy `.env.example` to `.env`. Set `WORKFLOW_SERVICE_TOKEN` to a long private local value. In `agent-platform/.env`, set `WORKFLOW_MANAGEMENT_SERVICE_TOKEN` to that same value and set `AGENT_PLATFORM_BASE_URL=http://127.0.0.1:8001` in the workflow service.

With the service virtual environment active, use two terminals:

```bash
cd workflow-management-service
source .venv/bin/activate
python -m alembic upgrade head
python -m uvicorn workflow_management.main:app --reload --port 8000
```

```bash
cd workflow-management-service
source .venv/bin/activate
python -m workflow_management.worker
```

Keep both the workflow API and worker running. The API stores and dispatches workflows; the worker polls Temporal and executes their actions. Restart the worker after changing activity code.

### 3. Configure and start Agentic Memory

Follow [Agentic Memory's setup guide](https://github.com/LuvkushSharma/agentic-memory#quick-start) to configure its database, model credentials, migrations and worker. Start its API on port `8002` and worker in separate terminals. Create an API key for the local integration from that repository:

```bash
python -m agentic_memory.admin create-api-key --tenant-id demo --name "Northstar local integration"
```

Copy the one-time key to `MEMORY_API_KEY` in `agent-platform/.env`. Set the same private random value as `MEMORY_GATEWAY_KEY` in both Agent Platform and Agentic Memory so the platform can route each signed tenant to Memory. Keep these values on the servers, never in the console.

### 4. Configure and start Agent Platform

```bash
cd agent-platform
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp -n .env.example .env
```

Set `PLATFORM_SESSION_SIGNING_KEY` to a random value at least 32 characters long. Set the workflow service token as above. Pinecone document indexes with integrated embedding do not need `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, or `EMBEDDING_MODEL`; create the Pinecone index with a string field named `chunk_text` configured for dense embedding with `llama-text-embed-v2`. Qdrant still needs the OpenAI-compatible embedding endpoint settings. Sign in and choose Pinecone or Qdrant under **Settings → Choose a vector store**. Each workspace saves its provider endpoint, index/collection, and API key; the API key is encrypted using `PLATFORM_CREDENTIAL_ENCRYPTION_KEY` and never returned to the browser. `PINECONE_API_KEY` is an optional server-side fallback when saving a Pinecone connection. To run agents and AI workflow steps, configure a model provider, for example `STUDIO_LLM_BASE_URL`, `STUDIO_LLM_API_KEY` and `STUDIO_LLM_MODEL`. Agent profiles can also use server-configured OpenRouter or Google credentials.

```bash
python -m uvicorn agent_platform.main:app --reload --port 8001
```

Sign up in the console to create a local account and tenant. Local account records and scrypt password hashes live in `agent-platform/.local/studio.db`. These accounts are for local development and do not include email verification, password recovery or production-grade identity management.

### 5. Start the console

```bash
cd agent-platform-console
npm install
cp -n .env.example .env.local
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The console calls only the Agent Platform API.

## Knowledge base

Open **Settings** and choose a vector store before opening **Knowledge**. Pinecone uses the index host URL, index name, and API key; Qdrant uses its URL, collection name, and optional API key. For Pinecone, create a document index whose `chunk_text` string field has dense embedding enabled with `llama-text-embed-v2` (the Starter integrated-embedding option). The setup check validates the connection and schema. Add a UTF-8 text, Markdown or CSV file (up to 200 KB in the browser) or paste text, then choose **Index document**. Northstar divides the text into overlapping sections; Pinecone embeds its `chunk_text` field, while Qdrant uses the configured embedding provider. Source text and document identifiers are stored in a tenant-specific Pinecone namespace or Qdrant collection. Search returns ranked passages with source name, chunk number and similarity score. Use the document library to remove a source and its matching chunks. Switching stores does not copy existing data; re-index documents after changing providers.

The `/api/v1/knowledge/search` endpoint scopes results to the authenticated tenant. Agent profiles can select `search_knowledge` in Gateway; the agent tool uses the same tenant isolation. Vector store adapters implement one shared contract for connection checks, upserts, queries, and document deletion; provider-specific HTTP details stay in the Qdrant and Pinecone adapters. Adding another provider means implementing that contract and registering its adapter, without changing Knowledge routes. Changing embedding models or stores requires re-indexing documents. Review your embedding and vector store providers' retention and data-use terms before indexing sensitive material.

## Workflow actions and execution notes

A workflow version must be activated before it can run. The Temporal worker supports manual trigger, field transforms, conditions, child workflows, agent calls, workspace-default model calls, HTTPS requests and local Python/Node handlers. Child workflows run as Temporal child executions and pin the selected active child version. Workflow output is saved in the run detail and can be opened from Runs.

HTTP workflow actions use the current graph data as a JSON request body (query parameters for GET). Optional auth is read from an environment variable on the worker. Requests require HTTPS except localhost in local mode, disable redirects, and reject hosts resolving to private addresses.

Python/Node workflow code runs in a time-limited child process on the worker. That process is **not a hardened sandbox**. Only use code written by trusted developers and do not allow untrusted people to create or activate code steps. Do not put secrets in workflow JSON or source code.

## Authentication and secrets

Email/password signup creates the account immediately and signs the user in; it does not send email or verify ownership of the address. Email verification, resend, and email password recovery are not available. Google sign-in remains available when `GOOGLE_OAUTH_CLIENT_ID` is configured. Signup and login are rate limited per client process. Every workspace API route requires a signed short-lived bearer session; internal agent and workflow callbacks require the separate workflow service token plus a validated tenant header. Tenant identity comes from the signed session, not a browser-provided tenant ID.

Paste a custom tool API key or bearer credential directly into Gateway. The platform encrypts it before storing the tool and only decrypts it in backend memory when the agent calls that tool; list and create responses never return it. Set one private `PLATFORM_CREDENTIAL_ENCRYPTION_KEY` on the platform server using `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. This is the app’s encryption key, not each user’s API token. Keep a protected backup of it; changing or losing it makes saved credentials unreadable. Existing environment-variable references remain supported for deployments that already use them, but new user-configured credentials do not require an operator to edit `.env`. Use HTTPS for external tool endpoints.

Email/password accounts and signed sessions are supported with MongoDB persistence in hosted mode. Since email delivery is disabled, there is no email ownership verification or in-app password recovery; a user who forgets their password currently cannot recover it through the app. Before opening registration broadly, add email verification and account recovery through a verified sender, shared rate limiting, managed secret storage, a secure cookie/session strategy or equivalent, backups, and a deployment security review. No system can be guaranteed “hack proof.” Never commit `.env`, paste a provider key into the browser, or save a raw secret in a workflow or tool definition.

## Public integration API

Create a workspace API token under **Settings → API access**. Choose a 30, 60, or 90 day lifetime and only the scopes the integrating application needs. The full `nsp_...` value is shown once; Northstar stores only a SHA-256 hash. Send it as `Authorization: Bearer <token>` over HTTPS. Revoking a token in Settings or reaching its expiry makes subsequent requests fail authentication immediately. Browser session tokens cannot be used to manage API tokens through this API; token management requires a signed Northstar session.

| Scope | Routes available to the token |
| --- | --- |
| `workflows:read` | List/read workflows and read workflow runs |
| `workflows:run` | Start a workflow run |
| `agents:read` | List agent profiles and read agent runs |
| `agents:run` | Start an agent run |
| `knowledge:search` | Search the workspace knowledge base |
| `memory:read` | Search memory and read episodes/operations |
| `memory:write` | Capture episodes and create/delete memories |

Use the API reference at `/docs` on the Agent Platform service for request and response schemas. The API token manager is tenant-scoped and secrets are never returned again after creation. Keep tokens in your server-side secret manager, never in browser code or a public repository.

## Checks

From the relevant repository:

```bash
# Agent Platform
PYTHONPATH=src ../workflow-management-service/.venv/bin/python -m pytest -q

# Workflow Management Service
.venv/bin/python -m pytest -q

# Console
npm run build
```

See each repository README for its API details and service-specific development instructions.
