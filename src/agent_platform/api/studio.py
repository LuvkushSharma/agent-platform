"""Studio resources, model-assisted planning, and tenant-scoped knowledge retrieval."""
import json
import uuid
import asyncio
import re
from typing import Literal
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from agent_platform.api.auth import require_demo_tenant
from agent_platform.api.workflows import _forward, WorkflowCreate
from agent_platform.config import settings
from agent_platform.api import vector_store
from agent_platform.persistence import platform_repository

router = APIRouter(prefix='/api/v1', tags=['studio'])
CATALOG = [
    {'id': 'manual_trigger', 'name': 'Manual trigger', 'available': True},
    {'id': 'transform', 'name': 'Set fields', 'available': True},
    {'id': 'condition', 'name': 'AND / OR condition', 'available': True},
    {'id': 'agent', 'name': 'Run an agent', 'available': True, 'reason': 'Calls an active agent profile through the platform API'},
    {'id': 'knowledge_search', 'name': 'Search knowledge base', 'available': True, 'reason': 'Retrieves relevant passages from this workspace’s indexed documents'},
    {'id': 'end', 'name': 'Finish', 'available': True},
    {'id': 'custom_code', 'name': 'Python / Node code', 'available': True, 'reason': 'Runs in the trusted local workflow worker with a time and output limit'},
    {'id': 'llm', 'name': 'AI model', 'available': True, 'reason': 'Uses the workspace model credentials configured on the platform server'},
    {'id': 'http', 'name': 'HTTP request', 'available': True, 'reason': 'Calls a configured HTTPS endpoint from the workflow worker'},
]

class Resource(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    config: dict = Field(default_factory=dict)


class SkillImport(BaseModel):
    markdown: str = Field(min_length=1, max_length=100_000)


def parse_skill(markdown: str) -> tuple[str, str, str]:
    """Read the small, safe subset of Agent Skills metadata Northstar uses."""
    if "\x00" in markdown:
        raise HTTPException(422, 'Skill file contains a null character')
    match = re.match(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", markdown, re.S)
    if not match:
        raise HTTPException(422, 'SKILL.md must start with YAML frontmatter containing name and description')
    metadata, instructions = match.groups()
    values: dict[str, str] = {}
    for line in metadata.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        key, separator, value = line.partition(':')
        if separator and key.strip() in {'name', 'description'}:
            values[key.strip()] = value.strip().strip("\"'")
    name, description = values.get('name', ''), values.get('description', '')
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name) or len(name) > 64:
        raise HTTPException(422, 'Skill name must use lowercase letters, numbers, and hyphens (up to 64 characters)')
    if not description or len(description) > 1024:
        raise HTTPException(422, 'Skill description is required and must be at most 1024 characters')
    instructions = instructions.strip()
    if not instructions:
        raise HTTPException(422, 'Skill instructions cannot be empty')
    return name, description, instructions


@router.get('/skills')
def list_skills(tenant: str = Depends(require_demo_tenant)):
    return platform_repository().list_resources(tenant, 'skills')


@router.post('/skills', status_code=201)
def import_skill(body: SkillImport, tenant: str = Depends(require_demo_tenant)):
    name, description, instructions = parse_skill(body.markdown)
    existing = platform_repository().list_resources(tenant, 'skills')
    if any(item.get('config', {}).get('skill_name') == name for item in existing):
        raise HTTPException(409, 'A Skill with this name already exists in this workspace')
    return persist('skills', tenant, {'name': name, 'config': {'skill_name': name, 'description': description, 'instructions': instructions}})


@router.delete('/skills/{skill_id}', status_code=204)
def delete_skill(skill_id: str, tenant: str = Depends(require_demo_tenant)):
    if not platform_repository().delete_resource(tenant, 'skills', skill_id):
        raise HTTPException(404, 'Skill not found')

@router.get('/resources/{kind}')
def resources(kind: Literal['agents', 'tickets', 'documents', 'integrations'], tenant: str = Depends(require_demo_tenant)):
    return platform_repository().list_resources(tenant, kind)

def persist(kind, tenant, body):
    item = {'id': str(uuid.uuid4()), **body}
    platform_repository().create_resource(tenant, kind, item)
    return item

@router.post('/resources/{kind}', status_code=201)
def create_resource(kind: Literal['agents', 'tickets', 'integrations'], body: Resource, tenant: str = Depends(require_demo_tenant)):
    # Configuration stores references only. Provider credentials belong in server settings.
    if any(word in key.lower() for key in body.config for word in ('secret', 'password', 'api_key', 'token')):
        raise HTTPException(422, 'Store credential references, never secret values')
    return persist(kind, tenant, body.model_dump())


@router.put('/resources/agents/{resource_id}')
def update_agent(resource_id: str, body: Resource, tenant: str = Depends(require_demo_tenant)):
    if any(word in key.lower() for key in body.config for word in ('secret', 'password', 'api_key', 'token')):
        raise HTTPException(422, 'Store credential references, never secret values')
    item = {'id': resource_id, **body.model_dump()}
    if not platform_repository().update_resource(tenant, 'agents', resource_id, item):
        raise HTTPException(404, 'Agent profile not found')
    return item


@router.delete('/resources/agents/{resource_id}', status_code=204)
def delete_agent(resource_id: str, tenant: str = Depends(require_demo_tenant)):
    if not platform_repository().delete_resource(tenant, 'agents', resource_id):
        raise HTTPException(404, 'Agent profile not found')
    return Response(status_code=204)

@router.get('/actions')
def actions(tenant: str = Depends(require_demo_tenant)):
    return CATALOG

class PlanRequest(BaseModel):
    prompt: str = Field(min_length=10, max_length=10000)

@router.post('/planner')
async def plan(body: PlanRequest, tenant: str = Depends(require_demo_tenant)):
    if not settings.studio_llm_api_key.get_secret_value():
        raise HTTPException(503, 'Configure STUDIO_LLM_API_KEY and STUDIO_LLM_MODEL in the platform environment to use chat generation')
    schema = WorkflowCreate.model_json_schema()
    async with httpx.AsyncClient(timeout=60) as client:
        try:
            response = await client.post(settings.studio_llm_base_url.rstrip('/')+'/chat/completions', headers={'Authorization': 'Bearer '+settings.studio_llm_api_key.get_secret_value()}, json={'model': settings.studio_llm_model, 'response_format': {'type':'json_object'}, 'messages': [{'role':'system','content': 'Design a workflow from this catalog: '+json.dumps(CATALOG)+'. Return JSON with workflow (matching '+json.dumps(schema)+'), missing_actions (array of strings), questions (array of concise clarification questions), explanation (brief decision summary, not hidden chain of thought). Ask questions when trigger, required inputs, recipient, or branch behavior is unclear. Use only available action IDs. If a needed action is unavailable, list it in missing_actions and explain the incomplete plan. Never invent executable actions. Conditions have config {operator: AND|OR, rules:[{field,operator:equals,value}]} and true/false source_handle edges.'}, {'role':'user','content':body.prompt}]})
            response.raise_for_status()
            result = json.loads(response.json()['choices'][0]['message']['content'])
            parsed = WorkflowCreate.model_validate(result['workflow'])
            available = {a['id'] for a in CATALOG if a['available']}
            if any(n.get('type') not in available for n in parsed.definition.nodes): raise ValueError('Unknown action')
            return {'workflow': parsed.model_dump(), 'missing_actions': [str(x)[:200] for x in result.get('missing_actions', [])][:20], 'questions': [str(x)[:500] for x in result.get('questions', [])][:10], 'explanation': str(result.get('explanation', ''))[:5000]}
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise HTTPException(502, 'The planner could not return a valid workflow. Check provider configuration and retry.') from exc

class Document(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200000)

class Search(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)

async def vectors(texts):
    if not settings.embedding_api_key.get_secret_value() or not settings.embedding_model:
        raise HTTPException(503, 'Configure EMBEDDING_API_KEY and EMBEDDING_MODEL to index and search knowledge')
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(settings.embedding_base_url.rstrip('/')+'/embeddings', headers={'Authorization':'Bearer '+settings.embedding_api_key.get_secret_value()}, json={'model':settings.embedding_model, 'input':texts})
        response.raise_for_status()
        return [row['embedding'] for row in sorted(response.json()['data'], key=lambda row: row['index'])]

def _configured_vector_store(tenant: str) -> dict[str, str]:
    config = vector_store.get_config(tenant)
    if not config:
        raise HTTPException(503, 'Choose and connect a Knowledge database in Settings before using Knowledge')
    return config


@router.get('/vector-store')
async def vector_store_status(tenant: str = Depends(require_demo_tenant)):
    public = vector_store.public_config(tenant)
    if not public['configured']:
        return {**public, 'connected': False}
    try:
        config = _configured_vector_store(tenant)
        await vector_store.check_connection(config)
        return {**public, 'connected': True}
    except HTTPException:
        return {**public, 'connected': False}


@router.put('/vector-store')
async def configure_vector_store(body: vector_store.VectorStoreInput, tenant: str = Depends(require_demo_tenant)):
    api_key = body.api_key or (settings.pinecone_api_key.get_secret_value() if body.provider == 'pinecone' else '')
    if body.provider == 'pinecone' and not api_key:
        raise HTTPException(422, 'Enter the vector store API key')
    if len(api_key) > 4096:
        raise HTTPException(422, 'The vector store API key is too long')
    candidate = {'provider': body.provider, 'endpoint': body.endpoint, 'index': body.index, 'api_key': api_key}
    await vector_store.check_connection(candidate)
    vector_store.save_config(tenant, body, api_key)
    return {**vector_store.public_config(tenant), 'connected': True}

@router.post('/knowledge/documents', status_code=201)
async def upload(body: Document, tenant: str = Depends(require_demo_tenant)):
    if not body.name.strip():
        raise HTTPException(422, 'Document name cannot be blank')
    normalized_text = body.text.strip()
    if not normalized_text:
        raise HTTPException(422, 'Document text cannot be blank')
    chunks = [normalized_text[start:start+1200] for start in range(0, len(normalized_text), 1000)]
    document_id = str(uuid.uuid4())
    config = _configured_vector_store(tenant)
    model = vector_store.embedding_model_for(config, settings.embedding_model)
    try:
        embedded = None if vector_store.uses_integrated_embeddings(config) else await vectors(chunks)
        await vector_store.upsert(config, tenant=tenant, model=model or '', chunks=chunks, vectors=embedded, document_id=document_id, source=body.name.strip())
    except (httpx.HTTPError, ValueError, KeyError) as exc: raise HTTPException(502, 'Knowledge indexing failed. Check the connected Knowledge database and embedding provider configuration.') from exc
    return persist('documents', tenant, {'name':body.name.strip(),'config':{'document_id':document_id,'chunks':len(chunks),'text':normalized_text,'embedding_model':model}})


@router.delete('/knowledge/documents/{resource_id}', status_code=204)
async def delete_document(resource_id: str, tenant: str = Depends(require_demo_tenant)):
    """Remove one tenant-owned document and its indexed chunks."""
    document = platform_repository().get_resource(tenant, 'documents', resource_id)
    if document is None:
        raise HTTPException(404, 'Knowledge document not found')
    document_id = document.get('config', {}).get('document_id')
    try:
        if document_id:
            await vector_store.delete_document(_configured_vector_store(tenant), tenant=tenant, document_id=document_id)
    except httpx.HTTPError as exc:
        raise HTTPException(502, 'Could not remove the indexed document. Check the connected Knowledge database and retry.') from exc
    platform_repository().delete_resource(tenant, 'documents', resource_id)
    return Response(status_code=204)

@router.post('/knowledge/search')
async def search(body: Search, tenant: str = Depends(require_demo_tenant)):
    try:
        return await _knowledge_query(tenant, body.query, body.top_k)
    except (httpx.HTTPError, ValueError, KeyError) as exc: raise HTTPException(502, 'Knowledge search failed. Check the Knowledge database and embedding provider.') from exc


async def _knowledge_query(tenant: str, query_text: str, limit: int = 5):
    config = _configured_vector_store(tenant)
    model = vector_store.embedding_model_for(config, settings.embedding_model) or ''
    query_vector = None if vector_store.uses_integrated_embeddings(config) else (await vectors([query_text]))[0]
    hits = await vector_store.query(config, tenant=tenant, model=model, vector=query_vector, query_text=query_text, limit=limit)
    return sorted(hits, key=lambda hit: float(hit.get('score', 0) or 0), reverse=True)[:limit]


@router.post('/knowledge/reindex')
async def reindex_knowledge(tenant: str = Depends(require_demo_tenant)):
    """Re-embed saved tenant documents into the currently selected Knowledge database."""
    config = _configured_vector_store(tenant)
    documents = platform_repository().list_resources(tenant, 'documents', newest_first=False)
    if not documents:
        return {"reindexed": 0}
    for document in documents:
        text = str(document.get('config', {}).get('text', '')).strip()
        document_id = str(document.get('config', {}).get('document_id', ''))
        if not text or not document_id:
            raise HTTPException(409, "A saved document is missing its source text and cannot be re-indexed")
        chunks = [text[start:start + 1200] for start in range(0, len(text), 1000)]
        try:
            model = vector_store.embedding_model_for(config, settings.embedding_model) or ''
            embedded = None if vector_store.uses_integrated_embeddings(config) else await vectors(chunks)
            await vector_store.upsert(config, tenant=tenant, model=model, chunks=chunks, vectors=embedded, document_id=document_id, source=str(document['name']))
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise HTTPException(502, "Re-indexing stopped. Check the embedding provider and vector index dimension, then retry.") from exc
    return {"reindexed": len(documents)}

async def _service_reachable(url: str, bearer_token: str | None = None) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
            response = await client.get(url, headers=headers)
            return response.is_success
    except httpx.HTTPError:
        return False


@router.get('/connections')
async def connections(tenant: str = Depends(require_demo_tenant)):
    workflow, memory, worker = await asyncio.gather(
        _service_reachable(settings.workflow_management_base_url.rstrip('/') + '/health'),
        _service_reachable(settings.memory_base_url.rstrip('/') + '/ready'),
        _service_reachable(settings.memory_worker_metrics_url, settings.memory_worker_metrics_token.get_secret_value()),
    )
    vector_config = vector_store.public_config(tenant)
    saved_vector_config = _configured_vector_store(tenant) if vector_config['configured'] else None
    try:
        vector_connection = await vector_store.check_connection(_configured_vector_store(tenant)) if vector_config['configured'] else None
        vector_reachable = vector_connection is None and bool(vector_config['configured'])
    except HTTPException:
        vector_reachable = False
    return {
        'planner_configured': bool(settings.studio_llm_api_key.get_secret_value()),
        'planner_model': settings.studio_llm_model if settings.studio_llm_api_key.get_secret_value() else None,
        'embeddings_configured': bool((saved_vector_config and vector_store.uses_integrated_embeddings(saved_vector_config) and vector_reachable) or (settings.embedding_api_key.get_secret_value() and settings.embedding_model)),
        'embedding_model': vector_store.embedding_model_for(saved_vector_config, settings.embedding_model) if saved_vector_config else (settings.embedding_model or None),
        'vector_store': {**vector_config, 'connected': vector_reachable},
        'workflow_reachable': workflow,
        'memory_url': settings.memory_base_url,
        'memory_reachable': memory,
        'memory_worker_reachable': worker,
        'memory_key_configured': bool(settings.memory_api_key.get_secret_value()),
        'tenant_id': tenant,
    }


async def _memory_call(method: str, path: str, *, tenant: str, params: dict | None = None, body: dict | None = None):
    key = settings.memory_api_key.get_secret_value()
    if not key:
        raise HTTPException(503, 'Memory service key is not configured in the platform environment')
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.request(
                method,
                settings.memory_base_url.rstrip('/') + path,
                headers={
                    'Authorization': f'Bearer {key}',
                    **({'X-Memory-Gateway-Key': settings.memory_gateway_key.get_secret_value(), 'X-Tenant-ID': tenant}
                       if settings.memory_gateway_key.get_secret_value() else {}),
                },
                params=params,
                json=body,
            )
        if response.status_code == 204:
            return Response(status_code=204)
        if not response.is_success:
            raise HTTPException(response.status_code, 'Memory service request failed; check its status in Settings')
        return response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(503, 'Memory service is not reachable; check its status in Settings') from exc


@router.post('/memory/episodes', status_code=202)
async def memory_episode(body: dict, tenant: str = Depends(require_demo_tenant)):
    return await _memory_call('POST', '/v1/episodes', tenant=tenant, body=body)


@router.get('/memory/episodes/{episode_id}')
async def memory_episode_detail(episode_id: str, tenant: str = Depends(require_demo_tenant)):
    return await _memory_call('GET', f'/v1/episodes/{episode_id}', tenant=tenant)


@router.get('/memory/operations')
async def memory_operations(limit: int = 20, tenant: str = Depends(require_demo_tenant)):
    return await _memory_call('GET', '/v1/operations', tenant=tenant, params={'limit': min(max(limit, 1), 100)})


@router.get('/memory/operations/{operation_id}')
async def memory_operation(operation_id: str, tenant: str = Depends(require_demo_tenant)):
    return await _memory_call('GET', f'/v1/operations/{operation_id}', tenant=tenant)


@router.post('/memory/search')
async def memory_search(body: dict, tenant: str = Depends(require_demo_tenant)):
    return await _memory_call('POST', '/v1/memories/search', tenant=tenant, body=body)


@router.post('/memory/memories', status_code=201)
async def memory_create(body: dict, tenant: str = Depends(require_demo_tenant)):
    return await _memory_call('POST', '/v1/memories', tenant=tenant, body=body)


@router.delete('/memory/memories/{memory_id}', status_code=204)
async def memory_delete(memory_id: str, user_id: str | None = None, agent_id: str | None = None, session_id: str | None = None, tenant: str = Depends(require_demo_tenant)):
    return await _memory_call(
        'DELETE', f'/v1/memories/{memory_id}', tenant=tenant,
        params={key: value for key, value in {'user_id': user_id, 'agent_id': agent_id, 'session_id': session_id}.items() if value},
    )

@router.api_route('/workflows/{workflow_id}/runs', methods=['GET', 'POST'])
async def run_proxy(workflow_id: str, request: Request, tenant: str = Depends(require_demo_tenant)):
    if request.method == 'POST':
        return await _forward(request, 'POST', f'/internal/v1/workflows/{workflow_id}/runs', tenant, json=await request.json())
    return await _forward(request, 'GET', f'/internal/v1/workflows/{workflow_id}/runs', tenant)

@router.get('/workflows/{workflow_id}/runs/{run_id}')
async def run_get(workflow_id: str, run_id: str, request: Request, tenant: str = Depends(require_demo_tenant)):
    return await _forward(request, 'GET', f'/internal/v1/workflows/{workflow_id}/runs/{run_id}', tenant)

@router.api_route('/workflows/{workflow_id}/schedule', methods=['GET','POST'])
async def schedule_proxy(workflow_id: str, request: Request, tenant: str = Depends(require_demo_tenant)):
    kwargs = {'json':await request.json()} if request.method == 'POST' else {}
    return await _forward(request, request.method, f'/internal/v1/workflows/{workflow_id}/schedule', tenant, **kwargs)

@router.post('/workflows/{workflow_id}/schedule/{operation}')
async def schedule_operation(workflow_id: str, operation: Literal['pause','resume'], request: Request, tenant: str = Depends(require_demo_tenant)):
    return await _forward(request, 'POST', f'/internal/v1/workflows/{workflow_id}/schedule/{operation}', tenant)
