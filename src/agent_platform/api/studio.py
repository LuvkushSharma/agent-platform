"""Studio resources, model-assisted planning and Qdrant knowledge retrieval."""
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Literal
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from agent_platform.api.auth import require_demo_tenant
from agent_platform.api.workflows import _forward, WorkflowCreate
from agent_platform.config import settings

router = APIRouter(prefix='/api/v1', tags=['studio'])
CATALOG = [
    {'id': 'manual_trigger', 'name': 'Manual trigger', 'available': True},
    {'id': 'transform', 'name': 'Set fields', 'available': True},
    {'id': 'condition', 'name': 'AND / OR condition', 'available': True},
    {'id': 'end', 'name': 'Finish', 'available': True},
    {'id': 'custom_code', 'name': 'Python / Node code', 'available': False, 'reason': 'Isolated runtime adapter required'},
    {'id': 'llm', 'name': 'AI model', 'available': False, 'reason': 'Workflow model activity required'},
    {'id': 'http', 'name': 'HTTP request', 'available': False, 'reason': 'Gateway adapter required'},
]

def database():
    Path('.local').mkdir(exist_ok=True)
    db = sqlite3.connect('.local/studio.db')
    db.execute('CREATE TABLE IF NOT EXISTS resources (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL)')
    return db

class Resource(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    config: dict = Field(default_factory=dict)

@router.get('/resources/{kind}')
def resources(kind: Literal['agents', 'tickets', 'documents', 'integrations'], tenant: str = Depends(require_demo_tenant)):
    with database() as db:
        return [json.loads(row[0]) for row in db.execute('SELECT body FROM resources WHERE tenant=? AND kind=? ORDER BY rowid DESC', (tenant, kind))]

def persist(kind, tenant, body):
    item = {'id': str(uuid.uuid4()), **body}
    with database() as db:
        db.execute('INSERT INTO resources VALUES (?, ?, ?, ?)', (item['id'], tenant, kind, json.dumps(item)))
    return item

@router.post('/resources/{kind}', status_code=201)
def create_resource(kind: Literal['agents', 'tickets', 'integrations'], body: Resource, tenant: str = Depends(require_demo_tenant)):
    # Configuration stores references only. Provider credentials belong in server settings.
    if any(word in key.lower() for key in body.config for word in ('secret', 'password', 'api_key', 'token')):
        raise HTTPException(422, 'Store credential references, never secret values')
    return persist(kind, tenant, body.model_dump())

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

async def vectors(texts):
    if not settings.embedding_api_key.get_secret_value() or not settings.embedding_model:
        raise HTTPException(503, 'Configure EMBEDDING_API_KEY and EMBEDDING_MODEL to index and search knowledge')
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(settings.embedding_base_url.rstrip('/')+'/embeddings', headers={'Authorization':'Bearer '+settings.embedding_api_key.get_secret_value()}, json={'model':settings.embedding_model, 'input':texts})
        response.raise_for_status()
        return [row['embedding'] for row in sorted(response.json()['data'], key=lambda row: row['index'])]

async def qdrant(method, path, body=None):
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.request(method, settings.qdrant_url.rstrip('/')+path, json=body, headers={'api-key':settings.qdrant_api_key.get_secret_value()} if settings.qdrant_api_key.get_secret_value() else {})
        response.raise_for_status()
        return response.json()

@router.post('/knowledge/documents', status_code=201)
async def upload(body: Document, tenant: str = Depends(require_demo_tenant)):
    chunks = [body.text[start:start+1200] for start in range(0, len(body.text), 1000)]
    document_id = str(uuid.uuid4())
    try:
        embedded = await vectors(chunks)
        collection = settings.qdrant_collection
        try: await qdrant('GET', '/collections/'+collection)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404: raise
            await qdrant('PUT', '/collections/'+collection, {'vectors':{'size':len(embedded[0]), 'distance':'Cosine'}})
        await qdrant('PUT', '/collections/'+collection+'/points?wait=true', {'points':[{'id':str(uuid.uuid4()),'vector':vector,'payload':{'tenant':tenant,'document_id':document_id,'source':body.name,'chunk':index,'text':chunk,'model':settings.embedding_model}} for index,(chunk,vector) in enumerate(zip(chunks,embedded, strict=True))]})
    except (httpx.HTTPError, ValueError, KeyError) as exc: raise HTTPException(502, 'Knowledge indexing failed. Check Qdrant and embedding provider configuration.') from exc
    return persist('documents', tenant, {'name':body.name,'config':{'document_id':document_id,'chunks':len(chunks),'text':body.text,'embedding_model':settings.embedding_model}})

@router.post('/knowledge/search')
async def search(body: Search, tenant: str = Depends(require_demo_tenant)):
    try:
        query = (await vectors([body.query]))[0]
        result = await qdrant('POST', '/collections/'+settings.qdrant_collection+'/points/query', {'query':query,'limit':5,'with_payload':True,'filter':{'must':[{'key':'tenant','match':{'value':tenant}}, {'key':'model','match':{'value':settings.embedding_model}}]}})
        return result['result']['points']
    except (httpx.HTTPError, ValueError, KeyError) as exc: raise HTTPException(502, 'Knowledge search failed. Check the vector store and embedding provider.') from exc

@router.get('/connections')
def connections(tenant: str = Depends(require_demo_tenant)):
    return {'planner_configured': bool(settings.studio_llm_api_key.get_secret_value()), 'embeddings_configured':bool(settings.embedding_api_key.get_secret_value()), 'qdrant_url':settings.qdrant_url, 'memory_url':settings.memory_base_url}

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
