"""Remote HTTP adapters; no server or model is bundled."""
import os
import httpx
from .core import ModelResponse

class OllamaAdapter:
    def __init__(self, model, base_url="http://localhost:11434", *, think=None, transport=None):
        self.model, self.base_url, self.think, self.transport = model, base_url.rstrip('/'), think, transport
    async def generate(self, messages, *, max_tokens, temperature, seed, json_mode):
        options = dict(num_predict=max_tokens, temperature=temperature)
        if seed is not None: options['seed'] = seed
        payload = dict(model=self.model, messages=messages, stream=False, options=options)
        if json_mode: payload['format'] = 'json'
        if self.think is not None: payload['think'] = self.think
        async with httpx.AsyncClient(timeout=None, transport=self.transport) as c:
            res = await c.post(self.base_url+'/api/chat', json=payload)
            res.raise_for_status(); d = res.json()
        return ModelResponse(d['message']['content'], d.get('prompt_eval_count'), d.get('eval_count'), d.get('done_reason'))

def list_served_models(base_url="http://127.0.0.1:8000/v1", *, api_key_env="VLLM_API_KEY", transport=None, timeout=2.0):
    """Model ids currently returned by a vLLM OpenAI server."""
    key = os.getenv(api_key_env)
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    with httpx.Client(timeout=timeout, transport=transport, headers=headers) as client:
        response = client.get(base_url.rstrip('/') + '/models')
        response.raise_for_status()
        data = response.json().get('data') or []
    ids = []
    for item in data:
        model_id = item.get('id') if isinstance(item, dict) else None
        if isinstance(model_id, str) and model_id.strip() and '://' not in model_id and model_id not in ids:
            ids.append(model_id.strip())
    return ids

class VLLMAdapter:
    def __init__(self, model, base_url="http://localhost:8000/v1", *, api_key_env="VLLM_API_KEY", transport=None):
        self.model, self.base_url, self.transport = model, base_url.rstrip('/'), transport
        self.key = os.getenv(api_key_env)
    async def generate(self, messages, *, max_tokens, temperature, seed, json_mode):
        payload = dict(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature, stream=False)
        if seed is not None: payload['seed'] = seed
        if json_mode: payload['response_format'] = {'type':'json_object'}
        headers = {'Authorization':f'Bearer {self.key}'} if self.key else {}
        async with httpx.AsyncClient(timeout=None, transport=self.transport) as c:
            res = await c.post(self.base_url+'/chat/completions', json=payload, headers=headers)
            res.raise_for_status(); d = res.json()
        choice = d['choices'][0]; usage = d.get('usage') or {}
        return ModelResponse(choice['message'].get('content') or '', usage.get('prompt_tokens'), usage.get('completion_tokens'), choice.get('finish_reason'))

class ScriptedModel:
    """Deterministic test double. No benchmark performance meaning."""
    def __init__(self, responses): self.responses = iter(responses); self.requests = []
    async def generate(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        value = next(self.responses, None)
        if value is None: raise RuntimeError('ScriptedModel response queue exhausted')
        return value if isinstance(value, ModelResponse) else ModelResponse(value, 20, 10, 'stop')
