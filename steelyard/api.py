"""JSON transports for teacher and selectable judges. No API key is read until an explicit live call."""
import os,json,time,re
def parse_json(content):
    text=content.rsplit('</think>',1)[-1].strip()
    if text.startswith('~~~'): text=text.strip('~').removeprefix('json').strip()
    if text.startswith(chr(96)*3): text=text.strip(chr(96)).removeprefix('json').strip()
    o=json.loads(text)
    if not isinstance(o,dict):raise ValueError('JSON object required')
    return o

# Keep each supplier's key tied to its own endpoint. Never fall back after a failure.
TRAIN_JUDGE = 'gpt-6.3-astra'
EVAL_JUDGE = 'deepseek-v4-pro'
JUDGE_EXAMPLES = ('gpt-6.3-astra','gpt-6.2-sol','gpt-6.1-terra','deepseek-v4-pro',
                  'deepseek-flash','compatible:<model-id>')
VERDICT = dict(type='object', additionalProperties=False,
               properties=dict(winner=dict(type='string',enum=['A','B','tie','both_bad']),
                               reason=dict(type='string'), refs=dict(type='array',items=dict(type='string'))),
               required=['winner','reason','refs'])


MAX_REQUESTS_PER_VERDICT = 2
CHECK = dict(type='object', additionalProperties=False,
             properties=dict(tool=dict(type='string',enum=['verify']),
                             A=dict(type='array',items=dict(type='string')),
                             B=dict(type='array',items=dict(type='string'))),
             required=['tool','A','B'])
# Keep the same JSON action protocol across Responses and Chat Completions.
JUDGE_STEP = dict(type='object', additionalProperties=False,
                  properties=dict(decision=dict(anyOf=[VERDICT,CHECK])),required=['decision'])


def judge_route(model):
    """Resolve a model without accessing keys, including in offline previews."""
    if re.fullmatch(r'gpt-[a-zA-Z0-9._-]+',model):
        return 'openai',model,'OPENAI_API_KEY'
    if re.fullmatch(r'deepseek-[a-zA-Z0-9._-]+',model):
        return 'deepseek',model,'DEEPSEEK_API_KEY'
    if re.fullmatch(r'compatible:[A-Za-z0-9][A-Za-z0-9.:_/-]*',model):
        return 'compatible',model.split(':',1)[1],'STEELYARD_API_KEY'
    raise ValueError('裁判模型应为 gpt-*、deepseek-* 或 compatible:<model-id>')


def _compatible_base():
    from urllib.parse import urlsplit
    base = os.environ.get('STEELYARD_API_BASE','').strip().rstrip('/')
    url = urlsplit(base)
    if (url.scheme!='https' or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError('兼容接口需要 STEELYARD_API_BASE 指定 HTTPS API 根地址')
    return base


def require_judge(model):
    provider, _, variable = judge_route(model)
    if provider=='compatible':
        _compatible_base()
    if not os.getenv(variable,'').strip():
        raise ValueError(f'{model} 需要环境变量 {variable}')


def _post(url, key, payload, attempts=1):
    import requests
    for i in range(attempts):
        try:
            response = requests.post(url, headers={'Authorization':'Bearer '+key},
                                     json=payload, timeout=(12,600 if payload.get('reasoning_effort')=='high' else 150), allow_redirects=False)
            if response.status_code in (429,500,502,503,504) and i+1 < attempts:
                time.sleep(2**(i+1))
                continue
            if 300 <= response.status_code < 400:
                raise RuntimeError('拒绝转发含凭据的请求')
            response.raise_for_status()
            return response.json()
        except (requests.Timeout,requests.ConnectionError):
            if i+1 == attempts:
                raise
            time.sleep(2**(i+1))


def deepseek_reasoning(model):
    """Opt in for the V4 Pro judge only. Distillation keeps its original settings."""
    return model == 'deepseek-v4-pro' and os.getenv('STEELYARD_DEEPSEEK_REASONING') == '1'


def _chat(base, key, messages, model, max_tokens, temperature, attempts=1, *, reasoning=False):
    payload=dict(model=model,messages=messages,max_tokens=max_tokens,temperature=temperature,
                 response_format={'type':'json_object'},stream=False)
    if base=='https://api.deepseek.com' and model.startswith('deepseek-'):
        payload['thinking']={'type':'enabled' if reasoning else 'disabled'}
        if reasoning:
            payload.pop('temperature')
            payload.update(reasoning_effort='high',max_tokens=16384)
    data=_post(base+'/chat/completions',key,payload,attempts)
    entry=data['choices'][0]
    if (entry.get('finish_reason')!='stop' or entry['message'].get('refusal')
            or not (entry['message'].get('content') or '').strip()):
        raise ValueError('接口返回不完整，未计入胜负 '
                         f"finish_reason={entry.get('finish_reason')} "
                         f"refusal={bool(entry['message'].get('refusal'))} "
                         f"completion_tokens={(data.get('usage') or {}).get('completion_tokens')} "
                         f"max_tokens={payload['max_tokens']}")
    return parse_json(entry['message']['content']),data.get('usage',{})


def complete(messages,model=None,max_tokens=1200,temperature=0.1):
    """Preserve the separate, opt-in DeepSeek teacher for distillation."""
    key=os.getenv('DEEPSEEK_API_KEY')
    if not key or not model:
        raise RuntimeError('设置 DEEPSEEK_API_KEY 并指定模型 ID')
    return _chat('https://api.deepseek.com',key,messages,model,max_tokens,temperature,attempts=3)


def complete_judge(messages,model):
    """One paid request per turn. Only the first turn can ask the local verifier for help."""
    require_judge(model)
    provider, name, variable = judge_route(model)
    key=os.environ[variable].strip()
    if provider!='openai':
        base='https://api.deepseek.com' if provider=='deepseek' else _compatible_base()
        return _chat(base,key,messages,name,480,0.,reasoning=deepseek_reasoning(model))
    schema=JUDGE_STEP if len(messages)==2 else VERDICT
    return structured_gpt(messages,name,schema,key)


def structured_gpt(messages,name,schema,key,*,budget=None):
    if judge_route(name)[0]!='openai':
        raise ValueError('GPT model required')
    fmt=dict(type='json_schema',name='annual_report_verdict',strict=True,schema=schema)
    payload=dict(model=name,input=messages,store=False,text=dict(format=fmt),max_output_tokens=2048)
    if name.startswith(('gpt-5','gpt-6')):
        payload['reasoning']=dict(effort='low')
    def send():
        return _post('https://api.openai.com/v1/responses',key,payload,attempts=1)
    if budget is None:
        data=send()
    else:
        payload['service_tier']='default'
        data=budget.request(payload,send)
    if data.get('status')!='completed':
        raise ValueError('OpenAI 裁判输出不完整，请检查用量和推理上限')
    parts=[part for item in data['output'] if item.get('type')=='message'
           for part in item.get('content',[])]
    if len(parts)!=1 or parts[0].get('type')!='output_text':
        raise ValueError('OpenAI 未返回可用裁决')
    return parse_json(parts[0]['text']),data.get('usage',{})
