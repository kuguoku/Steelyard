"""Read-only judge tools scoped to one candidate's original evidence. No model scores."""
import json
import re

from .agent import REF
from .api import parse_json
from .base import dump
from .eval_metrics import score_report
from .review import REVIEW_TASK
from .tools import calculate

_MARK = '\n已提取的当期指标\n'
_BAD = (TypeError, ValueError, AttributeError, KeyError, IndexError, RecursionError, ArithmeticError)
MAX_OUTPUT = 4800


def _fact(row):
    # Only fields emitted by Tools.facts. Never replay arbitrary metadata from saved files.
    fact = {k:row[k] for k in ('ref','key','value','unit')}
    if 'table' in row:
        fact['table'] = row['table']
    if not re.fullmatch(REF,fact['ref']) or any(type(v) not in (str,int,float) for v in fact.values()):
        raise ValueError('invalid fact')
    return fact


def _fixed(evidence):
    """Specialist prompts use explicit page headers at line starts, not a tool trajectory."""
    headers = list(re.finditer('^('+REF+')',evidence,re.M))
    if not headers or headers[0].start()!=0:
        raise ValueError('unstructured evidence')
    ends = [m.start() for m in headers[1:]] + [len(evidence)]
    pages = [dict(ref=m[1],text=evidence[m.end():end].strip()) for m,end in zip(headers,ends)]
    # Reuse the normal page parser without attributing a search to the student.
    item = dict(action=dump(dict(tool='search_report',args={})),result=dump(pages))
    return '',[item],[],pages,[],None


def _unpack(candidate):
    evidence = candidate['evidence']
    actions = candidate.get('actions',[])
    if (not isinstance(evidence,str) or len(evidence)>65536 or not isinstance(actions,list)
            or len(actions)>32 or any(not isinstance(a,str) or len(a)>8192 for a in actions)):
        raise ValueError('invalid or oversized trajectory')
    _,mark,rest = evidence.partition(_MARK)
    if not mark and not actions and candidate.get('task')!=REVIEW_TASK:
        return _fixed(evidence)
    if not mark:
        raise ValueError('missing initial evidence')
    head, *outputs = rest.split('\n')
    facts = [_fact(x) for x in json.loads(head)]
    initial = _MARK+dump(facts)
    trace, pages, calculations, unavailable = [],[],[],[]
    seen = set()
    if len(outputs)>len(actions):
        raise ValueError('unpaired tool results')
    for i,raw in enumerate(actions):
        try:
            entry = dict(action=raw,result=outputs[i])
            action = parse_json(raw)
            name, args = action['tool'], action.get('args',{})
            key = json.dumps([name,args],sort_keys=True)
            if key in seen:
                raise ValueError('duplicate action')
            seen.add(key)
            # This also verifies calculator outputs against both operands and their periods.
            if not score_report(dict(answer='',trace=[entry]),initial)['successful_tools']:
                raise ValueError('unusable result')
            result = json.loads(entry['result'])
            if name in ('search_report','search_history','read_section'):
                chunks = [{k:row[k] for k in ('ref','section','text','unit_ref') if k in row}
                          for row in result if re.fullmatch(REF,row['ref']) and row['text'].strip()]
                if any(not isinstance(v,str) for row in chunks for v in row.values()):
                    raise ValueError('invalid passage')
                pages.extend(chunks)
            elif name=='get_financial_metrics':
                facts.extend([_fact(r) for rows in result.values() for r in rows])
            elif name=='calculate':
                a,b = map(_fact,result['inputs'])
                periods = max(1,int(a['ref'][1:5])-int(b['ref'][1:5]))
                calc = calculate(result['op'],a['value'],b['value'],periods)
                unit = calc['unit']
                if unit=='原单位':
                    unit = '百分点' if a['unit']=='%' else a['unit']
                calculations.append(dict(op=result['op'],inputs=[a,b],formula=calc['formula'],
                                         value=calc['value'],unit=unit))
            trace.append(entry)
        except _BAD:
            unavailable.append(i+1)
    tools = dict(attempted=len(actions),successful=len(trace),unverified_steps=unavailable)
    return initial,trace,facts,pages,calculations,tools


def _bounded(result):
    """Clip long passages, then omit whole trailing items. Never cut a numeric value or JSON."""
    result['clipped'] = False
    for page in result.get('passages',[]):
        if len(page['text'])>1800:
            page['text'] = page['text'][:1800]+'（截断）'
            result['clipped'] = True
    for field in ('passages','calculations','facts','number_checks','invalid_refs'):
        items = result.get(field,[])
        while items and len(dump(result))>MAX_OUTPUT:
            result['clipped'] = True
            del items[max(0,len(items)-max(1,len(items)//5)):]
    return result


def verify_candidate(candidate):
    """Report page-local matches and unresolved claims, without ranking candidates."""
    try:
        answer = candidate['answer']
        if not isinstance(answer,str) or len(answer)>8192:
            return dict(error='invalid_or_oversized_answer')
        initial,trace,_,_,calcs,tools = _unpack(candidate)
        check = score_report(dict(answer=answer,trace=trace),initial)
        return _bounded(dict(number_checks=check['number_checks'],invalid_refs=check['invalid_refs'],
                             citations_found=bool(re.search(REF,answer)),calculations=calcs,tools=tools,
                             truncated=bool(candidate.get('truncated')),
                             note='仅检查可见数字和页码。匹配不能证明归因或口径正确，未匹配的数值需查原文。'))
    except _BAD:
        return dict(error='invalid_or_oversized_evidence')


def inspect_page(candidate, ref):
    """Return only previously visible material from this exact year and page."""
    if not isinstance(ref,str) or len(ref)>24 or not re.fullmatch(REF,ref):
        return dict(error='expected_[YYYY:pN]')
    try:
        _,_,facts,pages,calcs,_ = _unpack(candidate)
        facts = [f for f in facts if f['ref']==ref]
        pages = [p for p in pages if p['ref']==ref]
        calcs = [c for c in calcs if any(x['ref']==ref for x in c['inputs'])]
        if not (facts or pages or calcs):
            return dict(error='no_visible_evidence_for_page')
        return _bounded(dict(ref=ref,facts=facts,passages=pages,calculations=calcs))
    except _BAD:
        return dict(error='invalid_or_oversized_evidence')
