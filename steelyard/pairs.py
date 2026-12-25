"""Pair saved reviews by filing. Never expose model names, scores or previous verdicts."""
import json
from pathlib import Path
import random

from .base import read
from .review import REVIEW_QUERY, REVIEW_TASK


def _sample(pairs, limit, seed):
    if not pairs:
        raise ValueError('没有可供比较的整篇点评')
    if limit is None:
        return pairs
    if type(limit) is not int or not 1 <= limit <= len(pairs):
        raise ValueError(f'需要 {limit} 组，实际有 {len(pairs)} 组，请检查抽样数量')
    return random.Random(seed).sample(pairs,limit)


def _candidate(raw):
    answer, evidence, actions = raw['answer'], raw['evidence'], raw['actions']
    valid, truncated = raw['valid'], raw['truncated']
    if (raw['task'] != REVIEW_TASK or not isinstance(answer,str) or not isinstance(evidence,str)
            or not isinstance(actions,list) or not all(isinstance(a,str) for a in actions)
            or type(valid) is not bool or type(truncated) is not bool):
        raise ValueError('整篇点评候选格式有误')
    return dict(answer=answer, evidence=evidence, actions=actions, task=REVIEW_TASK,
                valid=valid and not truncated and bool(answer.strip()), truncated=truncated)


def _pair(key, question, a, b):
    if question != REVIEW_QUERY:
        raise ValueError('仅支持整篇年报点评问题')
    # agent.start emits exactly one JSON line of initial metrics, then tool returns can diverge.
    def initial(candidate):
        intro, sep, rest = candidate['evidence'].partition('\n'+question+'\n已提取的当期指标\n')
        facts = rest.partition('\n')[0]
        if not intro or not sep or not isinstance(json.loads(facts),list):
            raise ValueError(f'{key} 初始证据格式错误')
        return intro, facts
    if initial(a) != initial(b):
        raise ValueError(f'{key} 两端的公司、可用年份或初始指标不同')
    return dict(id=key,question=question,left=a,right=b)


def _evaluation(path):
    report = read(path)
    settings = report['settings']
    if settings['split'] not in ('val','external'):
        raise ValueError('请使用 val 或 external 的独立评测输出')
    options = {k: settings[k] for k in ('split','question','quant','history','length',
                                        'generation','tool_steps','thinking','temperature')}
    candidates = {}
    for row in report['rows']:
        doc, code, year = row['doc_id'], row['code'], row['year']
        prefix = f"{row['name']}（{code}）{year}年。"
        t = row['trajectory']
        if doc in candidates or doc != f'{code}_{year}_ar' or not t['evidence'].startswith(prefix):
            raise ValueError(f'{doc} 重复或公司与财年不匹配')
        candidates[doc] = _candidate(dict(task=REVIEW_TASK,answer=t['answer'],evidence=t['evidence'],
                                          actions=[x['action'] for x in t['trace']],
                                          valid=t['valid_citations'],truncated=t['truncated']))
    if report['summary']['n'] != len(candidates):
        raise ValueError('评测报告数量与明细不符')
    return options, candidates


def load_pairs(left: Path, right: Path, *, limit=None, seed=42):
    """Compare two evaluation files, checking all rows before sampling even a small subset."""
    if Path(left).samefile(right):
        raise ValueError('比较需要两个不同的评测文件')
    try:
        options, a = _evaluation(left)
        other, b = _evaluation(right)
        if options != other:
            raise ValueError('评测问题、数据划分或推理配置不同')
        if a.keys() != b.keys():
            raise ValueError('评测公司财年未完整配对')
        pairs = [_pair(doc,options['question'],a[doc],b[doc]) for doc in sorted(a)]
    except (KeyError,TypeError,AttributeError) as error:
        raise ValueError('请提供两份完整的 steelyard.evaluate 输出') from error
    return _sample(pairs,limit,seed)


def arena_pairs(directory: Path, *, limit=None, seed=42):
    """Read a two-candidate training run's arena/ files, including ties and invalid attempts."""
    pairs = []
    for path in sorted(Path(directory).glob('*.json')):
        match = read(path)
        try:
            a,b = match['candidates']
            # The same filing can appear more than once in a training run.
            key = f"{match['id']}@{path.stem}"
            pairs.append(_pair(key,match['question'],_candidate(a),_candidate(b)))
        except (KeyError,TypeError,ValueError) as error:
            raise ValueError(f'{path.name} 需要双人整篇点评的 arena 记录，{error}') from error
    return _sample(pairs,limit,seed)
