"""Build and audit full-review demonstrations with the actual inference protocol."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
import json
from pathlib import Path
import re
import sqlite3

from .agent import REF, run
from .base import DATA, dump, read, stream
from .model import supervised
from .review import REVIEW_QUERY, ReviewTools, review_schema

FILE = DATA / 'ready/sft_agent.jsonl'
AUDIT = DATA / 'ready/sft_agent_audit.json'
OBS = '工具结果\n'
FORCE = '\n请立即返回含final的JSON。'
TOOLS = {'get_toc','read_section','get_financial_metrics','calculate','search_report','search_history'}


def build_record(box, actions, body):
    """Teacher actions and original review only. The environment supplies every user observation."""
    if box.current['split'] != 'train' or not 2 <= len(actions) <= 4:
        raise ValueError('需要训练公司和 2–4 次工具调用')
    outputs = iter([*actions, dict(final=body)])
    conversation = []

    def generate(messages):
        content = dump(next(outputs))
        conversation[:] = messages + [dict(role='assistant', content=content)]
        return content

    result = run(box, REVIEW_QUERY, generate, steps=4, review=True, room=lambda _: 100000)
    if (result['errors'] or result['answer'] != body or not result['valid_citations']
            or len(result['trace']) != len(actions)):
        raise ValueError((box.current['id'], result['errors'], result['invalid_refs']))
    doc = box.current['id']
    return dict(id=doc+'-agent-review', task='agent_review', split='train', doc_id=doc,
                code=box.code, year=box.year, history=box.history, messages=conversation)


def inspect_record(row, db=None):
    """Check the frozen visible evidence even when the source training corpus is unavailable."""
    doc, year, msgs = row['doc_id'], row['year'], row['messages']
    if (row['id'] != doc+'-agent-review' or doc != f"{row['code']}_{year}_ar"
            or row['task'] != 'agent_review' or row['split'] != 'train'
            or not isinstance(row['history'], bool)):
        raise ValueError('样本元数据有误 ' + doc)
    n = (len(msgs)-3)//2
    if (not 2 <= n <= 4 or [m['role'] for m in msgs] != ['system','user']+['assistant','user']*n+['assistant']
            or msgs[0]['content'] != review_schema(row['history'])):
        raise ValueError('多轮对话格式有误 ' + doc)
    initial = msgs[1]['content']
    header, metrics = initial.split('\n'+REVIEW_QUERY+'\n已提取的当期指标\n')
    if f"（{row['code']}）{year}年。" not in header or '\n' in header:
        raise ValueError('初始问题有误 ' + doc)
    available = {x['ref'] for x in json.loads(metrics)}
    actions, trace = [], []
    for i in range(n):
        text = msgs[2+2*i]['content']
        action = json.loads(text)
        if (set(action) != {'tool','args'} or action['tool'] not in TOOLS or action in actions
                or not isinstance(action['args'],dict) or
                (action['tool']=='search_history' and not row['history'])):
            raise ValueError('非法或重复动作 ' + doc)
        actions.append(action)
        observation = msgs[3+2*i]['content']
        suffix = FORCE if i == 3 else ''
        if not observation.startswith(OBS) or not observation.endswith(suffix):
            raise ValueError('工具响应格式有误 ' + doc)
        content = observation.removeprefix(OBS).removesuffix(suffix)
        value = json.loads(content)
        if not value or (action['tool']=='get_financial_metrics' and not all(value.values())):
            raise ValueError('空工具结果 ' + doc)
        available.update(re.findall(r'"ref"\s*:\s*"(\[\d{4}:p\d+\])"',content))
        trace.append(dict(action=text,result=content))
    final = json.loads(msgs[-1]['content'])
    body = final['final']
    cited = set(re.findall(REF, body))
    if (set(final) != {'final'} or not body.strip() or '\n' not in body or not cited or not cited <= available
            or any(int(p[1:5]) > year or (int(p[1:5]) < year and not row['history']) for p in available)):
        raise ValueError('点评或引用有误 ' + doc)
    if db is not None:
        box = ReviewTools(db,row['code'],year,row['history'])
        if build_record(box, actions, body) != row:
            raise ValueError('原库回放不一致 ' + doc)
    return dict(trace=trace, answer=body, valid_citations=True, errors=[], invalid_refs=[])


def stats(rows, db=None):
    from .setup_data import checksum
    original = {r['doc_id'] for r in stream(DATA/'ready/sft_v2.jsonl') if r['task']=='经营结构'}
    rl = {r['doc_id'] for r in stream(DATA/'ready/grpo_review.jsonl')}
    if (len(rows) != 100 or len({r['code'] for r in rows}) != len(rows)
            or not {r['doc_id'] for r in rows} <= original-rl):
        raise ValueError('多轮样本应来自 100 家不同的 SFT 训练公司，且不与 GRPO 报告重合')
    tools, lengths, bodies = Counter(), Counter(), set()
    historical = 0
    for row in rows:
        result = inspect_record(row,db)
        bodies.add(result['answer'])
        lengths[str(len(result['trace']))] += 1
        tools.update(json.loads(t['action'])['tool'] for t in result['trace'])
        historical += any(int(p[1:5]) < row['year'] for p in re.findall(REF,result['answer']))
    if len(bodies) != len(rows):
        raise ValueError('重复点评')
    return dict(sha256=checksum(FILE), records=len(rows), assistant_turns=len(rows)+sum(tools.values()),
                tool_counts=dict(tools), calls_per_review=dict(lengths), historical_citations=historical,
                history_enabled=sum(r['history'] for r in rows))


def verify(db=None):
    rows = list(stream(FILE))
    if stats(rows,db) != read(AUDIT)['dataset']:
        raise ValueError('多轮 Agent SFT 数据与审计记录不一致')
    return rows


def diagnostics(rows):
    """Keep unresolved amounts visible for review. Do not use heuristic scores as gold labels."""
    from .eval_metrics import score_report
    counts = Counter()
    flags = []
    for row in rows:
        report = inspect_record(row)
        checks = score_report(report,row['messages'][1]['content'])
        counts['detected'] += checks['number_count']
        counts['matched'] += checks['supported_count']
        if checks['unsupported_numbers']:
            flags.append(dict(doc_id=row['doc_id'], check=checks['unsupported_numbers']))
            counts.update(item['reason'] for item in checks['unsupported_numbers'])
    return dict(counts=dict(counts), flagged_reviews=flags)


def lengths(rows, tokenizer, limit):
    pairs = [len(ids) for r in rows for ids,_ in supervised(tokenizer,r,'sft',limit)]
    return dict(limit=limit, turns=len(pairs), max_tokens=max(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,help='Optional full training corpus for exact tool replay')
    parser.add_argument('--tokenizer',type=Path,help='Optional local Qwen3 tokenizer directory')
    parser.add_argument('--length',type=int,default=4096)
    parser.add_argument('--diagnostics',action='store_true',help='Show per-document numeric checks on the demonstrations')
    args = parser.parse_args()
    source = nullcontext()
    if args.db:
        source = closing(sqlite3.connect(args.db.resolve(strict=True).as_uri()+'?mode=ro',uri=True))
    with source as db:
        if db is not None:
            db.row_factory = sqlite3.Row
        rows = verify(db)
    print(dump(dict(**read(AUDIT)['dataset'], replay=bool(args.db))))
    if args.diagnostics:
        print(dump(diagnostics(rows)))
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
        print(dump(lengths(rows,tok,args.length)))


if __name__ == '__main__':
    main()
