"""Compare two saved model outputs, audit training duels, or calibrate a single judge."""
import argparse
from collections import Counter
import os
from pathlib import Path
import random

from .api import MAX_REQUESTS_PER_VERDICT, EVAL_JUDGE, TRAIN_JUDGE, JUDGE_EXAMPLES, judge_route, require_judge, deepseek_reasoning
from .arena import compare, judge_messages
from .base import digest, dump, read, save
from .blind import export_blind, score_blind
from .calibration import calibration_pairs
from .pairs import arena_pairs, load_pairs

OUTCOMES = ('left','right','tie','both_bad','inconsistent','invalid_winner')


def _orders(pairs,seed):
    rng = random.Random(seed)
    for pair in pairs:
        sides = ['left','right']
        rng.shuffle(sides)
        yield pair, sides


def _winner(pair, calls):
    if not calls:
        return 'both_bad'
    votes = []
    for call in calls:
        raw = call['verdict']['winner']
        votes.append({'A':call['a'],'B':call['b']}.get(raw,raw))
    if votes[0] != votes[1]:
        return 'inconsistent'
    if votes[0] in ('left','right') and not pair[votes[0]]['valid']:
        return 'invalid_winner'
    return votes[0]


def summarize(rows, key=None):
    """Keep disputed and unusable responses in the denominator."""
    n = len(rows)
    counts = Counter({k:0 for k in OUTCOMES})
    counts.update(row['winner'] for row in rows)
    usages = [call['usage'] for row in rows for call in row['calls']]
    requests = sum(1+int('verification' in c['verdict']) for row in rows for c in row['calls'])
    usage = dict(requests=requests,
                 input_tokens=sum(u.get('input_tokens',u.get('prompt_tokens',0)) for u in usages),
                 output_tokens=sum(u.get('output_tokens',u.get('completion_tokens',0)) for u in usages))
    score = dict(n=n, counts=dict(counts), left_win_rate=counts['left']/n,
                 right_win_rate=counts['right']/n,usage=usage)
    if key is not None:
        correct = sum(row['winner']==key[row['id']]['winner'] for row in rows)
        score.update(correct=correct, accuracy=correct/n)
    return score


def judge_pairs(pairs, model, out, *, seed=42, key=None, max_calls=None, source='evaluation'):
    """Ask one judge twice per pair. Save each verdict immediately for interrupted runs."""
    if not pairs or not isinstance(model,str):
        raise ValueError('需提供对照样本和一位裁判')
    provider,_,_=judge_route(model)
    build_messages, evaluate_pair = judge_messages, compare
    request_limit = MAX_REQUESTS_PER_VERDICT
    if source == 'external_content':
        from . import content_eval
        if provider != 'openai':
            raise ValueError('Content-only evaluation requires a GPT judge')
        pairs = content_eval.prepare_pairs(pairs)
        build_messages, evaluate_pair = content_eval.messages, content_eval.compare
        request_limit = 1
    out = Path(out)
    first = pairs[0]
    signature = dict(version=3, source=source, judge=model, seed=seed, n=len(pairs),
                     inputs=digest(dump(pairs)),rubric=digest(dump(build_messages(
                         first['question'],first['left'],first['right']))))
    if deepseek_reasoning(model):
        signature['reasoning_effort'] = 'high'
    if provider=='compatible':
        signature['endpoint_hash'] = digest(os.getenv('STEELYARD_API_BASE',''))
    manifest = out/'manifest.json'
    if out.exists() and any(out.iterdir()) and (not manifest.exists() or read(manifest)!=signature):
        raise ValueError('目录含其他数据，或裁判、输入、提示词发生变化。请使用新目录')
    jobs = []
    for i,(pair,sides) in enumerate(_orders(pairs,seed)):
        if not (pair['left']['valid'] or pair['right']['valid']):
            continue
        for k,(a,b) in enumerate((sides,sides[::-1])):
            jobs.append((i,a,b,out/'calls'/f'{i:04d}-{k}.json'))
    pending = request_limit * sum(not path.exists() for _,_,_,path in jobs)
    if max_calls is not None and pending>max_calls:
        raise ValueError(f'剩余最多 {pending} 次请求，超过 --max-judge-calls，未发出新请求')
    if pending:
        require_judge(model)
    if not manifest.exists():
        save(manifest,signature)
    rows = [dict(id=p['id'],calls=[]) for p in pairs]
    for i,a,b,path in jobs:
        pair = pairs[i]
        meta = dict(id=pair['id'],judge=model,a=a,b=b)
        if path.exists():
            call = read(path)
            if any(call[k]!=v for k,v in meta.items()):
                raise ValueError('已有裁决与当前候选顺序不符')
        else:
            verdict,usage = evaluate_pair(pair['question'],pair[a],pair[b],model)
            call = dict(**meta,verdict=verdict,usage=usage)
            save(path,call)
        rows[i]['calls'].append(call)
    for row,pair in zip(rows,pairs):
        row['winner'] = _winner(pair,row['calls'])
        if key is not None:
            row['control'] = key[row['id']]
    result = dict(settings=signature,summary=summarize(rows,key),rows=rows)
    save(out/'report.json',result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list-judges',action='store_true')
    mode.add_argument('--calibration',action='store_true',help='10 controlled financial errors in training examples')
    mode.add_argument('--arena',type=Path,help='Two-candidate train run arena/ directory')
    mode.add_argument('--left',type=Path,help='Evaluation file for the model being tested')
    mode.add_argument('--score-blind',nargs=2,type=Path,metavar=('FORM','KEY'))
    ap.add_argument('--right',type=Path,help='Evaluation file for the baseline')
    ap.add_argument('--judge',action='append',metavar='MODEL',help='One judge, shown both orders')
    ap.add_argument('--out',type=Path,help='Directory for API verdicts and report.json')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--limit',type=int,help='Reproducible sample without replacement')
    ap.add_argument('--max-judge-calls',type=int)
    send = ap.add_mutually_exclusive_group()
    send.add_argument('--online-judge',action='store_true',help='Send the two candidates and evidence to the selected provider')
    send.add_argument('--blind',type=Path,help='New directory for a human A/B ballot. Always offline.')
    args = ap.parse_args(argv)
    if args.list_judges:
        print(dump(dict(examples=JUDGE_EXAMPLES,training_default=TRAIN_JUDGE,evaluation_default=EVAL_JUDGE)))
        return
    if bool(args.left) != bool(args.right):
        ap.error('--left 与 --right 必须同时指定')
    if args.online_judge and not args.out:
        ap.error('在线裁判需要 --out 指定目录')
    if args.limit is not None and args.limit<1:
        ap.error('--limit 应为正整数')
    try:
        if args.score_blind:
            print(dump(score_blind(*args.score_blind)))
            return
        key = None
        if args.calibration:
            source='calibration'
            pairs,key = calibration_pairs(args.seed)
            if args.limit:
                pairs = random.Random(args.seed).sample(pairs,args.limit)
        elif args.arena:
            source='training_arena'
            pairs = arena_pairs(args.arena,limit=args.limit,seed=args.seed)
        else:
            pairs = load_pairs(args.left,args.right,limit=args.limit,seed=args.seed)
            source=read(args.left)['settings']['split']
        if args.blind:
            print(dump(export_blind(pairs,args.blind,args.seed)))
            print('仅分发 review.md 和 form.csv，private/key.json 由组织者保管。')
            return
        if args.judge and len(args.judge)!=1:
            ap.error('每次只能选一位裁判')
        model = args.judge[0] if args.judge else (TRAIN_JUDGE if args.calibration else EVAL_JUDGE)
        provider = judge_route(model)[0]
        planned = 2*sum(p['left']['valid'] or p['right']['valid'] for p in pairs)
        print(dump(dict(source=source,pairs=len(pairs),judge=model,provider=provider,
                        verdicts=planned,max_requests_if_new=planned*MAX_REQUESTS_PER_VERDICT,online=args.online_judge)),flush=True)
        if not args.online_judge:
            print('仅预览，本次没有调用 API。')
            return
        result=judge_pairs(pairs,model,args.out,seed=args.seed,key=key,
                           max_calls=args.max_judge_calls,source=source)
        print(dump(result['summary']))
    except (ValueError,OSError) as error:
        ap.error(str(error))


if __name__=='__main__':
    main()
