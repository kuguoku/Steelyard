"""Optional paired follow-up after the frozen 50-question experiments."""
import argparse
import datetime as dt
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import time
from contextlib import closing

from .arena_eval import GUARDED_V2, PAPER_PASS
from .base import DATA, read, save, stream, write_rows
from .devset import load_cases
from .grpo_v2 import MODEL
from .review import BASIC_KEYS, REVIEW_QUERY, REVIEW_TASK, ReviewTools, jobs_from_topics, validate_reviews
from .start_selection import ROOT
from .training_state import weight_id


PARENTS={'v2':ROOT/PAPER_PASS,'v2plus':ROOT/GUARDED_V2}
STATE=ROOT/'continuous/extra10'
GUARD=ROOT/'continuous/guarded'
START=str(ROOT/'sft/step-362')
DB=Path('data/ready/train.sqlite')
TZ=dt.timezone(dt.timedelta(hours=8))

# Keep one unrestricted review in each block. No analyst answers, search plans or source pages.
TOPICS={
    '603815_2021_ar':(REVIEW_TASK, REVIEW_QUERY),
    '600195_2020_ar':('经营结构','比较至少两个业务板块的收入规模与同比变化，判断哪些业务对公司收入变动贡献较大，并说明依据。'),
    '600235_2021_ar':('盈利质量','比较经营活动现金流量净额与合并净利润的变化，结合营运资金或收付款情况，判断利润的现金支撑如何。'),
    '603810_2020_ar':('事实核验','核实前五名客户合计销售额、占年度销售总额的比例及其中的关联方销售额。这些披露能否证明公司依赖单一客户？'),
    '603387_2021_ar':('指标计算','计算本年末和上年末的资产负债率，列明计算依据和相差的百分点，并解释变化意味着什么。'),
    '600352_2020_ar':('偿债能力','结合短期债务、货币资金和经营现金流，分析公司未来一年的偿债压力，并指出还需要核实的资金约束。'),
    '003009_2021_ar':('跨年对比','对比本年与上年的营业收入、归母净利润和扣非归母净利润，判断三者的变化是否一致，并分析可能的原因。'),
    '603823_2020_ar':('毛利与费用','结合营业收入、营业成本与销售费用的同比变化，分析毛利率与费用率能否直接反映经营效率变化，说明可比性。'),
    '600389_2021_ar':(REVIEW_TASK, REVIEW_QUERY),
    '600139_2020_ar':('发展与风险','选择年报披露的一项重要经营风险，区分已经发生的影响与未来可能的影响，并给出可跟踪的指标。'),
}


def validate_mixed(data,db):
    base=list(stream(DATA/'ready/grpo_review.jsonl'))
    if data[:len(base)]!=base or len(data)<=len(base):
        raise ValueError('Expected the original 50 questions and a new block')
    canonical=jobs_from_topics(data)
    validate_reviews(canonical,db)
    suffix=canonical[len(base):]
    if [j['doc_id'] for j in suffix]!=list(TOPICS)[:len(suffix)]:
        raise ValueError('Unexpected extension roster')
    for j in suffix:
        j['task'],j['question']=TOPICS[j['doc_id']]
    if canonical!=data:
        raise ValueError('Unapproved question, extra evidence or duplicate target')


def select_jobs():
    """Pick different issuers from the train DB, with current and previous metrics."""
    blocked={r['code'] for r in load_cases()} | {r['code'] for r in stream(DATA/'history/reports.jsonl')}
    used={r.get('doc_id') for file in ('grpo_review','sft_v2','sft_agent')
          for r in stream(DATA/'ready'/(file+'.jsonl'))}
    with closing(sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        chosen=[]
        for doc in TOPICS:
            row=db.execute('SELECT * FROM docs WHERE id=?',(doc,)).fetchone()
            if not row or row['split']!='train':raise ValueError('Unexpected split')
            code,year=row['code'],row['year']
            if doc in used or code in blocked:raise ValueError('Training target overlap')
            box=ReviewTools(db,code,year,True)
            if year-1 not in box.docs:raise ValueError('Missing previous year')
            facts=[box.facts(y,BASIC_KEYS) for y in (year,year-1)]
            if any(len(rows)!=6 or {r['key'] for r in rows}!=set(BASIC_KEYS) for rows in facts):
                raise ValueError('Incomplete metrics')
            chosen.append(dict(split='train',doc_id=doc,code=code,year=year))
            blocked.add(code)
        jobs=jobs_from_topics(chosen)
        for j in jobs:
            j['task'],j['question']=TOPICS[j['doc_id']]
        validate_mixed(list(stream(DATA/'ready/grpo_review.jsonl'))+jobs,db)
        return jobs


def audit(run,label):
    """Check final state on the CPU, including the original 40-update Adam reset."""
    import torch
    folder=run/'final'
    s=read(run/'summary.json')
    c=read(run/'coverage.json')
    args=read(run/'settings.json')['arguments']
    guard=label=='v2plus'
    if (args['severe_guard']!=guard or args['finance'] or args['adapter']!=START or
            args['judge']!=MODEL or args['group']!=4 or args['groups_per_update']!=1 or not args['one_pass']):
        raise ValueError('Wrong policy or reward settings')
    rng=random.Random(args['seed'])
    ids=[]
    for path in args['input']:
        block=list(stream(path))
        rng.shuffle(block)
        ids.extend(r['id'] for r in block)
    data=torch.load(folder/'training_state.pt',weights_only=True,map_location='cpu')
    if (ids!=c['order'] or c['missing'] or c['unique']!=len(set(ids)) or
            not (args['steps']==s['attempts']==c['attempts']==len(ids)==c['unique']==data['attempts']) or
            not (data['step']==s['updates']==c['updates']) or data['judge_calls']!=s['judge_calls'] or
            data['weights']!=weight_id(folder) or data['shuffle']!=rng.getstate()):
        raise ValueError('Checkpoint metadata mismatch')
    reset=read(PARENTS['v2']/'continuation.json') if not guard else {}
    offset=reset['prefix'] if reset.get('adam_reset') else 0
    expected=data['step']-offset
    opt=data['optimizer']
    params=[p for group in opt['param_groups'] for p in group['params']]
    if not (expected>0 and len(params)==len(data['parameters']) and set(params)==set(opt['state'])):
        raise ValueError('Missing Adam parameters')
    for pair in opt['state'].values():
        if (int(pair['step'])!=expected or pair['exp_avg'].shape!=pair['exp_avg_sq'].shape or
                not all(torch.isfinite(pair[k]).all().item() for k in ('exp_avg','exp_avg_sq'))):
            raise ValueError('Incorrect Adam state')
    print(label,run,'verified',s['attempts'],'questions',data['step'],'updates',expected,'Adam steps',flush=True)
    return ids


def command(source,dest,extra,n):
    old=read(source/'settings.json')['arguments']
    summary=read(source/'summary.json')
    args=[sys.executable,'-B','-u','-m','steelyard.train','agent-grpo','--reward-v2','--one-pass',
          '--no-quant','--history','--eval-history','--swap','--online-judge',
          '--input',*old['input'],str(extra),'--out',str(dest),'--extend-from',str(source),
          '--steps',str(summary['attempts']+n),'--max-judge-calls',str(summary['judge_calls']+12*n+6)]
    if old['severe_guard']:args.append('--severe-guard')
    for k in ('model','adapter','db','group','groups_per_update','rank','lr','temperature','tool_steps',
              'length','generation','eval_every','eval_limit','judge','judge_workers','kl_beta','seed'):
        args.extend(['--'+k.replace('_','-'),str(old[k])])
    return args+['--save-every','1']


def status(message):
    line=dt.datetime.now(TZ).isoformat(timespec='seconds')+' '+message
    print(line,flush=True)
    with (STATE/'status.txt').open('a') as f:print(line,file=f)


def balance():
    import requests
    for delay in (0,5,15,30):
        time.sleep(delay)
        try:
            response=requests.get('https://api.deepseek.com/user/balance',timeout=12,
                                  headers={'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY']},
                                  allow_redirects=False)
            response.raise_for_status()
            return next(float(b['total_balance']) for b in response.json()['balance_infos'] if b['currency']=='CNY')
        except (requests.RequestException,ValueError,KeyError,StopIteration):
            continue
    raise RuntimeError('Cannot check DeepSeek balance')


def allowance(cny,minutes):
    # Reserve 2 yuan and 12 minutes beyond a conservative estimate for both versions.
    return max(0,min(5,int((cny-2)/2.30),int((minutes-12)/12)))


def remaining(deadline):
    return (deadline-dt.datetime.now(TZ)).total_seconds()/60


def paired(jobs,deadline):
    for line in (Path.home()/'.steelyard.env').read_text().splitlines():
        if line.startswith('DEEPSEEK_API_KEY='):
            os.environ['DEEPSEEK_API_KEY']=line.partition('=')[2].strip()
    from .api import require_judge
    require_judge(MODEL)
    parents=PARENTS.copy()
    orders=[audit(src,label) for label,src in parents.items()]
    if len(orders[0])!=50 or orders[0]!=orders[1]:raise ValueError('Initial orders differ')
    done=0
    for block in (1,2):
        funds=balance()
        minutes=remaining(deadline)
        n=allowance(funds,minutes)
        status(f'PLAN block={block} count={n} each CNY={funds:.2f} minutes={minutes:.0f}')
        if not n:break
        path=STATE/f'jobs_{block}.jsonl'
        write_rows(path,jobs[done:done+n])
        orders=[]
        for label,src in parents.items():
            dest=STATE/f'{label}_{50+done+n}'
            if dest.exists():raise FileExistsError(dest)
            status(f'RUNNING {dest.name} from {src.name}')
            subprocess.run(command(src,dest,path,n),check=True)
            continuation=read(dest/'continuation.json')
            if continuation['adam_reset'] or continuation['sampler_rng_reset']:
                raise ValueError('Unexpected reset')
            orders.append(audit(dest,label))
            parents[label]=dest
            status(f'VERIFIED {dest.name}')
        if orders[0]!=orders[1] or len(orders[0])!=50+done+n:raise ValueError('Different suffix order')
        done+=n
        save(STATE/'paired.json',dict(added=done,order=orders[0],runs={k:str(v) for k,v in parents.items()}))
        status(f'PAIRED added={done} each')
        if n<5:break
    status(f'COMPLETE added={done} each'+(' (balance or time limit)' if done<10 else ''))


def wait_and_run(jobs,deadline):
    import fcntl
    status('WAITING for original queue including playoffs and V2+ predictions')
    while True:
        last=(GUARD/'status.txt').read_text().splitlines()[-1]
        if ' COMPLETE training and DeepSeek playoffs' in last:break
        if ' FAILED ' in last:raise RuntimeError('Parent pipeline failed')
        if remaining(deadline)<24:
            status('COMPLETE added=0 each (time limit before parent completion)')
            return
        os.kill(int((GUARD/'follow.pid').read_text()),0)
        time.sleep(20)
    with (ROOT/'continuous/pipeline.lock').open('a') as pipe,(ROOT/'queue.lock').open('a') as queue:
        for handle in (pipe,queue):fcntl.flock(handle,fcntl.LOCK_EX)
        paired(jobs,deadline)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online-judge',action='store_true')
    parser.add_argument('--until',type=dt.datetime.fromisoformat)
    opts=parser.parse_args()
    jobs=select_jobs()
    print('New training targets',[(j['id'],j['task']) for j in jobs],flush=True)
    if not opts.online_judge:return
    if not opts.until or not opts.until.tzinfo or remaining(opts.until)<=0:
        parser.error('Specify a future deadline with timezone')
    os.umask(0o077)
    os.environ.pop('OPENAI_API_KEY',None)
    os.environ.update(OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',STEELYARD_DEEPSEEK_REASONING='1')
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/'extra.pid').open('x') as f:print(os.getpid(),file=f)
    try:
        write_rows(STATE/'planned.jsonl',jobs)
        wait_and_run(jobs,opts.until)
    except Exception as exc:
        status('FAILED '+type(exc).__name__)
        raise


if __name__=='__main__':main()
