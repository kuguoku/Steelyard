"""Select the ArenaRL starting policy using frozen validation outputs only."""
import argparse
import hashlib
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from . import grpo_v2 as arena
from .api import require_judge
from .arena_eval import compare_pairs
from .base import digest,dump,read,save
from .pairs import load_pairs
from .pick import _reports

ROOT=Path('runs/5090_42')
DEST=ROOT/'continuous/start_selection'
# Prefer V1's starting point on exact ties, then the shorter SFT run.
MODELS={'sft362':('sft',362),'sft181':('sft',181),'cpt_sft181':('cpt_sft',181)}


def inputs():
    runs={name:_reports((ROOT/name).resolve(strict=True)) for name in ('sft','cpt_sft')}
    paths={}
    hashes={}
    for label,(name,step) in MODELS.items():
        files,plan=runs[name]
        if plan['n']!=12:raise ValueError('Expected 12 validation companies')
        paths[label]=files[step]
        hashes[label]=plan['validation_sha256'][str(step)]
    jobs={(a,b):load_pairs(paths[a],paths[b]) for a,b in itertools.combinations(paths,2)}
    return jobs,hashes


def ranking(reports):
    totals={name:0 for name in MODELS}
    wins=dict(totals)
    for a,b in itertools.combinations(MODELS,2):
        report=reports[a+'_vs_'+b]
        if report['n']!=12 or len(report['rows'])!=12:raise ValueError('Incomplete validation')
        for row in report['rows']:
            totals[a]+=round(row['left']*100)
            totals[b]+=round(row['right']*100)
            wins[a]+=row['left']>row['right']
            wins[b]+=row['right']>row['left']
    order=sorted(MODELS,key=lambda name:(totals[name],wins[name]),reverse=True)
    return dict(order=order,winner=order[0],means={k:v/2400 for k,v in totals.items()},wins=wins)


def adapter(label):
    name,step=MODELS[label]
    return ROOT/name/f'step-{step}'


def fingerprint(label):
    path=adapter(label)
    h=hashlib.sha256()
    for filename in ('adapter_config.json','adapter_model.safetensors'):
        with (path/filename).open('rb') as f:
            for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()


def select(online=False,verify=False):
    jobs,hashes=inputs()
    if not online and not verify:
        print('Offline:',[(a,b,len(rows)) for (a,b),rows in jobs.items()])
        return
    if online:require_judge(arena.MODEL)
    lock=Lock()
    counter=DEST/'requests.json'
    def send(prompt):
        if not online:raise RuntimeError('Missing cached verdict')
        with lock:
            used=read(counter)['calls'] if counter.exists() else 0
            if used>=90:raise RuntimeError('Selection request limit reached')
            save(counter,dict(calls=used+1))
        return arena.request(prompt)
    def judge(prompt):return arena.retry_judge(send,prompt,False)
    def duel(pair):
        a,b=pair
        name=a+'_vs_'+b
        report=compare_pairs(jobs[pair],DEST/name,arena.MODEL,judge,workers=2)
        if online:print(name,report['means'],report['counts'],flush=True)
        return name,report
    with ThreadPoolExecutor(max_workers=3) as pool:
        reports=dict(pool.map(duel,jobs))
    summary=ranking(reports)
    winner=summary['winner']
    summary.update(validation=hashes,adapter_sha256=fingerprint(winner),
                   adapter=str(adapter(winner)),judge=arena.MODEL,
                   counts={k:v['counts'] for k,v in reports.items()})
    path=DEST/'summary.json'
    if verify:
        if read(path)!=summary:raise RuntimeError('Selection mismatch')
        print(adapter(winner))
    else:
        save(path,summary)
        print(dump(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--online-judge',action='store_true')
    g.add_argument('--verify',action='store_true')
    a=p.parse_args()
    select(a.online_judge,a.verify)
