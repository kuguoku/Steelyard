"""Choose a champion from frozen val trajectories, optionally away from the GPU."""
import argparse
from pathlib import Path
import shutil
import tempfile

from .api import EVAL_JUDGE, MAX_REQUESTS_PER_VERDICT, judge_route
from .base import digest, dump, read, save
from .devset import load_cases
from .judge import judge_pairs
from .pairs import load_pairs


def _local(path):
    if path.resolve() != path:
        raise ValueError(f'拒绝使用链接路径 {path.name}')
    return path


def _reports(run):
    files, hashes = {}, {}
    cases = load_cases()
    for path in _local(run/'validation').glob('step-*.json'):
        report = read(_local(path))
        step, rows = report['step'], report['rows']
        if type(step) is not int or step < 0 or path.name != f'step-{step:04d}.json':
            raise ValueError('验证文件名与训练步数不符')
        roster = sorted((r['doc_id'],r['name']) for r in rows)
        expected = sorted((r['doc_id'],r['name']) for r in cases[:len(rows)])
        if report['settings']['split']!='val' or not rows or roster!=expected:
            raise ValueError('选权重只能使用固定 val 公司')
        files[step] = path
        hashes[str(step)] = digest(dump(report))
    if 0 not in files or len(files)<2:
        raise ValueError('请提供第 0 步及至少一个更新后的验证结果')
    # Reject incompatible reports before asking for any paid verdict.
    steps = sorted(files)
    for step in steps[1:]:
        load_pairs(files[step],files[0])
    return files, dict(steps=steps,n=read(files[0])['summary']['n'],validation_sha256=hashes)


def _tournament(run, model, seed, files, plan, *, replay=False):
    champion, rounds = 0, []
    for step in plan['steps'][1:]:
        out = _local(run/'selection'/f'round-{step}')
        if replay:
            result = read(_local(out/'report.json'))
        else:
            pairs = load_pairs(files[step],files[champion])
            result = judge_pairs(pairs,model,out,seed=seed,source='val',
                                 max_calls=2*MAX_REQUESTS_PER_VERDICT*plan['n'])
        summary = result['summary']
        counts = summary['counts']
        if summary['n']!=plan['n'] or sum(counts.values())!=plan['n']:
            raise ValueError('裁判结果数量与验证集不符')
        rounds.append(dict(left=step,right=champion,counts=counts,
                           requests=summary['usage']['requests'],sha256=digest(dump(result))))
        if counts['left'] > counts['right']:
            champion = step
    return dict(**plan,judge=model,seed=seed,rounds=rounds,step=champion)


def apply_best(run):
    """Verify a copied selection/ against local validation/ before publishing best/."""
    run = Path(run).resolve(strict=True)
    files, plan = _reports(run)
    decision = read(_local(run/'selection/decision.json'))
    recorded = decision.pop('sha256')
    if recorded!=digest(dump(decision)) or decision!=_tournament(
            run,decision['judge'],decision['seed'],files,plan,replay=True):
        raise ValueError('决策、逐轮裁判记录或本地验证样本已变化')
    step = decision['step']
    target, meta = _local(run/'best'), _local(run/'best.json')
    info = dict(step=step,adapter='best',judge=decision['judge'],decision_sha256=recorded)
    if target.exists() or meta.exists():
        if target.is_dir() and meta.is_file() and read(meta)==info:
            return info
        raise FileExistsError('已有其他 best 权重或记录，请保留原目录')
    source = _local(run/f'step-{step}')
    if not (source/'adapter_config.json').is_file() or not any(
            (source/f'adapter_model.{suffix}').is_file() for suffix in ('safetensors','bin')):
        raise ValueError(f'未找到完整的 step-{step} 适配器')
    for path in source.rglob('*'):
        _local(path)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        staged = Path(tmp)/'adapter'
        shutil.copytree(source,staged)
        staged.rename(target)
    save(meta,info)
    return info


def pick(run, model, *, seed=42, max_calls=None, online=False):
    run = Path(run).resolve(strict=True)
    judge_route(model)
    files, plan = _reports(run)
    budget = 2*MAX_REQUESTS_PER_VERDICT*plan['n']*(len(files)-1)
    preview = dict(judge=model,n=plan['n'],steps=plan['steps'],max_requests=budget,online=online)
    if not online:
        return preview
    if max_calls is not None and max_calls<budget:
        raise ValueError(f'最坏需要 {budget} 次请求，预算不足，未发出请求')
    path = _local(run/'selection/decision.json')
    if _local(run/'best').exists() or _local(run/'best.json').exists():
        if not path.is_file():
            raise FileExistsError('已有其他 best 权重或记录，未发送请求')
        previous = read(path)
        if previous['judge']!=model or previous['seed']!=seed:
            raise FileExistsError('已有不同裁判或种子的选择记录')
        info = apply_best(run)
        return dict(**preview,step=info['step'],rounds=previous['rounds'],applied=True)
    decision = _tournament(run,model,seed,files,plan)
    save(path,dict(**decision,sha256=digest(dump(decision))))
    local = (run/f"step-{decision['step']}").is_dir()
    if local:
        apply_best(run)
    return dict(**preview,step=decision['step'],rounds=decision['rounds'],applied=local)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--judge',action='append',metavar='MODEL')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--max-judge-calls',type=int)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--online-judge',action='store_true')
    mode.add_argument('--apply',action='store_true',help='Only apply an existing selection/ locally')
    args = ap.parse_args(argv)
    if args.judge and (len(args.judge)>1 or args.apply):
        ap.error('只可指定一位裁判，离线应用决策无需 --judge')
    try:
        result = apply_best(args.run) if args.apply else pick(
            args.run,args.judge[0] if args.judge else EVAL_JUDGE,seed=args.seed,
            max_calls=args.max_judge_calls,online=args.online_judge)
        print(dump(result))
    except (OSError,ValueError,KeyError,TypeError) as error:
        ap.error(str(error))


if __name__=='__main__':
    main()
