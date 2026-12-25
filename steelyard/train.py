"""Single-GPU CPT, SFT and group-relative policy optimization, with explicit online opt-in."""
import argparse,random,time,json,re
from pathlib import Path
from .base import DATA,stream,dump,save,read
from .agent import run,REF
from .api import TRAIN_JUDGE, MAX_REQUESTS_PER_VERDICT, require_judge
from .tools import Tools
from .corpus import connect
from .arena import tournament,compare,policy_step
from .model import load_model,logps,supervised,decode,render
from .review import REVIEW_TASK,ReviewTools,validate_reviews

def supervised_step(model,batch,opt):
    import torch
    model.train();opt.zero_grad(set_to_none=True)
    loss=0.
    for sample in batch:
        z=-logps(model,sample).mean()/len(batch)
        if not torch.isfinite(z):raise FloatingPointError('nonfinite loss')
        z.backward();loss+=z.detach().item()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(loss=loss,grad_norm=float(norm))

def uses_review_tools(job,args):
    return job.get('task')==REVIEW_TASK or bool(getattr(args,'extend_from',None))

def rollout(model,tok,job,args,box=None):
    seq=[];finished=[]
    review=uses_review_tools(job,args)
    if review and box is None:
        raise ValueError('整篇业绩点评需要独立检索，请使用 agent-grpo')
    def generate(messages):
        text,pair,stop=decode(model,tok,messages,args.generation,args.thinking,args.temperature,args.length)
        seq.append(pair);finished.append(stop)
        return text
    if box is not None:
        def room(messages):
            return args.length-args.generation-len(render(tok,messages,args.thinking))
        res=run(box,job['question'],generate,args.tool_steps,
                budget=max(1100,(args.length-args.generation-600)//2),
                review=review,room=room if review else None)
        valid=res['valid_citations']
        visible=dict(answer=res['answer'],evidence=res['evidence'],actions=[t['action'] for t in res['trace']])
        if review:visible['task']=job['task']
        if getattr(args,'reward_v2',False):
            from .agent import start
            from .eval_metrics import score_report
            checks=score_report(res,start(box,job['question'],review=True),truncated=not all(finished))
            visible.update({k:checks[k] for k in ('number_support','number_count','supported_count',
                                                 'tool_calls','successful_tools')})
    else:
        content=job['question']+'\n证据材料\n'+job['evidence']
        text=generate([dict(role='system',content='只根据年报证据写一段简明点评，先给出具体判断，再用经营数据解释。按需换算成亿元或万元，就近引用[年份:p页码]。区分事实与推断。'),dict(role='user',content=content)])
        cited=set(re.findall(REF,text)); valid=bool(cited) and cited<=set(job['refs'])
        visible=dict(answer=text,evidence=job['evidence'])
    return seq,dict(**visible,valid=bool(valid and all(finished)),truncated=not all(finished))

def sample_group(model,tok,job,args,db):
    """Every candidate starts with fresh tool state. Only its own evidence goes to the judge."""
    tools=ReviewTools if uses_review_tools(job,args) else Tools
    trials=[]
    for idx in range(args.group):
        box=tools(db,job['code'],job['year'],args.history) if db is not None else None
        settings=args
        if getattr(args,'reward_v2',False) and idx==0:
            settings=argparse.Namespace(**{**vars(args),'temperature':0.})
        trials.append(rollout(model,tok,job,settings,box))
    return tuple(zip(*trials))

def play_group(model,tok,job,args,db,rng,judge):
    trajectories,answers=sample_group(model,tok,job,args,db)
    if getattr(args,'reward_v2',False):
        from .grpo_v2 import grade_group
        result=grade_group(job['question'],answers,judge,finance=args.finance,
                           severe_guard=args.severe_guard,workers=args.judge_workers)
        return trajectories,dict(id=job['id'],question=job['question'],candidates=answers,
                                 generated_tokens=sum(len(ids)-cut for t in trajectories for ids,cut in t),
                                 **result)
    rewards,decisions=tournament(job['question'],answers,judge,rng,args.swap)
    return trajectories,dict(id=job['id'],question=job['question'],candidates=answers,
                             decisions=decisions,rewards=rewards)

def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['cpt','sft','grpo','agent-grpo'])
    p.add_argument('--model',default='Qwen/Qwen3-4B');p.add_argument('--adapter')
    p.add_argument('--input',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--db',type=Path,default=DATA/'ready/train.sqlite')
    p.add_argument('--steps',type=int,required=True);p.add_argument('--minutes',type=float)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--lr',type=float)
    p.add_argument('--length',type=int,default=4096);p.add_argument('--generation',type=int,default=512)
    p.add_argument('--accum',type=int,default=8);p.add_argument('--rank',type=int,default=16)
    p.add_argument('--broker-share',type=float,default=None,metavar='FRACTION',
                   help='CPT only: broker share of usable windows (0 < share < 1). Omit for the original shuffle.')
    p.add_argument('--no-quant',action='store_true');p.add_argument('--thinking',action='store_true')
    p.add_argument('--temperature',type=float,default=.8);p.add_argument('--group',type=int,choices=[2,4,8,16],default=2)
    p.add_argument('--tool-steps',type=int,default=3);p.add_argument('--iterations',type=int,default=1)
    p.add_argument('--judge',action='append',help='training reward model: gpt-*, deepseek-* or compatible:<id>')
    p.add_argument('--online-judge',action='store_true')
    p.add_argument('--reward-v2',action='store_true',
                   help='ArenaRL seeded single elimination for agent-grpo')
    p.add_argument('--groups-per-update',type=int,default=4)
    p.add_argument('--one-pass',action='store_true',help='V2: use each training ID once, including skipped groups')
    p.add_argument('--finish-pass-from',type=Path,help='Finish a verified prefix using saved policy weights')
    p.add_argument('--extend-from',type=Path,help='Append a new file to a complete V2 pass with its final Adam state')
    p.add_argument('--replayed-state',type=Path,help='Adam and sampling state verified by offline replay')
    p.add_argument('--kl-beta',type=float,default=.01)
    p.add_argument('--judge-workers',type=int,default=8)
    rubric=p.add_mutually_exclusive_group()
    rubric.add_argument('--finance',action='store_true',help='V2 only: 40/60 rubric and severe-error guard')
    rubric.add_argument('--severe-guard',action='store_true',help='V2 only: 50/50, zero reward for two-way severe errors')
    p.add_argument('--max-judge-calls',type=int,help='stop before the next tournament could exceed this request budget')
    p.add_argument('--swap',action='store_true');p.add_argument('--history',action='store_true')
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--eval-every',type=int,default=0,help='0 disables validation, otherwise score step 0, every N updates and the final step')
    p.add_argument('--eval-limit',type=int,default=12,choices=range(1,13))
    p.add_argument('--eval-history',action='store_true',help='allow validation tools to access the previous year')
    p.add_argument('--selection-judge',action='append',metavar='MODEL',
                   help='optional judge for selecting val checkpoints after training, requires --online-judge')
    p.add_argument('--max-selection-calls',type=int,help='separate request budget for checkpoint selection')
    a=p.parse_args(argv)
    if a.selection_judge:
        if len(a.selection_judge)!=1 or not a.online_judge or a.eval_every<=0:
            p.error('选权重需指定一位 --selection-judge，启用 --eval-every N 和 --online-judge')
        a.selection_judge=a.selection_judge[0]
        try:require_judge(a.selection_judge)
        except ValueError as error:p.error(str(error))
        rounds=(a.steps+a.eval_every-1)//a.eval_every
        bound=rounds*a.eval_limit*2*MAX_REQUESTS_PER_VERDICT
        if a.max_selection_calls is not None and a.max_selection_calls<bound:
            p.error(f'选权重最多需要 {bound} 次请求，请检查 --max-selection-calls')
    elif a.max_selection_calls is not None:
        p.error('--max-selection-calls 仅用于 --selection-judge')
    if a.judge and len(a.judge)!=1:p.error('每次只能选一位裁判')
    a.judge=a.judge[0] if a.judge else TRAIN_JUDGE
    if a.replayed_state and not a.finish_pass_from:p.error('--replayed-state requires --finish-pass-from')
    if a.extend_from and (not a.one_pass or a.finish_pass_from or len(a.input)<2):
        p.error('--extend-from requires a complete pass and exactly one additional input file')
    if a.finish_pass_from and (not a.one_pass or not a.eval_every or a.severe_guard or a.finance):
        p.error('--finish-pass-from requires plain V2 with --one-pass and validation')
    if a.one_pass and (not a.reward_v2 or a.groups_per_update!=1 or a.minutes or a.selection_judge):
        p.error('--one-pass requires V2 K=1 without a timer or in-training selection')
    if not a.reward_v2 and (a.group>4 or a.finance or a.severe_guard):
        p.error('large groups, --finance and --severe-guard require --reward-v2')
    if a.reward_v2:
        from .grpo_v2 import MODEL,QWEN
        if (a.iterations!=1 or min(a.groups_per_update,a.judge_workers)<1 or not 0<a.kl_beta<1):
            p.error('ArenaRL requires one policy pass, positive groups/workers and 0 < KL beta < 1')
        if a.stage!='agent-grpo' or not a.swap or a.judge not in (MODEL,QWEN):
            p.error('--reward-v2 requires agent-grpo --swap and a supported ArenaRL judge')
        if (a.max_judge_calls is None or a.tool_steps<1 or
                a.max_judge_calls<calls_per_group(a)*a.groups_per_update):
            p.error('--reward-v2 requires a full update budget and at least one tool step')
    if min(a.steps,a.accum,a.iterations,a.save_every,a.temperature)<=0 or a.eval_every<0:p.error('invalid training parameters')
    if a.broker_share is not None:
        if a.stage!='cpt':p.error('--broker-share is only supported for cpt')
        if not 0<a.broker_share<1:p.error('--broker-share must be strictly between 0 and 1')
        if a.length<2:p.error('mixed CPT requires --length of at least 2')
    if 'grpo' in a.stage:
        if not a.online_judge:p.error('GRPO requires --online-judge')
        try:require_judge(a.judge)
        except ValueError as error:p.error(str(error))
        if a.max_judge_calls is not None and a.max_judge_calls < calls_per_group(a):
            p.error('--max-judge-calls must cover at least one tournament')
        if not a.adapter:p.error('GRPO starts from an SFT --adapter')
        if a.length<=a.generation:p.error('increase --length')
    if a.out.exists() and any(a.out.iterdir()):p.error('使用新的输出目录，已有权重可通过 --adapter 加载')
    return a

def calls_per_group(a):
    if getattr(a,'reward_v2',False):return 4*(a.group-1)
    return (a.group - 1) * (2 if a.swap else 1) * MAX_REQUESTS_PER_VERDICT

def examples(tok,data,a,rng):
    if a.broker_share is not None:
        from .cpt_mix import mixed_windows
        yield from mixed_windows(tok,data,a.length,a.broker_share,a.seed)
        return
    while True:
        rng.shuffle(data);count=0
        for x in data:
            if 'grpo' in a.stage:yield x;count+=1;continue
            for pair in supervised(tok,x,a.stage,a.length):
                count+=1;yield x,pair
        if count==0:raise RuntimeError('no usable samples; check lengths')

def supervised_batch(iterator,accum,stage):
    batch=[];metrics=dict(target_tokens=0)
    if stage=='cpt':metrics.update(broker_windows=0,broker_target_tokens=0)
    for _ in range(accum):
        row,pair=next(iterator)
        batch.append(pair)
        ids,cut=pair
        targets=len(ids)-cut
        metrics['target_tokens']+=targets
        if stage=='cpt' and row.get('source_type')=='broker':
            metrics['broker_windows']+=1
            metrics['broker_target_tokens']+=targets
    return batch,metrics

def load_prefix(a,iterator,validation):
    """Copy completed records only after confirming an identical first shuffle and reward setup."""
    import shutil
    src=a.finish_pass_from
    prev=read(src/'summary.json')
    count=prev['attempts']
    if not 0<count<a.steps or count!=prev['updates'] or prev['skipped']:
        raise ValueError('Expected a nonempty paper V2 prefix without skipped groups')
    old=read(src/'settings.json')['arguments']
    current=json.loads(json.dumps(vars(a),default=str))
    for key in ('stage','reward_v2','adapter','model','input','db','seed','group','groups_per_update',
                'lr','temperature','judge','finance','swap','history','tool_steps','length','generation',
                'kl_beta','rank','eval_every','eval_limit','eval_history','no_quant','thinking'):
        if old[key]!=current[key]:raise ValueError('Incompatible training prefix: '+key)
    if old.get('severe_guard'):raise ValueError('Guarded prefix is not supported')
    records=list(stream(src/'train.jsonl'))
    if len(records)!=count:raise ValueError('Incomplete prefix log')
    for i,row in enumerate(records,1):
        match=read(src/'arena'/f'{i:06d}.json')
        if row.get('step')!=i or row['attempt']!=i or match['id']!=next(iterator)['id']:
            raise ValueError('Training IDs or order differ from the saved prefix')
    if prev['judge_calls']+(a.steps-count)*calls_per_group(a)>a.max_judge_calls:
        raise ValueError('Not enough remaining calls to finish this pass')
    validation.history=read(src/'validation/diagnostics.json')['checkpoints']
    validation.seconds=prev['validation_seconds']
    if validation.history[-1]['step']!=count:raise ValueError('Missing prefix validation')
    for name in ['arena','groups','validation']+[f"step-{v['step']}" for v in validation.history]:
        shutil.copytree(src/name,a.out/name)
    shutil.copyfile(src/'train.jsonl',a.out/'train.jsonl')
    return prev


def extend_pass(a,rng):
    """Verify each previous shuffle before restoring the RNG. Only shuffle new jobs after restore."""
    import shutil
    src=a.extend_from
    prev=read(src/'summary.json')
    old=read(src/'settings.json')['arguments']
    current=json.loads(json.dumps(vars(a),default=str))
    for key in ('stage','reward_v2','adapter','model','db','seed','group','groups_per_update',
                'lr','temperature','judge','finance','swap','history','tool_steps','length','generation',
                'kl_beta','rank','eval_every','eval_limit','eval_history','no_quant','thinking',
                'one_pass','severe_guard','iterations','judge_workers'):
        if old[key]!=current[key]:raise ValueError('Incompatible extension: '+key)
    if current['input'][:-1]!=old['input'] or not (src/'final/training_state.pt').is_file():
        raise ValueError('Missing final state or mismatched input prefix')
    order=[]
    for path in a.input[:-1]:
        block=list(stream(path))
        rng.shuffle(block)
        order.extend(r['id'] for r in block)
    cov=read(src/'coverage.json')
    logs=list(stream(src/'train.jsonl'))
    count=len(order)
    if not (cov['order']==order and not cov['missing'] and
            count==len(logs)==old['steps']==prev['attempts']==cov['unique']==cov['attempts'] and
            0<count<a.steps and cov['updates']==prev['updates']==sum('step' in row for row in logs)):
        raise ValueError('Incomplete extension source or mismatched data order')
    for i,(ident,row) in enumerate(zip(order,logs),1):
        if row['attempt']!=i or read(src/'arena'/f'{i:06d}.json')['id']!=ident:
            raise ValueError('Mismatched saved question')
    if prev['judge_calls']+(a.steps-count)*calls_per_group(a)>a.max_judge_calls:
        raise ValueError('Insufficient extension request budget')
    for name in ('arena','groups'):
        shutil.copytree(src/name,a.out/name)
    shutil.copyfile(src/'train.jsonl',a.out/'train.jsonl')
    return prev


def main():
    a=parse()
    rng=random.Random(a.seed)
    for path in a.input:
        if not path.is_file():
            raise FileNotFoundError(f'{path} 缺失。首次使用请先运行 python -m steelyard.setup_data')
    data=[r for p in a.input for r in stream(p)]
    if not data or any(r.get('split')!='train' for r in data):raise ValueError('only nonempty train split accepted')
    if len({r['id'] for r in data})!=len(data):raise ValueError('duplicate IDs')
    if a.one_pass and a.steps!=len(data):raise ValueError('Set --steps to the number of unique training IDs')
    field={'cpt':'text','sft':'messages'}.get(a.stage,'question')
    if any(field not in r for r in data):raise ValueError('wrong data format')
    if a.broker_share is not None:
        from .cpt_mix import split_sources
        split_sources(data)
    validation=None
    if a.eval_every:
        from .selection import Validation
        validation=Validation(a,data)
    import torch
    from transformers import set_seed
    set_seed(a.seed)
    db=None
    if a.stage=='agent-grpo':
        if not a.db.is_file():raise ValueError('缺少训练库，请先运行 python -m steelyard.setup_data')
        db=connect(a.db)
        if db.execute("select count(*) from docs where split!='train'").fetchone()[0]:raise ValueError('train DB only')
    if a.extend_from:
        from .extra_pass import validate_mixed
        validate_mixed(data,db)
    elif 'grpo' in a.stage:
        validate_reviews(data,db)
    if a.reward_v2 and not a.extend_from and any(row.get('task')!=REVIEW_TASK for row in data):
        raise ValueError('V2 requires full review tasks')
    a.out.mkdir(parents=True,exist_ok=True)
    lr=a.lr or {'cpt':5e-5,'sft':1e-4}.get(a.stage,5e-6)
    save(a.out/'settings.json',dict(arguments=json.loads(json.dumps(vars(a),default=str)),learning_rate=lr,records=len(data),device=torch.cuda.get_device_name()))
    prefix={}
    if a.one_pass:
        iterator=examples(None,data,a,rng)
        if a.finish_pass_from:prefix=load_prefix(a,iterator,validation)
    if a.extend_from:
        prefix=extend_pass(a,rng)
        iterator=examples(None,data[prefix['attempts']:],a,rng)
        policy=str(a.extend_from/'final')
    else:
        policy=str(a.finish_pass_from/f"step-{prefix['updates']}") if prefix else a.adapter
    model,tok=load_model(a.model,policy,True,not a.no_quant,a.rank)
    if a.reward_v2:
        reference,_=load_model(a.model,a.adapter,False,not a.no_quant,a.rank)
        reference.requires_grad_(False)
    optimizer=torch.optim.Adam if a.reward_v2 else torch.optim.AdamW
    opt=optimizer((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=0.)
    def save_weights(name):
        model.save_pretrained(a.out/name);tok.save_pretrained(a.out/name)
        if a.one_pass:
            from .training_state import snapshot
            folder=a.out/name
            snapshot(folder/'training_state.pt',folder,model,opt,rng,step,attempts,judge_calls)
    if a.stage=='sft':
        # Check every long trajectory before the first update. Do not silently lose the final review.
        for row in data:
            if row.get('task')=='agent_review':list(supervised(tok,row,'sft',a.length))
    if not a.one_pass:iterator=examples(tok,data,a,rng)
    start=time.monotonic()-prefix.get('elapsed_seconds',0)
    step=prefix.get('updates',0)
    attempts=prefix.get('attempts',0)
    judge_calls=prefix.get('judge_calls',0)
    if prefix:
        from .training_state import restore
        saved=Path(policy)/'training_state.pt'
        state=saved if saved.exists() else a.replayed_state
        if a.extend_from and not state:raise ValueError('Extension requires Adam and RNG state')
        restored=False
        if state:
            try:
                restore(state,Path(policy),model,opt,rng,step,attempts,judge_calls)
                restored=True
            except (ValueError,RuntimeError,KeyError,OSError) as exc:
                if state==saved:raise
                print('Replay state rejected, reinitializing Adam:',type(exc).__name__,flush=True)
                opt=optimizer((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=0.)
                set_seed(a.seed)
        save(a.out/'continuation.json',dict(source=str(a.extend_from or a.finish_pass_from),prefix=step,
             prefix_attempts=attempts,prefix_calls=judge_calls,
             adam_reset=not restored,sampler_rng_reset=not restored,reference=a.adapter))
        print('Continuing at',step,'restored Adam:',restored,flush=True)
    if a.reward_v2:
        from .grpo_v2 import request,backward_group,retry_judge
        from threading import Lock
        lock=Lock()
        batch=[]
        opt.zero_grad(set_to_none=True)
        from collections import Counter
        skips=Counter(prefix.get('skipped',{}))
        generated=prefix.get('generated_tokens',0)
        prompt_tokens=prefix.get('judge_input_tokens',0)
        completion_tokens=prefix.get('judge_output_tokens',0)
        std_total=prefix.get('mean_reward_std',0.)*attempts
        def one_request(messages):
            nonlocal judge_calls,prompt_tokens,completion_tokens
            with lock:
                if judge_calls>=a.max_judge_calls:raise RuntimeError('Judge request budget reached')
                judge_calls+=1
            result,usage=request(messages,a.judge)
            with lock:
                prompt_tokens+=usage.get('prompt_tokens',0)
                completion_tokens+=usage.get('completion_tokens',0)
            return result,usage
        def grade(messages):
            return retry_judge(one_request,messages,a.finance,delays=(3,10,30,60,120))
    def judge(q,x,y):
        nonlocal judge_calls
        verdict,usage=compare(q,x,y,a.judge)
        judge_calls+=1+int('verification' in verdict)
        return verdict,usage
    multiplier=a.groups_per_update if a.reward_v2 else 1
    if validation and not prefix:validation.check(0,model,tok,save_weights)
    max_attempts=len(data) if a.one_pass else max(20,a.steps*6)*multiplier
    with (a.out/'train.jsonl').open('a',encoding='utf-8') as logfile:
        while step<a.steps and attempts<max_attempts:
            if a.minutes and time.monotonic()-start>=60*a.minutes:break
            if ('grpo' in a.stage and a.max_judge_calls is not None
                    and judge_calls+calls_per_group(a)*(multiplier-len(batch) if a.reward_v2 else 1)>a.max_judge_calls):
                print('Judge request budget reached.')
                break
            attempts+=1
            if 'grpo' not in a.stage:
                batch,counts=supervised_batch(iterator,a.accum,a.stage)
                metrics=supervised_step(model,batch,opt)
                metrics.update(counts)
            else:
                job=next(iterator)
                traj,match=play_group(model,tok,job,a,db,rng,grade if a.reward_v2 else judge)
                if a.extend_from:match['task']=job['task']
                match.update(judge=a.judge,judge_calls_total=judge_calls)
                rewards,answers=match['rewards'],match['candidates']
                save(a.out/'arena'/f'{attempts:06d}.json',match)
                if a.reward_v2:
                    generated+=match['generated_tokens']
                    std_total+=match['reward_std']
                    details=dict(reward_std=match['reward_std'],generated_tokens=match['generated_tokens'],
                                 judge_calls_total=judge_calls)
                    if match['skip_reason']:
                        skips[match['skip_reason']]+=1
                        item=dict(attempt=attempts,id=job['id'],status=match['skip_reason'],**details)
                        logfile.write(dump(item)+'\n');logfile.flush();print(dump(item),flush=True)
                        continue
                    part=backward_group(model,reference,traj,rewards,a.temperature,a.kl_beta,multiplier)
                    batch.append(part)
                    save(a.out/'groups'/f'{attempts:06d}.json',dict(**part,**details,attempt=attempts))
                    if len(batch)<multiplier:
                        print(dump(dict(attempt=attempts,accumulated=len(batch),**details)),flush=True)
                        continue
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    metrics=dict(loss=sum(x['loss'] for x in batch)/multiplier,
                                 kl=sum(x['kl'] for x in batch)/multiplier,
                                 grad_norm=float(norm),groups=multiplier,**details)
                    batch.clear()
                else:
                    metrics=policy_step(model,traj,rewards,opt,a.temperature,a.iterations)
                if metrics is None:
                    logfile.write(dump(dict(attempt=attempts,id=job['id'],status='no_preference',truncated=sum(x['truncated'] for x in answers)))+'\n')
                    logfile.flush();continue
                metrics['rewards']=rewards
            step+=1
            item=dict(step=step,attempt=attempts,elapsed_seconds=round(time.monotonic()-start,3),
                peak_vram_mb=round(torch.cuda.max_memory_allocated()/2**20,1),**metrics)
            print(dump(item),flush=True);logfile.write(dump(item)+'\n');logfile.flush()
            if step%a.save_every==0 or step==a.steps//2 or a.extend_from:save_weights(f'step-{step}')
            if validation and step<a.steps:validation.check(step,model,tok,save_weights)
    if db:db.close()
    if a.reward_v2:
        stats=dict(update_rate=step*multiplier/attempts if attempts else 0,skipped=dict(skips),
                   incomplete_batch=len(batch),groups_per_update=multiplier,
                   mean_reward_std=std_total/attempts if attempts else 0,
                   generated_tokens=generated,judge_input_tokens=prompt_tokens,
                   judge_output_tokens=completion_tokens,
                   generated_tokens_per_update=generated/step if step else None,
                   judge_tokens_per_update=(prompt_tokens+completion_tokens)/step if step else None)
        save(a.out/'reward_summary.json',dict(updates=step,attempts=attempts,judge_calls=judge_calls,**stats))
    if not step: raise RuntimeError('zero updates; inspect arena decisions/lengths')
    save_weights('final')
    if a.one_pass:
        ids=[read(a.out/'arena'/f'{i:06d}.json')['id'] for i in range(1,attempts+1)]
        expected={row['id'] for row in data}
        save(a.out/'coverage.json',dict(attempts=attempts,unique=len(set(ids)),updates=step,
             missing=sorted(expected-set(ids)),order=ids))
        if set(ids)!=expected or len(ids)!=len(expected):
            raise RuntimeError('Incomplete single pass; see coverage.json')
    extra={}
    if a.reward_v2:extra.update(stats)
    if validation:
        validation.check(step,model,tok,save_weights,last=True)
        extra.update(validation_seconds=validation.seconds,evaluations=len(validation.history))
    if 'grpo' in a.stage:extra.update(judge=a.judge,judge_calls=judge_calls)
    save(a.out/'summary.json',dict(updates=step,attempts=attempts,elapsed_seconds=time.monotonic()-start,requested=a.steps,**extra))
    if a.one_pass:print(f'Full pass: {attempts} distinct questions, {step} updates.')
    elif step<a.steps:print('Early stop: time, attempt or judge budget. Check summary.json.')
    if a.selection_judge:
        from .pick import pick
        result=pick(a.out,a.selection_judge,seed=a.seed,max_calls=a.max_selection_calls,online=True)
        print(dump(result),flush=True)
    elif validation:
        print('已保留验证轨迹及各步权重。可用 python -m steelyard.pick --run',a.out,'预览选权重流程。')
if __name__=='__main__':main()
