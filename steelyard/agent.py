"""A bounded tool loop shared by inference and on-policy training."""
import argparse,re,sqlite3
from pathlib import Path
from datetime import date
from .base import DATA,dump,save
from .tools import Tools,SCHEMA
from .review import BASIC_KEYS, REVIEW_QUERY, ReviewTools, review_schema
from .api import parse_json
from .corpus import connect,ingest
REF=r'\[\d{4}:p\d+\]'
def start(box,question,*,review=False):
    d=box.current
    if review:
        context=f"{d['name']}（{d['code']}）{d['year']}年。"
        if box.history:
            context+=f"可查年度{sorted(box.docs)}。"
        context+='\n'
    else:
        context=f"{d['name']} {d['code']}，当年{d['year']}。披露日{d['published']}，可用年度{sorted(box.docs)}。\n"
    return context+question+'\n已提取的当期指标\n'+dump(box.facts(box.year,BASIC_KEYS))

def _fit_observation(prefix,result,room,ending):
    """Keep a visible prefix of the observation, reserving space for a full reply."""
    def fits(s):
        return room(prefix+[dict(role='user',content='工具结果\n'+s+ending)])>=0
    if fits(result):
        return result,False
    suffix='（截断）'
    if not fits(suffix):
        return '',True
    lo,hi=0,len(result)
    while hi-lo>1:
        mid=(lo+hi)//2
        if fits(result[:mid]+suffix):lo=mid
        else:hi=mid
    return result[:lo]+suffix,True

def run(box,question,generate,steps=4,budget=6300,*,review=False,room=None):
    initial=start(box,question,review=review)
    trace=[]; evidence=initial;conversation=[];seen=set();answer='';errors=[]
    system=review_schema(box.history) if review else SCHEMA
    ending='\n请立即返回含final的JSON。'
    stop_search=False
    available=set(re.findall(REF,initial))
    for i in range(steps+1):
        force=i==steps or stop_search or (room is None and len(evidence)>budget-480)
        msgs=[dict(role='system',content=system),dict(role='user',content=initial)]+conversation
        if room is not None and room(msgs)<160:force=True
        note=ending if force else ''
        msgs[-1]=dict(msgs[-1],content=msgs[-1]['content']+note)
        content=generate(msgs)
        success=False
        try:
            obj=parse_json(content)
            if 'final' in obj and isinstance(obj['final'],str) and obj['final'].strip():
                answer=obj['final'].strip();break
            if force:break
            tool=obj['tool'];args=obj.get('args',{})
            key=dump([tool,args])
            if key in seen:raise ValueError('请避免重复调用')
            seen.add(key)
            res=box.call(tool,args)
            result=dump(res);success=True
        except (KeyError,TypeError,ValueError,IndexError,ArithmeticError) as er:
            result='操作失败，请修正或据已有材料回答。'+str(er)[:100]
            errors.append(result)
        if force:break
        action=content if review else content[:650]
        if room is not None:
            prefix=msgs+[dict(role='assistant',content=action)]
            result,stop_search=_fit_observation(prefix,result,room,ending)
            if not result:
                trace.append(dict(action=action,result=''))
                continue
        elif len(result)>budget-len(evidence):
            result=result[:max(0,budget-len(evidence))]+'（截断）'
        if success:
            available.update(re.findall(r'"ref"\s*:\s*"(\[\d{4}:p\d+\])"',result))
        trace.append(dict(action=action,result=result))
        conversation.extend([dict(role='assistant',content=action),dict(role='user',content='工具结果\n'+result)])
        evidence+='\n'+result
    cited=set(re.findall(REF,answer))
    if not review:available=set(re.findall(REF,evidence))
    ok=bool(answer and cited and cited<=available)
    return dict(answer=answer,trace=trace,evidence=evidence,valid_citations=ok,invalid_refs=sorted(cited-available),errors=errors)

def upload(db,path,code,year,published):
    from .history import pdf_to_md
    if not re.fullmatch(r'\d{6}',code):raise ValueError('股票代码应为六位数')
    date.fromisoformat(published)
    rec=dict(doc_id=f'{code}_{year}_ar',name=path.stem,code=code,year=year,
             split='external',published=published,source=path.name)
    md,meta=pdf_to_md(path.read_bytes(),rec)
    if code not in md.split('<!-- PAGE: 1 -->',1)[-1][:28000] or str(year) not in md.split('<!-- PAGE: 1 -->',1)[-1][:5000]:
        raise ValueError('请核查股票代码和年报年份')
    # Changes in this transaction are discarded on connection close.
    db.execute('BEGIN')
    old=db.execute('select id from docs where code=? and year=?',(code,year)).fetchone()
    if old:
        for t in ('facts','chunks'):db.execute(f'delete from {t} where doc=?',(old[0],))
        db.execute('delete from docs where id=?',(old[0],))
    ingest(db,meta,md)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',type=Path,default=DATA/'external.sqlite')
    p.add_argument('--code',required=True);p.add_argument('--year',type=int,required=True)
    p.add_argument('--pdf',type=Path);p.add_argument('--published');p.add_argument('--no-history',action='store_true')
    p.add_argument('--question',help='自定义专项问题，默认使用整篇年报点评任务')
    p.add_argument('--model',default='Qwen/Qwen3-4B');p.add_argument('--adapter')
    p.add_argument('--thinking',action='store_true');p.add_argument('--steps',type=int,default=4)
    p.add_argument('--offline',action='store_true',help='Only exercise tools. No LLM.')
    p.add_argument('--out',type=Path,default=Path('results/demo.json'))
    args=p.parse_args()
    if not args.db.is_file():p.error('缺少年报库，请先运行 python -m steelyard.setup_data')
    db=connect(args.db)
    try:
        if args.pdf:
            if not args.published:p.error('PDF 需要 --published YYYY-MM-DD')
            upload(db,args.pdf,args.code,args.year,args.published)
        review = args.question is None
        box = (ReviewTools if review else Tools)(db,args.code,args.year,not args.no_history)
        if args.offline:
            result={'mode':'tool_check','toc':box.call('get_toc',{}),'metrics':box.facts(box.year),
                    'hits':box.call('search_report',dict(query='经营活动产生的现金流量净额'))}
            if box.history:result['history']=box.call('search_history',dict(query='营业收入'))
            try:result['calc']=box.call('calculate',dict(op='debt_ratio'))
            except ValueError as err:result['calc']=str(err)
        else:
            from .model import load_model, decode, render
            model,tok=load_model(args.model,args.adapter,training=False)
            cap = 2048 if args.thinking else 1024
            def gen(msgs):
                return decode(model,tok,msgs,cap,args.thinking)[0]
            def room(msgs):
                return 8192 - cap - len(render(tok,msgs,args.thinking))
            result = run(box,args.question or REVIEW_QUERY,gen,args.steps,review=review,room=room)
            if result['valid_citations']:
                args.out.parent.mkdir(parents=True,exist_ok=True)
                args.out.with_suffix('.md').write_text(result['answer'],encoding='utf8')
            else:print('缺失或引用越界，未发布点评。查看 JSON 中的原始输出。')
        save(args.out,result);print(args.out)
    finally:db.close()
if __name__=='__main__':main()
