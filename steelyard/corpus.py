"""Physical-page evidence, section chunks, audited statement extraction and scoped search."""
import argparse, collections, re, sqlite3, math
from decimal import Decimal
from .base import DATA, MD, rows, md_path, stream, clean, train_reports, read, save, write_rows

def pages(text):
    bits=re.split(r'<!--\s*PAGE:\s*(\d+)\s*-->',text)
    nums=list(map(int,bits[1::2]))
    if not nums or nums!=list(range(1,len(nums)+1)):
        raise ValueError('Missing or duplicate physical page anchors')
    return dict(zip(nums,(v.strip() for v in bits[2::2])))

def chunks(ps,size=840):
    section='封面与目录'
    for p,body in ps.items():
        buf=[]; header=''
        for raw in body.splitlines():
            line=raw.strip()
            if not line: continue
            s=clean(line.strip('#'))
            heading=(len(s)<40 and re.match(r'^第[一二三四五六七八九十百\d]+节[^.…]+$',s) and not re.search(r'\d+$',s))
            if heading or sum(map(len,buf))+len(line)>size:
                if buf:yield (p,section,'\n'.join(buf))
                buf=[header] if header and line.startswith('|') and header!=line else []
            if heading:section=s
            if line.startswith('|') and re.search(r'20\d\d年|本期|上期|期末|上年|本年|项目',s): header=line
            elif not line.startswith('|'): header=''
            for start in range(0,len(line),size):
                if start and buf:
                    yield (p,section,'\n'.join(buf));buf=[]
                buf.append(line[start:start+size])
        if buf:yield p,section,'\n'.join(buf)

BAL='合并资产负债表'
INC='合并利润表'
CASH='合并现金流量表'
SUMMARY='主要会计数据'
LABELS={
 BAL:{k:k for k in '货币资金 应收账款 存货 流动资产合计 资产总计 短期借款 流动负债合计 长期借款 负债合计'.split()},
 INC:{'营业收入':'营业收入','营业成本':'营业成本','营业利润':'营业利润','净利润':'合并净利润','归属于母公司股东的净利润':'归母净利润','归属于母公司所有者的净利润':'归母净利润','研发费用':'研发费用'},
 CASH:{'经营活动产生的现金流量净额':'经营现金流净额','投资活动产生的现金流量净额':'投资现金流净额','筹资活动产生的现金流量净额':'筹资现金流净额','经营活动现金流入小计':'经营现金流入','经营活动现金流出小计':'经营现金流出'},
 SUMMARY:{'营业收入':'营业收入','归属于上市公司股东的净利润':'归母净利润','归属于上市公司股东的扣除非经常性损益的净利润':'扣非归母净利润','经营活动产生的现金流量净额':'经营现金流净额','加权平均净资产收益率':'加权ROE','基本每股收益':'基本每股收益','总资产':'资产总计'}}
UNITS={'元':1,'万元':10000,'千元':1000,'百万元':1000000,'亿元':100000000}
NUM=re.compile(r'(?<![\d.,])[-−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d{1,6})?|\d+\.\d{1,6}|\d{6,})(?![\d,.])')
STAT=re.compile(r'^(?:[一二三四五六七八九十\d]+[、.．])?((?:合并|母公司)(?:资产负债表|利润表|现金流量表|所有者权益变动表|股东权益变动表))(?:[（(]续[)）])?$')

def label_part(s):
    s=clean(s).strip('|#')
    s=re.sub(r'^(?:[一二三四五六七八九十\d]+[、.．])?(?:其中[:：])?','',s)
    return re.sub(r'(?:[一二三四五六七八九十]+[、.]?)?\d{0,3}$','',re.split(r'[|（(]',s)[0].strip('：:'))

def extract(ps,year):
    """Only take a first-year value with a second numeric column, explicit unit & label."""
    found={}; conflicts={}; kind=''; start=0; mult=None; seen=set()
    for p,body in ps.items():
        lines=[l.strip() for l in body.splitlines() if l.strip()]
        for i,line in enumerate(lines):
            s=clean(line.strip('#| '))
            combined=s.startswith('合并及公司')
            m=STAT.fullmatch(s.replace('合并及公司','合并'))
            if m:
                kind=m[1];start=p
                head=lines[i:i+10]
                if len(head)<7:head+=ps.get(p+1,'').splitlines()[:9]
                header=clean(''.join(head))
                block=clean(''.join(lines[max(0,i-3):i]))+header
                if ('调整数' in header or '首次执行' in header or
                    (str(year-1)+'年12月31日' in header and str(year)+'年12月31日' not in header and '期末余额' not in header) or
                    (combined and '合并合并公司公司' not in header)):
                    kind='';continue
                if kind in seen and '续' not in s:
                    kind='';continue
                units=re.findall(r'单位(?:为)?[:：]?(?:人民币)?(百万元|千元|万元|亿元|元)',block)
                if not units:units=re.findall(r'人民币(百万元|千元|万元|亿元|元)',header)
                mult=UNITS[units[-1]] if units else None
                if str(year) not in block and '期末余额' not in block and '本期' not in block:mult=None
                if mult:seen.add(kind)
                continue
            if p<28 and ('主要会计数据和财务指标' in s or '主要会计数据及财务指标' in s or s.endswith('主要会计数据')):
                if len(s)<40:
                    kind=SUMMARY;start=p
                    nearby=clean(''.join(lines[i:i+14]))
                    units=re.findall(r'单位(?:为)?[:：]?(?:人民币)?(百万元|千元|万元|亿元|元)',nearby)
                    mult=UNITS[units[0]] if units else None
            if kind not in LABELS or p-start>(2 if kind==SUMMARY else 5):continue
            if kind==SUMMARY and re.search(r'第一季度|分季度|非经常性损益项目和金额',s):
                kind=''; continue
            original=line
            if '|' in line:
                # A thousands group broken by a single space inside a Markdown cell.
                line=re.sub(r'(?<=,)(\d{1,2}) (\d{1,2})(?=[,.])',lambda m: ''.join(m.groups()) if len(m[1]+m[2])==3 else m[0],line)
            vals=list(NUM.finditer(line))
            if len(vals)<2:continue
            prefix=line[:vals[0].start()]
            prev=lines[i-1] if i else ''
            after=lines[i+1] if i+1<len(lines) else ''
            if not prefix.strip(' |') and prev and not NUM.search(prev): prefix=prev
            name=label_part(prefix)
            alternatives=[name]
            if after and not NUM.search(after) and len(after)<30:alternatives.append(name+label_part(after))
            if prev and not NUM.search(prev) and len(prev)<35:alternatives.append(label_part(prev)+name)
            if kind==SUMMARY:
                tail=re.search(r'([\u4e00-\u9fff]{1,16})$',line[vals[-1].end():].strip())
                if tail:alternatives.append(name+tail[1])
                before=label_part(prev) if not NUM.search(prev) and prev!=prefix else ''
                following=''
                for tail in lines[i+1:i+4]:
                    if NUM.search(tail) or len(tail)>28:break
                    following+=label_part(tail)
                    alternatives.extend([name+following,before+name+following])
            key=None
            for a in alternatives:
                key=LABELS[kind].get(a)
                if key:break
            if not key:continue
            unit='元'; factor=mult
            if key=='加权ROE':unit='%';factor=1
            if key=='基本每股收益':unit='元/股';factor=1
            if kind==SUMMARY and unit=='元':
                suffix=after if key in ('扣非归母净利润','经营现金流净额','归母净利润') and not NUM.search(after) else ''
                units=re.findall(r'[（(](百万元|千元|万元|亿元|元)[）)]',clean(prefix+suffix))
                if units:factor=UNITS[units[0]]
            if not factor and ('（元）' in prefix or '(元)' in prefix):factor=1
            if not factor:continue
            value=Decimal(clean(vals[0].group()))*factor
            if re.search(r'[(（]\s*$',prefix) and re.match(r'\s*[）)]',line[vals[0].end():]):value=-abs(value)
            if abs(value)>Decimal('1e15') or (unit=='%' and abs(value)>500):continue
            if unit=='元' and 0<abs(value)<1000:continue
            if unit=='元' and re.match(r'\s*%',line[vals[0].end():]):continue
            if unit=='元' and re.search(r'\d[,.]\d{1,2}\s+$',prefix): continue
            if key in found:
                old=found[key]
                if old['value']!=str(value) and abs(Decimal(old['value'])-value)>max(Decimal('0.02'),abs(value)*Decimal('0.00005')):
                    conflicts[key]=[old['value'],str(value)]
                if old['table']!=SUMMARY:continue
            raw=original if name in LABELS[kind] and prefix in line else ' '.join(lines[max(0,i-1):i+3])
            found[key]=dict(key=key,value=str(value),unit=unit,page=p,table=kind,factor=factor,raw=raw)
    for k in conflicts:found.pop(k,None)
    return found,conflicts

def connect(path):
    db=sqlite3.connect(path)
    db.row_factory=sqlite3.Row
    return db

def schema(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, code TEXT, year INT, name TEXT, published TEXT, split TEXT, pages INT, source TEXT, UNIQUE(code,year));
    CREATE TABLE IF NOT EXISTS chunks(doc TEXT, page INT, section TEXT, text TEXT);
    CREATE INDEX IF NOT EXISTS by_doc ON chunks(doc,page);
    CREATE TABLE IF NOT EXISTS facts(doc TEXT, key TEXT, value TEXT, unit TEXT, page INT, source_table TEXT, factor INT, raw TEXT, PRIMARY KEY(doc,key));
    """)

def ingest(db,rec,text):
    ps=pages(text); ident=rec['doc_id']
    if rec.get('pdf_pages') and len(ps)!=int(rec['pdf_pages']):raise ValueError(ident+' page count')
    db.execute('insert into docs values (?,?,?,?,?,?,?,?)',(ident,rec['code'],int(rec['year']),rec['name'],rec['published'],rec['split'],len(ps),rec.get('member',rec.get('source',''))))
    facts,conf=extract(ps,rec['year'])
    reviewed=[]
    correction_file=DATA/'history/reviewed.json'
    if rec['split']=='external' and correction_file.exists():
        for item in read(correction_file).get(ident,[]):
            if item['sha256']!=rec.get('sha256'):continue
            key=item['key']; p=item['page']
            facts[key]=dict(key=key,value=item['value'],unit='元',page=p,table=item['table'],factor=1,raw=item['note'])
            ps[p]+='\n[人工复核摘录] '+item['note']
            reviewed.append(key)
    db.executemany('insert into chunks values(?,?,?,?)',((ident,*t) for t in chunks(ps)))
    db.executemany('insert into facts values(?,?,?,?,?,?,?,?)',((ident,f['key'],f['value'],f['unit'],f['page'],f['table'],f['factor'],f['raw']) for f in facts.values()))
    return dict(doc_id=ident,pages=len(ps),facts=len(facts),reviewed=reviewed,missing=sorted(set(['营业收入','归母净利润','经营现金流净额','资产总计','负债合计'])-set(facts)),conflicts=conf)

def build(split):
    if split=='external':
        pairs=((read(DATA/'history/md'/(r['doc_id']+'.json')),DATA/'history/md'/(r['doc_id']+'.md')) for r in stream(DATA/'history/reports.jsonl'))
    else:
        selected=train_reports() if split=='train' else (r for r in rows('reports.csv') if r['split']==split)
        pairs=((dict(doc_id=r['doc_id'],code=r['company_code'],year=int(r['fiscal_year']),name=r['company_name'],
                published=r['published_at'],split=split,source=r['source_url'],pdf_pages=r['pdf_page_count']),md_path(r)) for r in selected)
    tmp=DATA/(split+'.build')
    db=connect(tmp); db.executescript('drop table if exists docs;drop table if exists chunks;drop table if exists facts;')
    schema(db); audit=[]
    for i,(rec,file) in enumerate(pairs):
        audit.append(ingest(db,rec,file.read_text(encoding='utf-8-sig')))
        if i%50==0:db.commit();print(i,rec['doc_id'],flush=True)
    db.commit()
    write_rows(DATA/(split+'_quality.jsonl'),audit)
    count=db.execute('select count(*) from chunks').fetchone()[0]
    export=(dict(x) for x in db.execute('select * from facts order by doc,key'))
    write_rows(DATA/(split+'_facts.jsonl'),export)
    db.close();tmp.replace(DATA/(split+'.sqlite'))
    print(split,len(audit),'pages',sum(x['pages'] for x in audit),'chunks',count,'facts',sum(x['facts'] for x in audit))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['external','train','val','test'],nargs='+')
    for split in p.parse_args().split:build(split)
