"""Select issuers from frozen CSI lists and parse their five local annual reports."""
import argparse, io, re, zipfile, random, hashlib, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .base import ROOT,DATA,rows,read,save,write_rows,stream

HIST=DATA/'history'
INDEXES={'000300':'沪深300','000905':'中证500','000852':'中证1000'}
YEARS=range(2021,2026)

def constituents(idx):
    import requests,xlrd
    p=HIST/'members'/(idx+'.xls')
    if not p.exists():
        url=f'https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/cons/{idx}cons.xls'
        r=requests.get(url,timeout=25)
        r.raise_for_status()
        xlrd.open_workbook(file_contents=r.content)
        p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(r.content)
    s=xlrd.open_workbook(file_contents=p.read_bytes()).sheet_by_index(0)
    assert s.nrows=={'000300':301,'000905':501,'000852':1001}[idx]
    return {str(s.cell_value(i,4)).zfill(6):(s.cell_value(i,0),s.cell_value(i,5).strip()) for i in range(1,s.nrows)}

def select(n=10):
    outside={r['company_code'] for r in rows('reports.csv')}
    outside.update(['689009','688077','603596','688529','688070','688556','688366','002215'])
    outside.add('300773')  # 2025 source fails text density check
    records={}
    for year in YEARS:
        path,=ROOT.parent.glob(f'{year}_*.zip')
        with zipfile.ZipFile(path,metadata_encoding='gbk') as z:
            for f in z.infolist():
                m=re.fullmatch(r'(\d{6})_(\d{4})_(.*?)_(.+)_(\d{4}-\d\d-\d\d)\.pdf',f.filename,re.I)
                if not m or int(m[2])!=year:continue
                code=m[1]
                if code in outside or re.search('银行|证券|保险|信托|人寿|人保|湘财股份|ST|期货|B股|H股|英文|摘要|取消|境外|退市',f.filename,re.I):continue
                if int(m[5][:4])!=year+1: continue
                records.setdefault(code,{})[year]=dict(code=code,year=year,name=m[3],published=m[5],zip=path.name,
                        member=f.filename,crc=f'{f.CRC:08x}',doc_id=f'{code}_{year}_ar',split='external')
    shortlist=[]
    blocked=set()
    # Stable seed, per-index sampling. Explicitly keep common demonstration issuers if eligible.
    preferred='600519 000858 000333 600887 000651 300750 002415 002594 600276 002475 600690 600309 600036 601318'.split()
    for idx,name in INDEXES.items():
        members=constituents(idx)
        choices=[k for k in sorted(members) if k not in blocked and len(records.get(k,{}))==5
                 and len({r['name'].replace(' ','') for r in records[k].values()})==1]
        random.Random(42).shuffle(choices)
        previous=HIST/'reports.jsonl'
        if previous.exists():
            old=[r['code'] for r in stream(previous) if r['index_id']==idx and r['year']==2025 and r['code'] in choices]
            choices=old+[k for k in choices if k not in old]
        forced=[c for c in preferred if c in choices][:3]
        picks=forced+[k for k in choices if k not in forced]
        if len(picks)<n: raise ValueError('not enough candidates')
        for code in picks[:n]:
            blocked.add(code)
            for rec in records[code].values():
                shortlist.append(dict(**rec,index=name,index_id=idx,snapshot=members[code][0]))
        print(name,members[choices[0]][0],[records[k][2025]['name'] for k in picks[:n]])
    write_rows(HIST/'reports.jsonl',shortlist)

def pdf_to_md(blob,meta):
    import pymupdf as fitz
    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)
    doc=fitz.open(stream=blob,filetype='pdf')
    text=[]; total=0
    for num,page in enumerate(doc,1):
        # Coordinate-sorted text retains horizontal row alignment, including comparative figures.
        body=page.get_text('text',sort=True)
        body='\n'.join(re.sub(r'[ \t]{2,}','  ',x.strip()) for x in body.splitlines() if x.strip())
        fitz.TOOLS.mupdf_warnings(reset=True)
        text.append(f'<!-- PAGE: {num} -->\n\n{body}\n')
        total+=len(body)
    count=len(doc)
    doc.close()
    if not count or total/count<80:raise ValueError('text density too low; inspect scan/OCR')
    h=dict(meta,pdf_pages=count,sha256=hashlib.sha256(blob).hexdigest())
    top='\n'.join(f'{k}: {v}' for k,v in h.items())
    return '---\n'+top+'\n---\n\n'+'\n'.join(text),h

def parse_one(rec):
    if not re.fullmatch(r'[0-9]{6}_[0-9]{4}_ar', rec['doc_id']):
        raise ValueError('Invalid filing ID')
    pdf=HIST/'pdf'/(rec['doc_id']+'.pdf')
    dest=HIST/'md'/(rec['doc_id']+'.md')
    info=dest.with_suffix('.json')
    cached=read(info) if info.exists() and dest.exists() else {}
    if pdf.is_file():
        blob=pdf.read_bytes()
        if f'{zlib.crc32(blob):08x}'!=rec['crc']:
            raise ValueError(f'PDF CRC-32 differs from the frozen manifest: {pdf}')
        if cached.get('crc')==rec['crc'] and cached.get('sha256')==hashlib.sha256(blob).hexdigest():
            return cached
    elif cached.get('crc')==rec['crc']:
        return cached
    else:
        archive=ROOT.parent/rec['zip']
        if not archive.is_file():
            raise FileNotFoundError(f'Provide the original {rec["member"]} at {pdf}')
        with zipfile.ZipFile(archive,metadata_encoding='gbk') as z:
            if f"{z.getinfo(rec['member']).CRC:08x}"!=rec['crc']: raise ValueError(rec['member'])
            blob=z.read(rec['member'])
    md,h=pdf_to_md(blob,rec)
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(md,encoding='utf-8')
    save(info,h)
    return h

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--select',action='store_true'); a.add_argument('--jobs',type=int,default=3)
    a.add_argument('--per-index',type=int,default=10)
    a.add_argument('--limit',type=int)
    args=a.parse_args()
    if args.select:select(args.per_index)
    recs=list(stream(HIST/'reports.jsonl'))[:args.limit]
    if recs:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for i,h in enumerate(ex.map(parse_one,recs),1):
                print(i,h['doc_id'],h['name'],h['pdf_pages'],flush=True)
