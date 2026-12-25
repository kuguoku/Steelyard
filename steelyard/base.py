import csv, json, re, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT/'data'
PACK = ROOT.parent/'NLP_FINAL_training_handoff_pack'
AUDIT = PACK/'06_manifests_and_audits'
MD = PACK/'03_RAG_and_SFT_lossless_md'

def rows(name):
    with (AUDIT/name).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def stream(p):
    with Path(p).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def dump(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False)

def save(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(dump(obj)+'\n',encoding='utf-8')
    tmp.replace(p)

def write_rows(p,seq):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        for x in seq:
            f.write(dump(x)+'\n')
    tmp.replace(p)

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def clean(s):
    return re.sub(r'\s+','',str(s)).replace(',','').replace('，','').replace('−','-')

def train_reports():
    forbidden=set((AUDIT/'val_test_company_blacklist.txt').read_text(encoding='utf-8-sig').split())
    bad=set(read(PACK/'05_CFQA_leak_free'/'cfqa_clean_summary.json')['train']['wrong_code_list'])
    for r in rows('reports.csv'):
        if r['split']=='train' and r['company_code'] not in forbidden|bad and r['verify_status']=='ok':
            yield r

def md_path(r):
    return MD/r['split']/(Path(r['local_pdf']).stem+'.md')
