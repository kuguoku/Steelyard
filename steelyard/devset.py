"""Fixed, company-held-out validation reports for checkpoint selection. No test data."""
import argparse
from contextlib import closing
from datetime import date
from decimal import Decimal
import json
import lzma
from pathlib import Path
import shutil
import sqlite3
import tempfile

from .base import DATA, PACK, clean, read, stream, train_reports
from .corpus import schema
from .review import BASIC_KEYS

DIRECTORY = DATA / 'validation'
DEFAULT_DB = DIRECTORY / 'dev.sqlite'
MANIFEST = DIRECTORY / 'manifest.json'
ARCHIVE = DIRECTORY / 'dev.sqlite.xz'
YEAR = 2022
# Frozen before scoring any model. Prefixes also mix industries and earnings patterns.
ISSUERS = (
    ('000895', '双汇发展'), ('002466', '天齐锂业'), ('300166', '东方国信'), ('600366', '宁波韵升'),
    ('600161', '天坛生物'), ('600168', '武汉控股'), ('603936', '博敏电子'), ('603833', '欧派家居'),
    ('603938', '三孚股份'), ('603789', '星光农机'), ('000012', '南玻A'), ('600116', '三峡水利'),
)


def _cases():
    return [dict(code=c, year=YEAR, doc_id=f'{c}_{YEAR}_ar', name=n) for c, n in ISSUERS]


def load_cases():
    """Return the stable evaluation order. Never inject reference answers or tool plans."""
    manifest = read(MANIFEST)
    if manifest['split'] != 'val' or manifest['cases'] != _cases():
        raise ValueError('验证公司、年份或顺序与固定清单不符')
    return manifest['cases']


def _open(path):
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    return db


def _check_overlap(cases, forbidden):
    overlap = {case['code'] for case in cases} & forbidden
    if overlap:
        raise ValueError('验证集公司与训练、演示或错码名单重合 ' + ', '.join(sorted(overlap)))


def _excluded():
    # Also catch new training inputs, including additional agent SFT files.
    codes = {r['code'] for r in stream(DATA / 'history/reports.jsonl')}
    codes.update(r['code'] for r in stream(DATA / 'analysts_v2/pairs500.jsonl'))
    for path in (DATA / 'ready').glob('*.jsonl'):
        for r in stream(path):
            if r.get('doc_id'):
                codes.add(r['doc_id'].split('_')[0])
            if r.get('code'):
                codes.add(r['code'])
    for path in (DATA / 'ready/train.sqlite', DATA / 'external.sqlite'):
        if path.is_file():
            with closing(_open(path)) as db:
                codes.update(x[0] for x in db.execute('SELECT DISTINCT code FROM docs'))
    return codes


def _verify(db, cases):
    if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
        raise ValueError('验证索引损坏')
    docs = {(d['code'], d['year']):d for d in db.execute('SELECT * FROM docs')}
    expected = {(c['code'], y) for c in cases for y in (c['year'] - 1, c['year'])}
    if set(docs) != expected:
        raise ValueError('验证库只应包含选定的当期及上一年年报')
    for table in ('chunks', 'facts'):
        if db.execute(f'SELECT 1 FROM {table} WHERE doc NOT IN (SELECT id FROM docs) LIMIT 1').fetchone():
            raise ValueError('验证库有无对应报告的记录')
    for case in cases:
        code, year = case['code'], case['year']
        curr, prev = docs[code, year], docs[code, year - 1]
        if (curr['name'] != case['name'] or curr['id'] != case['doc_id'] or
                date.fromisoformat(prev['published']) > date.fromisoformat(curr['published'])):
            raise ValueError('验证公司名称、编号或历史披露日不符 ' + code)
        for d in (curr, prev):
            doc = d['id']
            if d['split'] != 'val' or doc != f"{code}_{d['year']}_ar":
                raise ValueError('验证报告标记或编号错误 ' + doc)
            pages = {r[0] for r in db.execute('SELECT DISTINCT page FROM chunks WHERE doc=?', (doc,))}
            if not pages or pages != set(range(1, d['pages'] + 1)):
                raise ValueError('验证年报缺页 ' + doc)
            facts = {r['key']:r for r in db.execute('SELECT * FROM facts WHERE doc=?', (doc,))}
            if not set(BASIC_KEYS) <= facts.keys():
                raise ValueError('验证年报缺少初始指标 ' + doc)
            for key in BASIC_KEYS:
                f = facts[key]
                if (f['unit'] != '元' or f['factor'] != 1 or not Decimal(f['value']).is_finite()
                        or f['value'] not in clean(f['raw']) or not db.execute(
                            'SELECT 1 FROM chunks WHERE doc=? AND page=? AND instr(text,?)>0',
                            (doc, f['page'], f['raw'])).fetchone()):
                    raise ValueError(f'验证指标未能在原表定位 {doc} {key}')


def ensure_dev(check_only=False):
    """Restore the validation archive and check integrity, isolation and report coverage."""
    from .setup_data import restore
    cases = load_cases()
    _check_overlap(cases, _excluded())
    restore(ARCHIVE, DEFAULT_DB, read(MANIFEST)['database'], check_only)
    with closing(_open(DEFAULT_DB)) as db:
        _verify(db, cases)
    return cases


def build(source, out):
    """Rebuild from a val-only source and the original project handoff, never copying unused pages."""
    from .setup_data import checksum
    cases = _cases()
    qa = PACK / '05_CFQA_leak_free'
    eligible = {r['股票代码'] for r in read(qa / 'split_by_company_dev_clean.json')}
    bad = read(qa / 'cfqa_clean_summary.json')
    _check_overlap(cases, _excluded() | {r['company_code'] for r in train_reports()}
                   | set(bad['train']['wrong_code_list']) | set(bad['dev']['wrong_code_list']))
    if not all(c['code'] in eligible for c in cases):
        raise ValueError('所选公司未列入清洗后的开发集')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('请指定新的空目录，避免覆盖已有验证集')
    with tempfile.TemporaryDirectory(dir=out) as tmp, closing(_open(source)) as src:
        if src.execute("SELECT 1 FROM docs WHERE split IS NOT 'val' LIMIT 1").fetchone():
            raise ValueError('数据源应只含 val 年报')
        target = Path(tmp) / DEFAULT_DB.name
        with closing(sqlite3.connect(target)) as dst:
            dst.row_factory = sqlite3.Row
            schema(dst)
            for case in cases:
                for year in (case['year'] - 1, case['year']):
                    doc = f"{case['code']}_{year}_ar"
                    for table, key in (('docs','id'),('facts','doc'),('chunks','doc')):
                        sql = f'SELECT * FROM {table} WHERE {key}=? ORDER BY rowid'
                        cursor = src.execute(sql, (doc,))
                        marks = ','.join('?' for _ in cursor.description)
                        dst.executemany(f'INSERT INTO {table} VALUES ({marks})', cursor)
            dst.commit()
            _verify(dst, cases)
            counts = {t:dst.execute(f'SELECT count(*) FROM {t}').fetchone()[0]
                      for t in ('docs','facts','chunks')}
            counts['pages'] = dst.execute('SELECT sum(pages) FROM docs').fetchone()[0]
        archive = Path(tmp) / ARCHIVE.name
        with target.open('rb') as f, lzma.open(archive, 'wb', preset=2) as g:
            shutil.copyfileobj(f, g)
        manifest = dict(split='val', cases=cases, history_year=YEAR-1, counts=counts, database=dict(
            bytes=target.stat().st_size, sha256=checksum(target), archive_sha256=checksum(archive)))
        archive.rename(out / ARCHIVE.name)
        (out / MANIFEST.name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                         encoding='utf-8', newline='\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='Only check the restored data')
    action.add_argument('--build', type=Path, help='Optional source val.sqlite (requires the group handoff)')
    ap.add_argument('--out', type=Path, default=DATA/'rebuild/validation', help='Empty rebuild directory')
    args = ap.parse_args()
    if args.build:
        build(args.build, args.out)
        print('Validation archive created:', args.out)
    else:
        print('Validation issuers:', len(ensure_dev(args.check)))
