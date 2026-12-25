"""Restore versioned, compressed data and verify the V2 handoff. CPU and stdlib only."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import lzma
from pathlib import Path
import sqlite3
import tempfile

from .base import DATA, digest, dump, read, stream
from .check_cpt import validate as validate_cpt
from .review import BASIC_KEYS, ReviewTools, jobs_from_topics, validate_reviews

READY = DATA / 'ready'
SNAPSHOTS = DATA / 'snapshots'
FILES = ('ready/cpt.jsonl', 'ready/train.sqlite', 'external.sqlite')


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def restore(archive, target, spec, check_only=False):
    """Unpack to a temporary file, check content, never replace a modified user copy."""
    if checksum(archive) != spec['archive_sha256']:
        raise ValueError(f'压缩数据校验失败，请核对 Git 文件 {archive}')
    if target.exists():
        if checksum(target) != spec['sha256']:
            raise ValueError(f'{target} 已改动。请另存后移走该文件，再运行初始化。')
        return
    if check_only:
        raise FileNotFoundError(f'{target} 缺失，请运行 python -m steelyard.setup_data')
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.part', delete=False) as out:
            tmp = Path(out.name)
            with lzma.open(archive, 'rb') as src:
                while block := src.read(1024 * 1024):
                    if out.tell() + len(block) > spec['bytes']:
                        raise ValueError(f'文件大小异常 {archive}')
                    out.write(block)
        if tmp.stat().st_size != spec['bytes'] or checksum(tmp) != spec['sha256']:
            raise ValueError(f'还原数据校验失败 {archive}')
        if target.exists():
            raise FileExistsError(target)
        tmp.rename(target)
        print('Restored', target.name)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def training_rows(filename, count):
    rows = list(stream(READY / filename))
    if (len(rows) != count or len({r['id'] for r in rows}) != count
            or any(r['split'] != 'train' for r in rows)):
        raise ValueError(f'训练集数量、ID 或划分有误 {filename}')
    return rows


def check_sft():
    audit = read(DATA / 'direct_v2/audit_v2.json')
    if checksum(READY / 'sft_v2.jsonl') != audit['hashes']['sft_v2.jsonl']:
        raise ValueError('SFT 文件哈希与第二版不一致')
    rows = training_rows('sft_v2.jsonl', 2250)
    turns = sum(m['role']=='assistant' for r in rows for m in r['messages'])
    if turns != 2450:
        raise ValueError('SFT 回答轮次异常')
    checks = {r['id']:r for r in stream(DATA / 'direct_v2/checks_v2.jsonl')}
    writing = [r for r in rows if r['task'] not in {'qa','tool'}]
    if {r['id'] for r in writing} != set(checks):
        raise ValueError('点评样本与审计表不匹配')
    groups = {'commentary_990':[], 'analyst_60':[]}
    for r in writing:
        check = checks[r['id']]
        evidence = r['messages'][1]['content'].split('\n证据材料\n', 1)[1]
        if (digest(evidence) != check['source_digest']
                or digest(r['messages'][2]['content']) != check['answer_digest']):
            raise ValueError('证据或点评哈希不匹配 '+r['id'])
        group = 'analyst_60' if r['task']=='券商观点短评' else 'commentary_990'
        groups[group].append(dump(r)+'\n')
    if {k:digest(''.join(v)) for k,v in groups.items()} != audit['subset_sha256']:
        raise ValueError('写作子集哈希不匹配')
    return rows


def check_database(path, split, count, reviews=None):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        if db.execute('pragma integrity_check').fetchone()[0] != 'ok':
            raise ValueError(f'SQLite 校验失败 {path}')
        docs = list(db.execute('select id, code, split from docs'))
        if len(docs) != count or any(r['split'] != split for r in docs):
            raise ValueError(f'索引数量或划分异常 {path}')
        if reviews:
            validate_reviews(reviews, db)
            for job in reviews:
                box = ReviewTools(db, job['code'], job['year'])
                if Counter(x['key'] for x in box.facts(box.year,BASIC_KEYS)) != Counter(BASIC_KEYS):
                    raise ValueError('初始指标有缺失或重复 '+job['id'])
        elif {r['id'] for r in docs} != {r['doc_id'] for r in stream(DATA / 'history/reports.jsonl')}:
            raise ValueError('演示年报清单与索引不一致')
        return {r['code'] for r in docs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true', help='只检查现有文件')
    args = ap.parse_args()
    manifest = read(SNAPSHOTS / 'manifest.json')
    for name in FILES:
        restore(SNAPSHOTS/(Path(name).name+'.xz'), DATA/name, manifest[name], args.check)
    cpt = validate_cpt()
    from .agent_sft import verify
    from .devset import ensure_dev
    sft = check_sft() + verify()
    if len({r['id'] for r in sft}) != len(sft):
        raise ValueError('SFT 数据 ID 重复')
    cases = ensure_dev(args.check)
    topics = training_rows('grpo_v2.jsonl', 200)
    reviews = training_rows('grpo_review.jsonl', 50)
    if jobs_from_topics(topics) != reviews:
        raise ValueError('整篇点评任务与专项报告集合不一致')
    train = check_database(READY/'train.sqlite', 'train', 137, reviews)
    demo = check_database(DATA/'external.sqlite', 'external', 150)
    for rows in (cpt, sft, topics, reviews):
        train.update(r['doc_id'].split('_')[0] for r in rows)
    if len(demo) != 30 or demo & train:
        raise ValueError('外部演示公司数量或划分异常')
    print(f'OK | CPT {len(cpt)} | SFT {len(sft)} | GRPO {len(topics)} + {len(reviews)}'
          f' | val {len(cases)} companies | demo {len(demo)} companies / 150 reports')


if __name__ == '__main__':
    main()
