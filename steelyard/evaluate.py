"""Greedy full-report validation or separate external evaluation. No online judge."""
import argparse
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
import random
import sqlite3
import sys

from . import agent
from .base import DATA, digest, dump, read, save, stream
from .model import decode, load_model, render
from .review import BASIC_KEYS, REVIEW_QUERY, ReviewTools

EXTERNAL_DB = DATA / 'external.sqlite'


def _external_order(records, forbidden):
    """Round-robin across the three indices, preserving the manifest order within each."""
    groups = {k: [] for k in ('000300', '000905', '000852')}
    seen, membership = set(), {}
    for row in records:
        code, year, index = row['code'], row['year'], row['index_id']
        if (row['split'] != 'external' or code in forbidden or index not in groups
                or membership.setdefault(code,index) != index or not 2021 <= year <= 2025
                or row['doc_id'] != f'{code}_{year}_ar' or row['doc_id'] in seen):
            raise ValueError('外部年报清单异常或与训练、验证公司重合 ' + row['doc_id'])
        seen.add(row['doc_id'])
        if year == 2025:
            groups[index].append({k: row[k] for k in ('doc_id','code','year','split','name','index_id')})
    if len(seen) != 150 or len(membership) != 30 or any(len(g) != 10 for g in groups.values()):
        raise ValueError('外部评测需要每个指数 10 家公司，每家 2021–2025 年报齐全')
    return [case for triple in zip(*groups.values()) for case in triple]


def _archive_exclusions():
    """Restore the original full data package and exclude all training sources."""
    from .setup_data import FILES, SNAPSHOTS, restore
    manifest = read(SNAPSHOTS / 'manifest.json')
    for name in FILES:
        restore(SNAPSHOTS/(Path(name).name+'.xz'), DATA/name, manifest[name], False)
    forbidden = {r['code'] for r in stream(DATA/'analysts_v2/pairs500.jsonl')}
    for path in (DATA/'ready').glob('*.jsonl'):
        for r in stream(path):
            forbidden.update((r.get('code'),(r.get('doc_id') or '').split('_')[0]))
    with closing(sqlite3.connect((DATA/'ready/train.sqlite').as_uri()+'?mode=ro',uri=True)) as train:
        forbidden.update(r[0] for r in train.execute('SELECT DISTINCT code FROM docs'))
    return forbidden


def _check_rebuilt(records, quality):
    """Match each locally indexed document to its filing and extraction audit."""
    with closing(sqlite3.connect(EXTERNAL_DB.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        docs = {row[0]:row[1:] for row in db.execute(
            'SELECT id,code,year,name,published,source,pages,'
            '(SELECT COUNT(*) FROM facts WHERE doc=docs.id) FROM docs')}
    for r in records:
        ident = r['doc_id']
        q = quality[ident]
        if docs[ident] != (r['code'], r['year'], r['name'], r['published'],
                           r['member'], q['pages'], q['facts']):
            raise ValueError('Local index differs from the filing manifest or audit: '+ident)


def training_firms():
    """Verify both public lists and count firms shared by the branches only once."""
    firms = set()
    for name, count, expected in (
        ('train_firms.json', 303, 'e21c37e7f4013a794e572350e3d3cd8828b6231c4672db5ad6c03d3f645155b5'),
        ('cpt_firms.json', 300, '74e530bc22f1e70d41d4edd96f9cf68c0a8545bb0b70077dfe543926455e4757'),
    ):
        codes = read(DATA / name)
        if (not isinstance(codes, list) or len(codes) != count
                or any(not isinstance(c, str) or len(c) != 6 or not c.isdigit() for c in codes)
                or digest(''.join(sorted(codes))) != expected):
            raise ValueError('Invalid training firm list: ' + name)
        firms.update(codes)
    if len(firms) != 344:
        raise ValueError('Unexpected training firm count')
    return firms


def ensure_external():
    """Verify either the full archive or an index rebuilt from the 150 original PDFs."""
    from .devset import load_cases
    from .setup_data import SNAPSHOTS, check_database
    forbidden = {r['code'] for r in load_cases()}
    archived = (SNAPSHOTS / 'manifest.json').is_file()
    if archived:
        forbidden.update(_archive_exclusions())
    else:
        if not EXTERNAL_DB.is_file():
            raise FileNotFoundError('Run python -m steelyard.history then python -m steelyard.corpus external')
        train = training_firms()
        if not forbidden.isdisjoint(train):
            raise ValueError('Overlapping training and validation firm lists')
        forbidden.update(train)
    records = list(stream(DATA/'history/reports.jsonl'))
    cases = _external_order(records, forbidden)
    check_database(EXTERNAL_DB,'external',150)
    audit = list(stream(DATA/'external_quality.jsonl'))
    quality = {r['doc_id']:r for r in audit}
    if len(audit) != len(records) or set(quality) != {r['doc_id'] for r in records}:
        raise ValueError('Expected one quality record per external filing')
    if not archived:
        _check_rebuilt(records, quality)
    for case in cases:
        info = quality[case['doc_id']]
        case['conflicting_metrics'] = sorted(info['conflicts'])
    return cases


@contextmanager
def _inference(model):
    """Keep checkpoint evaluation from changing subsequent training or rollout sampling."""
    was_training = model.training
    state = random.getstate()
    # Loading a real policy already imports torch. Lightweight test doubles need no GPU stack.
    torch = sys.modules.get('torch')
    device = getattr(model, 'device', None)
    devices = [device] if getattr(device, 'type', None) == 'cuda' else []
    rng = torch.random.fork_rng(devices=devices) if torch is not None else nullcontext()
    try:
        with rng:
            model.eval()
            yield
    finally:
        model.train(was_training)
        random.setstate(state)


def _cases(db, cases, history, split='val'):
    if split not in ('val','external') or db.execute(
            'SELECT 1 FROM docs WHERE split IS NOT ? LIMIT 1',(split,)).fetchone():
        raise ValueError(f'评测库只能含 {split} 划分的年报')
    boxes = []
    seen = set()
    for case in cases:
        if (case.get('split', 'val') != split or case['doc_id'] in seen
                or (split == 'external' and case['year'] != 2025)):
            raise ValueError('验证样本重复或划分错误')
        box = ReviewTools(db, case['code'], case['year'], history)
        doc = box.current
        if (doc['id'] != case['doc_id'] or doc['name'] != case['name']
                or doc['year'] != case['year'] or doc['code'] != case['code']):
            raise ValueError('验证样本与年报索引不一致 ' + case['doc_id'])
        seen.add(doc['id'])
        boxes.append(box)
    if not boxes:
        raise ValueError('验证样本不能为空')
    return boxes


def _report(model, tok, box, length, generation, tool_steps):
    from .eval_metrics import score_report

    initial = agent.start(box, REVIEW_QUERY, review=True)
    turns = []

    def room(messages):
        return length - generation - len(render(tok, messages, thinking=False))

    def generate(messages):
        text, (ids, cut), ended = decode(model, tok, messages, generation, thinking=False,
                                        temp=0, max_context=length)
        turns.append(dict(text=text, prompt_tokens=cut, generated_tokens=len(ids)-cut,
                          truncated=not ended))
        return text

    trajectory = agent.run(box, REVIEW_QUERY, generate, steps=tool_steps, review=True, room=room)
    truncated = any(turn['truncated'] for turn in turns)
    metrics = score_report(trajectory, initial, truncated=truncated)
    trajectory.update(generations=turns, truncated=truncated)
    doc = box.current
    return dict(code=doc['code'], year=doc['year'], name=doc['name'], doc_id=doc['id'],
                metrics=metrics, trajectory=trajectory)


def evaluate(model, tok, cases, db_path, *, history=False, length=6144, generation=1024, tool_steps=4,
             split='val'):
    """Run one independent review per company. Include failed generations in all denominators."""
    if not 0 < generation < length or tool_steps < 0:
        raise ValueError('验证需要 0 < generation < length，工具步数不得为负')
    if split == 'external' and Path(db_path).resolve() != EXTERNAL_DB.resolve():
        raise ValueError('外部评测只允许使用 data/external.sqlite')
    uri = Path(db_path).resolve(strict=True).as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        boxes = _cases(db, cases, history, split)
        with _inference(model):
            rows = [_report(model, tok, box, length, generation, tool_steps) for box in boxes]
        if split == 'external':
            for row, box, case in zip(rows, boxes, cases):
                keys = {f['key'] for f in box.facts(box.year, BASIC_KEYS)}
                row['external_quality'] = dict(index_id=case['index_id'],
                    missing_basic=sorted(set(BASIC_KEYS)-keys), conflicts=case['conflicting_metrics'])
    keys = ('score', 'completed', 'citation_valid', 'number_support', 'tool_success', 'multistep')
    summary = {key: sum(r['metrics'][key] for r in rows) / len(rows) for key in keys}
    summary['n'] = len(rows)
    summary['truncated'] = sum(r['trajectory']['truncated'] for r in rows) / len(rows)
    return dict(summary=summary, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen3-4B')
    parser.add_argument('--adapter', type=Path, help='Local adapter directory. Omit for the base model.')
    parser.add_argument('--out', type=Path, required=True, help='New JSON file for scores and traces')
    parser.add_argument('--split', choices=('val','external'), default='val',
                        help='Fixed validation cases or 30 external companies in 2025')
    parser.add_argument('--limit', type=int, help='First N cases of the chosen list')
    parser.add_argument('--history', action='store_true')
    parser.add_argument('--length', type=int, default=6144)
    parser.add_argument('--generation', type=int, default=1024)
    parser.add_argument('--tool-steps', type=int, default=4)
    parser.add_argument('--no-quant', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('请用新的 --out 路径，避免覆盖已有结果')
    if args.adapter is not None and not args.adapter.is_dir():
        parser.error('--adapter 应指定已保存的本地适配器目录')
    if not 0 < args.generation < args.length or args.tool_steps < 0:
        parser.error('invalid generation length or tool step limit')
    if args.split == 'external':
        cases, db_path = ensure_external(), EXTERNAL_DB
    else:
        from .devset import DEFAULT_DB, ensure_dev
        cases, db_path = ensure_dev(), DEFAULT_DB
    if args.limit is not None and not 1 <= args.limit <= len(cases):
        parser.error(f'--limit must be between 1 and {len(cases)}')
    adapter = str(args.adapter) if args.adapter is not None else None
    model, tok = load_model(args.model, adapter, training=False, quant=not args.no_quant)
    options = dict(history=args.history, length=args.length, generation=args.generation,
                   tool_steps=args.tool_steps)
    result = evaluate(model, tok, cases[:args.limit], db_path, split=args.split, **options)
    result['settings'] = dict(model=args.model, adapter=adapter, quant=not args.no_quant,
                              split=args.split, thinking=False, temperature=0, question=REVIEW_QUERY, **options)
    save(args.out, result)
    print(dump(result['summary']))


if __name__ == '__main__':
    main()
