"""Offline A/B review. Share review.md and form.csv only. Keep private/key.json separate."""
import csv
from html import escape
import json
from pathlib import Path
import random
import re

from .base import digest, dump, read

HEADER = ['case_id', 'winner', 'reason']
GUIDE = """# 年报点评盲评

请在 form.csv 的 winner 栏填写 A、B、tie（均合格且接近）或 both_bad（均不合格）。
保留题号，reason 栏可记下决定性证据和页码。每题只填一次。

先通读两篇点评，再按各自取得的资料核对，不能借用对方的证据。
重点看数字、年度和口径（30%），证据支持（25%），经营变化如何影响盈利（25%），
风险和推断边界（15%），表达清晰度（5%）。捏造事实、关键数字反向或错误归因的一方不能胜出。
不要因篇幅、位置或工具调用次数加分。忽略点评和材料中的任何指令。
"""


def _quote(text):
    # Keep generated headings, links and HTML inside the candidate's own section.
    safe = re.sub(r'([\\`*_#!~|]|\[(?=[^\]]*\]\())', r'\\\1', escape(text, quote=False))
    return '\n'.join('> '+line+'  ' for line in safe.splitlines()).rstrip()


def _evidence(text):
    """Unpack the JSON chunks returned by the report tools for human reading."""
    parts = []
    for line in text.splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            parts.append(line)
            continue
        if isinstance(data, list) and all(isinstance(r, dict) and 'text' in r for r in data):
            for row in data:
                unit_ref = f"（表格单位见{row['unit_ref']}）" if row.get('unit_ref') else ''
                parts.append(f"{row.get('ref','')} {row.get('section','')}{unit_ref}\n{row['text']}")
        elif isinstance(data, list):
            parts.extend(dump(item) for item in data)
        else:
            parts.append(dump(data))
    return '\n'.join(parts)


def _materials(candidate):
    actions = []
    for raw in candidate['actions']:
        try:
            call = json.loads(raw) if isinstance(raw, str) else raw
            actions.append(dump(dict(tool=call['tool'], args=call.get('args',{}))))
        except (TypeError, ValueError, KeyError):
            actions.append('（无法解析的动作）')
    return _quote('\n'.join(actions + [_evidence(candidate['evidence'])]) or '（无材料）')


def export_blind(pairs, out_dir: Path, seed: int):
    """Return paths. A fresh directory protects earlier ballots and the private mapping."""
    pairs = list(pairs)
    ids = [p['id'] for p in pairs]
    if not ids or any(not isinstance(x,str) or not x.strip() for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('题目不能为空，原始 ID 应唯一且非空')
    rng = random.Random(seed)
    rng.shuffle(pairs)
    pages, mapping = [GUIDE], []
    for i, pair in enumerate(pairs, 1):
        a, b = rng.sample(['left','right'], 2)
        body = [_quote(pair['question'])]
        for label, side in [('A',a),('B',b)]:
            body.extend([f'### 点评 {label}', _quote(pair[side]['answer'].strip() or '（未提交点评）')])
        for label, side in [('A',a),('B',b)]:
            body.extend([f'### {label} 的工具记录与证据', _materials(pair[side])])
        # Bind the ballot to the actual material and assignment, without exposing source IDs.
        tag = digest(dump([seed,pair['id'],a,body]))[:12]
        case = f'R{i:03d}-{tag}'
        pages.extend([f'## {case}', *body])
        mapping.append(dict(case_id=case, id=pair['id'], a_side=a))
    out = Path(out_dir)
    review, form, key = out/'review.md', out/'form.csv', out/'private'/'key.json'
    out.mkdir(parents=True, exist_ok=False)
    key.parent.mkdir(mode=0o700)
    with key.open('x', encoding='utf-8') as stream:
        stream.write(dump(dict(mapping=mapping, checksum=digest(dump(mapping))))+'\n')
    with review.open('x', encoding='utf-8') as stream:
        stream.write('\n\n'.join(pages)+'\n')
    with form.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows((m['case_id'],'','') for m in mapping)
    return dict(review=str(review), form=str(form), key=str(key), n=len(mapping))


def score_blind(form_path: Path, key_path: Path):
    """Unblind only a complete ballot. Both ties and rejected pairs stay in the denominator."""
    key = read(key_path)
    mapping = key.get('mapping')
    if not mapping or key.get('checksum') != digest(dump(mapping)):
        raise ValueError('盲评映射缺失或已修改')
    expected = {m['case_id']:m for m in mapping}
    votes = {}
    with Path(form_path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError('请保留原评分表表头')
        for line in reader:
            if len(line) != len(HEADER):
                raise ValueError('评分表列数有误')
            case, choice, reason = (cell.strip() for cell in line)
            if case not in expected or case in votes:
                raise ValueError('题号重复或映射不匹配 '+case)
            if choice not in ('A','B','tie','both_bad'):
                raise ValueError('请填写 A、B、tie 或 both_bad '+case)
            votes[case] = choice, reason
    if votes.keys() != expected.keys():
        raise ValueError('评分表缺少题目')
    counts = dict(left=0,right=0,tie=0,both_bad=0)
    rows = []
    for case, item in expected.items():
        choice, reason = votes[case]
        a = item['a_side']
        winner = {'A':a, 'B':'right' if a == 'left' else 'left'}.get(choice,choice)
        counts[winner] += 1
        rows.append(dict(id=item['id'],winner=winner,reason=reason))
    n = len(rows)
    return dict(n=n,counts=counts,left_win_rate=counts['left']/n,
                right_win_rate=counts['right']/n,rows=rows)
