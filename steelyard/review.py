"""Prepare one open-ended Agent GRPO question per annual filing. No network or model."""
import argparse
import sqlite3
import re
from collections import Counter
from pathlib import Path
from .base import DATA, dump, stream, write_rows
from .tools import Tools

REVIEW_TASK = '整篇业绩点评'
REVIEW_QUERY = '请阅读该公司的年度报告，以证券研究员的视角撰写一篇业绩点评，自主判断最值得讨论的经营变化及其对公司盈利能力的影响。'
BASIC_KEYS = ('营业收入','归母净利润','扣非归母净利润','经营现金流净额','负债合计','资产总计')


def review_schema(history=False):
    from .tools import REVIEW_SCHEMA
    if history:
        return REVIEW_SCHEMA
    return REVIEW_SCHEMA.replace('search_history(query,year可选)，','')+'当前只可查询本年报。'

# Physical pages verified against this training snapshot. Read the first current-year
# amount from its original row. Never change the shared specialist database.
_ROWS = {
    '688030_2022_ar': [('经营现金流净额',8,'经营活动产生的现金流量净额')],
    '003009_2022_ar': [('营业收入',10,'营业收入（元）'),('资产总计',10,'总资产（元）'),
                      ('负债合计',159,'负债合计')],
    '000417_2022_ar': [('资产总计',64,'资产总计'),('负债合计',65,'负债合计')],
    '600433_2021_ar': [('经营现金流净额',5,'经营活动产生的现金流量净额')],
    '601118_2021_ar': [('扣非归母净利润',6,'归属于上市公司股东的扣除非经常性损益的净利润'),
                      ('经营现金流净额',6,'经营活动产生的现金流量净额')],
    '688356_2021_ar': [('负债合计',118,'负债合计')],
}


class ReviewTools(Tools):
    """Make the same reviewed values available to the prompt, lookup and calculator."""
    def __init__(self, db, code, year, history=False):
        super().__init__(db,code,year,history)
        self.extra = []
        doc = self.current['id']
        if self.current['split'] != 'train':
            return
        def page(n):
            return '\n'.join(r[0] for r in db.execute(
                'SELECT text FROM chunks WHERE doc=? AND page=? ORDER BY rowid',(doc,n)))
        if doc == '600122_2022_ar' and '*ST宏图' in page(1).replace(' ',''):
            self.current['name'] = '*ST宏图'
        if doc == '603338_2022_ar' and '公司简称：浙江鼎力' in page(1).replace(' ',''):
            self.current['name'] = '浙江鼎力'
        known = {r['key'] for r in super().facts(self.year)}
        for key,p,label in _ROWS.get(doc,()):
            if key in known:
                continue
            matches = re.findall(r'^\|[ \t]*'+re.escape(label)+
                                 r'[ \t]*\|(?:[ \t]*\|)?[ \t]*(-?[\d,]+\.\d{2})[ \t]*\|',
                                 page(p), re.M)
            if len(set(matches)) != 1:
                raise ValueError(f'Please check {doc} p{p} {key}')
            self.extra.append(dict(key=key,value=matches[0].replace(',',''),unit='元',
                                   table='合并资产负债表' if p>60 else '主要会计数据',
                                   ref=f'[{self.year}:p{p}]'))

    def call(self, action, args):
        rows = super().call(action, args)
        if action in ('read_section','search_report','search_history'):
            for row in rows:
                text = row['text']
                if '|' not in text[:80]:
                    continue
                year, page = map(int, re.findall(r'\d+', row['ref']))
                sql = 'SELECT text,section FROM chunks WHERE doc=? AND page=? ORDER BY rowid'
                doc = self.year_doc(year)
                parts = [r[0] for r in self.db.execute(sql,(doc,page))]
                if parts.count(text) != 1:
                    continue
                before = parts[:parts.index(text)]
                unit = _table_unit(before) if text.startswith('|') else None
                if not unit and page > 1:
                    prior = list(self.db.execute(sql,(doc,page-1)))
                    if prior and prior[-1][1] == row['section']:
                        unit = _continued_unit([r[0] for r in prior],before,text)
                        if unit:
                            row['unit_ref'] = f'[{year}:p{page-1}]'
                if unit:
                    row['text'] = unit + '\n' + text
        return rows

    def facts(self,year,keys=None):
        rows=super().facts(year,keys)
        if int(year)==self.year:
            rows.extend(r.copy() for r in self.extra if not keys or r['key'] in keys)
        return rows


def _table_unit(previous):
    """Restore the literal scale of a split table. Stop at any prose, heading or page break."""
    for chunk in reversed(previous):
        for line in reversed(chunk.splitlines()):
            line = line.strip()
            if not line or line.startswith('|'):
                continue
            if re.fullmatch(r'单位\s*[:：]\s*(?:人民币)?(?:百万元|亿元|万元|千元|元)(?:\s*币种\s*[:：]\s*人民币)?',line):
                return line
            return None
    return None


def _continued_unit(prior, before, text):
    """Allow one page boundary for a continuous table. Never infer scale from magnitude."""
    left = '\n'.join(prior).strip().splitlines()
    right = '\n'.join(before+[text.splitlines()[0]]).strip().splitlines()
    if not text.startswith('|'):
        right.extend(text.splitlines()[1:2])
    if left and re.fullmatch(r'\d+(?:\s*/\s*\d+)?',left[-1].strip()):
        left.pop()
    if right and re.fullmatch(r'.{0,40}(?:年度报告|股份有限公司)',right[0].strip()):
        right.pop(0)
    if not left or not right or any(not s.startswith('|') for s in right):
        return None
    if left[-1].startswith('|') and left[-1].count('|') != right[0].count('|'):
        return None
    return _table_unit(left)


def jobs_from_topics(rows):
    jobs = {}
    for row in rows:
        code, year, doc = row['code'], row['year'], row['doc_id']
        if row.get('split') != 'train' or doc != f'{code}_{year}_ar':
            raise ValueError(f'Invalid training report {doc}')
        # Only identifiers cross over. No analyst hints, snippets or answer-bearing fields.
        jobs[doc] = dict(id=f'{doc}-review', split='train', task=REVIEW_TASK,
                         doc_id=doc, code=code, year=year, question=REVIEW_QUERY)
    if not jobs:
        raise ValueError('No training reports')
    return list(jobs.values())


def validate_reviews(rows, db):
    reviews = [r for r in rows if r.get('task') == REVIEW_TASK]
    if not reviews:
        return
    if db is None:
        raise ValueError('整篇点评任务需要 agent-grpo 和年报库，不能用固定证据 grpo')
    if reviews != jobs_from_topics(reviews):
        raise ValueError('整篇点评任务不得重复、夹带证据、指定分析角度或包含额外字段')
    for job in reviews:
        box = ReviewTools(db, job['code'], job['year'], False)
        doc = box.current
        if doc['split'] != 'train' or doc['id'] != job['doc_id']:
            raise ValueError(f"Report mismatch: {job['id']}")
        if not box.facts(box.year, BASIC_KEYS):
            raise ValueError(f"No starting metrics: {job['id']}")
        if not db.execute('SELECT 1 FROM chunks WHERE doc=? AND length(trim(text))>0 LIMIT 1',
                          (doc['id'],)).fetchone():
            raise ValueError(f"Missing report text: {job['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DATA/'ready/grpo_v2.jsonl')
    parser.add_argument('--db', type=Path, default=DATA/'ready/train.sqlite')
    parser.add_argument('--output', type=Path, default=DATA/'ready/grpo_review.jsonl')
    parser.add_argument('--build', action='store_true', help='Write the task file instead of just checking')
    parser.add_argument('--preview', action='store_true', help='Display the first policy prompt')
    args = parser.parse_args()
    if args.output.resolve() in {args.source.resolve(), args.db.resolve()}:
        parser.error('output must not replace the source or database')
    db = sqlite3.connect(args.db.resolve().as_uri()+'?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    try:
        if db.execute("SELECT 1 FROM docs WHERE split!='train' LIMIT 1").fetchone():
            raise ValueError('Training DB only')
        jobs = jobs_from_topics(stream(args.source))
        validate_reviews(jobs, db)
        if args.build:
            write_rows(args.output, jobs)
        if list(stream(args.output)) != jobs:
            raise ValueError('Review jobs mismatch')
        counts = Counter()
        for job in jobs:
            box = ReviewTools(db,job['code'],job['year'])
            counts[len(box.facts(box.year,BASIC_KEYS))] += 1
        print(dump(dict(reports=len(jobs),issuers=len({r['code'] for r in jobs}),
                        initial_metric_counts=counts,teacher_or_judge_calls=0)))
        if args.preview:
            from .agent import start
            r = jobs[0]
            print(review_schema())
            print(start(ReviewTools(db,r['code'],r['year']),r['question'],review=True))
    finally:
        db.close()


if __name__ == '__main__':
    main()
