"""Prepare the optional brokerage portion of CPT from local, paired train pages."""
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import re
import unicodedata
from decimal import Decimal
from functools import lru_cache
from .base import DATA, digest, dump, read, save, stream, train_reports, write_rows

SOURCE = DATA / 'analysts/local_sources'
META = DATA / 'analysts_v2'
READY = DATA / 'ready'
BROKERS = READY / 'cpt_analyst.jsonl'
ANNUAL = READY / 'cpt.jsonl'
LOG = META / 'cpt_sources.jsonl'
SUMMARY = META / 'cpt_audit.json'
METRICS = {'营业收入', '归母净利润', '扣非归母净利润', '经营现金流净额'}
MIN_BODY = 300
MAX_BODY = 1350
MAX_PER_DOC = 2

# Page-specific exclusions from local review. Do not guess replacements for bad figures.
REVIEW_EXCLUSIONS = {
    'AP202303291584638383': 'OCR errors in technical terms and percentages',
    'AP202303311584761244': 'R&D unit conflict and concatenated margins',
    'AP202306061590451849': 'undated contract from the following year',
    'AP202103151471986107': 'unclear growth signs and missing quarter context',
    'AP202204011556500699': 'inconsistent production and sales units',
    'AP202204191560180413': 'missing margin and sales figures',
    'AP202304101585259863': 'pending acquisition in last paragraph',
    'AP202304191585591856': 'unattributed segment share and long-term target',
    'AP202204171559786943': 'lost section between numbered paragraphs',
    'AP202304261585867960': 'truncated source and disjoint numbered sections',
    'AP202303211584440147': 'missing unit on segment revenue',
    'AP202303311584736194': 'missing unit on adjusted earnings',
    'AP202303311584750242': 'segment and consolidated gross profit mixed',
    'AP202304021585023385': 'inconsistent customer segment shares',
    'AP202303311584749182': 'segment attribution lost during excerpting',
    'AP202204131559044239': 'conflicting segment shares and ambiguous pct units',
    'AP202303241584539267': 'regional revenue differs from annual table',
    'AP202204291562297919': 'page footer embedded in prose',
    'AP202304271585925205': 'revenue growth and mix shift conflated',
    'AP202304261585858657': 'inconsistent fourth-quarter revenue in adjacent paragraphs',
    'AP202304181585534370': 'supply chain revenue differs from the annual report',
}

# Match on normalized text only. Preserve the original punctuation and signs in training.
def normalized(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', s)).upper().replace('−', '-')


TAIL = re.compile(r'^(?:盈利预测|估值与|盈利调整|投资建议|投资评级|风险因素|风险提示|主要风险|'
                  r'风险分析|风险警示|风险点|免责声明|重要声明|分析师声明|评级说明|附录|相关报告)')
RATING = re.compile(
    r'目标价|目标市值|股价|股息率|收盘价|现价|市值|市盈率|市净率|市销率|估值|评级|买入|卖出|'
    r'推荐|超配|增持|减持|中性|跑赢|跑输|强推|首次覆盖|投资要点|投资建议|风险提示|风险因素|'
    r'分析师|免责声明|风险揭示|催化剂|数据来源|资料来源|相关报告|分红预案|派息|派发|每10股|'
    r'(?<![A-Z])(?:X?P/?[EBS](?:TTM)?|EPS|PEG|DCF|EV/EBITDA|WIND)(?![A-Z])')
FORWARD = re.compile(
    r'预计|预期|预测|预告|估计|指引|快报|展望|或将|或有[所望]|未来|盼|有望|看好|可期|可望|期待|'
    r'建议|将|拟|规划|计划|明年|后年|今明|下一步|明后|下一年|下个季度|下季度|往后看|往前看|'
    r'向前看|往前展望|后续|我们|测算|推算|猜测|有待|有潜力|力争|目标为|在即|即将|调研|'
    r'维持.{0,8}(?:观点|判断)|盈利调整|上调|下调.{0,5}盈利|弹性空间|成长空间|提升空间|成长潜力|发展前景')
UNDATED = re.compile(
    r'首季|开门红|[一1]季(?:报|度)|[一1]季末|Q1|1Q(?![0-9])|首个季度|今年|本年初以来|'
    r'至今|目前|当前|近期|近日|最新|当下|年初以来|开年以来|春节后|'
    r'春节以来|开年|上周|本周|上月|本月|(?<!\d)[1-6]月\d{1,2}日')
NOISE = re.compile(r'[\[\]�□◆■●]|</?\w+|HTTP|WWW\.|UMMARY|TABLE_|%%|如图|详见图|见下表|^图\d|^表\d|'
                   r'[。]{3}|进一步。|%\d|提比|随收益于|MYOY|毛利率%|[环同]比(?:增加|增长|下降|减少|下滑|提升)[+-]?\d+\.\d+[。,;]')
REASON = re.compile(r'受益|受制|受[到限]|得益|由于|主要系|主因|主要因|主要为|主要原因|主要是|'
                    r'导致|影响|带动|拖累|拉动|驱动|贡献|来自|原因|源于|推动|得以|受.*扰动|'
                    r'受.*制约|支撑|归因|使得|反映|带来|压制|抵消|对冲|受.*所致|挤压|提振|推升|'
                    r'增厚|增长引擎|增长动力|增长点|拖累|增速放缓|结构优化|成本上升|量价|承压|摊薄|'
                    r'单[瓦吨店车]盈利|分业务|分产品|分地区|分板块|分渠道|分区域|分行业|修复|拉升|降本|增效')
FINANCE = re.compile(r'毛利|净利|费用率|利润|收入|营收|现金流|回款|盈利|成本|减值|ROE')
BULLET = re.compile(r'^[\s◆■●◎★➢·\uf0b7\u3000◇▪]+|^(?:事件(?:概述|描述|回顾)?|核心观点|报告要点|要点|'
                    r'投资要点|业绩简评|点评|事件点评|内容提要|主要观点|观点|公司公告|事项|业绩回顾)[：:]')
DISCLOSURE = re.compile(
    r'^(?:事件说明。|业绩(?:概要|总结|摘要)[：:])?[^。；;]{0,28}?(?:发布|披露|公布|公告)了?'
    r'(?:ummary)?\]?(?:20)?\d{0,2}年?(?:年报|年度报告)(?:(?:和|及|以及|与|、|暨|&)(?:20)?\d{0,2}年?'
    r'(?:[一1]季(?:报|度报告)|Q1)(?:公告)?)?[，,：:。]', re.I)
# Cut only at a punctuation boundary. Never keep the tail of a next-period sentence.
UNWANTED_END = re.compile(
    r'[，,；;](?:(?:业绩|增长|基本|整体|结果|略|低于|高于|超出|符合|不及|表现|好于|略超|差于|公司|市场|我们|此前)*预期'
    r'|(?:对应|摊薄|基本|实现|全年|每股)?EPS|(?:公司)?拟(?:向|以|每|派|分|10)|(?:公司)?(?:20)?\d{2}年?[一1]季(?:度|报))'
    r'[^。]*。$', re.I)
RESTORE = re.compile(r'^(?:公司)?(?:全年|报告期内|年内|第四季度|四季度|单四季度|Q4|4Q(?!\d))')
COVER = re.compile(r'^(?:[\u4e00-\u9fa5A-Za-z*]{1,12})?(?:发布|披露|公布)了?(?:20)?\d{2}年?(?:年度报告|年报)[。:：]?$')


@lru_cache(None)
def periods(year):
    yy = str(year)[2:]
    later = '|'.join(str(i)[2:] for i in range(year + 1, 2031))
    # Do not confuse a decimal ending in .23 or a 23% margin with fiscal 2023.
    next_year = re.compile(
        rf'(?<![\d.])20(?:{later}|[3-9]\d)(?!\d)|(?<![\d.])(?:FY)?(?:{later})(?=年|[QH]|[EA](?![A-Z])|财年|全年|'
        rf'收入|营收|归母|业绩|净利|公司|上半年|下半年|季度|[./~至—-](?:20)?(?:{later})(?!\d))|'
        rf'(?:[1-4]Q|[12]H|FY|Q[1-4]|H[12])(?:20)?(?:{later})(?!\d)')
    this_year = re.compile(rf'(?<![\d.])(?:20{yy}(?!\d)|{yy}(?=年|[QH]|全年|财年|公司|营收|收入|业绩))|'
                           rf'(?:[1-4]Q|[12]H|FY)(?:20)?{yy}(?!\d)')
    return next_year, this_year


def rejection(s, year):
    later, _ = periods(year)
    if later.search(s) or UNDATED.search(s):
        return 'period'
    if RATING.search(s):
        return 'rating'
    if FORWARD.search(s):
        return 'outlook'
    if NOISE.search(s):
        return 'noise'
    return ''


def clean_body(body, year):
    """Keep complete retrospective sentences. Require explicit re-entry after a time shift."""
    _, this_year = periods(year)
    dropped = Counter()
    in_period = True
    time_shift = False
    seen = set()
    result = []
    length = 0
    for line in body.splitlines():
        line = re.sub(r'(?<![a-zA-Z])\s+|\s+(?![a-zA-Z])', '', line.strip('\u3000 \t\ufeff'))
        line = BULLET.sub('', BULLET.sub('', line)).strip()
        line = re.sub(r'[，,]{2,}', '，', line).replace('，；','；')
        if not line or re.fullmatch(r'.{1,20}[(（]\d{6}[)）]', line):
            continue
        if TAIL.match(normalized(line)):
            dropped['tail'] += 1
            break
        part = []
        for sentence in re.split(r'(?<=[。！？])', line):
            if time_shift:
                in_period = False
                time_shift = False
            if not sentence:
                continue
            sentence = DISCLOSURE.sub('', sentence)
            if not sentence:
                continue
            if not result and not part and sentence.startswith(('同时，','其中，','另外，','此外，')):
                dropped['orphan'] += 1
                continue
            suffix = UNWANTED_END.search(sentence)
            if suffix and FINANCE.search(sentence[:suffix.start()]) and len(sentence[:suffix.start()]) > 32:
                ending = normalized(sentence[suffix.start():])
                time_shift = bool(periods(year)[0].search(ending) or UNDATED.search(ending))
                sentence = sentence[:suffix.start()] + '。'
                dropped['suffix'] += 1
            s = normalized(sentence)
            if TAIL.match(s):
                dropped['tail'] += 1
                in_period = False
                break
            reason = rejection(s, year)
            if reason:
                dropped[reason] += 1
                if reason in ('period', 'outlook', 'rating'):
                    in_period = False
                continue
            if this_year.search(s) or RESTORE.match(s):
                in_period = True
            if not in_period:
                dropped['continuation'] += 1
                continue
            if (not sentence.endswith(('。','！','？')) or COVER.fullmatch(sentence)
                    or len(s) < 7 or s in seen or s.count('(') != s.count(')')):
                dropped['fragment'] += 1
                continue
            if length + len(sentence) > MAX_BODY:
                dropped['limit'] += 1
                break
            length += len(sentence)
            seen.add(s)
            part.append(sentence)
        if part and len(''.join(part)) >= 32:
            result.append(''.join(part))
        if dropped['limit']:
            break
    # Drop a short lead that just repeats amounts and growth rates in the next paragraph.
    if len(result) >= 2 and len(result[0]) <= 120 and not REASON.search(result[0]):
        figures = lambda p: set(re.findall(r'[+-]?\d+(?:\.\d+)?(?:亿|%)', normalized(p)))
        first = figures(result[0])
        if len(first) >= 4 and first <= figures(result[1]):
            result.pop(0)
            dropped['repeat_lead'] += 1
    return result, dict(dropped)


def matched(text, facts):
    """Recheck distinct signed annual amounts *after* selection; these are not claim labels."""
    s = normalized(text).replace(',', '')
    hits = {}
    for f in facts:
        if f['key'] not in METRICS:
            continue
        value = Decimal(f['value']) / Decimal(100000000)
        if abs(value) < Decimal('0.1'):
            continue
        for precision in (3, 2, 1):
            amount = round(value, precision)
            if re.search(r'(?<![.\d-])'+re.escape(str(amount))+'亿', s):
                hits.setdefault(amount, dict(metric=f['key'], yi=str(amount), page=f['page']))
                break
    return list(hits.values())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    pairs = list(stream(META / 'pairs500.jsonl'))
    if len(pairs) != len({r['id'] for r in pairs}) or len(pairs) != len({r['sha256'] for r in pairs}):
        raise ValueError('duplicate brokerage source')
    train = {r['doc_id']: r for r in train_reports()}
    external = {x['code'] for x in stream(DATA / 'history/reports.jsonl')}
    sft = {x['id'] for x in stream(META / 'selected60.jsonl')}
    arena = {x['doc_id'] for name in ('grpo_review.jsonl','grpo_v2.jsonl') for x in stream(READY / name)}
    facts = defaultdict(list)
    for f in stream(DATA / 'train_facts.jsonl'):
        facts[f['doc']].append(f)
    audit = []
    candidates = []
    for r in pairs:
        src, doc, code, y = r['id'], r['doc_id'], r['code'], r['year']
        if not re.fullmatch('AP[0-9]+', src) or doc not in train or code in external:
            raise ValueError('not an eligible training source: ' + src)
        ref = train[doc]
        raw = read(SOURCE / (src+'.json'))
        days = (dt.date.fromisoformat(r['date']) - dt.date.fromisoformat(ref['published_at'])).days
        if (not 0 <= days <= 14 or r['annual_date'] != ref['published_at'] or
                ref['company_code'] != code or int(ref['fiscal_year']) != y or
                any(r[k] != raw[k] for k in ('id','doc_id','code','year','date','annual_date','broker','authors','url','title')) or
                digest(raw['body']) != r['sha256']):
            raise ValueError('broker page mismatch: ' + src)
        item = {k:r[k] for k in ('id','doc_id','code','year','date','broker','url','sha256')}
        audit.append(item)
        if not r['screened'] or not r['authors'] or r['mixed']:
            item['status'] = 'initial_screen'
            continue
        if src in sft or doc in arena:
            item['status'] = 'sft_source' if src in sft else 'arena_report'
            continue
        if src in REVIEW_EXCLUSIONS:
            item.update(status='source_review', issue=REVIEW_EXCLUSIONS[src])
            continue
        paragraphs, dropped = clean_body(raw['body'], y)
        body = '\n'.join(paragraphs)
        hits = matched(body, facts[doc])
        item.update(chars=len(body), dropped=dropped, matches=hits)
        if len(hits) < 2:
            item['status'] = 'amounts'
        elif len(body) < MIN_BODY or len(paragraphs) < 2:
            item['status'] = 'short'
        elif not any(REASON.search(p) and FINANCE.search(p) for p in paragraphs):
            item['status'] = 'no_driver'
        else:
            score = (min(3, sum(bool(REASON.search(p)) for p in paragraphs)), len(hits), min(len(body), 1000))
            candidates.append((score, item, body))
    selected = []
    counts = Counter()
    seen = set()
    for _, item, body in sorted(candidates, key=lambda t: t[0], reverse=True):
        doc = item['doc_id']
        keys = {normalized(s) for s in body.splitlines() if len(s) >= 50}
        if counts[doc] >= MAX_PER_DOC:
            item['status'] = 'doc_cap'
            continue
        if keys & seen:
            item['status'] = 'duplicate'
            continue
        seen.update(keys)
        counts[doc] += 1
        header = f"{train[doc]['company_name']}（{item['code']}）{item['year']}年业绩点评"
        text = header + '\n' + body
        item.update(status='kept', text_sha256=digest(text))
        selected.append(dict(id='broker-'+item['id'], source_type='broker', source_id=item['id'],
                             doc_id=doc, split='train', text=text))
    selected.sort(key=lambda r:r['source_id'])
    if not selected:
        raise ValueError('no eligible brokerage commentary')
    out = DATA / 'rebuild'
    write_rows(out / BROKERS.name, selected)
    write_rows(out / LOG.name, audit)
    kept = [r for r in audit if r['status'] == 'kept']
    annual_docs = set()
    annual_count = annual_chars = 0
    for r in stream(ANNUAL):
        if r['split'] != 'train' or r['doc_id'] not in train:
            raise ValueError('invalid annual report')
        annual_docs.add(r['doc_id'])
        annual_count += 1
        annual_chars += len(r['text'])
    result = dict(source_count=len(audit), statuses=dict(Counter(r['status'] for r in audit)),
                  brokers=len({r['broker'] for r in kept}), companies=len({r['code'] for r in kept}),
                  analyst_documents=len(counts), analyst_records=len(kept),
                  analyst_years=dict(Counter(r['year'] for r in kept)),
                  analyst_chars=sum(len(x['text']) for x in selected),
                  annual_records=annual_count, annual_documents=len(annual_docs), annual_chars=annual_chars,
                  overlap_with_annual=len(annual_docs & counts.keys()), overlap_with_arena=len(arena & counts.keys()),
                  overlap_with_sft_sources=len({x['id'] for x in kept} & sft),
                  hashes={p.name:sha(p) for p in (ANNUAL, out / BROKERS.name, out / LOG.name)})
    save(out / SUMMARY.name, result)
    if result['hashes'] != read(SUMMARY)['hashes']:
        raise ValueError('重建结果与第二版数据哈希不一致，请核对来源。')
    print(dump(result))


if __name__ == '__main__':
    if not SOURCE.is_dir() or not (DATA / 'train_facts.jsonl').is_file():
        raise SystemExit('可选重建需要原始网页和训练财务表。直接使用现成数据请运行 python -m steelyard.setup_data')
    build()
