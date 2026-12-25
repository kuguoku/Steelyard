"""Cheap, deterministic diagnostics for review checkpoints. Not a semantic judge.

Only visible structured references count. A numeric match is page-local evidence
of a value, not proof that a causal claim or a reporting basis is correct.
"""
import json
import re
import unicodedata
from decimal import Decimal

from .agent import REF
from .api import parse_json
from .tools import calculate


_MONEY = {'元': 1, '千元': 1000, '万元': 10**4, '百万元': 10**6,
          '亿元': 10**8, '万亿元': 10**12, '亿': 10**8, '万': 10**4}
_NUMBER = r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
_CLAIM = re.compile(r'(?<![\d.])(' + _NUMBER + r')'
                    r'(万亿元|亿元|百万元|万元|千元|元/股|元|%|个?百分点|pcts?|pp|倍|[亿万](?![股吨人户件台家套辆瓶只个平方米千册头箱片升]))',
                    re.I)
_DOWN = re.compile(r'(?:下滑|下降|回落|减少|降低|收缩|下行|收窄|降|减|下跌|下挫|同比负增长|负|'
                   r'降幅(?:仅|相对较小,|[大小]于[一-鿿]{1,8}的)?(?:达到|达|为)?)(?:约|了)?$')
_LOSS = re.compile(r'(?:亏损|净流出|损失|减值分别|财务费用[^,。]{0,18}转为净收益)(?:却)?(?:由|从)?'
                   r'(?:上年|上期|\d{4}年)?的?(?:分别[为达]?|达)?(?:[\d,.]+[亿万]?元[、和]?)?'
                   r'(?:额|为|达|仍|高|小幅|扩大至|收窄至|升至|降至|约)*$')
_REFS = re.compile(r'(?:'+REF+r')(?:[\s、,，]*(?:'+REF+r'))*')
_TERMS = {
    '扣非归母净利润': r'扣非(?:后)?(?:归母)?(?:净利润|净利|利润)?',
    '归母净利润': r'归母(?:净利润|净利|利润|净?亏损)|归属于上市公司股东的净利润',
    '营业收入': r'营收|营业收入',
    '经营现金流净额': r'经营(?:活动产生的)?(?:性)?(?:现金流(?:量)?净额|净现金流|现金净流[入出])',
    '资产总计': r'总资产|资产总计',
    '负债合计': r'总负债|负债合计',
    '资产负债率': r'资产负债率|负债率',
    '毛利率': r'毛利率',
    '净利率': r'净利率',
}
_TERMS.update({k:k for k in ('营业成本','营业利润','应收账款','存货','研发费用','货币资金','投资现金流净额',
                               '筹资现金流净额','基本每股收益','加权ROE','合并净利润')})
_LABEL = re.compile('|'.join(f'(?P<{k}>{v})' for k,v in _TERMS.items()))
_RATIO = {'gross_margin':'毛利率', 'net_margin':'净利率', 'debt_ratio':'资产负债率'}
_DRIVER = re.compile(r'结构|产品|客户|订单|销量|量价|单价|原料|原材料|价格|产能|需求|费用|减值|成本|回款|应收|库存|存货|周转|渠道|运费|采购|税费|研发|汇兑')
_EFFECT = re.compile(r'营收|收入|毛利|利润|盈利|净利|现金|亏损|费用率|周转率|偿债|净流[入出]')
_CAUSE = re.compile(r'主因|主要系|由于|受益|源于|带动|推动|拉动|拖累|压缩|侵蚀|导致|影响|抵消|挤压|支撑|归因|贡献|推高|抬升|放大')
_CONDITION = re.compile(r'若|一旦|如果|风险|取决于|需关注|需跟踪|仍需|留意')


def _normalize(text):
    line = unicodedata.normalize('NFKC', text).replace('−','-')
    line = re.sub(r'(?<!\d) | (?!\d)', '', re.sub(r'\s+', ' ', line))
    return re.sub(r'(?<=%)-(?=\d)', '至', line)


def _quantity(number, unit, prefix=''):
    """Canonical magnitude and half the last reported digit, rounded in the stated unit."""
    value = Decimal(number.replace(',',''))
    if not value.is_finite():
        raise ValueError('invalid amount')
    if _DOWN.search(prefix) or (unit in _MONEY and _LOSS.search(prefix)):
        value = -abs(value)
    scale = _MONEY.get(unit, 1)
    kind = '元' if unit in _MONEY else '百分点' if unit.lower() in ('个百分点','pct','pcts','pp') else unit
    if unit == '元' and '每股' in prefix[-15:]:
        kind = '元/股'
    tolerance = Decimal('0.5').scaleb(value.as_tuple().exponent) * scale
    tail = re.split(r'[,;。|]|(?:%|元|百分点)的',prefix)[-1][-36:]
    labels = list(_LABEL.finditer(tail))
    pair = len(labels)>=2 and '分别' in tail and not _CLAIM.search(tail.split('分别')[-1])
    key = labels[-2 if pair else -1].lastgroup if labels else None
    return kind, value * scale, tolerance, key


_CURRENCY = r'(万亿元|亿元|百万元|万元|千元|元)'
_AMOUNT = re.compile(r'收入|成本|金额|利润|资产|负债|现金|费用|余额|支出|流量|款项|损[益失]|收益|补助|合计|影响额|减值')


def _anchored_unit(lines, anchors):
    """A clipped table can inherit a unit only from an exact, same-year named metric."""
    candidates = set()
    for line in lines:
        if not line.startswith('|'):
            break
        cells = line.split('|')
        key = _LABEL.search(cells[1])
        if not key:
            continue
        raw = next((v for v in cells[2:] if v), '')
        if not re.fullmatch(_NUMBER,raw):
            continue
        amount = Decimal(raw.replace(',',''))
        if amount:
            candidates.update(unit for unit in ('元','千元','万元','百万元','亿元')
                              if (key.lastgroup,amount*_MONEY[unit]) in anchors)
    return candidates.pop() if len(candidates)==1 else None


def _text_values(text, anchors):
    """Respect printed table units, including per-column overrides and markdown's blank first cell."""
    printed, headers = None, []
    lines = [_normalize(raw) for raw in text.splitlines()]
    for index,line in enumerate(lines):
        unit = re.search(r'单位[:(]?(?:人民币)?'+_CURRENCY, line)
        if unit:
            printed = unit[1]
        if not line.startswith('|'):
            for m in _CLAIM.finditer(line):
                yield _quantity(m[1], m[2], line[:m.start()])
            continue
        if not index or not lines[index-1].startswith('|') or unit:
            scale = printed or _anchored_unit(lines[index:],anchors)
            headers = []
        cells = line[1:].removesuffix('|').split('|')
        if not re.search(r'\|[+-]?\d+(?:[,.%]|\|)',line) and re.search(r'[%率]|本期|上年|本年|收入|成本|元/|每股|金额',line):
            headers = cells
        if not headers and len(cells) in (4,6) and all(re.fullmatch(_NUMBER,c) for c in cells[1:]):
            # Verify growth against both visible periods, without assuming a currency scale.
            a,b,v = (Decimal(c.replace(',','')) for c in (cells[1],cells[2 if len(cells)==4 else 3],cells[-1]))
            if b > 0 and abs((a-b)/b*100-v) <= Decimal('0.005'):
                yield _quantity(cells[-1],'%',cells[0]+':')
        for i,cell in enumerate(cells[1:],1):
            heading = headers[i] if i < len(headers) else ''
            context = cells[0] + heading
            # "毛利率比上年增减" is a change of rate, even when the column is printed as %.
            pct = '百分点' if re.search(r'毛利率.*(?:增减|同比|变动)',heading) else '%'
            compact = cell.replace(' ','')
            if re.fullmatch(_NUMBER+r'%?',compact):
                cell = compact
            for m in _CLAIM.finditer(cell):
                yield _quantity(m[1],pct if m[2]=='%' else m[2],context+':'+cell[:m.start()])
            if cell.startswith('(') and cell.endswith(')'):
                cell = '-' + cell[1:-1]
            if scale and re.fullmatch(_NUMBER+r'/[一-鿿]+',cell):
                yield _quantity(cell.split('/')[0],scale,context+':')
            if not re.fullmatch(_NUMBER,cell):
                continue
            row_unit = re.search(r'[(,]'+_CURRENCY+r'[)/]',context)
            if '每股收益' in heading:
                kind = '元/股'
            elif re.search(r'%|比例|占比|比重|同比增减|同比增长',heading):
                kind = pct
            elif row_unit:
                kind = row_unit[1]
            elif _AMOUNT.search(context):
                kind = scale or '未标单位'
            else:
                continue
            yield _quantity(cell,kind,context+':')


def _evidence(initial, trace):
    """Index exact tool returns. Ignore model actions, free-form evidence strings and error replies."""
    known, extra, values = set(), set(), []
    seen, good, drivers = set(), 0, {}

    def add_facts(rows):
        refs = set()
        for row in rows:
            ref = row.get('ref','')
            if not re.fullmatch(REF, ref):
                continue
            value = _quantity(str(row['value']), row['unit'], row['key'])
            refs.add(ref)
            values.append(({ref},value))
        return refs

    if '\n已提取的当期指标\n' in initial:
        known.update(add_facts(json.loads(initial.rsplit('\n已提取的当期指标\n',1)[1])))
    anchors = {(q[3],q[1]) for _,q in values if q[0]=='元' and q[3]}
    year = next(iter(known),'')[1:5]
    for entry in trace:
        start = len(values)
        passages = []
        try:
            action = parse_json(entry['action'])
            name, args = action['tool'], action.get('args',{})
            key = json.dumps([name,args],sort_keys=True)
            if not isinstance(args,dict) or key in seen:
                continue
            seen.add(key)
            result = json.loads(entry['result'])
            if not result:
                continue
            if name == 'get_toc':
                if all('section' in r and 'page' in r for r in result):
                    good += 1
                continue
            if name in ('read_section','search_report','search_history'):
                for row in result:
                    if re.fullmatch(REF,row['ref']) and row['text'].strip():
                        passages.append((row['ref'],row['text']))
                        values.append(({row['ref']}, None))
                        same_year = row['ref'][1:5] == year
                        values.extend(({row['ref']},q) for q in _text_values(row['text'],anchors if same_year else set()))
            elif name == 'get_financial_metrics':
                for rows in result.values():
                    add_facts(rows)
            elif name == 'calculate' and result['op'] == args['op']:
                a, b = result['inputs']
                if a['unit'] != b['unit'] or not all(re.fullmatch(REF,r['ref']) for r in (a,b)):
                    raise ValueError('invalid inputs')
                refs = add_facts([a,b])
                op = result['op']
                periods = max(1, int(a['ref'][1:5])-int(b['ref'][1:5]))
                calc = calculate(op,a['value'],b['value'],periods)
                if (calc['unit'] != result['result']['unit'] or
                    Decimal(calc['value']) != Decimal(str(result['result']['value']))):
                    raise ValueError('inconsistent result')
                unit = calc['unit']
                if unit == '原单位':
                    unit = a['unit']
                    if unit == '%':
                        unit = '百分点'
                values.append((refs, _quantity(calc['value'],unit,_RATIO.get(op,args.get('metric','')))))
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, RecursionError):
            del values[start:]
            continue
        if len(values) > start:
            good += 1
            for ref, text in passages:
                drivers.setdefault(ref,set()).update(_DRIVER.findall(text))
            extra.update(ref for refs,_ in values[start:] for ref in refs)
    return known | extra, extra, [(refs,q) for refs,q in values if q], good, drivers


def _statements(answer):
    """Bind numbers to the next citation cluster in their own sentence, never the whole report."""
    text = re.sub(r'([。!?！？])([ \t]*)('+_REFS.pattern+r')',r'\3\1',answer)
    for sentence in re.split(r'[。!?！？\n]',text):
        offset, prefix = 0,set()
        for m in _REFS.finditer(sentence):
            clause = sentence[offset:m.start()].strip()
            refs = set(re.findall(REF,m[0]))
            if clause:
                yield clause, refs | prefix
                prefix = set()
            else:
                prefix = refs
            offset = m.end()
        if sentence[offset:].strip():
            yield sentence[offset:].strip(), prefix


def _matching_pages(claim, refs, facts):
    kind, value, tolerance, label = claim
    for pages, (unit,observed,_,key) in facts:
        if not pages <= refs or kind != unit or (key and label and key != label):
            continue
        if (value > 0) != (observed > 0) or (value < 0) != (observed < 0):
            continue
        if abs(value - observed) <= tolerance:
            return pages
    return set()


def _unverified_reason(claim, refs, facts):
    if not refs:
        return 'missing_citation'
    kind, value, tolerance, _ = claim
    if kind=='元' and any(pages <= refs and unit=='未标单位' and
                          any(abs(value-observed*scale)<=tolerance for scale in set(_MONEY.values()))
                          for pages,(unit,observed,_,_) in facts):
        return 'missing_table_unit'
    return 'no_direct_match'


def score_report(report, initial, *, truncated=False):
    """Score a completed review on a 0–100 scale, with inspectable evidence checks."""
    answer = report.get('answer','').strip()
    trace = report.get('trace',[])
    known, extra, facts, good, drivers = _evidence(initial, trace)
    cited = set(re.findall(REF,answer))
    invalid = sorted((cited-known) | set(report.get('invalid_refs',[])))
    valid = bool(cited and not invalid and report.get('valid_citations',True))
    success = good/len(trace) if trace else 0.
    checks, supported, spans, used = [],set(),[],set()
    mechanism = risk = False
    for text, refs in _statements(answer):
        text = _normalize(text).strip(',;、')
        if text:
            spans.append(text)
        terms = set(_DRIVER.findall(text))
        if terms and _EFFECT.search(text):
            if _CAUSE.search(text) and not _CONDITION.search(text):
                linked = {ref for ref in refs if terms & drivers.get(ref,set())}
                mechanism |= bool(linked)
                used.update(linked)
            risk |= bool(_CONDITION.search(text))
        for m in _CLAIM.finditer(text):
            claim = _quantity(m[1],m[2],text[:m.start()])
            pages = _matching_pages(claim,refs,facts)
            if pages:
                supported.add(claim[:2])
                used.update(pages)
            check = dict(claim=m[0],refs=sorted(refs),supported=bool(pages))
            if not pages:
                check['reason'] = _unverified_reason(claim,refs,facts)
            checks.append(check)
    missing = [c for c in checks if not c['supported']]
    n = len(checks)
    ratio = (n-len(missing))/n if n else 0.
    unique = len(set(spans))/max(1,len(spans))
    body = re.sub(r'(?m)^#{1,6}\s+.*$', '', re.sub(REF,'',answer))
    substance = (len(re.findall('[一-鿿]',body)) >= 14 and _EFFECT.search(body) and (n or mechanism)
                 and (mechanism or re.search(r'[。!?！？；;，\n]|(?<!\d),(?!\d)',body)))
    completed = bool(substance and valid and not truncated and not report.get('truncated'))
    grounded = valid and bool(used & extra)
    parts = dict(citations=15*int(valid), numbers=40*ratio*min(len(supported)/3,1),
                 tool_use=15*success*int(grounded), mechanism=20*int(mechanism), risk=10*int(risk))
    raw = sum(parts.values()) * unique
    score = min(raw, 30+70*ratio, 100 if mechanism else 55) if completed else 0.
    return dict(score=round(score,2), completed=completed, citation_valid=valid,
                number_support=round(ratio,4), tool_success=round(success,4),
                multistep=bool(good>=2 and extra), tool_calls=len(trace),successful_tools=good,
                number_count=n, supported_count=n-len(missing), unsupported_numbers=missing,
                number_checks=checks, invalid_refs=invalid, used_refs=sorted(used), parts=parts,
                analysis_signals=dict(mechanism=mechanism,risk=risk,uses_tool_page=grounded,
                                      unique_clause_ratio=round(unique,4)))
