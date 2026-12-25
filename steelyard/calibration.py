"""Offline judge controls from training examples, never scores for a trained model.

Each pair has one deliberate financial error. Only the candidates are public to
the judge. The separately returned key stays local for scoring after judging.
"""
import random

from .agent_sft import inspect_record, verify
from .review import REVIEW_QUERY, REVIEW_TASK


# Frozen report ID, original fragment, altered fragment, local explanation.
_CASES = (
    ('688418_2020_ar', '经营现金净流出扩大至0.87亿元', '经营现金净流出收窄至0.87亿元',
     '经营活动现金流净额从上年的约负5,917万元变为负8,671万元，净流出扩大[2020:p43]。'),
    ('688116_2022_ar', '留抵退税、补贴和票据保证金收回', '留抵退税、补贴和新增借款',
     '年报将新增借款列为筹资现金流的来源，经营现金流改善的原因包括收回应付票据保证金[2022:p35]。'),
    ('600499_2022_ar', '占合并净利润的73.92%', '占归母净利润的73.92%',
     '蓝科锂业投资收益占合并净利润73.92%[2022:p101]，以归母净利润42.51亿元为分母则约为90.5%[2022:p7]。'),
    ('600021_2022_ar', '上年调整后的15.36亿元', '上年调整后的15.57亿元',
     '上年原披露经营现金流净额约15.57亿元[2021:p7]，当年报告将比较期数据调整至约15.36亿元[2022:p7]。'),
    ('600416_2020_ar', '确认投资收益3.40亿元', '确认投资收益3.38亿元',
     '股权处置收益为340,208,585.36元，3.38亿元为公司全年投资收益合计的近似值[2020:p67]。'),
    ('601390_2022_ar', '毛利率回落5.12个百分点', '毛利率相对上年下降5.12%',
     '地产开发毛利率由22.19%降至17.07%，下降5.12个百分点，相对降幅约23.1%[2022:p25]。'),
    ('600061_2021_ar', '营业总收入169.36亿元', '营业总收入16.94亿元',
     '表中营业总收入16,936.09的单位为百万元，换算为169.36亿元，与财富管理收入30.36亿元占18%相符[2021:p15]。'),
    ('002326_2021_ar', '毛利额减少1.02亿元', '毛利额降至1.02亿元',
     '第三、四季度毛利额分别为5.06亿元和4.04亿元，1.02亿元是环比减少额[2021:p9]。'),
    ('603883_2022_ar', '直营门店由6129家增至7649家', '直营门店由6129家增至7824家',
     '上年末直营店6,129家[2021:p26]，当年新开1,695家、关闭175家，期末为7,649家[2022:p28]。'),
    ('603997_2022_ar', '无形资产及固定资产减值损失分别为', '固定资产及无形资产减值损失分别为',
     '无形资产减值损失约2.86亿元[2022:p227]，固定资产减值损失约2.35亿元[2022:p226]。'),
)


def calibration_pairs(seed=42):
    """Return ten same-evidence pairs and a private answer key, with five originals per side."""
    records = {row['doc_id']: row for row in verify()}
    sides = ['left', 'right'] * (len(_CASES) // 2)
    random.Random(seed).shuffle(sides)
    pairs, key = [], {}
    for (doc, original, altered, reason), side in zip(_CASES, sides, strict=True):
        row = records[doc]
        result = inspect_record(row)
        answer = result['answer']
        if answer.count(original) != 1 or altered in answer:
            raise ValueError('校准片段与原点评不匹配 ' + doc)
        other = answer.replace(original, altered, 1)
        evidence = '\n'.join([row['messages'][1]['content']] + [t['result'] for t in result['trace']])
        actions = [t['action'] for t in result['trace']]
        # Both answers pass the format and page checks. Detecting the error is the judge's job.
        pair = dict(id=doc, question=REVIEW_QUERY)
        for position in ('left', 'right'):
            pair[position] = dict(answer=answer if position == side else other,
                                  evidence=evidence, actions=actions.copy(),
                                  valid=True, truncated=False, task=REVIEW_TASK)
        pairs.append(pair)
        key[doc] = dict(winner=side, reason=reason)
    return pairs, key
