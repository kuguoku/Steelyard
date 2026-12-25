"""Offline replay of Tables 1 and 2, training tournaments and trace comparisons.
Run with Python 3.12. Uses the original scoring functions and no network services.
"""
import itertools
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
from steelyard import arena_eval, grpo_v2, start_selection
from steelyard.base import digest, dump, read, stream
from steelyard.eval_metrics import score_report
from steelyard.evaluate import _external_order, training_firms
from steelyard.pairs import load_pairs

ROOT = Path(__file__).resolve().parent
VALID = ROOT / 'results/validation'
TEST = ROOT / 'results/test'
TRAIN = ROOT / 'results/training'
JUDGES = read(ROOT / 'environment.json')['judges']
NAMES = {'base': 'Base', 'sft': 'SFT', 'cpt_sft': 'CPT+SFT', 'arena': 'ArenaRL'}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def wlt(diffs):
    d = list(diffs)
    return '/'.join(str(sum(test(x) for x in d)) for test in
                    (lambda x: x > 0, lambda x: x < 0, lambda x: x == 0))


def check_inputs():
    """Check disjoint firms and compare the exact starting input across all models."""
    train = training_firms()
    val = {case['code'] for case in read(ROOT/'data/validation/manifest.json')['cases']}
    check(len(val) == 12 and val.isdisjoint(train), 'Training/validation split')
    roster = _external_order(stream(ROOT/'data/history/reports.jsonl'), train | val)
    cases = list(stream(ROOT/'data/test.jsonl'))
    question = read(ROOT/'config.json')['external']['question']
    for case, original in zip(cases, roster, strict=True):
        check(all(case[k] == original[k] for k in ('code','name','year','index_id','doc_id')),
              'Test roster or order changed')
        check(question in case['initial_input'], 'Task prompt changed')
    for name in NAMES:
        saved = read(TEST/(name+'.json'))
        if name == 'arena':
            expected = read(ROOT/'environment.json')['checkpoints']['ArenaRL 50']['adapter_sha256']
            check(saved['adapter_sha256'] == expected, 'Final checkpoint mismatch')
        for case, row in zip(cases, saved['rows'], strict=True):
            t = row['trajectory']
            evidence = case['initial_input'] + ''.join('\n'+s['result'] for s in t['trace'])
            check(row['doc_id'] == case['doc_id'] and evidence == t['evidence'],
                  name + ': input or tool observations changed')
    print('Verified disjoint firms and identical test inputs for all four models.')


def duel(folder, left, right, view=None):
    """Feed original verdicts in prompt order to the experiment's own pair scorer."""
    pairs = load_pairs(folder / (left+'.json'), folder / (right+'.json'))
    if folder == VALID:
        name = f'{left}_vs_{right}'
        stage = 'training_and_validation' if right == 'arena' else 'selection'
        judge = JUDGES[stage]['api_id']
        expected = {r['doc_id'] for r in read(ROOT/'data/validation/manifest.json')['cases']}
    else:
        name = f'{left}-vs-{right}-{view}'
        judge = JUDGES['external']['api_id']
        expected = {r['doc_id'] for r in stream(ROOT/'data/history/reports.jsonl')
                    if r['split'] == 'external' and r['year'] == 2025}
    check({p['id'] for p in pairs} == expected, name + ': different firms')
    raw = list(stream(folder / (name+'.jsonl')))
    check(len(raw) == 2*len(pairs), name + ': missing verdicts')
    calls = iter(enumerate(raw))

    def recorded(prompt):
        i, row = next(calls)
        doc = pairs[i//2]['id']
        key = digest(dump([judge, prompt, doc]))
        check((doc, i % 2, key) == (row['id'], row['reverse'], row['key']),
              f'{name} {doc}: prompt, order or model mismatch')
        return row['result'], row['usage']

    # A fresh output folder forces compare_pairs to score both orders from scratch.
    with TemporaryDirectory() as tmp:
        report = arena_eval.compare_pairs(pairs, Path(tmp), judge, recorded,
                                          content=view == 'text', workers=1)
    check(next(calls, None) is None, 'Unused judge response')
    return report, raw


def validation():
    models = list(start_selection.MODELS)
    reports = {}
    gaps = {}
    for a, b in itertools.combinations(models, 2):
        report, _ = duel(VALID, a, b)
        reports[a+'_vs_'+b] = report
        gaps[a, b] = [r['left']-r['right'] for r in report['rows']]
        gaps[b, a] = [-x for x in gaps[a, b]]
    print('Table 1 | W/L/T |', *models, 'overall', sep='  ')
    for a in models:
        line = ['-' if a == b else wlt(gaps[a, b]) for b in models]
        print(f'{a:12}', *(f'{s:11}' for s in line),
              wlt(x for b in models if a != b for x in gaps[a, b]))
    print('Selected by average score, then wins:', start_selection.ranking(reports)['winner'])
    head, _ = duel(VALID, 'sft362', 'arena')
    print('ArenaRL vs SFT on validation:', wlt(r['right']-r['left'] for r in head['rows']))


def tournaments():
    """Regenerate seeding, bracket and rewards using both orders of each original match."""
    tasks = {row['id'] for row in stream(ROOT/'data/ready/grpo_review.jsonl')}
    count = 0
    for row, log in zip(stream(TRAIN/'arena.jsonl'), stream(TRAIN/'arena-loss.jsonl'), strict=True):
        tasks.remove(row['id'])
        candidates = row['candidates']
        calls = iter(c for m in row['decisions'] for c in m['calls'])

        def judge(prompt):
            call = next(calls)
            data = json.loads(prompt[1]['content'])
            for label, idx in zip('AB', call['pair'], strict=True):
                check(all(candidates[idx][k] == v for k, v in data[label].items()),
                      row['id'] + ': candidate mismatch')
            return call['grades'], call['usage']

        out = grpo_v2.grade_group(row['question'], candidates, judge, workers=1)
        check(next(calls, None) is None and out['ranking'] == row['ranking']
              and out['rewards'] == log['rewards'] == row['rewards'], row['id'])
        count += 1
    check(not tasks, 'Missing training filings')
    losses = [r['loss'] for r in stream(TRAIN/'sft-loss.jsonl')]
    print(f'SFT loss (first/last 10): {mean(losses[:10]):.3f} / {mean(losses[-10:]):.3f}')
    print('Training tournaments verified against optimizer logs:', count)


def avg(xs):
    values = [Decimal(str(x)) for x in xs]
    return sum(values) / len(values)


def rounded(x):
    return str(x.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP))


def judge_cost(usage):
    """Estimated USD per external judgment using the recorded rates per million tokens."""
    details = usage['input_tokens_details']
    write = details['cache_write_tokens_details']
    short, long = write['ttl_30m_tokens'], write['ttl_12h_tokens']
    cached = details['cached_tokens']
    fresh = usage['input_tokens'] - cached - short - long
    check(fresh >= 0 and short + long == details['cache_write_tokens'], 'Invalid token usage')
    return (8*fresh + Decimal('0.4')*cached + 10*short + 20*long + 40*usage['output_tokens']) / 1_000_000


def trace_stats(model, trajectories):
    delivered = set()
    valid = calls = repeats = product = 0
    for doc, t in trajectories.items():
        if t['answer'].strip() and not t['truncated']:
            delivered.add(doc)
        steps = t['trace']
        # The initial observation ends immediately before the first tool result.
        initial = t['evidence'].split('\n'+steps[0]['result'], 1)[0] if steps else t['evidence']
        valid += score_report(t, initial)['citation_valid']
        calls += len(steps)
        repeats += sum('请避免重复调用' in step['result'] for step in steps)
        first = json.loads(steps[0]['action']) if steps else {}
        product += (first.get('tool') == 'search_report'
                    and first.get('args', {}).get('query') == '主营业务分产品')
    print(f'{NAMES[model]} | delivered {len(delivered)} | valid citations {valid} | '
          f'calls {calls} | duplicates {repeats} | product first {product}')
    return delivered


def external():
    data = {k: {r['doc_id']: r['trajectory'] for r in read(TEST/(k+'.json'))['rows']}
            for k in NAMES}
    delivered = {k: trace_stats(k, v) for k,v in data.items()}
    shared = {doc for doc, t in data['sft'].items() if t['trace'] == data['arena'][doc]['trace']}
    complete = delivered['sft'] & delivered['arena']
    subset = {}
    print('\nTable 2 | First vs second | View | W/L/T | First mean | Second mean | Difference')
    by_axis = {}
    costs = []
    cpt_gaps = {}
    for a, b in [('arena','base'), ('sft','base'), ('cpt_sft','sft'), ('arena','sft')]:
        for view in ['full','text']:
            # The original Base/SFT fixture presents Base first. Table 2 presents SFT first.
            flipped = (a, b) == ('sft','base')
            report, raw = duel(TEST, b, a, view) if flipped else duel(TEST, a, b, view)
            costs.extend(judge_cost(row['usage']) for row in raw)
            rows = report['rows']
            first, second = ('right','left') if flipped else ('left','right')
            ma, mb = (avg(r[k] for r in rows) for k in (first, second))
            d = {r['id']: round(r[first]-r[second], 5) for r in rows}
            pair = f'{NAMES[a]} vs {NAMES[b]}'
            print(f'{pair:17} {view:5} {wlt(d.values()):9} {rounded(ma):>9} {rounded(mb):>12} {rounded(ma-mb):>11}')
            if (a, b) == ('arena','sft'):
                subset[view] = rounded(avg(d[doc] for doc in complete))
                if view == 'text':
                    same_text_view = {doc:d[doc] for doc in shared}
            if view == 'full' and (a,b) != ('arena','base'):
                def deltas(field):
                    for i in range(0,len(raw),2):
                        f, r = raw[i]['result'], raw[i+1]['result']
                        gap = f['A'][field]-f['B'][field]+r['B'][field]-r['A'][field]
                        yield round((-gap if flipped else gap) / 2, 5)
                if (a,b) == ('cpt_sft','sft'):
                    # Raw rubric scores precede the judge's per-order composite rounding.
                    cpt_gaps = {k:avg(deltas(k)) for k in ('overall_p','overall_a')}
                else:
                    axes = ('framework','tool_usage','coverage','relevance','accuracy','depth','clarity')
                    by_axis[pair] = {k:wlt(deltas(k)) for k in axes}
    print(f'External judge cost at recorded rates: {len(costs)} judgments, estimated USD {sum(costs):.2f}')
    print('CPT+SFT vs SFT | Full trajectory, raw mean differences | '
          f"process {cpt_gaps['overall_p']:+.3f} | writing {cpt_gaps['overall_a']:+.3f}")
    print('\nBoth delivered:',len(complete),'| ArenaRL vs SFT mean differences:',subset)
    print('Identical tool traces:',len(shared),'| ArenaRL vs SFT, text:',wlt(same_text_view.values()),
          '| Both delivered:',wlt(same_text_view[doc] for doc in shared & complete))
    for pair, values in by_axis.items():
        print('Figure 4 |',pair,'|', ' '.join(f'{k}={v}' for k,v in values.items()))


if __name__ == '__main__':
    check_inputs()
    validation()
    tournaments()
    external()
