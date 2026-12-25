"""Validate the handoff. With --tokenizer, replay the example without loading weights."""
import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .analyst_cpt import (ANNUAL, BROKERS, LOG, META, READY, SUMMARY, MAX_PER_DOC,
                         MIN_BODY, normalized, rejection, sha)
from .base import digest, dump, read, save, stream
from .cpt_mix import mixed_windows


def validate():
    stats = read(SUMMARY)
    for path in (ANNUAL, BROKERS, LOG):
        if sha(path) != stats['hashes'][path.name]:
            raise ValueError('data hash mismatch: ' + path.name)
    rows = list(stream(LOG))
    sources = {x['id']:x for x in rows if x['status'] == 'kept'}
    if (len(rows) != stats['source_count'] or len({r['id'] for r in rows}) != len(rows)
            or Counter(r['status'] for r in rows) != stats['statuses']):
        raise ValueError('inconsistent screening log')
    examples = list(stream(BROKERS))
    reports = list(stream(ANNUAL))
    if len(reports) != stats['annual_records'] or len(examples) != stats['analyst_records']:
        raise ValueError('bad record count')
    data = reports + examples
    if len({r['id'] for r in data}) != len(data) or any(r['split'] != 'train' for r in data):
        raise ValueError('duplicate id or non-train split')
    if len(sources) != len(examples) or set(sources) != {r['source_id'] for r in examples}:
        raise ValueError('source mismatch')
    reuse = Counter(r['doc_id'] for r in examples)
    arena = {r['doc_id'] for f in ('grpo_v2.jsonl','grpo_review.jsonl') for r in stream(READY / f)}
    sft = {r['id'] for r in stream(META / 'selected60.jsonl')}
    if max(reuse.values()) > MAX_PER_DOC or reuse.keys() & arena or sources.keys() & sft:
        raise ValueError('incompatible source reuse')
    for r in examples:
        info = sources[r['source_id']]
        head, body = r['text'].split('\n',1)
        if (r['source_type'] != 'broker' or r['doc_id'] != info['doc_id']
                or info['code'] not in head or str(info['year']) not in head
                or digest(r['text']) != info['text_sha256'] or len(body) < MIN_BODY
                or len(body.splitlines()) < 2 or len({Decimal(h['yi']) for h in info['matches']}) < 2):
            raise ValueError('broken broker record: ' + r['id'])
        for p in body.splitlines():
            if not p.endswith(('。','！','？')) or any(rejection(normalized(s), info['year'])
                                                       for s in p.split('。') if s):
                raise ValueError('check period, content or ending: ' + r['id'])
    return data


def preview(data, tokenizer):
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
    seed, limit, share, steps, accum = 42, 2048, 0.125, 100, 8
    lengths = [len(tok.encode(r['text'], add_special_tokens=False)) + 1
               for r in data if r.get('source_type') == 'broker']
    if max(lengths) > limit:
        raise ValueError('broker record split by example length')
    it = mixed_windows(tok, data, limit, share, seed)
    broker_ids, tokens, broker_tokens = set(), 0, 0
    for _ in range(steps):
        windows = 0
        for _ in range(accum):
            row, (ids, cut) = next(it)
            tokens += len(ids) - cut
            if row.get('source_type') == 'broker':
                windows += 1
                broker_ids.add(row['source_id'])
                broker_tokens += len(ids) - cut
        if windows != 1:
            raise ValueError('wrong mix in step')
    if len(broker_ids) != steps:
        raise ValueError('repeated broker in 100-step example')
    return dict(tokenizer=tokenizer.name, transformers=transformers.__version__,
                seed=seed, length=limit, steps=steps, accum=accum, broker_share=share,
                annual_windows=steps * (accum-1), broker_windows=steps, unique_broker_sources=len(broker_ids),
                target_tokens=tokens, broker_target_tokens=broker_tokens,
                broker_token_share=round(broker_tokens / tokens, 6),
                broker_min_length=min(lengths), broker_max_length=max(lengths),
                source_hashes=read(SUMMARY)['hashes'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', type=Path, help='Local Qwen3-4B tokenizer directory')
    ap.add_argument('--out', type=Path, help='Write the optional replay summary to a new JSON file')
    args = ap.parse_args()
    if args.out and (args.out.exists() or not args.tokenizer):
        ap.error('--out requires --tokenizer and a new file')
    data = validate()
    print('CPT inputs OK:', len(data))
    if args.tokenizer:
        summary = preview(data, args.tokenizer)
        print(dump(summary))
        if args.out:
            save(args.out, summary)


if __name__ == '__main__':
    main()
