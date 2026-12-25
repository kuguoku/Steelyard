"""Freeze validation trajectories and adapters. Local rules only provide diagnostics."""
import math
from pathlib import Path
import time

from .base import dump, save
from .devset import DEFAULT_DB, ensure_dev
from .evaluate import evaluate
from .review import REVIEW_QUERY

class Validation:
    def __init__(self, args, data):
        self.out = Path(args.out)
        self.every = args.eval_every
        cases = ensure_dev()
        self.cases = cases[:args.eval_limit]
        held_out = {case['code'] for case in cases}
        for row in data:
            if held_out & {row.get('code'), (row.get('doc_id') or '').split('_')[0]}:
                raise ValueError('训练数据包含验证公司 ' + row['id'])
        self.options = dict(history=args.eval_history, length=6144, generation=1024, tool_steps=4)
        self.settings = dict(model=args.model, initial_adapter=args.adapter, quant=not args.no_quant,
                             split='val', question=REVIEW_QUERY, thinking=False, temperature=0,
                             **self.options)
        self.history = []
        self.seconds = 0.

    def check(self, step, model, tok, save_weights, *, last=False):
        if not last and step % self.every:
            return
        if self.history and self.history[-1]['step'] == step:
            return
        start = time.monotonic()
        result = evaluate(model, tok, self.cases, DEFAULT_DB, **self.options)
        summary = result['summary']
        if summary['n']!=len(self.cases) or any(not math.isfinite(v) for v in summary.values()):
            raise ValueError('验证结果不完整')
        # Every candidate must remain loadable even if the judge is on another machine.
        name = f'step-{step}'
        if not (self.out/name).exists():
            save_weights(name)
        path = f'validation/step-{step:04d}.json'
        save(self.out/path,dict(step=step,settings=self.settings,**result))
        seconds = time.monotonic()-start
        self.seconds += seconds
        self.history.append(dict(step=step,summary=summary,adapter=name,report=path,seconds=round(seconds,3)))
        save(self.out/'validation/diagnostics.json',dict(checkpoints=self.history))
        print(dump(dict(validation=step,diagnostics=summary,adapter=name)),flush=True)
