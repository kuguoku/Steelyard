"""Deterministic CPT sampling by usable language-model windows."""
from array import array
from fractions import Fraction
import random

from .model import supervised


def split_sources(data):
    """Validate the two input sources before loading the model."""
    reports, brokers = [], []
    for row in data:
        if row.get('split') != 'train':
            raise ValueError('CPT mixing accepts only the train split')
        if 'source_type' not in row:
            reports.append(row)
        elif row['source_type'] == 'broker':
            if not row.get('source_id'):
                raise ValueError('broker CPT record requires source_id')
            brokers.append(row)
        else:
            raise ValueError(f"unknown CPT source_type: {row['source_type']!r}")
    if not reports or not brokers:
        raise ValueError('--broker-share requires both annual reports and broker records')
    return reports, brokers


def _windows(tok, rows, limit, seed, label):
    # Shuffle actual windows, including usable tails. Store token IDs compactly
    # so a full epoch need not keep millions of individual Python ints alive.
    pool = [(row, array('i', ids), cut) for row in rows
            for ids, cut in supervised(tok, row, 'cpt', limit)]
    if not pool:
        raise ValueError(f'no usable CPT windows in {label} pool')
    rng = random.Random(seed)

    def epochs():
        while True:
            rng.shuffle(pool)
            for row, ids, cut in pool:
                yield row, (ids.tolist(), cut)
    return epochs()


def mixed_windows(tok, data, limit, share, seed):
    """Yield (record, (ids, cut)) with round-half-up broker quotas per prefix."""
    if not 0 < share < 1:
        raise ValueError('broker share must be strictly between 0 and 1')
    if limit < 2:
        raise ValueError('CPT window length must be at least 2')
    reports, brokers = split_sources(data)
    annual = _windows(tok, reports, limit, seed, 'annual')
    research = _windows(tok, brokers, limit, seed + 1, 'broker')
    # Decimal input interpreted exactly, with half a window of initial credit.
    # After n draws, broker_count == floor(n * share + 1/2).
    ratio = Fraction(str(share))
    credit = ratio.denominator // 2
    while True:
        take_broker, credit = divmod(credit + ratio.numerator, ratio.denominator)
        yield next(research if take_broker else annual)
