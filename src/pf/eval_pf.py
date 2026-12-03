"""ATE, RTE, end-point distance, and jumps for the IEKF and PF variants.

    python pf/eval_pf.py --pf-dir ../results/pf_comparison

Run from ``src``. The IEKF baseline is ``results/iphone_zupt_raw/<name>_filter.p``
against ``data/iphone_zupt_raw/<name>.p``. PF pickles are in
``<pf-dir>/<sequence>/<tag>.p``.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch

from iphone_dataset import PhoneDataset


SEQUENCES = [
    'james_1',
    'james_3',
    'sachini_car_aligned_28102026_3',
    'sachini_car_aligned_28102026_4',
    'sachini_car_aligned_28102026_5',
]


def _arr(value):
    if torch.is_tensor(value):
        return value.detach().cpu().double().numpy()
    return np.asarray(value, dtype=np.float64)


def metrics(p, p_gt, t, rte_s=60.0, rte_step_s=10.0, jump_m=20.0):
    n = min(len(p), len(p_gt), len(t))
    p = _arr(p)[:n, :2]
    g = _arr(p_gt)[:n, :2]
    t = _arr(t)[:n]
    finite = np.isfinite(p).all(axis=1) & np.isfinite(g).all(axis=1)
    if not np.any(finite):
        return None
    err = np.full(n, np.nan)
    err[finite] = np.linalg.norm(p[finite] - g[finite], axis=1)
    ate = float(np.sqrt(np.nanmean(err ** 2)))
    end = float(err[np.where(finite)[0][-1]])
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    jumps = int(np.sum(step > jump_m))
    rte_err = []
    cursor = float(t[0])
    while cursor + rte_s <= float(t[-1]):
        i0 = int(np.searchsorted(t, cursor))
        i1 = int(np.searchsorted(t, cursor + rte_s))
        i0 = min(i0, n - 1)
        i1 = min(i1, n - 1)
        if finite[i0] and finite[i1]:
            rte_err.append(np.linalg.norm((p[i1] - p[i0]) - (g[i1] - g[i0])))
        cursor += rte_step_s
    rte = float(np.sqrt(np.mean(np.square(rte_err)))) if rte_err else float('nan')
    return ate, rte, end, jumps


def iekf_pair(repo, name):
    filt = PhoneDataset.load(os.path.join(repo, 'results', 'iphone_zupt_raw', name + '_filter.p'))
    data = PhoneDataset.load(os.path.join(repo, 'data', 'iphone_zupt_raw', name + '.p'))
    return filt['p'], data['p_gt'], data['t']


def pf_pair(pf_dir, name, tag):
    path = os.path.join(pf_dir, name, tag + '.p')
    if not os.path.isfile(path):
        return None
    saved = PhoneDataset.load(path)
    return saved['p'], saved['p_gt_map'], saved['t']


def main():
    parser = argparse.ArgumentParser(description='Compare IEKF and PF variants.')
    parser.add_argument(
        '--pf-dir', default=None,
        help='Directory of main_pf.py --out pickles. Default: results/pf_comparison.')
    args = parser.parse_args()
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    pf_dir = args.pf_dir or os.path.join(repo, 'results', 'pf_comparison')

    # Discover all PF tags from the first sequence that has results
    pf_tags = []
    for name in SEQUENCES:
        seq_dir = os.path.join(pf_dir, name)
        if os.path.isdir(seq_dir):
            pf_tags = sorted(set(
                os.path.splitext(f)[0] for f in os.listdir(seq_dir) if f.endswith('.p')
            ))
            break

    header = '{:42s} {:28s} {:>8s} {:>8s} {:>8s} {:>6s}'.format(
        'sequence', 'variant', 'ATE', 'RTE60', 'end', 'jumps')
    print(header)
    print('-' * len(header))
    for name in SEQUENCES:
        # IEKF baseline
        try:
            pair = iekf_pair(repo, name)
            scored = metrics(*pair)
            if scored:
                ate, rte, end, jumps = scored
                print('{:42s} {:28s} {:8.1f} {:8.1f} {:8.1f} {:6d}'.format(
                    name, 'iekf', ate, rte, end, jumps))
        except Exception:
            print('{:42s} {:28s} {:>8s}'.format(name, 'iekf', 'missing'))

        # PF variants
        for tag in pf_tags:
            pair = pf_pair(pf_dir, name, tag)
            if pair is None:
                print('{:42s} {:28s} {:>8s}'.format(name, tag, 'missing'))
                continue
            scored = metrics(*pair)
            if scored is None:
                print('{:42s} {:28s} {:>8s}'.format(name, tag, 'empty'))
                continue
            ate, rte, end, jumps = scored
            print('{:42s} {:28s} {:8.1f} {:8.1f} {:8.1f} {:6d}'.format(
                name, tag, ate, rte, end, jumps))
        print()


if __name__ == '__main__':
    main()
