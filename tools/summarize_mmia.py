#!/usr/bin/env python3
"""Summarize MMIA and MI-FGSM scores after validating the reference pairs."""
import argparse
import numpy as np
import pandas as pd

THRESHOLDS = {'lfw_pairs': 0.306555, 'celeba_pairs': 0.293804}
PAIR_COLUMNS = ['row_id', 'img1', 'img2', 'dataset', 'attack_type']
ATTACKS = ('MMIA', 'MI_FGSM')


def summarize(scores, pairs):
    required = PAIR_COLUMNS + ['attacker_model', 'objective', 'source_lambda', 'Facenet512_clean']
    required += [f'Facenet512_{attack}_SM_adv' for attack in ATTACKS]
    missing_scores = set(required) - set(scores.columns)
    missing_pairs = set(PAIR_COLUMNS) - set(pairs.columns)
    if missing_scores or missing_pairs:
        raise ValueError(f'Missing score columns: {sorted(missing_scores)}; pair columns: {sorted(missing_pairs)}')
    if len(pairs) != 20 or pairs.row_id.nunique() != 20 or len(scores) != 20 or scores.row_id.nunique() != 20:
        raise ValueError('Expected 20 unique pairs in each CSV')
    expected = pairs[PAIR_COLUMNS].sort_values('row_id').reset_index(drop=True)
    actual = scores[PAIR_COLUMNS].sort_values('row_id').reset_index(drop=True)
    if not actual.equals(expected):
        raise ValueError('Score rows do not match the supplied pair manifest')
    if not scores.attack_type.isin(['impersonation_attack', 'dodging_attack']).all():
        raise ValueError('Unknown attack type')
    thresholds = scores.dataset.map(THRESHOLDS)
    if thresholds.isna().any():
        raise ValueError('Unknown dataset')
    if not scores.attacker_model.eq('Facenet512').all() or not scores.objective.eq('facesm').all():
        raise ValueError('Expected Facenet512 attacker and FaceSM objective')
    if not np.isclose(pd.to_numeric(scores.source_lambda, errors='coerce'), 0.20).all():
        raise ValueError('Expected source lambda 0.20')
    score_columns = ['Facenet512_clean'] + [f'Facenet512_{attack}_SM_adv' for attack in ATTACKS]
    values = scores[score_columns].apply(pd.to_numeric, errors='coerce').to_numpy()
    if not np.isfinite(values).all() or (np.abs(values) > 1.0001).any():
        raise ValueError('Missing, non-finite or invalid cosine scores')
    impersonation = scores.attack_type.eq('impersonation_attack')
    for attack in ATTACKS:
        adv = pd.to_numeric(scores[f'Facenet512_{attack}_SM_adv'])
        clean = pd.to_numeric(scores.Facenet512_clean)
        breach = ((adv >= thresholds) & impersonation) | ((adv < thresholds) & ~impersonation)
        impact = (adv - clean).where(impersonation, clean - adv)
        print(attack)
        groups = [('overall', scores.index)]
        groups += [(f'dataset={x}', scores.index[scores.dataset == x]) for x in sorted(THRESHOLDS)]
        groups += [(f'goal={x}', scores.index[scores.attack_type == x]) for x in ('dodging_attack', 'impersonation_attack')]
        for label, group in groups:
            print(f'  {label}: {int(breach.loc[group].sum())}/{len(group)}; mean impact {impact.loc[group].mean():.6f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', help='Evaluator output CSV')
    parser.add_argument('--pairs-csv', required=True, help='Original fixed 20-pair CSV used for generation')
    args = parser.parse_args()
    try:
        summarize(pd.read_csv(args.scores), pd.read_csv(args.pairs_csv))
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
