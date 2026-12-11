import argparse
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('scores')
a = p.parse_args()
d = pd.read_csv(a.scores)
thresholds = {'lfw_pairs': 0.306555, 'celeba_pairs': 0.293804}
if len(d) != 20 or d.row_id.nunique() != 20:
    raise SystemExit('Expected 20 unique pairs')
for attack in ('MMIA', 'MI_FGSM'):
    col = f'Facenet512_{attack}_SM_adv'
    if d[col].isna().any() or d.Facenet512_clean.isna().any():
        raise SystemExit(f'Missing scores for {attack}')
    threshold = d.dataset.map(thresholds)
    if threshold.isna().any():
        raise SystemExit('Unknown dataset')
    impersonation = d.attack_type.eq('impersonation_attack')
    breach = ((d[col] >= threshold) & impersonation) | ((d[col] < threshold) & ~impersonation)
    impact = (d[col] - d.Facenet512_clean).where(impersonation, d.Facenet512_clean - d[col])
    print(attack)
    for label, group in [('overall', d.index), *[(f'dataset={x}', d.index[d.dataset == x]) for x in sorted(d.dataset.unique())], *[(f'goal={x}', d.index[d.attack_type == x]) for x in sorted(d.attack_type.unique())]]:
        print(f'  {label}: {int(breach.loc[group].sum())}/{len(group)}; mean impact {impact.loc[group].mean():.6f}')
