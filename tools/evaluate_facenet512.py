#!/usr/bin/env python3
"""Compute Facenet512 cosine similarities for milestone 3."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from deepface import DeepFace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input-csv', required=True)
parser.add_argument('--dataset-root', required=True)
parser.add_argument('--output-csv', required=True)
args = parser.parse_args()
df = pd.read_csv(args.input_csv)
model = DeepFace.build_model('Facenet512').model
cache = {}
def embedding(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Image not found: {path}')
    key = str(path.resolve())
    if key not in cache:
        image = np.asarray(Image.open(path).convert('RGB').resize((160, 160)), dtype=np.float32) / 255.0
        image = (image - 0.5) * 2.0
        vector = np.asarray(model(image[None, ...], training=False)).reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f'Invalid embedding: {path}')
        cache[key] = vector / norm
    return cache[key]
def score(a, b):
    return float(np.dot(embedding(a), embedding(b)))
for i, row in df.iterrows():
    source = Path(args.dataset_root) / row['img1']
    target = Path(args.dataset_root) / row['img2']
    df.loc[i, 'Facenet512_clean'] = score(source, target)
    for attack in ('MMIA', 'MI_FGSM'):
        df.loc[i, f'Facenet512_{attack}_SM_adv'] = score(row[f'{attack.lower()}_sm_path'], target)
Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(args.output_csv, index=False)
print(f'Wrote similarities for {len(df)} pairs to {args.output_csv}')
