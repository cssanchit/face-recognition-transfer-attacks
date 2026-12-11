# Preliminary 20-pair evaluation

This report evaluates the experimental face-verification adaptation described in the adjacent README. Paper: Zhang et al., [Enhancing the Transferability of Adversarial Attacks with Stealth Preservation](https://openaccess.thecvf.com/content/CVPR2024W/AdvML/html/Zhang_Enhancing_the_Transferability_of_Adversarial_Attacks_with_Stealth_Preservation_CVPRW_2024_paper.html) (CVPR 2024 Workshop).

## Setup

Base repository commit: `685b987b75fa1e6b68c2d8136ed2a795540aeec2`. The implementation in this branch adds `MMIA` to the attack registry. The input is the fixed `milestones/pairs-20.csv` from the learning repository: 10 LFW and 10 CelebA pairs, half impersonation and half dodging in each dataset. All 20 pairs generated and evaluated for each method; no failures.

Both attacks used the FaceSM objective, source weight 0.20, Facenet512 attacker and evaluator, epsilon 0.062 in the [-1,1] input scale, 5 steps and the repository preprocessing. The evaluator uses cosine similarity with thresholds 0.306555 (LFW) and 0.293804 (CelebA). Breach means similarity >= threshold for impersonation or < threshold for dodging. Impact is adversarial minus clean similarity for impersonation, and clean minus adversarial for dodging.

MMIA uses 50% spatial mask, 2 random pad/resize gradient samples per step, and momentum decay 1. The generator did not set a seed; exact MMIA results can vary. These settings and the face-verification objective differ from the paper; this is an adaptation, not a paper reproduction. Environment: Python 3.12.14, TensorFlow 2.22.0, DeepFace 0.0.106, pandas 3.1.2; CPU. Runtime was not measured.

## Results

| Method | Overall breaches | LFW | CelebA | Impersonation | Dodging | Mean impact |
|---|---:|---:|---:|---:|---:|---:|
| MMIA adaptation | 19/20 (95%) | 10/10 | 9/10 | 10/10 | 9/10 | 0.844421 |
| MI-FGSM | 20/20 (100%) | 10/10 | 10/10 | 10/10 | 10/10 | 0.953705 |

The only non-breach in this run was a CelebA dodging pair: 4/5, versus 5/5 for the other three dataset/goal groups. MI-FGSM reached 5/5 in each group. The saved images' largest observed L-infinity difference was 0.062746 after PNG quantization; a synthetic in-memory check verified both goals stay within 0.062 before saving.

The MMIA adaptation did not outperform the matched baseline on this small run. Both generation and evaluation use Facenet512, so these results do not measure cross-model transfer. A different victim and larger sample are needed before drawing conclusions about transfer or general performance. Do not infer imperceptibility from the norm alone.

## Reproduce

Use an authorized copy of the aligned crops and the learning repository's `pairs-20.csv`. From this branch, use a fresh output directory:

```bash
python experiments/generate_adversarial_examples.py \
  --input-csv /path/to/pairs-20.csv --dataset-root /path/to/dataset_extractedfaces \
  --output-root /path/to/new-output --attacker-model Facenet512 \
  --attacks MMIA,MI_FGSM --objective facesm --source-lambda 0.20
python tools/evaluate_facenet512.py \
  --input-csv /path/to/new-output/Facenet512_facesm_adv_paths.csv \
  --dataset-root /path/to/dataset_extractedfaces --output-csv /path/to/new-output/scores.csv
python tools/summarize_mmia.py /path/to/new-output/scores.csv --pairs-csv /path/to/pairs-20.csv
```

The input CSV contains relative paths. Keep generated faces, original images, scores containing private paths and dataset links private. The local output is not included in this branch.
