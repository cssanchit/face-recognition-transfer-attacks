# ANDA

## Contributor
- **Name:** Pranjali
- **College:** KIET Group of Institutions

## Original paper / basis
- **Title:** Strong Transferable Adversarial Attacks via Ensembled Asymptotically Normal Distribution Learning
- **Authors:** Zhengwei Fang, Rui Wang, Tao Huang, Liping Jing
- **Venue:** CVPR 2024
- **Link:** https://arxiv.org/html/2209.11964v2
- **Official implementation:** https://github.com/CLIAgroup/ANDA

## Implementation note
- Adaptation of ANDA for CNN-based face verification.
- Uses the shared face-verification embedding and optimization pipeline.
- Supports impersonation and dodging objectives, subject to the implemented configuration.

## Code location
- Shared implementation lives in [`core/transfer_attack_core.py`](../../core/transfer_attack_core.py)
- Attack registry name: `ANDA`

## Slide
- Student presentation is provided in `slides/student_presentation.pdf` when available.
