# face-recognition-transfer-attacks

A public repository of transfer-based adversarial attacks for **CNN-based face recognition / face verification**, with **FaceSM as the default objective** and vanilla available as an option.

This repository focuses on **attack code, usage instructions, paper references, and contributor attribution**. It does **not** aim to be a public benchmark leaderboard. The implementations here were adapted in a shared face-verification pipeline and are intended to help researchers and students quickly reuse, inspect, and extend transfer attacks in the face-recognition setting.


## FaceSM: the default verification objective

**FaceSM** is an objective function designed to improve the transferability of adversarial attacks on face verification systems. It combines:

- **Source separation:** explicitly reduces alignment with the original source identity while optimizing the verification score.
- **Mirror fusion:** averages L2-normalized embeddings of the original and horizontally flipped image, then renormalizes the result to form a shared representation.
- **Impersonation and dodging support:** attracts the adversarial image toward a target identity for impersonation, or reduces similarity to a genuine reference for dodging.
- **Integration with existing attacks:** changes the embedding representation and objective while retaining the attack's optimizer, iteration schedule, and perturbation budget.

FaceSM is enabled by default in the command-line runner and `run_attack` API. Use `--objective vanilla` for the conventional objective or `--objective both` for a side-by-side comparison. The source-separation weight defaults to `--source-lambda 0.20`; setting it to zero retains mirror fusion alone.

![FaceSM overview: mirror-fused embeddings and source-separated verification objectives](docs/images/facesm-overview.png)

**FaceSM overview.** Mirror fusion combines original and horizontally flipped embeddings, while source separation adds explicit repulsion from the source identity to the verification objective. Reproduced from Figure 1 of the FaceSM paper.

### Brief experimental results

The paper compares FaceSM with the conventional objective. Two tables group the same benchmark by different criteria.

- **By method and goal.** The [method table](paper/results_summary/pairwise_split_summary.csv) has 18 rows covering nine methods and two goals. Each row averages over the eligible model pairs. The largest row-level increase in breach rate was **10.48 percentage points**.
- **By model pair.** The [cross-model table](paper/results_summary/cross_model_transferability_analysis_with_attacker_victim_pairs.csv) has one row per eligible surrogate–victim model pair. The mean increase in breach rate across those 19 pairs was **6.27 percentage points**.

The component ablation found a larger contribution from mirror fusion and an additional benefit from source separation. See the [result summaries](paper/results_summary/) for the reported aggregate measurements.

For the full methodology, experimental setup, results, and analysis, please refer to our paper:

> **FaceSM: Improving Transferable Adversarial Attacks via Source-Separated and Mirror-Fused Objectives for Face Verification**
>
> Sanchit Gupta, Vishakha Agrawal, Pratishtha Jaiswal, and Ananya Jain.
>
> **Accepted for presentation at ICISS 2026.**

The [ICISS 2026 proceedings](https://link.springer.com/book/9783032496164) link opens the full Springer LNCS volume. The accompanying code and experimental material are in [`paper/`](paper/). See the [integration notes](docs/facesm.md) for setup details.

### Run with FaceSM

```bash
python -m experiments.generate_adversarial_examples \
  --input-csv /path/to/input_pairs.csv \
  --dataset-root /path/to/aligned_faces \
  --output-root /path/to/outputs \
  --attacker-model ArcFace \
  --attacks MI_FGSM,SI_NI_FGSM,BSR
```

This command uses FaceSM automatically. You can also specify `--objective facesm` explicitly. FaceSM outputs use an `_SM` suffix in directories and CSV columns; vanilla outputs retain their attack names. Supply your own face crops, pair lists, and model weights.

### Cite FaceSM

```bibtex
@misc{gupta2026facesm,
  title = {FaceSM: Improving Transferable Adversarial Attacks via Source-Separated and Mirror-Fused Objectives for Face Verification},
  author = {Gupta, Sanchit and Agrawal, Vishakha and Jaiswal, Pratishtha and Jain, Ananya},
  year = {2026},
  note = {Accepted for presentation at ICISS 2026},
  howpublished = {\url{https://github.com/cssanchit/face-recognition-transfer-attacks}}
}
```

This citation identifies the code repository. Please also cite the original papers for the methods you use. The catalog below lists the original authors and the contributors who adapted each method.

## Scope
- CNN-oriented face-recognition attack adaptations
- transfer-based adversarial attacks for embedding-based face verification
- student-contributed implementations consolidated into one reusable codebase
- per-attack documentation with original paper references and contributor credit

## Important note
Some attacks in this repository were originally proposed for **generic image classification** or **Vision Transformer settings**. The code included here reflects **CNN-side face-verification adaptations**, not necessarily exact official reproductions of the original paper implementations.

To avoid ambiguity, this repository distinguishes between:
- **original paper authors**, who proposed the method in the literature, and
- **repository implementation contributors**, who adapted or integrated a version of the attack for this CNN face-verification codebase.

## Repository layout
- `core/transfer_attack_core.py`: shared attack implementations and registry
- `core/facesm_objective.py`: mirror fusion and source-separated scores
- `paper/`: original FaceSM review code and compact result summaries
- `tests/test_facesm.py`: objective and integration tests
- `experiments/generate_adversarial_examples.py`: generic batch generation script
- `attacks/`: per-attack notes, references, contributor information, and student slide PDFs
- `docs/usage.md`: how to run the code
- `CONTRIBUTORS.md`: attack-wise contributor list

## Attack catalog

| Attack | Original paper / source | Original authors | Repository implementation / adaptation |
|---|---|---|---|
| [`PGD`](attacks/README.md) | *Towards Deep Learning Models Resistant to Adversarial Attacks* (2018) | Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, Adrian Vladu | Shared repository implementation integrated in the CNN face-verification pipeline by **Vishaka** from **Delhi University** |
| [`MI_FGSM`](attacks/README.md) | *Boosting Adversarial Attacks with Momentum* (CVPR 2018) | Yinpeng Dong, Fangzhou Liao, Tianyu Pang, Hang Su, Jun Zhu, Xiaolin Hu, Jianguo Li | Shared repository implementation integrated in the CNN face-verification pipeline by **Vishaka** from **Delhi University** |
| [`TI_FGSM`](attacks/README.md) | *Evading Defenses to Transferable Adversarial Examples by Translation-Invariant Attacks* (CVPR 2019) | Yinpeng Dong, Tianyu Pang, Hang Su, Jun Zhu | Shared repository implementation integrated in the CNN face-verification pipeline by **Ananya Jain** from **Jaypee Institute of Information Technology, Noida** |
| [`SI_NI_FGSM`](attacks/README.md) | *Nesterov Accelerated Gradient and Scale Invariance for Adversarial Attacks* (2020) | Jiadong Lin, Chuanbai Xiao, Lei Yang, Xiaoyuan Mao, Tian Xia, Tong He, Wei Yang | Shared repository implementation integrated in the CNN face-verification pipeline by **Vishaka** from **Delhi University** |
| [`MI_ADMIX_DI_TI`](attacks/README.md) | *Admix* (ICCV 2021) with DI/TI-style transfer components | Xiaosen Wang, Jiefeng Chen, Si'wei Lyu, Yisen Wang | Shared repository implementation integrated in the CNN face-verification pipeline by **Ananya Jain** from **Jaypee Institute of Information Technology, Noida** |
| [`MIG`](attacks/mig) | *Transferable Adversarial Attack for Both Vision Transformers and Convolutional Networks via Momentum Integrated Gradients* (ICCV 2023) | Wenshuo Ma, Yidong Li, Xiaofeng Jia, Wei Xu | CNN face-verification adaptation contributed by [**Lakshita Sharma**](https://github.com/slakshita04) from **Bhagwan Parshuram Institute of Technology** |
| [`ADAMSI_FGM`](attacks/adamsi_fgm) | *On the Convergence of an Adaptive Momentum Method for Adversarial Attacks* (AAAI 2024) | Yuxiao Long, Xuanyu Yi, Jinglun Xu, Yuan Wu, Xiaosen Wang | CNN face-verification adaptation contributed by **Bhumika Singh** from **SRM Institute of Science and Technology** |
| [`BPA_CNN`](attacks/bpa_cnn) | *Rethinking the Backward Propagation for Adversarial Transferability* (NeurIPS 2023) | Xiaosen Wang, Kangheng Tong, Kun He | CNN-side face-verification adaptation contributed by [**Om Singh Rawat**](https://github.com/Om-Singh-Rawat) from **IIT Delhi** |
| [`PGN`](attacks/pgn) | *Boosting Adversarial Transferability by Achieving Flat Local Maxima* (NeurIPS 2023) | Yao Ge, Yao Xiao, Weijie Huang, Xiaosen Wang, Yong Liu, Bo Han, Jiang Bian, Chunhua Shen | CNN face-verification adaptation contributed by [**Chidroopa Kanaparthy**](https://github.com/Chidroopakanaparthy) from **Maharaja Agrasen Institute of Technology (MAIT)** |
| [`BSR`](attacks/bsr) | *Boosting Adversarial Transferability by Block Shuffle and Rotation* (CVPR 2024) | Kunyu Wang, Xuanran He, Wenxuan Wang, Xiaosen Wang | Face-verification adaptation contributed by [**Chirag Sharma**](https://github.com/chiraagsharma24) from **IIIT Vadodara** |
| [`ANDA`](attacks/anda) | *[Strong Transferable Adversarial Attacks via Ensembled Asymptotically Normal Distribution Learning](https://openaccess.thecvf.com/content/CVPR2024/papers/Fang_Strong_Transferable_Adversarial_Attacks_via_Ensembled_Asymptotically_Normal_Distribution_Learning_CVPR_2024_paper.pdf)* (CVPR 2024) | Zhengwei Fang, Rui Wang, Tao Huang, Liping Jing | CNN face-verification adaptation contributed by [**Pranjali Nagpal**](https://github.com/Pranjali-Nagpal) from **KIET Group of Institutions** |
| [`DECOWA`](attacks/decowa) | *Boosting Adversarial Transferability across Model Genus by Deformation-Constrained Warping* (AAAI 2024) | Jiayi Lin, Chuanbai Xiao, Chao Ma, Jie Zhang, Qiong Cao, Xiaosen Wang | Face-verification adaptation contributed by [**Om Singh Rawat**](https://github.com/Om-Singh-Rawat) from **IIT Delhi** |
| [`SIA_MI_TI`](attacks/sia_mi_ti) | *Structure Invariant Transformation for better Adversarial Transferability* (ICCV 2023) | Xiaosen Wang, Zeliang Zhang, Jianping Zhang | CNN face-verification adaptation contributed by [**Janhavi Kishor**](https://github.com/Janhavi187) from **SRM University** |
| [`SIA`](attacks/sia) | *Structure Invariant Transformation for better Adversarial Transferability* (ICCV 2023) | Xiaosen Wang, Zeliang Zhang, Jianping Zhang | CNN face-verification adaptation contributed by [**Aditi Raj**](https://github.com/aditiraj2006) from **IGDTUW** |
| [`OPS`](attacks/ops) | *Boosting Adversarial Transferability through Augmentation in Hypothesis Space* (CVPR 2025) | Yu Guo, Weiquan Liu, Qingshan Xu, Shijun Zheng, Shujun Huang, Yu Zang, Siqi Shen, Chenglu Wen, Cheng Wang | Face-verification adaptation contributed by [**Kkartik Aggarwal**](https://github.com/skigeek16) from **Delhi Technological University (DTU)** |
| [`ATT_CNN`](attacks/att_cnn) | *Boosting the Transferability of Adversarial Attack on Vision Transformer with Adaptive Token Tuning* (NeurIPS 2024) | Di Ming, Peng Ren, Yunlong Wang, Xin Feng | CNN-side adaptation inspired by the original ATT method, contributed by [**Keshav Raj**](https://github.com/keshavraj220507) from **IIIT Delhi** |
| [`ATT_CNN_PATCH`](attacks/att_cnn_patch) | *Boosting the Transferability of Adversarial Attack on Vision Transformer with Adaptive Token Tuning* (NeurIPS 2024) | Di Ming, Peng Ren, Yunlong Wang, Xin Feng | Separate CNN-side stochastic patch-masking adaptation inspired by ATT, contributed by **Pratyush Kumar** from **KCC Institute of Technology and Management, A.K.T.U.** |
| [`LI_BOOST_MI`](attacks/li_boost_mi) | *Boosting the Local Invariance for Better Adversarial Transferability* (arXiv 2025) | Bohan Liu, Xiaosen Wang | CNN face-verification adaptation contributed by [**Charushi**](https://github.com/Charushi06) from **IGDTUW** |
| [`GRA`](attacks/gra) | *Boosting Adversarial Transferability via Gradient Relevance Attack* (ICCV 2023) | Yingwen Wu, Yinpeng Dong, Qin Wang, Jun Zhu, Xiaolin Hu | CNN face-verification adaptation contributed by [**Krish Bansal**](https://github.com/KrishBnsl) from **Delhi Technological University (DTU)** |
| [`IDAA`](attacks/idaa) | Student-submitted IDAA basis for CNN face verification | Not independently standardized in the submitted materials | CNN face-verification adaptation contributed by [**Arnav Asthana**](https://github.com/Arnav1730) from **IIIT Delhi** |
| [`DPA_HMA`](attacks/dpa_hma) | *Improving the Transferability of Adversarial Attacks on Face Recognition with Diverse Parameters Augmentation* (CVPR 2025) | Fengfan Zhou, Bangjie Yin, Hefei Ling, Qianyu Zhou, Wenxuan Wang | Face-recognition adaptation contributed by [**Kushal Khemka**](https://github.com/Kushalkhemka) from **Delhi Technological University (DTU)** |
| [`DPA_VMI`](attacks/dpa_vmi) | Hybrid of *Diverse Parameters Augmentation* (CVPR 2025) and *Variance Tuning* (CVPR 2021) | Fengfan Zhou, Bangjie Yin, Hefei Ling, Qianyu Zhou, Wenxuan Wang; Xiaosen Wang, Kun He | DPA+VMI face-verification adaptation contributed by [**Amogh Saxena**](https://github.com/SaxenaAmogh) from **ADGIPS, Delhi** |
| [`VMI_FGSM`](attacks/vmi_fgsm) | *Enhancing the Transferability of Adversarial Attacks through Variance Tuning* (CVPR 2021) | Xiaosen Wang, Kun He | CNN face-verification adaptation contributed by [**Khushi**](https://github.com/Khushi250321) from **IGDTUW** |
| [`MEF`](attacks/mef) | *Boosting Adversarial Transferability with Low-Cost Optimization via Maximin Expected Flatness* (IEEE T-IFS 2024) | Chunlin Qiu, Ang Li, Yiheng Duan, Shenyi Zhang, Yuanjie Zhang, Lingchen Zhao, Qian Wang | CNN face-verification adaptation contributed by [**Hiya Trehan**](https://github.com/Heya28) from **IGDTUW** |
| [`DYNAMIC_MORPH`](attacks/dynamic_morph) | Student-submitted morph-style semantic face-region mixing basis for CNN face verification | Not independently standardized in the submitted materials | CNN face-verification adaptation contributed by [**Puneet Kumar**](https://github.com/puneetkumar-2005) from **Indian Institute of Information Technology, Senapati, Manipur** |

IDAA remains documented for attribution but is not runnable: its implementation function is absent from the supplied vanilla core. DYNAMIC_MORPH remains vanilla-only because it perturbs a mixed-image baseline instead of the original source.

## Quick start

Keep private datasets and pair manifests outside the checkout. Store per-image results in a private folder or the ignored `outputs/` directory. Before opening a pull request, check the staged files for private paths, images and scores. Share only aggregate measurements publicly.

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate adversarial images from a CSV of source-target pairs:

```bash
python experiments/generate_adversarial_examples.py \
  --input-csv /path/to/input_pairs.csv \
  --dataset-root /path/to/dataset_extractedfaces \
  --output-root /path/to/adv_outputs \
  --attacker-model Facenet512 \
  --attacks BSR,DPA_HMA,LI_BOOST_MI
```

For input CSV format and field descriptions, see [`docs/usage.md`](docs/usage.md).

## Acknowledgment
This repository consolidates student implementations created in a guided research setting. Each attack folder includes the contributor name, college affiliation, original paper reference, and an implementation note describing the adaptation.
