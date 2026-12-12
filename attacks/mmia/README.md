# MMIA face verification adaptation (experimental)

Based on Zhang et al., “Enhancing the Transferability of Adversarial Attacks with Stealth Preservation,” CVPR 2024 Workshop: https://openaccess.thecvf.com/content/CVPR2024W/AdvML/html/Zhang_Enhancing_the_Transferability_of_Adversarial_Attacks_with_Stealth_Preservation_CVPRW_2024_paper.html

The implementation averages gradients over two random pad-and-resize transformations, accumulates momentum, selects the 50% of spatial locations with largest channel-summed momentum magnitude, and applies a masked sign step. It uses the repository's face verification loss and optional FaceSM objective. The original paper evaluates classification, uses different experimental settings and also explores model ensembles. This is a single-model adaptation, not a reproduction of the paper's results. Randomness is not seeded by the public runner. Default input scale is [-1, 1], epsilon 0.062 and 5 steps.

The mask is recalculated at each step, so 50% refers to locations updated in a single step, not necessarily the fraction changed in the final image. Each call expects one image. The paper's stochastic input-diversity settings are not reproduced: this adaptation always applies a random pad and resize for each of its two gradient samples.
