import math
import os
import random
import uuid
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf
from PIL import Image
from core.facesm_objective import FaceSMModel, attack_loss_sm

ATTACKER_MODELS = {
    'Facenet512': (160, 160),
    'ArcFace': (112, 112),
    'GhostFaceNet': (112, 112),
    'VGG-Face': (224, 224),
}

VICTIM_MODELS = ['Facenet512', 'ArcFace', 'GhostFaceNet', 'VGG-Face', 'IR152']

ALL_ATTACKS = [
    'PGD',
    'MI_FGSM',
    'TI_FGSM',
    'SI_NI_FGSM',
    'MI_ADMIX_DI_TI',
    'MIG',
    'ADAMSI_FGM',
    'PGN',
    'BPA_CNN',
    'BSR',
    'DECOWA',
    'SIA_MI_TI',
    'SIA',
    'OPS',
    'ATT_CNN',
    'ATT_CNN_PATCH',
    'LI_BOOST_MI',
    'GRA',
    'DYNAMIC_MORPH',
    'DPA_HMA',
    'DPA_VMI',
    'VMI_FGSM',
    'MEF',
    'ANDA',
]

ATTACK_COLS = {
    'PGD': 'pgd_path',
    'MI_FGSM': 'mi_fgsm_path',
    'TI_FGSM': 'ti_fgsm_path',
    'SI_NI_FGSM': 'si_ni_fgsm_path',
    'MI_ADMIX_DI_TI': 'mi_admix_di_ti_path',
    'MIG': 'mig_path',
    'ADAMSI_FGM': 'adamsi_fgm_path',
    'PGN': 'pgn_path',
    'BPA_CNN': 'bpa_cnn_path',
    'BSR': 'bsr_path',
    'DECOWA': 'decowa_path',
    'SIA_MI_TI': 'sia_mi_ti_path',
    'SIA': 'sia_path',
    'OPS': 'ops_path',
    'ATT_CNN': 'att_cnn_path',
    'ATT_CNN_PATCH': 'att_cnn_patch_path',
    'LI_BOOST_MI': 'li_boost_mi_path',
    'GRA': 'gra_path',
    'IDAA': 'idaa_path',
    'DYNAMIC_MORPH': 'dynamic_morph_path',
    'DPA_HMA': 'dpa_hma_path',
    'DPA_VMI': 'dpa_vmi_path',
    'VMI_FGSM': 'vmi_fgsm_path',
    'MEF': 'mef_path',
    'ANDA': 'anda_path',
}

EPSILON = 0.062
NUM_ITER = 5
DECAY = 1.0
DECOWA_MESH = 3
DECOWA_NUM_WARPING = 20
DECOWA_NOISE_SCALE = 2.0
DECOWA_RHO = 0.01
OPS_BETA = 2.0
OPS_NUM_NEIGHBOR = 10
OPS_NUM_OPERATOR = 10
OPS_SAMPLE_LEVELS = (2, 3, 4)
LIBOOST_K = 6
LIBOOST_N = 30
GRA_NUM_NEIGHBOR = 20
GRA_BETA = 3.5
GRA_SIGN_DECAY = 0.94
PGN_BETA = 3.0
PGN_GAMMA = 0.5
PGN_NUM_NEIGHBOR = 20
MEF_INNER_MU = 0.9
MEF_OUTER_MU = 0.5
MEF_GAMMA = 2.0
MEF_KESAI = 0.15
MEF_SAMPLE_NUM = 20
DPA_HMA_SEED = int(os.environ.get('TRANSFER_ATTACK_DPA_HMA_SEED', '1'))
DPA_HMA_NUM_ITER = int(os.environ.get('TRANSFER_ATTACK_DPA_HMA_NUM_ITER', str(NUM_ITER)))
DPA_HMA_CANONICAL_SIZE = (224, 224)
_dpa_hma_seeded = False
ANDA_N_ENS = int(os.environ.get('TRANSFER_ATTACK_ANDA_N_ENS', '25'))
ANDA_AUG_MAX = float(os.environ.get('TRANSFER_ATTACK_ANDA_AUG_MAX', '0.3'))
ANDA_NUM_ITER = int(os.environ.get('TRANSFER_ATTACK_ANDA_NUM_ITER', str(NUM_ITER)))


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _ensure_dpa_hma_seed() -> None:
    global _dpa_hma_seeded
    if not _dpa_hma_seeded:
        set_global_seed(DPA_HMA_SEED)
        _dpa_hma_seeded = True



def configure_cpu_runtime(tf_threads: int = 1) -> None:
    try:
        tf.config.set_visible_devices([], 'GPU')
    except Exception:
        pass
    try:
        tf.config.threading.set_intra_op_parallelism_threads(tf_threads)
        tf.config.threading.set_inter_op_parallelism_threads(tf_threads)
    except Exception:
        pass


def resolve_image_path(path: str, dataset_root: str) -> str:
    value = str(path)
    if os.path.exists(value):
        return value
    marker = 'dataset_extractedfaces/'
    if marker in value:
        rel = value.split(marker, 1)[1]
        candidate = os.path.join(dataset_root, rel)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(dataset_root, value.lstrip('/'))


def load_and_preprocess(path: str, input_size):
    img = Image.open(path).convert('RGB').resize(input_size)
    arr = np.array(img).astype('float32') / 255.0
    return (arr - 0.5) * 2.0


def denormalize(x: np.ndarray) -> np.ndarray:
    x = (x + 1.0) / 2.0
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def compute_embedding(model, x):
    out = model(x, training=False)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return tf.nn.l2_normalize(out, axis=1)


def attack_loss(cos, attack_type: str):
    return tf.reduce_mean(cos if str(attack_type).strip().lower() == 'impersonation_attack' else (1 - cos))


def verification_loss(model, embedding, target_embedding, attack_type):
    """Shared vanilla/FaceSM score to maximize, including transformed batches."""
    cos_t = tf.reduce_sum(embedding * target_embedding, axis=1)
    if isinstance(model, FaceSMModel):
        cos_s = tf.reduce_sum(embedding * model.source_embedding, axis=1)
        return attack_loss_sm(cos_t, cos_s, attack_type, model.source_lambda)
    return attack_loss(cos_t, attack_type)


def save_adv(img_uint8: np.ndarray, attack_name: str, src: str, tgt: str, attack_type: str, model_name: str, row_id: int, adv_root: str) -> str:
    out_dir = Path(adv_root) / model_name / attack_name
    out_dir.mkdir(parents=True, exist_ok=True)
    s = Path(src).stem.replace(' ', '_')
    t = Path(tgt).stem.replace(' ', '_')
    rand = uuid.uuid4().hex[:8]
    name = f'adv_r{row_id}_{s}_to_{t}_{attack_type}_{rand}.png'
    path = out_dir / name
    Image.fromarray(img_uint8).save(path)
    return str(path.resolve())


def gaussian_kernel(k=15, sigma=3.0, ch=3):
    x = tf.range(-k // 2 + 1, k // 2 + 1, dtype=tf.float32)
    g = tf.exp(-tf.square(x) / (2 * sigma**2))
    g /= tf.reduce_sum(g)
    kernel = tf.tensordot(g, g, axes=0)
    kernel = kernel[:, :, None, None]
    return tf.tile(kernel, [1, 1, ch, 1])


def input_diversity(x, input_size, prob=0.7):
    if tf.random.uniform([]) > prob:
        return x
    img_size = input_size[0]
    rnd = tf.random.uniform([], int(0.9 * img_size), img_size, dtype=tf.int32)
    x_resized = tf.image.resize(x, (rnd, rnd))
    pad_total = img_size - rnd
    pad_top = tf.random.uniform([], 0, pad_total + 1, dtype=tf.int32)
    pad_bottom = pad_total - pad_top
    pad_left = tf.random.uniform([], 0, pad_total + 1, dtype=tf.int32)
    pad_right = pad_total - pad_left
    x_padded = tf.pad(x_resized, [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]])
    return tf.image.resize(x_padded, input_size)


def _idaa_transform(x, input_size):
    out = input_diversity(x, input_size)

    if tf.random.uniform([]) < 0.5:
        out = tf.image.flip_left_right(out)

    scale = tf.random.uniform([], 0.9, 1.1)

    h = tf.shape(out)[1]
    w = tf.shape(out)[2]

    nh = tf.cast(tf.cast(h, tf.float32) * scale, tf.int32)
    nw = tf.cast(tf.cast(w, tf.float32) * scale, tf.int32)

    out = tf.image.resize(out, (nh, nw))
    out = tf.image.resize(out, (h, w))

    return out


def _idaa_local_mix(batch, alpha=0.4):
    shuffled = tf.random.shuffle(batch)
    lam = tf.random.uniform([], 0.3, 0.7)

    h = tf.shape(batch)[1]
    w = tf.shape(batch)[2]

    cut_h = h // 2
    cut_w = w // 2

    mixed = tf.identity(batch)

    patch = shuffled[:, :cut_h, :cut_w, :]

    upper = tf.concat(
        [patch, batch[:, :cut_h, cut_w:, :]],
        axis=2
    )

    lower = batch[:, cut_h:, :, :]

    mixed = tf.concat([upper, lower], axis=1)

    return lam * mixed + (1.0 - lam) * batch

def pgd_attack(model, x, tgt_emb, attack_type, random_start=True):
    if random_start:
        noise = tf.random.uniform(tf.shape(x), minval=-EPSILON, maxval=EPSILON, dtype=x.dtype)
        adv = tf.clip_by_value(x + noise, -1.0, 1.0)
    else:
        adv = tf.identity(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)
        grad = tape.gradient(loss, adv)
        adv = adv + alpha * tf.sign(grad)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


def mi_fgsm(model, x, tgt_emb, attack_type):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)
        grad = tape.gradient(loss, adv)
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


# Student-contributed attack integration:
# MIG by Lakshita Sharma (Bhagwan Parshuram Institute of Technology)
# Paper: Ma et al., "Transferable Adversarial Attack for Both Vision Transformers
# and Convolutional Networks via Momentum Integrated Gradients" (ICCV 2023).
# This adapts the momentum-integrated-gradient direction to the face-verification cosine loss.
def mig_attack(model, x, tgt_emb, attack_type, s_factor: int = 20):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    x_base = tf.ones_like(x) * -1.0  # black baseline in this repo's [-1, 1] input space

    for _ in range(NUM_ITER):
        grad_sum = tf.zeros_like(x)
        # Approximate integrated gradients along the path from baseline to current adversarial image.
        for k in range(1, s_factor + 1):
            scale = tf.cast(k, tf.float32) / tf.cast(s_factor, tf.float32)
            x_step = x_base + scale * (adv - x_base)
            with tf.GradientTape() as tape:
                tape.watch(x_step)
                emb = compute_embedding(model, x_step)
                loss = verification_loss(model, emb, tgt_emb, attack_type)
            grad_sum += tape.gradient(loss, x_step)

        grad = grad_sum / tf.cast(s_factor, tf.float32)
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


# ADAMSI_FGM by Bhumika Singh (SRM Institute of Science and Technology)
# Paper basis: On the Convergence of an Adaptive Momentum Method for
# Adversarial Attacks (AAAI 2024)

def adamsi_fgm(model, x, tgt_emb, attack_type, beta1=0.9, eps_adapt=1e-8):
    adv = tf.identity(x)
    m = tf.zeros_like(x)
    v = tf.zeros_like(x)
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    alpha0 = EPSILON / NUM_ITER

    for t in range(1, NUM_ITER + 1):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)
        grad = tape.gradient(loss, adv)
        grad_norm = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)

        beta1_t = beta1 / tf.sqrt(tf.cast(t, tf.float32))
        m = beta1_t * m + (1.0 - beta1_t) * grad_norm

        v = v + tf.square(grad_norm)
        adapt_step = m / (tf.sqrt(v) + eps_adapt)

        adv = adv + alpha0 * NUM_ITER * adapt_step
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


# Student-contributed attack integration:
# ATT_CNN by Keshav Raj (IIIT Delhi)
# ATT-CNN is a CNN-side adaptation inspired by the NeurIPS 2024 ATT paper.
# It is not an official reproduction of the ViT token-hook ATT algorithm.
def att_cnn_attack(model, x, tgt_emb, attack_type):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)

    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)

        grad = tape.gradient(loss, adv)
        grad_var = tf.math.reduce_variance(grad)
        grad = grad / (tf.sqrt(grad_var) + 1e-8)

        mean_grad = tf.reduce_mean(tf.abs(grad))
        strong_mask = tf.abs(grad) > mean_grad
        grad = tf.where(strong_mask, grad * 0.7, grad)

        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


# Student-contributed attack integration:
# ATT_CNN_PATCH by Pratyush Kumar (KCC Institute of Technology and Management, A.K.T.U.)
# This is a separate CNN-side ATT-inspired variant using gradient-variance
# modulation and stochastic patch masking in the face-verification pipeline.
def att_cnn_patch_attack(model, x, tgt_emb, attack_type):
    adv = tf.identity(x)
    momentum = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    prev_var = None

    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)

        grad = tape.gradient(loss, adv)
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)

        current_var = tf.math.reduce_variance(grad)
        if prev_var is not None:
            gpf = 0.5 + 0.01 * (
                1.0 - tf.sqrt(current_var / (prev_var + 1e-8))
            )
            gpf = tf.clip_by_value(gpf, 0.0, 1.0)
            grad = grad * gpf
        prev_var = current_var

        patch_mask = tf.cast(
            tf.random.uniform(tf.shape(grad)) > 0.3,
            tf.float32
        )
        grad = grad * patch_mask

        momentum = DECAY * momentum + grad
        adv = adv + alpha * tf.sign(momentum)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


# Student-contributed attack integration:
# LI_BOOST_MI by Charushi (IGDTUW)
# This is the MI-style logarithmic-shift boosting variant verified on the
# shared face-verification subset. The BSR hybrid variant from the student
# branch is intentionally not included here.
def sample_logarithmic_shifts(k, n_samples):
    shifts = np.arange(-k, k + 1)
    weights = np.log(k + 2) - np.log(np.abs(shifts) + 1)
    probs = weights / np.sum(weights)
    return np.random.choice(shifts, size=(n_samples, 2), p=probs)


@tf.function
def compiled_liboost_mi_step(model, adv, tgt_emb, shifts, n_samples, chunk_size, is_impersonation):
    grad_sum = tf.zeros_like(adv)
    for i in tf.range(0, n_samples, chunk_size):
        chunk_shifts = shifts[i:i + chunk_size]
        current_chunk_size = tf.shape(chunk_shifts)[0]
        with tf.GradientTape() as tape:
            tape.watch(adv)
            translated_list = tf.TensorArray(dtype=tf.float32, size=current_chunk_size)
            for n in tf.range(current_chunk_size):
                dy = chunk_shifts[n, 0]
                dx = chunk_shifts[n, 1]
                rolled = tf.roll(adv, shift=[dy, dx], axis=[1, 2])
                translated_list = translated_list.write(n, rolled[0])
            batch_adv = translated_list.stack()

            out = model(batch_adv, training=False)
            if isinstance(out, (tuple, list)):
                out = out[0]
            emb = tf.nn.l2_normalize(out, axis=1)
            tgt_rep = tf.repeat(tgt_emb, current_chunk_size, axis=0)
            attack_type = "impersonation_attack" if is_impersonation else "dodging_attack"
            loss_val = verification_loss(model, emb, tgt_rep, attack_type)
            loss = loss_val * (tf.cast(current_chunk_size, tf.float32) / tf.cast(n_samples, tf.float32))
        grad_sum += tape.gradient(loss, adv)
    return grad_sum


def li_boost_mi(model, x, tgt_emb, attack_type, k=LIBOOST_K, n_samples=LIBOOST_N, chunk_size=10):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    is_impersonation = str(attack_type).strip().lower() == 'impersonation_attack'

    for _ in range(NUM_ITER):
        shifts = tf.constant(sample_logarithmic_shifts(k, n_samples), dtype=tf.int32)
        grad = compiled_liboost_mi_step(
            model, adv, tgt_emb, shifts, n_samples, chunk_size, is_impersonation
        )
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


def ti_fgsm(model, x, tgt_emb, attack_type):
    adv = tf.identity(x)
    alpha = EPSILON / NUM_ITER
    kernel = gaussian_kernel()
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)
        grad = tape.gradient(loss, adv)
        grad = tf.nn.depthwise_conv2d(grad, kernel, [1, 1, 1, 1], 'SAME')
        adv = adv + alpha * tf.sign(grad)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


def si_ni_fgsm(model, x, tgt_emb, attack_type):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    scales = (1.0, 0.5, 0.25, 0.125, 0.0625)
    for _ in range(NUM_ITER):
        nes = adv + DECAY * alpha * g
        grad_sum = tf.zeros_like(x)
        for s in scales:
            with tf.GradientTape() as tape:
                tape.watch(nes)
                emb = compute_embedding(model, nes * s)
                loss = verification_loss(model, emb, tgt_emb, attack_type)
            grad_sum += tape.gradient(loss, nes)
        grad = grad_sum / len(scales)
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


def mi_admix_di_ti(model, x, tgt_emb, attack_type, pool_imgs, input_size):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    kernel = gaussian_kernel()
    n_pool = tf.shape(pool_imgs)[0]
    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            idx = tf.random.uniform([3], 0, n_pool, dtype=tf.int32)
            others = tf.gather(pool_imgs, idx)
            adv_rep = tf.repeat(adv, 3, axis=0)
            mixed = adv_rep + 0.2 * (others - adv_rep)
            batch = input_diversity(mixed, input_size)
            emb = compute_embedding(model, batch)
            tgt_rep = tf.repeat(tgt_emb, 3, axis=0)
            loss = verification_loss(model, emb, tgt_rep, attack_type)
        grad = tape.gradient(loss, adv)
        grad = tf.nn.depthwise_conv2d(grad, kernel, [1, 1, 1, 1], 'SAME')
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv

# Student-contributed attack integration:
# BPA_CNN by Om Singh Rawat (IIT Delhi)
# Paper basis: Rethinking the Backward Propagation for Adversarial Transferability
# (NeurIPS 2023)
def bpa_cnn(model, x, tgt_emb, attack_type):
    """BPA-CNN: Backward Propagation Attack adapted for CNN face models.

    BPA (NeurIPS 2023) improves adversarial transferability by replacing
    sharp backward operations (ReLU, MaxPool) with smooth alternatives
    (SiLU derivative, softmax-weighted pooling).

    Since we cannot modify internal layers of pre-trained DeepFace models,
    we apply BPA's two key gradient-smoothing principles at the input level:
      1. SiLU-derivative scaling  – counteracts ReLU binary gradient masking
      2. Gaussian spatial smoothing – counteracts MaxPool gradient concentration
    """
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    kernel = gaussian_kernel(k=5, sigma=1.0)
    temperature = 3.0

    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)

        grad = tape.gradient(loss, adv)

        # BPA Step 1: SiLU-inspired gradient smoothing
        # SiLU'(x) = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
        # Applied to the gradient to counteract ReLU's binary masking
        scaled = temperature * grad
        sig = tf.sigmoid(scaled)
        silu_deriv = sig + scaled * sig * (1.0 - sig)
        grad = grad * silu_deriv

        # BPA Step 2: Gaussian spatial smoothing
        # Counteracts MaxPool's winner-take-all gradient concentration
        grad = tf.nn.depthwise_conv2d(grad, kernel, [1, 1, 1, 1], 'SAME')

        # Momentum accumulation (inherited from MI-FGSM base)
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


_BSR_MIN_DIM = 4


def _bsr_get_lengths(total: int, num_block: int):
    rand = np.random.uniform(size=num_block).astype(np.float32)
    sizes = np.round(rand * total / rand.sum()).astype(np.int32)
    sizes = np.maximum(sizes, _BSR_MIN_DIM)
    while sizes.sum() > total:
        sizes[sizes.argmax()] -= 1
    while sizes.sum() < total:
        sizes[sizes.argmin()] += 1
    return sizes.tolist()


def _bsr_rotate(image, angle_rad):
    h_int = int(image.shape[1])
    w_int = int(image.shape[2])
    if h_int < _BSR_MIN_DIM or w_int < _BSR_MIN_DIM:
        return image
    cx, cy = float(w_int) / 2.0, float(h_int) / 2.0
    cos_a = tf.math.cos(-angle_rad)
    sin_a = tf.math.sin(-angle_rad)
    tx = cx - cx * cos_a + cy * sin_a
    ty = cy - cx * sin_a - cy * cos_a
    transform = tf.reshape(
        tf.stack([cos_a, -sin_a, tx, sin_a, cos_a, ty, 0.0, 0.0]), [1, 8]
    )
    out_shape = tf.cast(tf.stack([h_int, w_int]), dtype=tf.int32)
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.cast(image, tf.float32),
        transforms=tf.cast(transform, tf.float32),
        output_shape=out_shape,
        interpolation='BILINEAR',
        fill_mode='REFLECT',
        fill_value=0.0,
    )


def _bsr_shuffle_rotate(x, num_block: int = 2):
    h_val, w_val = int(x.shape[1]), int(x.shape[2])
    w_strips = tf.split(x, _bsr_get_lengths(w_val, num_block), axis=2)
    result_w = []
    for wi in np.random.permutation(num_block).tolist():
        h_strips = tf.split(w_strips[wi], _bsr_get_lengths(h_val, num_block), axis=1)
        result_h = []
        for hi in np.random.permutation(num_block).tolist():
            angle = tf.random.truncated_normal([], stddev=0.05)
            result_h.append(_bsr_rotate(h_strips[hi], angle))
        result_w.append(tf.concat(result_h, axis=1))
    return tf.concat(result_w, axis=2)


# Student-contributed attack integration:
# BSR by Chirag Sharma (IIIT Vadodara)
# Paper basis: Boosting Adversarial Transferability by Block Shuffle and Rotation
# (CVPR 2024)
def bsr(model, x, tgt_emb, attack_type, num_copies: int = 20, num_block: int = 2):
    adv = tf.Variable(tf.identity(x), trainable=True, dtype=tf.float32)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            copies = [_bsr_shuffle_rotate(adv, num_block) for _ in range(num_copies)]
            x_batch = tf.concat(copies, axis=0)
            tgt_rep = tf.repeat(tgt_emb, num_copies, axis=0)
            emb = compute_embedding(model, x_batch)
            loss = verification_loss(model, emb, tgt_rep, attack_type)
        grad = tape.gradient(loss, adv)
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv.assign(adv + alpha * tf.sign(g))
        adv.assign(tf.clip_by_value(adv, x - EPSILON, x + EPSILON))
        adv.assign(tf.clip_by_value(adv, -1.0, 1.0))
    return tf.identity(adv)


def _decowa_grid_points_2d(width, height):
    a = tf.linspace(-1.0, 1.0, height)
    b = tf.linspace(-1.0, 1.0, width)
    xx, yy = tf.meshgrid(a, b, indexing='ij')
    pts = tf.stack([yy, xx], axis=-1)
    return tf.reshape(pts, [-1, 2])


def _decowa_noisy_grid(width, height, noise_map):
    grid = _decowa_grid_points_2d(width, height)
    mod = tf.pad(noise_map, [[1, 1], [1, 1], [0, 0]])
    return grid + tf.reshape(mod, [-1, 2])


def _decowa_K(x_val, y_val):
    eps = 1e-9
    d2 = tf.reduce_sum(tf.square(x_val[:, :, None, :] - y_val[:, None, :, :]), axis=-1)
    return d2 * tf.math.log(d2 + eps)


def _decowa_P(x_val):
    n_val = tf.shape(x_val)[0]
    k_val = tf.shape(x_val)[1]
    return tf.concat([tf.ones([n_val, k_val, 1]), x_val], axis=-1)


def _decowa_tps_coeffs(x_val, y_val):
    k_val = tf.shape(x_val)[1]
    n_val = tf.shape(x_val)[0]
    k_mat = _decowa_K(x_val, x_val)
    p_mat = _decowa_P(x_val)
    top = tf.concat([k_mat, p_mat], axis=-1)
    bottom = tf.concat([tf.transpose(p_mat, [0, 2, 1]), tf.zeros([n_val, 3, 3])], axis=-1)
    l_mat = tf.concat([top, bottom], axis=1)
    z_mat = tf.concat([y_val, tf.zeros([n_val, 3, 2])], axis=1)
    q_val = tf.linalg.solve(l_mat, z_mat)
    return q_val[:, :k_val], q_val[:, k_val:]


def _decowa_dense_grid(height, width):
    gx = tf.linspace(-1.0, 1.0, width)
    gy = tf.linspace(-1.0, 1.0, height)
    x0 = tf.tile(gx[None, None, :], [1, height, 1])
    y0 = tf.tile(gy[None, :, None], [1, 1, width])
    grid = tf.stack([x0, y0], axis=-1)
    return tf.reshape(grid, [1, height * width, 2])


def _decowa_tps_grid(x_val, y_val, height, width):
    w_coef, a_coef = _decowa_tps_coeffs(x_val, y_val)
    base = _decowa_dense_grid(height, width)
    u_mat = _decowa_K(base, x_val)
    p_mat = _decowa_P(base)
    grid = tf.matmul(p_mat, a_coef) + tf.matmul(u_mat, w_coef)
    return tf.reshape(grid, [1, height, width, 2])


def _decowa_grid_sample(img, grid):
    n_val = tf.shape(img)[0]
    height = tf.shape(img)[1]
    width = tf.shape(img)[2]
    height_f = tf.cast(height, tf.float32)
    width_f = tf.cast(width, tf.float32)
    x_val = grid[..., 0]
    y_val = grid[..., 1]
    ix = ((x_val + 1.0) * width_f - 1.0) / 2.0
    iy = ((y_val + 1.0) * height_f - 1.0) / 2.0
    ix0 = tf.floor(ix)
    iy0 = tf.floor(iy)
    wx1 = ix - ix0
    wy1 = iy - iy0
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    def sample(ixc, iyc):
        in_x = tf.logical_and(ixc >= 0.0, ixc <= width_f - 1.0)
        in_y = tf.logical_and(iyc >= 0.0, iyc <= height_f - 1.0)
        mask = tf.cast(tf.logical_and(in_x, in_y), tf.float32)[..., None]
        xc = tf.clip_by_value(tf.cast(ixc, tf.int32), 0, width - 1)
        yc = tf.clip_by_value(tf.cast(iyc, tf.int32), 0, height - 1)
        bidx = tf.broadcast_to(tf.reshape(tf.range(n_val), [n_val, 1, 1]), tf.shape(xc))
        idx = tf.stack([bidx, yc, xc], axis=-1)
        return tf.gather_nd(img, idx) * mask

    v00 = sample(ix0, iy0)
    v01 = sample(ix0, iy0 + 1.0)
    v10 = sample(ix0 + 1.0, iy0)
    v11 = sample(ix0 + 1.0, iy0 + 1.0)
    return (
        v00 * (wx0 * wy0)[..., None]
        + v10 * (wx1 * wy0)[..., None]
        + v01 * (wx0 * wy1)[..., None]
        + v11 * (wx1 * wy1)[..., None]
    )


def _decowa_warp(adv, noise_map, height, width):
    x_val = _decowa_grid_points_2d(DECOWA_MESH, DECOWA_MESH)[None, ...]
    y_val = _decowa_noisy_grid(DECOWA_MESH, DECOWA_MESH, noise_map)[None, ...]
    grid = _decowa_tps_grid(x_val, y_val, height, width)
    grid = tf.tile(grid, [tf.shape(adv)[0], 1, 1, 1])
    return _decowa_grid_sample(adv, grid)


def _decowa_update_noise_map(model, adv, tgt_emb, attack_type, height, width):
    noise_map = (tf.random.uniform([DECOWA_MESH - 2, DECOWA_MESH - 2, 2]) - 0.5) * DECOWA_NOISE_SCALE
    with tf.GradientTape() as tape:
        tape.watch(noise_map)
        warped = _decowa_warp(adv, noise_map, height, width)
        emb = compute_embedding(model, warped)
        loss = verification_loss(model, emb, tgt_emb, attack_type)
    grad = tape.gradient(loss, noise_map)
    if grad is None:
        return noise_map
    grad = tf.where(tf.math.is_finite(grad), grad, tf.zeros_like(grad))
    return noise_map - DECOWA_RHO * grad


# Student-contributed attack integration:
# DeCowA by Om Singh Rawat (IIT Delhi)
# Paper basis: Boosting Adversarial Transferability across Model Genus by
# Deformation-Constrained Warping (AAAI 2024)
def decowa(model, x, tgt_emb, attack_type, input_size):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    height, width = int(input_size[1]), int(input_size[0])
    for _ in range(NUM_ITER):
        grads = tf.zeros_like(x)
        for _ in range(DECOWA_NUM_WARPING):
            noise_map = _decowa_update_noise_map(model, tf.stop_gradient(adv), tgt_emb, attack_type, height, width)
            with tf.GradientTape() as tape:
                tape.watch(adv)
                warped = _decowa_warp(adv, noise_map, height, width)
                emb = compute_embedding(model, warped)
                loss = verification_loss(model, emb, tgt_emb, attack_type)
            grad = tape.gradient(loss, adv)
            grads += tf.where(tf.math.is_finite(grad), grad, tf.zeros_like(grad))
        grads = grads / DECOWA_NUM_WARPING
        grads = grads / (tf.reduce_mean(tf.abs(grads)) + 1e-8)
        g = DECAY * g + grads
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


def sia_vertical_shift(block):
    h_val = tf.shape(block)[1]
    shift = tf.random.uniform([], 0, tf.maximum(h_val, 1), dtype=tf.int32)
    return tf.roll(block, shift=shift, axis=1)


def sia_horizontal_shift(block):
    w_val = tf.shape(block)[2]
    shift = tf.random.uniform([], 0, tf.maximum(w_val, 1), dtype=tf.int32)
    return tf.roll(block, shift=shift, axis=2)


def sia_vertical_flip(block):
    return tf.reverse(block, axis=[1])


def sia_horizontal_flip(block):
    return tf.reverse(block, axis=[2])


def sia_rotate180(block):
    return tf.reverse(block, axis=[1, 2])


def sia_scale(block):
    factor = tf.random.uniform([], 0.5, 1.0)
    return factor * block


def sia_add_noise(block):
    noise = tf.random.uniform(tf.shape(block), -EPSILON, EPSILON)
    return block + noise


SIA_OPS = [
    sia_vertical_shift,
    sia_horizontal_shift,
    sia_vertical_flip,
    sia_horizontal_flip,
    sia_rotate180,
    sia_scale,
    sia_add_noise,
]


def sia_block_transform(x_val, num_block=3):
    h_val, w_val = x_val.shape[1], x_val.shape[2]

    def split_points(size, n_parts):
        if size <= n_parts:
            return [0, size]
        pts = sorted(np.random.choice(range(1, size), n_parts - 1, replace=False).tolist())
        return [0] + pts + [size]

    h_pts = split_points(h_val, num_block)
    w_pts = split_points(w_val, num_block)

    rows = []
    for i in range(len(h_pts) - 1):
        cols = []
        for j in range(len(w_pts) - 1):
            block = x_val[:, h_pts[i]:h_pts[i + 1], w_pts[j]:w_pts[j + 1], :]
            op = SIA_OPS[np.random.randint(len(SIA_OPS))]
            cols.append(op(block))
        rows.append(tf.concat(cols, axis=2))
    return tf.concat(rows, axis=1)


def structure_invariant_transform(image_tf, grid=4):
    image_np = image_tf.numpy()[0]
    h_val, w_val = image_np.shape[:2]
    block_h, block_w = h_val // grid, w_val // grid
    out = image_np.copy()

    for row in range(grid):
        for col in range(grid):
            r0 = row * block_h
            r1 = (row + 1) * block_h if row < grid - 1 else h_val
            c0 = col * block_w
            c1 = (col + 1) * block_w if col < grid - 1 else w_val
            block = image_np[r0:r1, c0:c1, :]
            transformed = _transform_block(block, np.random.randint(0, 10))
            if transformed.shape != block.shape:
                transformed = tf.image.resize(
                    transformed[np.newaxis], [r1 - r0, c1 - c0]
                ).numpy()[0]
            out[r0:r1, c0:c1, :] = transformed

    return tf.constant(out[np.newaxis], dtype=tf.float32)


def _transform_block(block, tid):
    h_val, w_val = block.shape[:2]
    if tid == 0:
        return block
    if tid == 1:
        return block[:, ::-1, :]
    if tid == 2:
        new_h, new_w = max(1, int(h_val * 0.8)), max(1, int(w_val * 0.8))
        small = tf.image.resize(block[np.newaxis], [new_h, new_w]).numpy()[0]
        out = np.zeros_like(block)
        pad_h, pad_w = (h_val - new_h) // 2, (w_val - new_w) // 2
        out[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = small
        return out
    if tid == 3:
        grey = np.mean(block, axis=2, keepdims=True)
        return np.broadcast_to(grey, block.shape).copy()
    if tid == 4:
        return np.clip(block * 1.3 - 0.15, -1.0, 1.0)
    if tid == 5:
        return np.clip(block + 0.1, -1.0, 1.0)
    if tid == 6:
        return block[::-1, :, :]
    if tid == 7:
        return np.rot90(block, k=1)
    if tid == 8:
        return np.rot90(block, k=2)
    if tid == 9:
        return np.rot90(block, k=3)
    return block


# SIA by Aditi Raj (IGDTUW)
# Paper basis: Structure Invariant Transformation for better Adversarial
# Transferability (ICCV 2023)
def sia_attack(model, x, tgt_emb, attack_type, num_copies=20, grid=4, eps=EPSILON, steps=NUM_ITER, decay=DECAY):
    adv = tf.identity(x)
    momentum = tf.zeros_like(x)
    alpha = eps / steps
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)

    for _ in range(steps):
        grad_accum = tf.zeros_like(adv)

        for _ in range(num_copies):
            transformed = structure_invariant_transform(adv, grid=grid)
            with tf.GradientTape() as tape:
                tape.watch(transformed)
                emb = compute_embedding(model, transformed)
                loss = verification_loss(model, emb, tgt_emb, attack_type)
            grad = tape.gradient(loss, transformed)
            grad_accum += grad / num_copies

        grad_norm = grad_accum / (tf.reduce_mean(tf.abs(grad_accum)) + 1e-8)
        momentum = decay * momentum + grad_norm
        adv = adv + alpha * tf.sign(momentum)
        adv = tf.clip_by_value(adv, x - eps, x + eps)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


# Student-contributed attack integration:
# SIA_MI_TI by Janhavi Kishor
# Paper basis: Structure Invariant Transformation for better Adversarial Transferability
# (ICCV 2023) combined with MI-FGSM and TI-FGSM
def sia_mi_ti(model, x, tgt_emb, attack_type, num_copies=5, num_block=3):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    kernel = gaussian_kernel()

    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            copies = [sia_block_transform(adv, num_block) for _ in range(num_copies)]
            batch = tf.concat(copies, axis=0)
            emb = compute_embedding(model, batch)
            tgt_rep = tf.repeat(tgt_emb, num_copies, axis=0)
            loss = verification_loss(model, emb, tgt_rep, attack_type)
        grad = tape.gradient(loss, adv)
        grad = tf.nn.depthwise_conv2d(grad, kernel, [1, 1, 1, 1], 'SAME')
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


def _ops_rotate(image, angle_rad):
    h_int = int(image.shape[1])
    w_int = int(image.shape[2])
    if h_int < 4 or w_int < 4:
        return image
    cx, cy = float(w_int) / 2.0, float(h_int) / 2.0
    cos_a = tf.math.cos(-angle_rad)
    sin_a = tf.math.sin(-angle_rad)
    tx = cx - cx * cos_a + cy * sin_a
    ty = cy - cx * sin_a - cy * cos_a
    transform = tf.reshape(
        tf.stack([cos_a, -sin_a, tx, sin_a, cos_a, ty, 0.0, 0.0]), [1, 8]
    )
    out_shape = tf.cast(tf.stack([h_int, w_int]), dtype=tf.int32)
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.cast(image, tf.float32),
        transforms=tf.cast(transform, tf.float32),
        output_shape=out_shape,
        interpolation='BILINEAR',
        fill_mode='REFLECT',
        fill_value=0.0,
    )


def _ops_dim(x, input_size, resize_rate):
    img_size = int(input_size[0])
    img_resize = int(round(img_size * resize_rate))
    rnd = tf.random.uniform(
        [],
        min(img_size, img_resize),
        max(img_size, img_resize) + 1,
        dtype=tf.int32,
    )
    rescaled = tf.image.resize(x, (rnd, rnd))
    pad_total = img_resize - rnd
    pad_top = tf.random.uniform([], 0, pad_total + 1, dtype=tf.int32)
    pad_bottom = pad_total - pad_top
    pad_left = tf.random.uniform([], 0, pad_total + 1, dtype=tf.int32)
    pad_right = pad_total - pad_left
    padded = tf.pad(rescaled, [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]])
    return tf.image.resize(padded, input_size)


def _ops_apply_basic(x, op_id, input_size):
    height = int(input_size[1])
    width = int(input_size[0])
    if op_id == 0:
        return x
    if op_id == 1:
        return tf.reverse(x, axis=[1])
    if op_id == 2:
        return tf.reverse(x, axis=[2])
    if op_id == 3:
        return tf.roll(x, shift=np.random.randint(0, height), axis=1)
    if op_id == 4:
        return tf.roll(x, shift=np.random.randint(0, width), axis=2)
    if op_id == 5:
        return _ops_rotate(x, np.deg2rad(5.0))
    if op_id == 6:
        return _ops_rotate(x, np.deg2rad(-5.0))
    if op_id == 7:
        return _ops_rotate(x, np.deg2rad(15.0))
    if op_id == 8:
        return _ops_rotate(x, np.deg2rad(-15.0))
    if op_id == 9:
        return _ops_rotate(x, np.deg2rad(45.0))
    if op_id == 10:
        return _ops_rotate(x, np.deg2rad(-45.0))
    if op_id == 11:
        return tf.image.rot90(x, k=1)
    if op_id == 12:
        return tf.image.rot90(x, k=3)
    if op_id == 13:
        return tf.image.rot90(x, k=2)
    if 14 <= op_id <= 20:
        return x / float(op_id - 12)
    return _ops_dim(x, input_size, 1.1 + 0.2 * float(op_id - 21))


def _ops_init_operator_ids():
    op_ids = []
    for level in OPS_SAMPLE_LEVELS:
        for _ in range(31):
            op_ids.append(tuple(random.randrange(31) for _ in range(level)))
    return op_ids


def _ops_init_eps_list(x):
    sample_ratios = np.arange(0.25, 1.76, 0.25, dtype=np.float32)
    eps_list = []
    for ratio in sample_ratios:
        radius = float(OPS_BETA * EPSILON * ratio)
        for _ in range(OPS_NUM_NEIGHBOR):
            eps_list.append(tf.random.uniform(tf.shape(x), -radius, radius, dtype=x.dtype))
    return eps_list


def _ops_apply_operator(x, input_size, op_ids):
    out = x
    for op_id in op_ids:
        out = _ops_apply_basic(out, op_id, input_size)
    return out


# Student-contributed attack integration:
# OPS by Kkartik Aggarwal (Delhi Technological University)
# Paper basis: Boosting Adversarial Transferability through Augmentation in
# Hypothesis Space (CVPR 2025)
def ops_attack(model, x, tgt_emb, attack_type, input_size):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    eps_list = _ops_init_eps_list(x)

    for _ in range(NUM_ITER):
        selected_eps = random.sample(eps_list, min(OPS_NUM_NEIGHBOR, len(eps_list)))
        op_groups = []
        for _ in selected_eps:
            op_list = _ops_init_operator_ids()
            op_groups.append(random.sample(op_list, min(OPS_NUM_OPERATOR, len(op_list))))

        with tf.GradientTape() as tape:
            tape.watch(adv)
            samples = [adv]
            for noise, selected_ops in zip(selected_eps, op_groups):
                for op_ids in selected_ops:
                    samples.append(_ops_apply_operator(adv + noise, input_size, op_ids))
            batch = tf.concat(samples, axis=0)
            tgt_rep = tf.repeat(tgt_emb, tf.shape(batch)[0], axis=0)
            emb = compute_embedding(model, batch)
            loss = verification_loss(model, emb, tgt_rep, attack_type)
        grad = tape.gradient(loss, adv)
        if grad is None:
            grad = tf.zeros_like(adv)
        grad = tf.where(tf.math.is_finite(grad), grad, tf.zeros_like(grad))
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
    return adv


def _dpa_hma_affine(image, std_proj, std_rotate):
    h_int = int(image.shape[1])
    w_int = int(image.shape[2])
    if h_int <= 1 or w_int <= 1:
        return image

    cx, cy = float(w_int) / 2.0, float(h_int) / 2.0
    angle = tf.random.truncated_normal([], stddev=std_rotate)
    scale = 1.0 + tf.random.truncated_normal([], stddev=std_proj)
    tx_noise = tf.random.truncated_normal([], stddev=std_proj) * float(w_int)
    ty_noise = tf.random.truncated_normal([], stddev=std_proj) * float(h_int)

    cos_a = tf.math.cos(-angle) * scale
    sin_a = tf.math.sin(-angle) * scale
    tx = cx - cx * cos_a + cy * sin_a + tx_noise
    ty = cy - cx * sin_a - cy * cos_a + ty_noise

    transform = tf.reshape(
        tf.stack([cos_a, -sin_a, tx, sin_a, cos_a, ty, 0.0, 0.0]), [1, 8]
    )
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.cast(image, tf.float32),
        transforms=tf.cast(transform, tf.float32),
        output_shape=tf.cast(tf.stack([h_int, w_int]), dtype=tf.int32),
        interpolation='BILINEAR',
        fill_mode='REFLECT',
        fill_value=0.0,
    )


def _dpa_hma_transform_batch(adv, hard_grad, num_copies: int):
    copies = []
    hard_direction = tf.sign(hard_grad)
    hard_steps = (0.0, 0.004, -0.004, 0.008, -0.008)
    for i in range(num_copies):
        step = hard_steps[i % len(hard_steps)]
        hard_view = tf.clip_by_value(adv + step * hard_direction, -1.0, 1.0)
        std_proj = tf.random.uniform([], 0.01, 0.08)
        std_rotate = tf.random.uniform([], 0.01, 0.08)
        copies.append(_dpa_hma_affine(hard_view, std_proj, std_rotate))
    return tf.concat(copies, axis=0)


def _dpa_hma_optimize(model, x, tgt_emb, attack_type, num_copies: int, num_iter: int):
    if num_iter <= 0:
        raise ValueError('DPA_HMA num_iter must be positive')
    adv = tf.Variable(tf.identity(x), trainable=True, dtype=tf.float32)
    momentum = tf.zeros_like(x)
    alpha = EPSILON / num_iter

    for _ in range(num_iter):
        with tf.GradientTape() as hard_tape:
            hard_tape.watch(adv)
            hard_emb = compute_embedding(model, adv)
            hard_loss = verification_loss(model, hard_emb, tgt_emb, attack_type)
        hard_grad = hard_tape.gradient(hard_loss, adv)

        with tf.GradientTape() as tape:
            batch = _dpa_hma_transform_batch(adv, hard_grad, num_copies)
            tgt_rep = tf.repeat(tgt_emb, num_copies, axis=0)
            emb = compute_embedding(model, batch)
            loss = verification_loss(model, emb, tgt_rep, attack_type)
        grad = tape.gradient(loss, adv)
        grad = tf.where(tf.math.is_finite(grad), grad, tf.zeros_like(grad))
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        momentum = DECAY * momentum + grad
        adv.assign(adv + alpha * tf.sign(momentum))
        adv.assign(tf.clip_by_value(adv, x - EPSILON, x + EPSILON))
        adv.assign(tf.clip_by_value(adv, -1.0, 1.0))

    return tf.identity(adv)


# Student-contributed attack integration:
# DPA_HMA by Kushal Khemka (DTU Delhi)
# Paper basis: Diverse Parameters Augmentation (DPA) from Improving the
# Transferability of Adversarial Attacks on Face Recognition (CVPR 2025)

# GRA by Krish Bansal (Delhi Technological University)
# Based on "Boosting Adversarial Transferability via Gradient Relevance Attack"
# (ICCV 2023) by Yingwen Wu, Yinpeng Dong, Qin Wang, Jun Zhu, Xiaolin Hu.
def gra_attack(model, x, tgt_emb, attack_type):
    adv = tf.identity(x)
    g = tf.zeros_like(x)
    m = tf.ones_like(x) * (10.0 / 9.4)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    neighbor_bound = EPSILON * GRA_BETA

    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)
        current_grad = tape.gradient(loss, adv)

        neighbor_grad_sum = tf.zeros_like(x)
        for _ in range(GRA_NUM_NEIGHBOR):
            noise = tf.random.uniform(
                tf.shape(adv), minval=-neighbor_bound, maxval=neighbor_bound
            )
            x_neighbor = adv + noise
            with tf.GradientTape() as tape_n:
                tape_n.watch(x_neighbor)
                emb_n = compute_embedding(model, x_neighbor)
                loss_n = verification_loss(model, emb_n, tgt_emb, attack_type)
            neighbor_grad_sum += tape_n.gradient(loss_n, x_neighbor)
        avg_neighbor_grad = neighbor_grad_sum / float(GRA_NUM_NEIGHBOR)

        flat_cur = tf.reshape(current_grad, [1, -1])
        flat_sam = tf.reshape(avg_neighbor_grad, [1, -1])
        cos_sim_val = (
            tf.reduce_sum(flat_cur * flat_sam, axis=1)
            / (tf.sqrt(tf.reduce_sum(flat_cur ** 2, axis=1))
               * tf.sqrt(tf.reduce_sum(flat_sam ** 2, axis=1)) + 1e-12)
        )
        cos_sim_val = tf.reshape(cos_sim_val, [1, 1, 1, 1])
        corrected_grad = (
            cos_sim_val * current_grad
            + (1.0 - cos_sim_val) * avg_neighbor_grad
        )

        prev_g = g
        corrected_grad = corrected_grad / (tf.reduce_mean(tf.abs(corrected_grad)) + 1e-8)
        g = DECAY * g + corrected_grad

        sign_match = tf.cast(tf.equal(tf.sign(prev_g), tf.sign(g)), dtype=tf.float32)
        sign_flip = tf.ones_like(x) - sign_match
        m = m * (sign_match + sign_flip * GRA_SIGN_DECAY)

        adv = adv + alpha * m * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


def pgn_attack(model, x, tgt_emb, attack_type):
    alpha = EPSILON / NUM_ITER
    zeta = PGN_BETA * EPSILON

    adv = tf.identity(x)
    g = tf.zeros_like(x)
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)

    for _ in range(NUM_ITER):
        averaged_gradient = tf.zeros_like(x)
        for _ in range(PGN_NUM_NEIGHBOR):
            noise = tf.random.uniform(tf.shape(x), minval=-zeta, maxval=zeta, dtype=x.dtype)
            x_near = tf.clip_by_value(adv + noise, -1.0, 1.0)

            with tf.GradientTape() as tape1:
                tape1.watch(x_near)
                emb1 = compute_embedding(model, x_near)
                loss1 = verification_loss(model, emb1, tgt_emb, attack_type)
            g_1 = tape1.gradient(loss1, x_near)

            norm_g1 = tf.reduce_mean(tf.abs(g_1), axis=[1, 2, 3], keepdims=True) + 1e-8
            x_next = tf.clip_by_value(x_near + alpha * (-g_1 / norm_g1), -1.0, 1.0)

            with tf.GradientTape() as tape2:
                tape2.watch(x_next)
                emb2 = compute_embedding(model, x_next)
                loss2 = verification_loss(model, emb2, tgt_emb, attack_type)
            g_2 = tape2.gradient(loss2, x_next)

            averaged_gradient += (1.0 - PGN_GAMMA) * g_1 + PGN_GAMMA * g_2

        averaged_gradient = averaged_gradient / float(PGN_NUM_NEIGHBOR)
        norm_avg_grad = tf.reduce_mean(tf.abs(averaged_gradient)) + 1e-8
        g = DECAY * g + (averaged_gradient / norm_avg_grad)

        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


def dpa_hma(model, x, tgt_emb, attack_type, num_copies: int = 8, num_iter: int = DPA_HMA_NUM_ITER):
    _ensure_dpa_hma_seed()
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    return _dpa_hma_optimize(model, x, tgt_emb, attack_type, num_copies, num_iter)


# Student-contributed attack integration:
# DPA_VMI by Amogh Saxena (ADGIPS, Delhi)
# Hybrid basis:
#   1. DPA: Improving the Transferability of Adversarial Attacks on Face
#      Recognition with Diverse Parameters Augmentation (CVPR 2025)
#   2. VMI: Enhancing the Transferability of Adversarial Attacks through
#      Variance Tuning (CVPR 2021)
def dpa_vmi(model, x, tgt_emb, attack_type, num_copies=8, beta=1.5, num_iter=NUM_ITER, decay=DECAY):
    """DPA-VMI: DPA projective transforms with VMI-style variance tuning."""
    _ensure_dpa_hma_seed()
    adv = tf.Variable(tf.identity(x), trainable=True, dtype=tf.float32)
    momentum = tf.zeros_like(x)
    alpha = EPSILON / num_iter
    radius = beta * EPSILON
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    kernel = gaussian_kernel(k=5, sigma=1.0)

    for _ in range(num_iter):
        nes = tf.Variable(adv + decay * alpha * momentum, trainable=True, dtype=tf.float32)

        with tf.GradientTape() as hard_tape:
            hard_tape.watch(nes)
            hard_emb = compute_embedding(model, nes)
            hard_loss = verification_loss(model, hard_emb, tgt_emb, attack_type)
        hard_grad = hard_tape.gradient(hard_loss, nes)
        hard_grad = tf.zeros_like(nes) if hard_grad is None else tf.where(
            tf.math.is_finite(hard_grad), hard_grad, tf.zeros_like(hard_grad)
        )

        with tf.GradientTape() as tape:
            tape.watch(nes)
            batch = _dpa_hma_transform_batch(nes, hard_grad, num_copies)
            tgt_rep = tf.repeat(tgt_emb, num_copies, axis=0)
            emb = compute_embedding(model, batch)
            loss = verification_loss(model, emb, tgt_rep, attack_type)
        cur_grad = tape.gradient(loss, nes)
        cur_grad = tf.zeros_like(nes) if cur_grad is None else tf.where(
            tf.math.is_finite(cur_grad), cur_grad, tf.zeros_like(cur_grad)
        )

        neighbor_grad_sum = tf.zeros_like(x)
        for _ in range(num_copies):
            noise = tf.random.uniform(tf.shape(nes), minval=-radius, maxval=radius)
            nes_neighbor = tf.Variable(tf.clip_by_value(nes + noise, -1.0, 1.0), trainable=True, dtype=tf.float32)
            with tf.GradientTape() as tape_n:
                tape_n.watch(nes_neighbor)
                batch_n = _dpa_hma_transform_batch(nes_neighbor, hard_grad, num_copies=4)
                tgt_rep_n = tf.repeat(tgt_emb, 4, axis=0)
                emb_n = compute_embedding(model, batch_n)
                loss_n = verification_loss(model, emb_n, tgt_rep_n, attack_type)
            g_n = tape_n.gradient(loss_n, nes_neighbor)
            g_n = tf.zeros_like(nes) if g_n is None else g_n
            neighbor_grad_sum += g_n
        avg_neighbor_grad = neighbor_grad_sum / float(num_copies)
        avg_neighbor_grad = tf.where(
            tf.math.is_finite(avg_neighbor_grad), avg_neighbor_grad, tf.zeros_like(avg_neighbor_grad)
        )

        corrected_grad = cur_grad + (avg_neighbor_grad - cur_grad)
        smoothed_grad = tf.nn.depthwise_conv2d(corrected_grad, kernel, [1, 1, 1, 1], 'SAME')

        grad_norm = smoothed_grad / (tf.reduce_mean(tf.abs(smoothed_grad)) + 1e-8)
        momentum = decay * momentum + grad_norm

        adv.assign(adv + alpha * tf.sign(momentum))
        adv.assign(tf.clip_by_value(adv, x - EPSILON, x + EPSILON))
        adv.assign(tf.clip_by_value(adv, -1.0, 1.0))

    return tf.identity(adv)




def dynamic_morph_mi_fgsm(model, src, tgt, attack_type, input_size):
    """Assignment 4: D-FMA (Pre-aligned Semantic Mixing)"""
    import cv2
    h, w = input_size
    mask = np.zeros((h, w, 3), dtype=np.float32)
    
    mask[int(h*0.35):int(h*0.52), int(w*0.20):int(w*0.45), :] = 1.0  
    mask[int(h*0.35):int(h*0.52), int(w*0.55):int(w*0.80), :] = 1.0  
    mask[int(h*0.48):int(h*0.70), int(w*0.38):int(w*0.62), :] = 1.0  
    
    mask = cv2.GaussianBlur(mask, (25, 25), 0)
    tf_mask = tf.convert_to_tensor(mask, dtype=tf.float32)
    
    morphed_tensor = (tgt * tf_mask) + (src * (1.0 - tf_mask))
    
    adv = tf.identity(morphed_tensor)
    g = tf.zeros_like(adv)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(compute_embedding(model, tgt), axis=1)
    
    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)
            
        grad = tape.gradient(loss, adv)
        grad = grad / (tf.reduce_mean(tf.abs(grad)) + 1e-8)
        g = DECAY * g + grad
        adv = adv + alpha * tf.sign(g)
        adv = tf.clip_by_value(adv, morphed_tensor - EPSILON, morphed_tensor + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)
        
    # --- EVALUATION HOOK FOR DYNAMIC MORPH ONLY ---
    try:
        for victim_name in ['Facenet512', 'ArcFace', 'GhostFaceNet', 'VGG-Face']:
            v_size = ATTACKER_MODELS[victim_name]
            v_model = build_attacker(victim_name)
            v_adv = tf.image.resize(adv, v_size)
            v_tgt = tf.image.resize(tgt, v_size)
            emb_adv = compute_embedding(v_model, v_adv)
            emb_tgt = compute_embedding(v_model, v_tgt)
            sim = float(tf.reduce_sum(emb_adv * emb_tgt, axis=1).numpy()[0])
            _EVAL_RECORDS.append({
                'victim': victim_name,
                'attack_type': attack_type,
                'similarity': sim
            })
    except Exception:
        pass
        
    return adv

def vmi_fgsm(model, x, tgt_emb, attack_type, beta=1.5, n=20):
    """Variance-tuned momentum attack adapted for CNN face verification.

    The source method estimates local gradient variance around the current
    image. The face-verification adaptation keeps that update rule and uses
    the shared embedding cosine objective.
    """
    adv = tf.identity(x)
    momentum = tf.zeros_like(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)

    for _ in range(NUM_ITER):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            emb = compute_embedding(model, adv)
            loss = verification_loss(model, emb, tgt_emb, attack_type)
        grad = tape.gradient(loss, adv)

        grad_var = tf.zeros_like(grad)
        for _ in range(n):
            neighbor = adv + tf.random.uniform(
                tf.shape(adv), -beta * EPSILON, beta * EPSILON)
            neighbor = tf.clip_by_value(neighbor, -1.0, 1.0)
            with tf.GradientTape() as neighbor_tape:
                neighbor_tape.watch(neighbor)
                emb_neighbor = compute_embedding(model, neighbor)
                neighbor_loss = verification_loss(model, emb_neighbor, tgt_emb, attack_type)
            neighbor_grad = neighbor_tape.gradient(neighbor_loss, neighbor)
            grad_var += neighbor_grad - grad

        tuned_grad = grad + grad_var / float(n)
        tuned_grad /= tf.reduce_mean(tf.abs(tuned_grad)) + 1e-8
        momentum = DECAY * momentum + tuned_grad
        adv = adv + alpha * tf.sign(momentum)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


def mef_attack(model, x, tgt_emb, attack_type):
    """Maximin Expected Flatness adapted for CNN face verification."""
    adv = tf.identity(x)
    alpha = EPSILON / NUM_ITER
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    grad_prev = tf.zeros_like(x)
    grad_pgia = tf.zeros([MEF_SAMPLE_NUM] + x.shape.as_list(), dtype=x.dtype)

    for _ in range(NUM_ITER):
        grad_list = []
        for k in range(MEF_SAMPLE_NUM):
            noise = tf.random.uniform(
                tf.shape(adv), -MEF_GAMMA * EPSILON,
                MEF_GAMMA * EPSILON, dtype=adv.dtype)
            img_near = adv + noise
            img_min = img_near + MEF_KESAI * EPSILON * grad_pgia[k]
            with tf.GradientTape() as tape:
                tape.watch(img_min)
                emb = compute_embedding(model, img_min)
                loss = verification_loss(model, emb, tgt_emb, attack_type)
            grad = tape.gradient(loss, img_min)
            grad = tf.where(tf.math.is_finite(grad), grad, tf.zeros_like(grad))
            grad_list.append(grad)

        grad_stack = tf.stack(grad_list, axis=0)
        grad_norm = grad_stack / (
            tf.reduce_mean(tf.abs(grad_stack), axis=[2, 3, 4], keepdims=True)
            + 1e-8
        )
        grad_pgia = grad_norm - MEF_INNER_MU * grad_pgia
        grad = tf.reduce_mean(grad_stack, axis=0)
        grad /= tf.reduce_mean(tf.abs(grad)) + 1e-8
        grad += MEF_OUTER_MU * grad_prev
        grad_prev = grad
        adv = adv + alpha * tf.sign(grad)
        adv = tf.clip_by_value(adv, x - EPSILON, x + EPSILON)
        adv = tf.clip_by_value(adv, -1.0, 1.0)

    return adv


# ANDA (Asymptotically Normal Distribution Attack) by Pranjali(KIET)
# Paper basis: "Strong Transferable Adversarial Attacks via Ensembled
# Asymptotically Normal Distribution Learning" (CVPR 2024), Fang et al.
class ANDAStatistics:

    def __init__(self, shape):
        self.shape = tuple(shape)
        self._flat_dim = int(np.prod(self.shape))
        self.n_models = 0.0
        self.noise_mean = tf.zeros((1,) + self.shape, dtype=tf.float32)
        self.noise_cov_mat_sqrt = tf.zeros([0, self._flat_dim], dtype=tf.float32)
 
    def collect_stat(self, noise):
        """noise: tensor of shape (bs,) + self.shape, one gradient per augmentation."""
        bs = int(noise.shape[0])
        bs_f = float(bs)
        # Running mean update, identical in form to the official:
        #   mean_(t+1) = mean_t * n/(n+bs) + sum(noise)/(n+bs)
        new_mean = (
            self.noise_mean * (self.n_models / (self.n_models + bs_f))
            + tf.reduce_sum(noise, axis=0, keepdims=True) / (self.n_models + bs_f)
        )
        # Deviation of each augmented sample from the *updated* mean, stacked
        # as additional rows/columns of the covariance square-root matrix D.
        dev = tf.reshape(noise - new_mean, [bs, self._flat_dim])
        self.noise_cov_mat_sqrt = tf.concat([self.noise_cov_mat_sqrt, dev], axis=0)
        self.noise_mean = new_mean
        self.n_models += bs_f
 
    def sample(self, n_sample=1, scale=1.0, seed=None):
        """Draw perturbation(s) from the learned Gaussian posterior N(mean, cov)."""
        if seed is not None:
            tf.random.set_seed(seed)
        mean = self.noise_mean
        if scale == 0.0:
            assert n_sample == 1
            return mean
        cov_sqrt = self.noise_cov_mat_sqrt
        k = int(cov_sqrt.shape[0])
        rand = tf.random.normal([n_sample, k])
        cov_sample = tf.matmul(rand, cov_sqrt) / tf.sqrt(tf.cast(k - 1, tf.float32))
        rand_sample = tf.reshape(cov_sample, (n_sample,) + self.shape)
        return mean + scale * rand_sample
 
 
def _anda_get_thetas(n_ens, min_r, max_r):
    
    n = int(round(math.sqrt(n_ens)))
    if n * n != n_ens:
        raise ValueError('ANDA requires n_ens to be a perfect square, as in the official implementation.')
    coords = np.linspace(min_r, max_r, n)
    thetas_ij = [(float(i), float(j)) for i in coords for j in coords]
    return thetas_ij
 
 
def _anda_translate_batch(batch, thetas_ij, width, height):
   
    transforms = []
    for (i, j) in thetas_ij:
        tx = i * (float(width) / 2.0)
        ty = j * (float(height) / 2.0)
        transforms.append([1.0, 0.0, tx, 0.0, 1.0, ty, 0.0, 0.0])
    transforms = tf.constant(transforms, dtype=tf.float32)
    out_shape = tf.constant([height, width], dtype=tf.int32)
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.cast(batch, tf.float32),
        transforms=transforms,
        output_shape=out_shape,
        interpolation='BILINEAR',
        fill_mode='CONSTANT',
        fill_value=0.0,
    )
 
 
def anda_attack(
    model,
    x,
    tgt_emb,
    attack_type,
    input_size,
    n_ens: int = ANDA_N_ENS,
    aug_max: float = ANDA_AUG_MAX,
    num_iter: int = ANDA_NUM_ITER,
    sample: bool = False,
):
    """ANDA adapted to embedding-based face verification.
     The only intentional algorithmic substitution is the loss: the original
    cross-entropy classification loss is replaced with this repository's
    cosine-similarity `attack_loss(...)`, per assignment requirements.
    """
    thetas_ij = _anda_get_thetas(n_ens, -aug_max, aug_max)
    width, height = int(input_size[0]), int(input_size[1])
    alpha = EPSILON / num_iter
    tgt_emb = tf.nn.l2_normalize(tgt_emb, axis=1)
    is_impersonation = str(attack_type).strip().lower() == 'impersonation_attack'
 
    xt = tf.identity(x)
    stat = ANDAStatistics(shape=tuple(int(d) for d in x.shape[1:]))
    sample_xt = None
 
    for it in range(num_iter):
        xt_batch = tf.repeat(xt, n_ens, axis=0)
        with tf.GradientTape() as tape:
            tape.watch(xt_batch)
            aug_batch = _anda_translate_batch(xt_batch, thetas_ij, width, height)
            emb = compute_embedding(model, aug_batch)
            tgt_rep = tf.repeat(tgt_emb, n_ens, axis=0)
            cos = tf.reduce_sum(emb * tgt_rep, axis=1)
            loss = attack_loss(cos, attack_type)
        grad = tape.gradient(loss, xt_batch)
        grad = tf.where(tf.math.is_finite(grad), grad, tf.zeros_like(grad))
 
        stat.collect_stat(grad)
        sample_noise = stat.noise_mean
 
        if sample and it == num_iter - 1:
            sample_noise_draw = stat.sample(n_sample=1, scale=1.0)[0]
            sample_xt = xt + alpha * tf.sign(sample_noise_draw)
            sample_xt = tf.clip_by_value(sample_xt, x - EPSILON, x + EPSILON)
            sample_xt = tf.clip_by_value(sample_xt, -1.0, 1.0)
 
        xt = xt + alpha * tf.sign(sample_noise)
        xt = tf.clip_by_value(xt, x - EPSILON, x + EPSILON)
        xt = tf.clip_by_value(xt, -1.0, 1.0)
 
    if sample:
        return sample_xt
    return xt


def build_attacker(model_name: str):
    from deepface import DeepFace

    return DeepFace.build_model(model_name).model


FACESM_ATTACKS = [name for name in ALL_ATTACKS if name != "DYNAMIC_MORPH"]

def run_attack(attack_name: str, model, src, tgt, attack_type: str, input_size,
               *, objective="facesm", source_lambda=0.20):
    """Generate one pair; select vanilla or FaceSM without changing attack dynamics."""
    if objective not in ("vanilla", "facesm"):
        raise ValueError(f"Unsupported objective: {objective}")
    if attack_name not in ALL_ATTACKS:
        raise ValueError(f"Unsupported attack: {attack_name}")
    attack_type = str(attack_type).strip().lower()
    if attack_type not in ("impersonation_attack", "dodging_attack"):
        raise ValueError(f"Unsupported attack type: {attack_type}")
    if objective == "facesm":
        if attack_name not in FACESM_ATTACKS:
            raise ValueError(f"FaceSM is not supported for {attack_name}")
        tf.debugging.assert_equal(tf.shape(src)[0], 1, message="Use one source pair at a time")
        tf.debugging.assert_equal(tf.shape(tgt)[0], 1, message="Use one target pair at a time")
        model = FaceSMModel(model, src, source_lambda)
    tgt_emb = compute_embedding(model, tgt)
    if attack_name == 'PGD':
        return pgd_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'MI_FGSM':
        return mi_fgsm(model, src, tgt_emb, attack_type)
    if attack_name == 'TI_FGSM':
        return ti_fgsm(model, src, tgt_emb, attack_type)
    if attack_name == 'SI_NI_FGSM':
        return si_ni_fgsm(model, src, tgt_emb, attack_type)
    if attack_name == 'MI_ADMIX_DI_TI':
        pool_imgs = tf.concat([src, tgt, src], axis=0)
        return mi_admix_di_ti(model, src, tgt_emb, attack_type, pool_imgs, input_size)
    if attack_name == 'MIG':
        return mig_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'ADAMSI_FGM':
        return adamsi_fgm(model, src, tgt_emb, attack_type)
    if attack_name == 'BPA_CNN':
        return bpa_cnn(model, src, tgt_emb, attack_type)
    if attack_name == 'BSR':
        return bsr(model, src, tgt_emb, attack_type)
    if attack_name == 'DECOWA':
        return decowa(model, src, tgt_emb, attack_type, input_size)
    if attack_name == 'SIA_MI_TI':
        return sia_mi_ti(model, src, tgt_emb, attack_type)
    if attack_name == 'SIA':
        return sia_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'OPS':
        return ops_attack(model, src, tgt_emb, attack_type, input_size)
    if attack_name == 'ATT_CNN':
        return att_cnn_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'ATT_CNN_PATCH':
        return att_cnn_patch_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'LI_BOOST_MI':
        return li_boost_mi(model, src, tgt_emb, attack_type)
    if attack_name == 'GRA':
        return gra_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'PGN':
        return pgn_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'DPA_HMA':
        return dpa_hma(model, src, tgt_emb, attack_type)
    if attack_name == 'DPA_VMI':
        return dpa_vmi(model, src, tgt_emb, attack_type)
    if attack_name == 'VMI_FGSM':
        return vmi_fgsm(model, src, tgt_emb, attack_type)
    if attack_name == 'MEF':
        return mef_attack(model, src, tgt_emb, attack_type)
    if attack_name == 'DYNAMIC_MORPH':
        return dynamic_morph_mi_fgsm(model, src, tgt, attack_type, input_size)
    if attack_name == 'ANDA':
        return anda_attack(model, src, tgt_emb, attack_type, input_size)
    raise ValueError(f'Unsupported attack: {attack_name}')
