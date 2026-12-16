import contextlib
import io
import unittest

import numpy as np
import pandas as pd
import tensorflow as tf

from core import transfer_attack_core as core
from tools.summarize_mmia import summarize


class MMIATests(unittest.TestCase):
    def test_attack_bounds_and_objectives(self):
        tf.keras.utils.set_random_seed(12)
        model = tf.keras.Sequential([tf.keras.layers.Input((16, 16, 3)),
                                     tf.keras.layers.Flatten(), tf.keras.layers.Dense(8)])
        source = tf.random.uniform((1, 16, 16, 3), -.7, .7)
        target = tf.random.uniform((1, 16, 16, 3), -.7, .7)
        for objective in ('vanilla', 'facesm'):
            for goal in ('impersonation_attack', 'dodging_attack'):
                with self.subTest(objective=objective, goal=goal):
                    adv = core.run_attack('MMIA', model, source, target, goal, (16, 16), objective=objective)
                    self.assertTrue(np.isfinite(adv).all())
                    self.assertLessEqual(float(tf.reduce_max(tf.abs(adv - source))), core.EPSILON + 1e-6)
                    self.assertLessEqual(float(tf.reduce_max(tf.abs(adv))), 1.0)
                    self.assertGreater(float(tf.reduce_max(tf.abs(adv - source))), 0)

    def test_bad_parameters_fail_clearly(self):
        x = tf.zeros((1, 8, 8, 3))
        for kwargs in ({'samples': 0}, {'mask_fraction': 0}, {'mask_fraction': 1.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                core.mmia_attack(None, x, None, 'dodging_attack', **kwargs)
        with self.assertRaises(ValueError):
            core.mmia_attack(None, tf.zeros((2, 8, 8, 3)), None, 'dodging_attack')

    def test_summary_rejects_bad_inputs(self):
        pairs = pd.DataFrame([{'row_id': i, 'img1': f'a{i}', 'img2': f'b{i}',
                               'dataset': 'lfw_pairs', 'attack_type': 'dodging_attack'} for i in range(20)])
        scores = pairs.assign(attacker_model='Facenet512', objective='facesm', source_lambda=.2,
                              Facenet512_clean=.5, Facenet512_MMIA_SM_adv=.2,
                              Facenet512_MI_FGSM_SM_adv=.4)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            summarize(scores, pairs)
        self.assertIn('overall: 20/20', output.getvalue())
        for field, value in [('img1', 'wrong'), ('attack_type', 'unknown'),
                             ('Facenet512_clean', float('nan')), ('source_lambda', .4)]:
            bad = scores.copy()
            bad.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(bad, pairs)


if __name__ == '__main__':
    unittest.main()
