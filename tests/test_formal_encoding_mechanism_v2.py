import unittest

import numpy as np
import pandas as pd

from scripts import formal_encoding_mechanism_v2 as mechanism


class CodecTest(unittest.TestCase):
    def test_round_trip_and_stay_alignment(self):
        k = 5
        for kind, seed in [("original", None), ("relative", None), *(
            (kind, seed) for kind, seeds in mechanism.SEEDS.items() for seed in seeds
        )]:
            with self.subTest(kind=kind, seed=seed):
                forward, inverse = mechanism.codec(k, kind, seed)
                expected = np.tile(np.arange(k + 1), (k, 1))
                np.testing.assert_array_equal(np.take_along_axis(inverse, forward, axis=1), expected)
                np.testing.assert_array_equal(forward[:, 0], 0)
                if kind in ("relative", "stay_aligned_cond_perm"):
                    np.testing.assert_array_equal(forward[np.arange(k), np.arange(1, k + 1)], 1)
                if kind == "cond_random_perm":
                    self.assertGreater(len(set(forward[np.arange(k), np.arange(1, k + 1)])), 1)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            mechanism.codec(0, "relative")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            mechanism.codec(k, "global_perm")

    def test_vocabulary_control_remaps_labels_and_context_but_preserves_features(self):
        x = pd.DataFrame({"category": [1, 3, 2]})
        splits = [(x, np.array([0, 1, 2])), (x, np.array([3, 2, 0])), (x.iloc[:0], np.array([], dtype=int))]
        restricted, names, mapping, dropped, donor = mechanism.controlled_vocab(
            splits, ["Exit", "one", "other", "unknown"],
        )
        self.assertEqual(names, ["Exit", "one", "other"])
        self.assertEqual(dropped, ["unknown"])
        self.assertIsNone(donor)
        self.assertIs(restricted[1][0], x)
        np.testing.assert_array_equal(restricted[1][1], [2, 2, 0])
        c, labels = mechanism.target_transform(restricted, *mechanism.codec(2, "relative"), mapping)
        np.testing.assert_array_equal(c[1], [0, 1, 1])
        np.testing.assert_array_equal(labels[1], [2, 1, 0])
        self.assertEqual(len(labels[2]), 0)
        self.assertIsNone(mechanism.controlled_vocab(splits, ["Exit", "one", "other"]))
        _, relocated, remap, _, donor = mechanism.controlled_vocab(splits, ["Exit", "one", "two", "other"])
        self.assertEqual((relocated, donor), (["Exit", "other", "two"], "one"))
        np.testing.assert_array_equal(remap, [0, 1, 2, 1])
        with self.assertRaisesRegex(ValueError, "requires other"):
            mechanism.controlled_vocab(splits, ["Exit", "one", "two", "unknown"])


class PairedEffectsTest(unittest.TestCase):
    def test_stage2_difference_and_bootstrap_sign(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        bad = np.array([0, 2, 1, 0, 2, 1])
        predictions = {"original": {"B": bad, "D": bad}, "relative": {"B": bad, "D": y}}
        result = mechanism.stage2_interval(y, np.repeat(np.arange(2), 3), predictions, 3, 20)
        self.assertAlmostEqual(result["difference"], 2 / 3)
        np.testing.assert_allclose(result["ci_95"], [2 / 3, 2 / 3])
        with self.assertRaisesRegex(ValueError, "aligned nonempty"):
            mechanism.stage2_interval(y[:0], [], predictions, 3, 20)

    def test_alignment_contrast_uses_paired_seed_means_not_an_ensemble(self):
        scores = {"original": .4, "relative": .5, "independent": .6}
        for kind, seeds in mechanism.SEEDS.items():
            scores.update({f"{kind}/{seed}": .5 if kind == "stay_aligned_cond_perm" else .4 for seed in seeds})
        contrasts = mechanism.ap_contrasts(scores)
        for key in ("stay_alignment_mean_gain_minus_conditional_random", "relative_minus_original_gain"):
            self.assertAlmostEqual(sum(scores[name] * w for name, w in contrasts[key].items()), -.1)


if __name__ == "__main__":
    unittest.main()
