import unittest

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from scripts import formal_mechanism_encoding as mechanism


class RelativeEncodingTest(unittest.TestCase):
    def test_exhaustive_round_trip_and_probability_permutation(self):
        for k in (4, 13):
            current = np.repeat(np.arange(1, k + 1), k + 1)
            labels = np.tile(np.arange(k + 1), k)
            encoded = mechanism.remap(current, labels, k)
            np.testing.assert_array_equal(encoded == 0, labels == 0)
            np.testing.assert_array_equal(encoded == 1, labels == current)
            np.testing.assert_array_equal(mechanism.remap(current, encoded, k, inverse=True), labels)
            relative = np.tile(np.arange(k + 1), (len(current), 1))
            original = mechanism.original_probabilities(current, relative, k)
            np.testing.assert_array_equal(original[np.arange(len(current)), labels], encoded)

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(mechanism.remap([], [], 4).size, 0)
        for current, labels, k in (([0], [1], 4), ([1], [5], 4), ([1, 2], [1], 4), ([1], [1], 0)):
            with self.subTest(current=current, labels=labels, k=k), self.assertRaises(ValueError):
                mechanism.remap(current, labels, k)


class BootstrapTest(unittest.TestCase):
    def test_paired_intervals_match_expanded_cluster_draws(self):
        y = np.array([0, 1, 0, 1, 0, 2, 1])
        clusters = np.array([1, 1, 2, 2, 3, 3, 3])
        scores = np.array([[.4, .5, .2, .4, .7, .3, .3],
                           [.5, .4, .8, .5, .4, .3, .2],
                           [.1, .9, .5, .3, .9, .1, .6]])
        stats = mechanism.compare_ap(y, clusters, *scores, resamples=20)
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(20):
            rows = np.concatenate([np.flatnonzero(clusters == c) for c in rng.integers(1, 4, size=3)])
            orig, rel, binary = (average_precision_score(y[rows] == 0, score[rows]) for score in scores)
            draws.append((binary - orig, binary - rel, orig - rel))
        intervals = [stats["original"]["gain_ci_95"], stats["relative"]["gain_ci_95"],
                     stats["gain_relative_minus_original"]["ci_95"]]
        np.testing.assert_allclose(intervals, np.percentile(draws, [2.5, 97.5], axis=0).T)
        with self.assertRaisesRegex(ValueError, "aligned rows"):
            mechanism.compare_ap(y, [], *scores)


class Stage2ErrorsTest(unittest.TestCase):
    def test_per_class_counts_and_macro_contributions(self):
        labels = np.array([0, 0, 1, 1, 2, 2, 2])
        predictions = {"B": [0, 1, 1, 2, 0, 2, 2], "D": [0, 2, 1, 1, 0, 1, 1]}
        report = mechanism.stage2_errors(labels, predictions, ["Exit", "a", "other", "absent"])
        rows = report["classes"]
        self.assertEqual(rows[0]["top_confusion_d"], {"target": "other", "count": 1})
        self.assertEqual((rows[2]["support"], rows[2]["predicted_count_d"], rows[2]["true_positive_count_d"]), (3, 1, 0))
        self.assertEqual(rows[2]["top_confusion_d"], {"target": "a", "count": 2})
        self.assertIsNone(rows[3]["top_confusion_b"])
        expected = [f1_score(labels, predictions[cell], labels=np.arange(4), average="macro", zero_division=0)
                    for cell in ("B", "D")]
        self.assertAlmostEqual(report["macro_f1_difference_d_minus_b"], expected[1] - expected[0])
        self.assertAlmostEqual(sum(row["macro_f1_contribution"] for row in rows), expected[1] - expected[0])


if __name__ == "__main__":
    unittest.main()
