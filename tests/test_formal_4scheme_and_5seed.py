import unittest

import numpy as np
import pandas as pd

from scripts import formal_4scheme_and_5seed as experiment


class EncodingTest(unittest.TestCase):
    def test_relative_targets_preserve_exit_and_follow_each_current_category(self):
        features = pd.DataFrame({"category": [1, 3, 4, 2]})
        labels = np.array([0, 3, 1, 1])
        result, empty = experiment.relative_targets(((features, labels), (features.iloc[:0], labels[:0])))
        np.testing.assert_array_equal(result, [0, 1, 2, 4])
        self.assertEqual(len(empty), 0)
        with self.assertRaisesRegex(ValueError, "aligned labels"):
            experiment.relative_targets(((features, labels[:2]),))

    def test_replacing_neural_targets_keeps_inputs_and_prefix_lengths(self):
        rows = experiment.models.NeuralRows([[0.], [1.]], [1, 2], [3, 4], np.array([1, 2]))
        replacement = experiment.replace_targets(rows, [2, 1])
        np.testing.assert_array_equal(rows.labels.numpy(), [1, 2])
        np.testing.assert_array_equal(replacement.labels.numpy(), [2, 1])
        np.testing.assert_array_equal(replacement.numeric.numpy(), rows.numeric.numpy())
        np.testing.assert_array_equal(replacement.category.numpy(), rows.category.numpy())
        np.testing.assert_array_equal(replacement.lengths, rows.lengths)


class ComparisonTest(unittest.TestCase):
    def test_gain_difference_and_bootstrap_use_same_exit_scores_per_scheme(self):
        labels = np.array([0, 1, 0, 1])
        scores = {"original": np.array([.1, .9, .1, .9]), "relative": np.array([.9, .1, .9, .1]),
                  "independent": np.array([.5, .5, .5, .5])}
        ap = experiment.ap_points(labels, scores)
        self.assertEqual((ap["gain_orig"], ap["gain_rel"], ap["gain_rel_minus_orig"]), (0., -.5, -.5))
        uncertainty = experiment.score_comparison(labels, [0, 0, 1, 1], scores, resamples=20)
        self.assertEqual(uncertainty["gain_relative_minus_original"]["ci_95"], [-.5, -.5])

    def test_seed_summaries_are_separate_from_score_averaging(self):
        a = {"original": np.array([.1, .3]), "relative": np.array([.2, .5]),
             "independent": np.array([.5, .7])}
        b = {"original": np.array([.5, .3]), "relative": np.array([.6, .5]),
             "independent": np.array([.9, .7])}
        mean = experiment.average_predictions([a, b])
        np.testing.assert_allclose(mean["original"], [.3, .3])
        np.testing.assert_allclose(mean["relative"], [.4, .5])
        np.testing.assert_allclose(mean["independent"], [.7, .7])
        out = experiment.seed_statistics([{"ap": .25}, {"ap": .75}])["ap"]
        self.assertEqual(out, {"mean": .5, "sd": .25, "min": .25, "max": .75})
        for function in (experiment.average_predictions, experiment.seed_statistics):
            with self.assertRaisesRegex(ValueError, "at least one run"):
                function([])


if __name__ == "__main__":
    unittest.main()
