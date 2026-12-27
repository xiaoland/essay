import unittest

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from scripts import formal_uci as formal


def macro_f1(labels, predictions):
    return f1_score(labels, predictions, average="macro", labels=formal.uci.CLASSES, zero_division=0)


class ThresholdTest(unittest.TestCase):
    def test_shared_threshold_optimizes_mean_at_all_distinct_scores(self):
        labels = np.array([0, 0, 1, 2, 3, 4, 2, 3])
        scores = np.array([0.9, 0.8, 0.8, 0.8, 0.3, 0.2, 0.1, 0.2])
        categories = {"A": np.array([1, 1, 1, 2, 2, 4, 2, 3]), "C": np.array([1, 2, 4, 1, 3, 4, 2, 4])}
        candidates = [*np.unique(scores), np.nextafter(scores.max(), np.inf)]
        best = max(
            (np.mean([macro_f1(labels, np.where(scores >= candidate, 0, category))
                      for category in categories.values()]), candidate)
            for candidate in candidates
        )
        result = formal.tune_joint_threshold(labels, scores, categories)
        self.assertEqual(result["threshold"], best[1])
        self.assertAlmostEqual(result["validation_mean_macro_f1"], best[0])
        for name, category in categories.items():
            self.assertAlmostEqual(
                result["validation_macro_f1_by_cell"][name],
                macro_f1(labels, np.where(scores >= best[1], 0, category)),
            )
        with self.assertRaisesRegex(ValueError, "validation rows"):
            formal.tune_joint_threshold(labels[:0], scores[:0], {})

    def test_factorial_shares_exit_decisions_but_swaps_categories(self):
        labels = np.array([0, 0, 1, 2, 3, 4])
        probabilities = np.array([
            [0.8, 0.2, 0, 0, 0], [0.7, 0, 0.3, 0, 0], [0.2, 0.8, 0, 0, 0],
            [0.2, 0, 0.8, 0, 0], [0.2, 0, 0, 0.8, 0], [0.2, 0, 0, 0, 0.8],
        ])
        independent_exit = np.array([0.8, 0.2, 0.1, 0.4, 0.1, 0.1])
        independent_category = np.array([2, 1, 2, 1, 3, 4])
        inputs = probabilities, independent_exit, independent_category
        preds, scores, thresholds = formal.make_predictions(labels, inputs, inputs)
        self.assertEqual(set(thresholds["tau_U"]["validation_macro_f1_by_cell"]), {"A", "C"})
        self.assertEqual(set(thresholds["tau_S"]["validation_macro_f1_by_cell"]), {"B", "D"})
        self.assertEqual(set(thresholds["A_indiv"]["validation_macro_f1_by_cell"]), {"A_indiv"})
        self.assertEqual(set(thresholds["D_indiv"]["validation_macro_f1_by_cell"]), {"D_indiv"})
        for a, b, raw_scores in (("A", "C", probabilities[:, 0]), ("B", "D", independent_exit)):
            np.testing.assert_array_equal(preds[a] == 0, preds[b] == 0)
            np.testing.assert_array_equal(scores[a], raw_scores)
            np.testing.assert_array_equal(scores[b], raw_scores)
            self.assertFalse(np.array_equal(preds[a], preds[b]))
        np.testing.assert_array_equal(preds["unified_argmax"], probabilities.argmax(axis=1))


class MetricsTest(unittest.TestCase):
    def test_exit_calibration_includes_both_endpoints_and_bins_together(self):
        result = formal.binary_calibration(np.array([1, 0, 1, 0]), np.array([0, 0.1, 0.12, 1]))
        self.assertAlmostEqual(result["exit_brier"], (0.9**2 + 0.12**2) / 4)
        self.assertAlmostEqual(result["exit_ece"], (0.9 - 0.12) / 4)
        with self.assertRaisesRegex(ValueError, "test rows"):
            formal.binary_calibration([], [])

    def test_depth_conditional_accuracy_uses_common_continue_mask(self):
        depth, labels = np.array([1, 2, 2, 2, 11]), np.array([0, 1, 2, 1, 0])
        unified = np.array([0.4, 0.1, 0.8, 0.5, 0.9])
        independent = np.array([0.9, 0.2, 0.6, 0.3, 0.1])
        predictions = {
            "A": np.array([1, 1, 0, 2, 0]), "C": np.array([2, 1, 0, 1, 0]),
            "B": np.array([0, 1, 0, 0, 2]), "D": np.array([0, 2, 0, 0, 1]),
        }
        rows = formal.depth_analysis(depth, labels, predictions, unified, independent)
        self.assertEqual(rows["2"]["samples"], 3)
        self.assertIsNone(rows["2"]["exit_ap_difference"])
        self.assertEqual(rows["2"]["conditional_category_accuracy"]["A vs C"], {
            "actual_and_predicted_continue": 2, "A": 0.5, "C": 1.0,
        })
        self.assertEqual(rows["2"]["conditional_category_accuracy"]["B vs D"], {
            "actual_and_predicted_continue": 1, "B": 1.0, "D": 0.0,
        })
        self.assertEqual(rows["11+"]["exit_rate"], 1.0)
        self.assertIsNone(rows["3-5"]["exit_rate"])
        predictions["C"][2] = 2
        with self.assertRaisesRegex(AssertionError, "different continue decisions"):
            formal.depth_analysis(depth, labels, predictions, unified, independent)

    def test_paired_bootstrap_matches_explicit_session_row_expansion(self):
        labels = np.array([0, 1, 0, 2, 3, 0, 4])
        sessions = np.array([1, 1, 2, 2, 2, 3, 3])
        u = np.array([0.4, 0.7, 0.6, 0.3, 0.1, 0.8, 0.5])
        s = np.array([0.8, 0.2, 0.5, 0.6, 0.1, 0.7, 0.4])
        names = sorted({name for pair in formal.CONTRASTS for name in pair})
        prediction_rng = np.random.default_rng(123)
        predictions = {name: prediction_rng.integers(0, 5, size=7) for name in names}
        result = formal.paired_bootstrap(labels, sessions, predictions, u, s, resamples=25)
        rng = np.random.default_rng(42)
        rows = [np.flatnonzero(sessions == group) for group in (1, 2, 3)]
        draws = []
        for _ in range(25):
            ids = np.concatenate([rows[i] for i in rng.integers(3, size=3)])
            f1 = {name: macro_f1(labels[ids], pred[ids]) for name, pred in predictions.items()}
            ap = average_precision_score(labels[ids] == 0, s[ids]) - average_precision_score(labels[ids] == 0, u[ids])
            draws.append([ap, *(f1[a] - f1[b] for a, b in formal.CONTRASTS)])
        intervals = [result["exit_ap_independent_minus_unified"]["ci_95"]]
        intervals.extend(result["macro_f1_differences"][f"{a} - {b}"]["ci_95"] for a, b in formal.CONTRASTS)
        np.testing.assert_allclose(intervals, np.percentile(draws, [2.5, 97.5], axis=0).T)
        self.assertEqual(result["test_sessions"], 3)


if __name__ == "__main__":
    unittest.main()
