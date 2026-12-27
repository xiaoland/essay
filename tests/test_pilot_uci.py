import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from scripts import pilot_uci as pilot


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "session_id": [1, 1, 1, 1, 2, 2],
            "month": [4, 4, 4, 4, 5, 6],
            "order": [1, 2, 3, 4, 1, 2],
            "category": [1, 1, 2, 1, 3, 4],
            "price": [9, 9, 4, 9, 2, 3],
            "model": ["a", "a", "b", "a", "x", "y"],
        })

    def test_cross_month_exclusion_and_prefix_audit(self):
        kept, excluded = pilot.exclude_cross_month_sessions(self.data)
        self.assertEqual(excluded, {"sessions_dropped": 1, "clicks_dropped": 2})
        features = pilot.prefix_features(kept)
        self.assertEqual(features.to_numpy().tolist(), [
            [1, 9, 1, 0, 0], [1, 9, 2, 1, 0], [2, 4, 3, 0, 1], [1, 9, 4, 2, 2],
        ])
        self.assertEqual(pilot.next_category(kept).tolist(), [1, 2, 1, 0])
        self.assertEqual(pilot.audit_prefixes(kept, features, samples=4)["exact_matches"], 4)
        features.loc[0, "interaction_count"] = 4
        with self.assertRaisesRegex(AssertionError, "Prefix feature mismatch"):
            pilot.audit_prefixes(kept, features, samples=4)


class EvaluationTest(unittest.TestCase):
    def test_threshold_matches_exhaustive_search_with_ties(self):
        labels = np.array([0, 0, 1, 2, 3, 4, 2, 3])
        scores = np.array([0.9, 0.8, 0.8, 0.8, 0.3, 0.2, 0.1, 0.2])
        continuing = np.array([1, 1, 1, 2, 2, 4, 2, 3])
        candidates = [*np.unique(scores), np.nextafter(scores.max(), np.inf)]
        best = max(
            (f1_score(labels, pilot.apply_threshold(scores, continuing, threshold),
                      labels=pilot.CLASSES, average="macro", zero_division=0), threshold)
            for threshold in candidates
        )
        tuned = pilot.tune_threshold(labels, scores, continuing)
        self.assertAlmostEqual(tuned["validation_macro_f1"], best[0])
        self.assertEqual(tuned["threshold"], best[1])
        with self.assertRaisesRegex(ValueError, "empty validation"):
            pilot.tune_threshold(labels[:0], scores[:0], continuing[:0])

    def test_continue_outcomes(self):
        labels = np.array([0, 1, 2, 3, 4])
        preds = np.array([0, 0, 1, 3, 4])
        scores = np.array([1.0, 0.6, 0.4, 0.2, 0.1])
        result = pilot.evaluate(labels, preds, scores)["continue_breakdown"]
        self.assertEqual(result, {
            "actual_continue_rows": 4,
            "misclassified_as_exit_pct": 25.0,
            "wrong_category_pct": 25.0,
            "correct_category_pct": 50.0,
        })
        self.assertIsNone(pilot.evaluate(labels[:1], preds[:1], scores[:1])[
            "continue_breakdown"
        ]["correct_category_pct"])

    def test_markov_probabilities_use_train_only(self):
        train_cat = np.array([1, 1, 2, 2])
        train_y = np.array([0, 2, 1, 1])
        result = pilot.markov_probabilities(train_cat, train_y, np.array([2, 1, 3]))
        np.testing.assert_allclose(result, [[0, 1, 0, 0, 0], [0.5, 0, 0.5, 0, 0], [0.25, 0.5, 0.25, 0, 0]])

    def test_paired_bootstrap_matches_expanded_session_draws(self):
        truth = np.array([0, 1, 0, 2, 4, 0, 2])
        sessions = np.array([10, 10, 20, 20, 20, 30, 30])
        unified = np.array([0.4, 0.6, 0.6, 0.2, 0.1, 0.7, 0.5])
        staged = np.array([0.8, 0.2, 0.5, 0.6, 0.1, 0.7, 0.4])
        result = pilot.paired_bootstrap(truth, sessions, unified, staged, resamples=25)
        groups = [np.flatnonzero(sessions == sid) for sid in sorted(set(sessions))]
        rng = np.random.default_rng(pilot.SEED)
        draws = []
        for _ in range(25):
            idx = np.concatenate([groups[i] for i in rng.integers(3, size=3)])
            draws.append(average_precision_score(truth[idx] == 0, staged[idx])
                         - average_precision_score(truth[idx] == 0, unified[idx]))
        self.assertEqual(result["session_count"], 3)
        np.testing.assert_allclose(result["ci_95"], np.percentile(draws, [2.5, 97.5]))
        with self.assertRaisesRegex(ValueError, "at least one resample"):
            pilot.paired_bootstrap(truth, sessions, unified, staged, resamples=0)


if __name__ == "__main__":
    unittest.main()
