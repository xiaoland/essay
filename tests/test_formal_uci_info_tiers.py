import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts import formal_uci_info_tiers as tiers


class InformationTiersTest(unittest.TestCase):
    def test_feature_selection_and_causal_sequence_boundary(self):
        x = pd.DataFrame({name: np.arange(35) for name in tiers.uci.FEATURES})
        x["category"] = np.resize([1, 2, 3, 4], len(x))
        y = np.zeros(len(x), dtype=int)
        sessions = np.r_[np.repeat(1, 33), 2, 2]
        splits = ((x, y),) * 3
        for tier, (columns, limit) in tiers.TIERS.items():
            selected = tiers.select_features(splits, tier)
            self.assertEqual(list(selected[0][0]), columns)
            rows = tiers.models.sequence_inputs(selected, (sessions,) * 3, limit, columns[1:])[0]
            (_, category, lengths), _ = rows.batch(np.array([32, 33]))
            self.assertEqual(lengths.tolist(), [limit, 1])
            np.testing.assert_array_equal(category[0, :limit], x["category"].iloc[33 - limit:33])
            self.assertEqual(category[1, 0].item(), x["category"].iloc[33])
        self.assertEqual(tiers.TIERS["current_only"][0], ["category", "price"])

    def test_truncation_counts_only_prefixes_longer_than_limit(self):
        x = pd.DataFrame({"interaction_count": [1, 32, 33, 34]})
        report = tiers.truncation({"train": (x, None), "test": (x.iloc[:0], None)})
        self.assertEqual(report["overall"], {"interactions": 4, "truncated_interactions": 2, "truncation_rate": .5})
        self.assertIsNone(report["test"]["truncation_rate"])

    def test_paired_gain_and_adjacent_contrasts_match_expanded_clusters(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        sessions = np.repeat([1, 2, 3], 2)
        scores = {
            tier: dict(zip(tiers.HEADS, vectors))
            for tier, vectors in zip(tiers.TIERS, (
                ([.4, .3, .8, .2, .8, .4], [.4, .2, .7, .2, .2, .5]),
                ([.2, .3, .8, .2, .8, .5], [.4, .3, .7, .2, .2, .2]),
                ([.3, .3, .4, .2, .8, .5], [.4, .1, .2, .9, .2, .5]),
            ))
        }
        report = tiers.compare_tiers(y, sessions, scores, resamples=20)
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(20):
            rows = np.concatenate([np.flatnonzero(sessions == session) for session in rng.integers(1, 4, size=3)])
            draws.append([np.diff([average_precision_score(y[rows] == 0, np.asarray(score)[rows])
                                   for score in pair.values()])[0] for pair in scores.values()])
        np.testing.assert_allclose([r["gain_ci_95"] for r in report["by_tier"].values()],
                                   np.percentile(draws, [2.5, 97.5], axis=0).T)
        np.testing.assert_allclose([r["ci_95"] for r in report["gain_differences"].values()],
                                   np.percentile(np.diff(draws, axis=1), [2.5, 97.5], axis=0).T)
        with self.assertRaisesRegex(ValueError, "aligned rows"):
            tiers.compare_tiers(y, [], scores)

    def test_fpr_uses_frozen_validation_threshold_and_counts_continue_rows(self):
        point = tiers.validation_operating_point(
            np.array([0, 1]), [.9, .2], np.array([1, 1]), np.array([0, 1, 1]), [.1, .9, .2],
        )
        self.assertEqual(point["threshold"], .9)
        self.assertEqual((point["test_fpr"], point["test_false_positives"], point["test_recall"]), (.5, 1, 0.))
        point = tiers.validation_operating_point(
            np.array([0, 1]), [.9, .2], np.array([1, 1]), np.array([], dtype=int), [],
        )
        self.assertIsNone(point["test_fpr"])
        self.assertIsNone(point["test_recall"])


if __name__ == "__main__":
    unittest.main()
