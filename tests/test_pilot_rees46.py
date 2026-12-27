import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts import pilot_rees46 as pilot


def event(user, timestamp, kind="view", product=1, category="electronics.phone", price=12, session="raw"):
    return {
        "user_id": user, "event_time": f"{timestamp} UTC", "event_type": kind,
        "product_id": product, "category_code": category, "price": price, "user_session": session,
    }


class PreparationTest(unittest.TestCase):
    def test_duplicate_rows_and_same_timestamp_merge(self):
        t1, t2, t3 = ("2019-10-05 10:00:00", "2019-10-05 10:01:00", "2019-10-05 10:02:00")
        raw = event(1, t1)
        data, quality = pilot.merge_interactions(pd.DataFrame([
            raw, raw, event(1, t1, "cart", 2, "apparel.shoes", 24),
            event(1, t2, category=None, product=None),
            event(1, t3, category=None), event(1, t3, "purchase", 2),
            event(2, t1, category=None),
        ]))
        self.assertEqual(quality["original_session_ids_with_multiple_users"], 1)
        self.assertEqual(quality["exact_duplicate_rows_removed"], 1)
        self.assertEqual(quality["rows_collapsed_by_same_user_timestamp"], 2)
        self.assertEqual(data["level1"].tolist(), ["multi_category", "unknown", "electronics", "unknown"])
        self.assertEqual(data["product_ids"].tolist(), [(1, 2), (), (1, 2), (1,)])
        self.assertEqual(data.loc[0, "price"], 18)
        self.assertEqual(data.loc[0, pilot.FLAGS].tolist(), [True, True, False])
        self.assertEqual(data.loc[2, pilot.FLAGS].tolist(), [True, False, True])
        with self.assertRaisesRegex(ValueError, "missing user_id"):
            pilot.merge_interactions(pd.DataFrame([event(None, t1)]))

    def test_gap_sensitivity_and_full_session_exclusions(self):
        times = {
            1: ["2019-10-01 00:15:00"], 2: ["2019-10-21 23:45:00", "2019-10-22 00:10:00"],
            3: ["2019-10-31 23:15:00", "2019-11-01 00:00:00"], 4: ["2019-11-30 23:40:00"],
            5: ["2019-10-15 12:00:00", "2019-10-15 13:00:00", "2019-10-15 13:31:00"],
            6: ["2019-11-01 00:00:00"],
        }
        merged, _ = pilot.merge_interactions(pd.DataFrame([
            event(uid, t) for uid, timestamps in times.items() for t in timestamps
        ]))
        primary, stats = pilot.reconstruct_sessions(merged, 60)
        self.assertEqual(primary.groupby("user_id")["session_id"].nunique().to_dict(), {5: 1, 6: 1})
        self.assertEqual(stats["dropped"]["split_boundary"], {"sessions": 2, "interactions": 4})
        self.assertEqual(stats["dropped"]["any_reason"], {"sessions": 4, "interactions": 6})
        self.assertEqual(primary["split"].tolist(), [0, 0, 0, 2])
        alternate, stats = pilot.reconstruct_sessions(merged, 30)
        self.assertEqual(alternate.groupby("user_id")["session_id"].nunique().to_dict(), {3: 2, 5: 3, 6: 1})
        self.assertEqual(stats["dropped"]["any_reason"], {"sessions": 3, "interactions": 4})

    def test_train_vocab_prefix_features_and_targets(self):
        data, _ = pilot.merge_interactions(pd.DataFrame([
            event(1, "2019-10-05 10:00:00"),
            event(1, "2019-10-05 10:01:00", "cart", 1, "apparel.shoes"),
            event(1, "2019-10-05 10:01:00", "view", 2, "apparel.shoes"),
            event(1, "2019-10-05 10:01:05", "cart", 2, "apparel.shoes"),
            event(1, "2019-11-05 10:05:00", "view", 1, "test_only.category"),
        ]))
        data, _ = pilot.reconstruct_sessions(data, 60)
        vocab = pilot.category_vocab(data.loc[data["split"].eq(0), "level1"], top_n=1)
        self.assertNotIn("test_only", vocab)
        data["category"] = pilot.map_categories(data["level1"], vocab)
        features = pilot.prefix_features(data)
        self.assertEqual(features["category"].tolist(), [vocab["other"], vocab["apparel"], vocab["apparel"], vocab["other"]])
        self.assertEqual(features["interaction_count"].tolist(), [1, 2, 3, 1])
        self.assertEqual(features["repeat_views"].tolist(), [0, 1, 1, 0])
        self.assertEqual(features["category_switches"].tolist(), [0, 1, 1, 0])
        self.assertEqual(features["seconds_since_previous"].tolist(), [-1, 60, 5, -1])
        self.assertEqual(features["cumulative_cart_count"].tolist(), [0, 1, 2, 0])
        self.assertEqual(pilot.target_labels(data).tolist(), [vocab["apparel"], vocab["apparel"], 0, 0])
        self.assertEqual(pilot.audit_prefixes(data, features, samples=4)["exact_matches"], 4)
        features.loc[0, "repeat_views"] = 2
        with self.assertRaisesRegex(AssertionError, "Prefix mismatch"):
            pilot.audit_prefixes(data, features, samples=4)


class EvaluationTest(unittest.TestCase):
    def test_first_cart_excludes_prior_or_simultaneous_purchase(self):
        data = pd.DataFrame({
            "session_id": [1, 1, 2, 3, 3, 4, 4, 4, 5, 5],
            "has_cart": [False, True, True, True, False, True, True, True, True, False],
            "has_purchase": [True, False, True, False, True, False, False, False, False, False],
        })
        self.assertEqual(pilot.first_cart_labels(data).to_dict(), {3: 0, 5: 1, 8: 1})
        self.assertTrue(pilot.first_cart_labels(data.loc[:2]).empty)

    def test_ranked_lift_against_first_cart_baseline(self):
        result = pilot.rank_first_carts([1, 1, 0, 0], [0.9, 0.7, 0.9, 0.6], percentages=(5, 50, 100))
        self.assertEqual(result["5"], {"selected_sessions": 1, "non_purchase_rate": 1.0, "extra_non_purchases_per_100": 50.0})
        self.assertEqual(result["50"]["extra_non_purchases_per_100"], 0)
        self.assertEqual(result["100"]["non_purchase_rate"], 0.5)
        self.assertIsNone(pilot.rank_first_carts([], [])["10"]["non_purchase_rate"])

    def test_bootstrap_matches_explicit_user_resampling_with_ties(self):
        labels = np.array([0, 1, 0, 2, 0, 3, 1])
        users = np.array([100, 100, 200, 200, 200, 300, 300])
        unified = np.array([0.9, 0.5, 0.3, 0.5, 0.9, 0.6, 0.7])
        staged = np.array([0.8, 0.4, 0.7, 0.3, 0.4, 0.6, 0.2])
        result = pilot.bootstrap_exit_ap(labels, users, unified, staged, resamples=31)
        rng = np.random.default_rng(pilot.uci.SEED)
        groups = [np.flatnonzero(users == uid) for uid in np.unique(users)]
        deltas = []
        for _ in range(31):
            idx = np.concatenate([groups[i] for i in rng.integers(3, size=3)])
            deltas.append(average_precision_score(labels[idx] == 0, staged[idx])
                          - average_precision_score(labels[idx] == 0, unified[idx]))
        self.assertEqual(result["user_count"], 3)
        np.testing.assert_allclose(result["ci_95"], np.percentile(deltas, [2.5, 97.5]))


if __name__ == "__main__":
    unittest.main()
