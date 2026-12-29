import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import formal_rees46_t4_aligned as aligned


class AlignedFirstCartTest(unittest.TestCase):
    def test_first_cart_endpoints_same_second_and_cross_visit(self):
        start = pd.Timestamp("2019-11-02T00:00:00Z")
        retained = pd.DataFrame([
            (1, 1, 0, True, False), (1, 1, 10, True, False),
            (2, 2, 0, False, True), (2, 2, 1, True, False),
            (3, 3, 0, True, True), (3, 3, 1, True, False),
            (4, 4, 0, True, False), (4, 4, 10, False, True),
            (5, 5, 61, True, False), (6, 6, 0, True, False),
        ], columns=["user_id", "session_id", "minute", "has_cart", "has_purchase"])
        retained["event_time"] = start + pd.to_timedelta(retained["minute"], unit="min")
        retained["split"] = 2
        extra = pd.DataFrame({"user_id": [1, 6], "event_time": [
            start + aligned.DAY, start + aligned.DAY + pd.Timedelta(seconds=1),
        ], "has_purchase": True})
        original = pd.concat([retained, extra], ignore_index=True)
        end = start + aligned.DAY + pd.Timedelta(hours=1)
        result = aligned.first_cart_outcomes(retained, original, (end, end, end))
        self.assertEqual(result["user_id"].tolist(), [1, 4, 5, 6])
        self.assertEqual(result[aligned.TARGETS[0]].tolist(), [1, 0, 1, 1])
        self.assertEqual(result[aligned.TARGETS[1]].fillna(-1).tolist(), [0, 0, -1, 1])
        self.assertEqual(result["continued_after_cart"].tolist(), [True, True, False, False])
        cohorts = aligned.visits.cart_cohorts(result)
        self.assertEqual(cohorts["test"]["window_24h_excluded_visits"], 1)
        self.assertAlmostEqual(cohorts["test"]["continue_no_order_rate"], 1 / 3)
        self.assertTrue(aligned.first_cart_outcomes(retained.iloc[:0], original).empty)

    def test_screening_shared_direct_model_and_clustered_top_k(self):
        carts = pd.DataFrame({"split": [0, 0, 2, 2, 2], "user_id": [1, 2, 3, 3, 4],
                              "target": [0, 1, 1, 0, 1]})
        features = pd.DataFrame({"category": [1, 1, 1, 1, 1]})
        scores = {name: pd.Series([.4, .9, .8], index=[2, 3, 4])
                  for name in ("next_action", "next_category", "IndepExit")}
        model = Mock()
        model.predict_proba.return_value = np.array([[.1, .9], [.9, .1], [.4, .6]])
        with patch.object(aligned.formal, "fit_model", return_value=model) as fit:
            output = aligned.screen_target(carts, features, scores, "target", None, resamples=10)
        fit.assert_called_once()
        self.assertEqual(fit.call_args.args[0].index.tolist(), [0, 1])
        for task in ("next_action", "next_category"):
            table = output[task]
            self.assertEqual(table["ranking"]["20"]["DirectNP"]["selected_visits"], 1)
            self.assertEqual(table["ranking"]["20"]["DirectNP"]["hits"], 1)
            self.assertEqual(table["paired_user_bootstrap"]["test_users"], 2)
            self.assertEqual(table["paired_user_bootstrap"]["resamples"], 10)
        with self.assertRaisesRegex(ValueError, "both training outcomes"):
            aligned.screen_target(carts.iloc[2:], features, scores, "target", None)
