import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts import formal_rees46_extensions as ext


class RecallOperatingPointsTest(unittest.TestCase):
    def test_counts_include_whole_score_ties_and_take_highest_threshold(self):
        labels = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        scores = np.array([.95, .9, .8, .8, .8, .8, .7, .6])
        points = ext.recall_operating_points(labels, scores)
        self.assertEqual([row["threshold"] for row in points], [.9, .8, .8, .8])
        self.assertEqual([row["recall"] for row in points], [.25, .75, .75, .75])
        for point in points:
            selected = scores >= point["threshold"]
            tp = np.count_nonzero(selected & (labels == 0))
            fp = np.count_nonzero(selected & (labels != 0))
            self.assertEqual((point["tp_count"], point["fp_count"]), (tp, fp))
            self.assertEqual(point["precision"], tp / (tp + fp))
            self.assertEqual(point["fpr"], fp / 4)

    def test_rejects_empty_single_class_invalid_score_and_invalid_target(self):
        for labels, scores in (([], []), ([0], [.5]), ([1], [.5]), ([0, 1], [.5, np.nan]), ([0, 1], [.5])):
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                ext.recall_operating_points(labels, scores)
        with self.assertRaisesRegex(ValueError, "targets"):
            ext.recall_operating_points([0, 1], [.6, .4], targets=(0,))


class CategoryErrorsTest(unittest.TestCase):
    def test_macro_contributions_and_wrong_targets(self):
        truth = [0, 1, 1, 1, 2, 2, 3]
        preds = {"B": [0, 1, 0, 2, 2, 2, 3], "D": [0, 2, 0, 2, 2, 2, 3]}
        classes = ["Exit", "a", "b", "c", "absent"]
        result = ext.category_errors(truth, preds, classes)
        rows = result["classes"]
        self.assertEqual([row["support"] for row in rows], [1, 3, 2, 1, 0])
        self.assertEqual(rows[1]["top_confusion_b"], {"target": "Exit", "count": 1})
        self.assertEqual(rows[1]["top_confusion_d"], {"target": "b", "count": 2})
        self.assertIsNone(rows[0]["top_confusion_b"])
        self.assertIsNone(rows[2]["top_confusion_d"])
        self.assertEqual(rows[4]["f1_b"], 0)
        expected = [f1_score(truth, preds[cell], labels=np.arange(len(classes)), average=None, zero_division=0)
                    for cell in ("B", "D")]
        np.testing.assert_allclose([row["f1_difference_d_minus_b"] for row in rows], expected[1] - expected[0])
        self.assertAlmostEqual(sum(row["macro_f1_contribution"] for row in rows),
                               result["macro_f1_difference_d_minus_b"])


class NextActionTest(unittest.TestCase):
    def test_priority_and_next_action_never_crosses_sessions(self):
        data = pd.DataFrame({
            "session_id": [1, 1, 1, 2, 2],
            "has_purchase": [False, True, False, False, False],
            "has_cart": [False, True, True, False, True],
        }, index=[2, 4, 6, 8, 10])
        actions = ext.current_action(data)
        np.testing.assert_array_equal(actions, [1, 3, 2, 1, 2])
        np.testing.assert_array_equal(ext.next_action(data, actions), [3, 2, 0, 2, 0])
        empty = data.iloc[:0]
        self.assertEqual(ext.next_action(empty, ext.current_action(empty)).size, 0)

    def test_factorial_returns_all_cells_and_clustered_contrasts(self):
        actions = np.tile([1, 2, 3, 1], 8)
        labels = np.tile([2, 3, 1, 0], 8)
        x = pd.DataFrame({"category": np.tile([1, 2], 16), "has_cart": actions == 2, "has_purchase": actions == 3})
        splits = ((x, labels),) * 3
        result = ext.evaluate_action(splits, actions, actions, np.repeat(np.arange(8), 4), "balanced")
        self.assertEqual(set(result["models"]), {"markov", "unified_argmax", "A", "B", "C", "D", "A_indiv", "D_indiv"})
        self.assertEqual(set(result["thresholds"]), {"tau_U", "tau_S", "A_indiv", "D_indiv"})
        self.assertEqual(result["paired_user_bootstrap"]["resamples"], 1000)
        self.assertEqual(result["paired_user_bootstrap"]["test_users"], 8)
        boot = result["paired_user_bootstrap"]["macro_f1_differences"]
        self.assertAlmostEqual(boot["D - B"]["difference"],
                               result["models"]["D"]["macro_f1"] - result["models"]["B"]["macro_f1"])


class ScalingTest(unittest.TestCase):
    def test_extra_bucket_adds_only_complete_train_sessions_using_frozen_vocab(self):
        user = {bucket: next(i for i in range(1, 1000) if ((i * 2654435761) & 0xFFFFFFFF) % 100 == bucket)
                for bucket in (1, 2, 3)}
        rows = [
            (user[1], "2019-10-03 12:00:00 UTC", "known"),
            (user[2], "2019-10-03 12:00:00 UTC", "known"),
            (user[2], "2019-10-03 12:10:00 UTC", "novel"),
            (user[2], "2019-10-21 23:55:00 UTC", "known"),
            (user[2], "2019-10-22 00:10:00 UTC", "novel"),
            (user[2], "2019-11-03 12:00:00 UTC", "novel"),
            (user[3], "2019-11-03 12:00:00 UTC", "novel"),
        ]
        events = pd.DataFrame(rows, columns=["user_id", "event_time", "category_code"]).assign(
            user_session="example", event_type="view", product_id=1, price=2.0,
        )
        vocab = {"known": 1, "unknown": 2, "multi_category": 3, "other": 4}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.parquet"
            events.to_parquet(path)
            [(bucket, (features, labels), n_users)] = ext.additional_training(path, (2,), vocab)
            self.assertEqual((bucket, n_users), (2, 1))
            self.assertEqual(features["category"].tolist(), [1, 4])
            self.assertEqual(labels.tolist(), [4, 0])
            with self.assertRaisesRegex(ValueError, "No bucket-3 training"):
                list(ext.additional_training(path, (3,), vocab))
            with self.assertRaisesRegex(ValueError, "No bucket-4 rows"):
                list(ext.additional_training(path, (4,), vocab))


if __name__ == "__main__":
    unittest.main()
