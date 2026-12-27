import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from scripts import formal_rees46 as formal


class CohortTest(unittest.TestCase):
    def test_filters_exact_bucket_and_rejects_pilot_overlap(self):
        def user_in_bucket(bucket):
            return next(i for i in range(1, 1000) if ((i * 2654435761) & 0xFFFFFFFF) % 100 == bucket)

        zero, one, two = (user_in_bucket(i) for i in range(3))
        with TemporaryDirectory() as directory:
            candidate, pilot = (Path(directory) / name for name in ("candidate.parquet", "pilot.parquet"))
            pd.DataFrame({"user_id": [one, two, one], "event_type": ["view", "cart", "purchase"]}).to_parquet(candidate)
            pd.DataFrame({"user_id": [zero, zero]}).to_parquet(pilot)
            cohort, stats = formal.load_cohort(candidate, pilot)
            self.assertEqual(cohort["event_type"].tolist(), ["view", "purchase"])
            self.assertEqual(stats["raw_rows"], 2)
            self.assertEqual(stats["unique_users"], 1)
            self.assertEqual(stats["overlapping_users"], 0)
            pd.DataFrame({"user_id": [one]}).to_parquet(pilot)
            with self.assertRaisesRegex(AssertionError, "overlap by 1"):
                formal.load_cohort(candidate, pilot)
            pd.DataFrame({"user_id": [two]}).to_parquet(candidate)
            with self.assertRaisesRegex(ValueError, "No bucket-1 rows"):
                formal.load_cohort(candidate, pilot)


class FactorialTest(unittest.TestCase):
    def test_sparse_user_bootstrap_matches_expanded_rows_for_larger_class_space(self):
        labels = np.array([0, 1, 0, 2, 6, 0, 4])
        users = np.array([1, 1, 2, 2, 2, 3, 3])
        unified = np.array([0.4, 0.7, 0.6, 0.3, 0.1, 0.8, 0.5])
        independent = np.array([0.8, 0.2, 0.5, 0.6, 0.1, 0.7, 0.4])
        contrasts = formal.formal.CONTRASTS
        names = sorted({name for pair in contrasts for name in pair})
        rng = np.random.default_rng(17)
        predictions = {name: rng.integers(0, 7, size=len(labels)) for name in names}
        boot = formal.bootstrap_factorial(labels, users, predictions, unified, independent, 7, resamples=25)
        rng = np.random.default_rng(42)
        groups = [np.flatnonzero(users == i) for i in (1, 2, 3)]
        draws = []
        for _ in range(25):
            rows = np.concatenate([groups[i] for i in rng.integers(3, size=3)])
            truth = labels[rows]
            ap = average_precision_score(truth == 0, independent[rows]) - average_precision_score(truth == 0, unified[rows])
            f1 = {key: f1_score(truth, pred[rows], labels=np.arange(7), average="macro", zero_division=0)
                  for key, pred in predictions.items()}
            draws.append([ap, *(f1[a] - f1[b] for a, b in contrasts)])
        intervals = [boot["exit_ap_independent_minus_unified"]["ci_95"],
                     *(boot["macro_f1_differences"][f"{a} - {b}"]["ci_95"] for a, b in contrasts)]
        np.testing.assert_allclose(intervals, np.percentile(draws, [2.5, 97.5], axis=0).T)
        with self.assertRaisesRegex(ValueError, "at least one"):
            formal.bootstrap_factorial(labels, users, predictions, unified, independent, 7, resamples=0)

    def test_action_groups_prefer_purchase_then_cart_and_include_empty_group(self):
        x = pd.DataFrame({"has_purchase": [True, False, False, True], "has_cart": [True, True, False, False]})
        truth = np.array([0, 1, 0, 2])
        scores = np.array([0.7, 0.1, 0.2, 0.5])
        preds = {key: truth.copy() for key in ("A", "B", "C", "D")}
        groups = formal.action_analysis(x, truth, preds, scores, scores)
        self.assertEqual([groups[k]["samples"] for k in ("purchase", "cart", "view")], [2, 1, 1])
        self.assertEqual(groups["purchase"]["exit_rate"], 0.5)
        self.assertEqual(groups["purchase"]["conditional_category_accuracy"]["A vs C"]["actual_and_predicted_continue"], 1)
        self.assertIsNone(groups["cart"]["exit_ap_difference"])
        self.assertIsNone(formal.action_analysis(x.iloc[:1], truth[:1], {k: p[:1] for k, p in preds.items()},
                                                 scores[:1], scores[:1])["cart"]["exit_rate"])

    def test_pr_coordinates_are_empirical_and_span_recall(self):
        labels = np.array([0, 1, 2, 0, 3, 0])
        scores = np.array([0.1, 0.5, 0.6, 0.9, 1, 0.3])
        result = formal.pr_coordinates(labels, scores, points=11)
        precision, recall, _ = precision_recall_curve(labels == 0, scores)
        self.assertEqual((result["recall"][0], result["recall"][-1]), (0.0, 1.0))
        for p, r, target in zip(result["precision"], result["recall"], result["recall_grid"]):
            self.assertIn((p, r), set(zip(precision, recall)))
            self.assertGreaterEqual(r, target)


class FirstCartTest(unittest.TestCase):
    def test_hybrid_selects_validation_best_and_larger_alpha_for_ties(self):
        y = np.array([0, 0, 1])
        direct = np.array([0.7, 0.1, 0.6])
        indep = np.array([0.1, 0.7, 0.6])
        tuned = formal.select_hybrid_alpha(y, direct, indep)
        self.assertEqual(tuned["validation_top_10_non_purchase_rates"]["0.0"], 0)
        self.assertEqual(tuned["validation_top_10_non_purchase_rates"]["1.0"], 0)
        self.assertEqual(tuned["alpha"], 0.8)
        with self.assertRaisesRegex(ValueError, "eligible validation"):
            formal.select_hybrid_alpha([], np.array([]), np.array([]))

    def test_user_bootstrap_matches_expanded_and_reranked_first_carts(self):
        labels = np.array([1, 1, 0, 1, 0, 0, 1, 0])
        users = np.array([1, 1, 2, 2, 2, 3, 4, 4])
        scores = {
            "UnifExit": np.array([.9, .5, .8, .4, .6, .3, .2, .4]),
            "IndepExit": np.array([.2, .8, .2, .9, .4, .3, .4, .3]),
            "DirectNP": np.array([.7, .9, .8, .1, .2, .1, .7, .8]),
            "Hybrid": np.array([.5, .7, .2, .4, .3, .7, .8, .6]),
        }
        cutoffs = (5, 30, 50)
        boot = formal.bootstrap_first_cart(labels, users, scores, resamples=33, cutoffs=cutoffs)
        rng = np.random.default_rng(42)
        groups = [np.flatnonzero(users == i) for i in (1, 2, 3, 4)]
        draws = []
        for _ in range(33):
            rows = np.sort(np.concatenate([groups[i] for i in rng.integers(4, size=4)]))
            rates = {}
            for name, score in scores.items():
                ranked_rows = rows[np.argsort(-score[rows], kind="stable")]
                rates[name] = np.array([labels[ranked_rows[:int(np.ceil(len(rows) * p / 100))]].mean()
                                        for p in cutoffs])
            draws.append(np.column_stack([rates[a] - rates[b] for a, b in formal.RANK_CONTRASTS]))
        intervals = [[boot["non_purchase_rate_differences"][str(p)][f"{a} - {b}"]["ci_95"]
                      for a, b in formal.RANK_CONTRASTS] for p in cutoffs]
        np.testing.assert_allclose(intervals, np.percentile(draws, [2.5, 97.5], axis=0).transpose(1, 2, 0))
        self.assertEqual(boot["test_users"], 4)


if __name__ == "__main__":
    unittest.main()
