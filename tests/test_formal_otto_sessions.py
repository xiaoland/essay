import unittest

import numpy as np
import pandas as pd

from scripts import formal_otto_sessions as visits


def events(rows):
    return pd.DataFrame(rows, columns=visits.otto.SCHEMA.names)


class VisitTest(unittest.TestCase):
    def test_gap_is_strict_and_prefix_resets(self):
        sample = events([
            (1, 0, 0, 9, 1), (1, 1, 60 * 60_000, 9, 2), (1, 2, 120 * 60_000 + 1, 9, 1),
            (1, 3, 120 * 60_000 + 1, 9, 1), (2, 0, 0, 9, 1),
        ])
        result = visits.reconstruct_visits(sample.iloc[::-1], 60)
        self.assertEqual(result["session_id"].tolist(), [1, 1, 2, 2, 3])
        self.assertEqual(result["orig_session_id"].tolist(), [1, 1, 1, 1, 2])
        self.assertEqual(visits.reconstruct_visits(sample, 30)["session_id"].tolist(), [1, 2, 3, 3, 4])
        x = visits.otto.prefix_features(result)
        self.assertEqual(x["repeat_aid_count"].tolist(), [0, 1, 0, 1, 0])
        self.assertEqual(visits.otto.next_action(result).tolist(), [2, 0, 1, 0, 0])
        self.assertEqual(visits.visit_stats(result)["same_timestamp_adjacencies"], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            visits.reconstruct_visits(pd.concat([sample, sample]), 60)
        self.assertIsNone(visits.visit_stats(visits.reconstruct_visits(sample.iloc[:0], 60))["length"])

    def test_cart_eligibility_cross_visit_orders_and_inclusive_window(self):
        d = visits.DAY_MS
        original = visits.reconstruct_visits(events([
            (1, 0, 0, 1, 2), (1, 1, 1, 1, 1), (1, 2, d, 1, 3),
            (2, 0, 0, 1, 2), (2, 1, d + 1, 1, 3),
            (3, 0, 0, 1, 2), (3, 1, 0, 1, 3), (3, 2, 9, 1, 2),
            (4, 0, 1, 1, 2), (5, 0, 0, 1, 3), (5, 1, 1, 1, 2),
            (6, 0, 0, 1, 2), (6, 1, 5, 1, 3),
        ]), 60)
        kept = original.loc[original["ts"].lt(d)].assign(split=0)
        carts = visits.first_cart_outcomes(kept, original, [d]).set_index("orig_session_id")
        self.assertEqual(carts.index.tolist(), [1, 2, 4, 6])
        self.assertEqual(carts["visit_non_purchase"].tolist(), [1, 1, 1, 0])
        self.assertEqual(carts["continued_after_cart"].tolist(), [True, False, False, True])
        self.assertEqual(carts["window_24h_non_purchase"].fillna(-1).tolist(), [0, 1, -1, 0])
        counts = visits.cart_cohorts(carts)
        self.assertEqual(counts["train"]["window_24h_excluded_visits"], 1)
        self.assertEqual(counts["train"]["continue_no_order_rate"], 1 / 3)
        self.assertIsNone(counts["test"]["continue_no_order_rate"])
        self.assertTrue(visits.first_cart_outcomes(kept.iloc[:0], original, [d]).empty)
        no_orders = original.loc[original["action"].ne(3)]
        self.assertTrue(visits.first_cart_outcomes(kept, no_orders, [d]).iloc[0]["window_24h_non_purchase"])


class ScreeningTest(unittest.TestCase):
    def test_clustered_reranking_matches_explicit_variable_size_draws(self):
        labels = np.array([1, 0, 0, 1, 0, 1, 1])
        clusters = np.array([1, 2, 2, 3, 3, 3, 3])
        scores = {name: np.array(score) for name, score in (
            ("UnifExit", [.9, .9, .1, .5, .6, .1, .2]),
            ("IndepExit", [.1, .2, .3, .5, .6, .7, .9]),
            ("DirectNP", [.8, .2, .7, .1, .9, .3, .5]),
        )}
        metrics = visits.screening_metrics(labels, scores)
        self.assertEqual(metrics["ranking"]["20"]["UnifExit"]["selected_visits"], 2)
        self.assertEqual(metrics["ranking"]["20"]["UnifExit"]["hits"], 1)
        self.assertIsNone(visits.screening_metrics(labels[:0], {k: v[:0] for k, v in scores.items()})["baseline_rate"])
        pairs = visits.otto.RANK_CONTRASTS
        boot = visits.rees.bootstrap_first_cart(labels, clusters, scores, resamples=30, contrasts=pairs)
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(30):
            rows = np.sort(np.concatenate([np.flatnonzero(clusters == i) for i in rng.integers(1, 4, size=3)]))
            rates = {}
            for name, score in scores.items():
                ranked = rows[np.argsort(-score[rows], kind="stable")]
                rates[name] = np.array([labels[ranked[:(len(rows) * k + 99) // 100]].mean()
                                        for k in visits.otto.CUTOFFS])
            draws.append(np.column_stack([rates[a] - rates[b] for a, b in pairs]))
        expected = np.percentile(draws, [2.5, 97.5], axis=0).transpose(1, 2, 0)
        observed = [[boot["non_purchase_rate_differences"][str(k)][f"{a} - {b}"]["ci_95"] for a, b in pairs]
                    for k in visits.otto.CUTOFFS]
        np.testing.assert_allclose(observed, expected)

    def test_each_outcome_is_fit_on_its_own_eligible_rows(self):
        rows = [(split * 10 + i, idx, split * 3 * visits.DAY_MS + 1000 * idx, 9, action)
                for split in range(3) for i, actions in enumerate(([1, 2, 3], [1, 2], [1, 1], [1, 3]))
                for idx, action in enumerate(actions)]
        data = visits.reconstruct_visits(events(rows), 60)
        data["split"] = data["orig_session_id"] // 10
        ends = [2 * visits.DAY_MS, 5 * visits.DAY_MS, 8 * visits.DAY_MS]
        carts = visits.first_cart_outcomes(data, data, ends)
        x = visits.otto.prefix_features(data)
        labels = visits.otto.next_action(data)
        result = visits.evaluate(data, x, labels, carts, None, resamples=10)
        self.assertEqual(result["paired_original_sequence_bootstrap"]["test_original_sequences"], 4)
        for target in visits.TARGETS:
            self.assertEqual(result["first_cart"][target]["baseline_rate"], .5)
        carts.loc[carts["split"].eq(0), visits.TARGETS[1]] = pd.NA
        with self.assertRaisesRegex(ValueError, "window_24h_non_purchase"):
            visits.screen_target(carts, visits.TARGETS[1], x, [], {}, None, 10)


if __name__ == "__main__":
    unittest.main()
