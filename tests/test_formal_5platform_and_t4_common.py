import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import formal_5platform_and_t4_common as formal


class CommonCandidateTests(unittest.TestCase):
    def test_both_targets_train_and_score_only_identical_eligible_carts(self):
        data = pd.DataFrame({"split": [0, 0, 0, 0, 2, 2, 2, 2]})
        columns = formal.visits.TARGETS
        carts = data.assign(**{columns[0]: [1, 0, 1, 1, 1, 0, 0, 1],
                               columns[1]: [0, 1, None, 0, 0, 1, None, 0]},
                            continued_after_cart=[True] * 7 + [False], group=[1, 2, 3, 4] * 2)
        carts[columns[1]] = carts[columns[1]].astype("Int8")
        features = pd.DataFrame({"category": [1] * len(data)})
        labels = np.array([1, 0, 1, 0] * 2)
        with patch.object(formal.v2, "fit", return_value=(None, 0)) as fit, patch.object(
            formal.cross, "exit_scores", side_effect=lambda model, x, label: x.index.to_numpy() * .1,
        ):
            result = formal.evaluate_common(data, features, labels, carts, "group", resamples=10)
        json.dumps(result, allow_nan=False)
        for call in fit.call_args_list[2:]:
            self.assertEqual(list(call.args[0].index), [0, 1, 3])
        self.assertEqual(result["candidate_counts"]["test"], {"common": 3, "eligible_visit": 4})
        for target in columns:
            self.assertEqual(result["targets"][target]["ranking"]["10"]["IndepExit"]["selected_visits"], 1)
            self.assertEqual(result["targets"][target]["continued_cart_score_similarity"]["candidates"], 2)
            self.assertEqual(result["targets"][target]["paired_cluster_bootstrap"]["test_users"], 3)
        self.assertTrue(formal.common_carts(carts.iloc[:0]).empty)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            formal.evaluate_common(data, features, labels, carts.iloc[:0], "group")

    def test_similarity_has_stable_top_list_ties_and_null_for_undefined_ranks(self):
        self.assertEqual(formal.ranking_similarity([3, 2, 1], [1, 2, 3]), {
            "candidates": 3, "selected_per_list": 1, "intersection": 0, "intersection_over_k": 0, "spearman": -1,
        })
        self.assertEqual(formal.ranking_similarity([1, 1], [2, 1])["intersection"], 1)
        self.assertIsNone(formal.ranking_similarity([1, 1], [2, 1])["spearman"])
        self.assertIsNone(formal.ranking_similarity([], [])["intersection_over_k"])
        with self.assertRaisesRegex(ValueError, "aligned"):
            formal.ranking_similarity([1], [])

    def test_transfer_matrix_places_sources_on_rows_and_preserves_local_diagonal(self):
        keys = ("rees46", "merrec", "uci", "coveo", "otto")
        results = {}
        for i, target in enumerate(keys):
            scores = {f"transfer/{source}": (j + 1) / (i + 10)
                      for j, source in enumerate((*keys, "pooled_natural", "pooled_equal")) if source != target}
            results[target] = {"exit_ap": scores, "contrasts": {
                key + "_minus_local100": {"difference": value - .3, "ci_95": [-.3, .3]} for key, value in scores.items()
            }}
        matrix = formal.transfer_matrix(results)
        self.assertIsNone(matrix["merrec"]["merrec"])
        self.assertEqual(matrix["merrec"]["rees46"]["exit_ap"], .2)
        self.assertEqual(matrix["rees46"]["merrec"]["exit_ap"], 1 / 11)
        self.assertEqual(list(matrix["pooled_equal"]), list(keys))
        self.assertEqual(formal.transfer_matrix({}), {"pooled_natural": {}, "pooled_equal": {}})

    def test_merrec_maps_only_completed_purchases_to_purchase(self):
        actions = pd.Series(["item_view", "item_add_to_cart_tap", "buy_start", "buy_comp", "offer_make", "item_like"])
        self.assertEqual(formal.cross.encode_actions(actions, "merrec").tolist(), [1, 2, 4, 3, 4, 4])
        with self.assertRaisesRegex(ValueError, "Unmapped merrec"):
            formal.cross.encode_actions(pd.Series(["unknown"]), "merrec")
