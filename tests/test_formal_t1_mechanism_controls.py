import unittest

import numpy as np
import pandas as pd

from scripts import formal_t1_mechanism_controls as controls


class MechanismControlsTest(unittest.TestCase):
    def test_four_encodings_and_lossless_inversion(self):
        current = np.array([1, 2, 3, 4, 1])
        truth = np.array([0, 2, 1, 1, 4])
        targets, permutation = controls.encoded_targets(current, truth, 4)
        self.assertEqual(tuple(targets), controls.ENCODINGS)
        np.testing.assert_array_equal(permutation, np.r_[0, np.random.default_rng(123).permutation([1, 2, 3, 4])])
        np.testing.assert_array_equal(np.argsort(permutation)[targets["global_perm"]], truth)
        np.testing.assert_array_equal(targets["relative"], [0, 1, 3, 2, 4])
        np.testing.assert_array_equal(targets["stay_switch_3class"], [0, 1, 2, 2, 2])
        np.testing.assert_array_equal(controls.encoding.remap(current, targets["relative"], 4, inverse=True), truth)
        with self.assertRaisesRegex(ValueError, "aligned labels"):
            controls.encoded_targets([1], [5], 4)

    def test_stratum_contrasts_and_missing_outcomes(self):
        labels = np.array([True, False, True, False])
        group = np.array([1, 1, 2, 3])
        better = np.array([.9, .4, .8, .1])
        worse = 1 - better
        scores = {name: better for name in (*controls.ENCODINGS, "independent")}
        scores["original"] = worse
        results = controls.stratified_ap(labels, group, scores, np.array([False, False, True, True]),
                                         ("known", "special"), 10)
        for category in ("known", "special"):
            self.assertEqual(results[category]["exit_ap"]["independent"], 1)
            self.assertEqual(results[category]["contrasts"]["gain_change/relative_minus_original"]["difference"], -.5)
        missing = controls.stratified_ap(labels, group, scores, np.zeros(4, dtype=bool), ("known", "special"), 10)
        self.assertEqual(missing["special"]["test_interactions"], 0)
        self.assertEqual(missing["special"]["status"], "not_estimable_without_both_outcomes")

    def test_browsing_only_preserves_splits_and_relabels_within_sessions(self):
        data = pd.DataFrame({"session_id": [1, 1, 1, 2], "source": ["browsing", "search", "browsing", "search"],
                             "split": [2, 2, 2, 0], "event_index": [0, 1, 2, 0], "category": [1, 2, 3, 4]})
        browsing = controls.browsing_only(data)
        self.assertEqual(browsing.index.tolist(), [0, 2])
        self.assertEqual(browsing["event_index"].tolist(), [0, 1])
        self.assertEqual(browsing["split"].tolist(), [2, 2])
        inputs = controls.coveo.task_inputs(browsing, browsing[["category"]], browsing["category"])
        self.assertEqual(inputs[2][1].tolist(), [3, 0])
        self.assertTrue(controls.browsing_only(data.iloc[0:0]).empty)
