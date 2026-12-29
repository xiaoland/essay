import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts import formal_cross_platform as cross


class CommonFeaturesTest(unittest.TestCase):
    def test_prefix_features(self):
        data = pd.DataFrame({
            "session": ["a"] * 5 + ["b"],
            "items": [(1, 2), (1,), (), (1, 3), (), ()],
            "action": [1, 2, 4, 3, 4, 1],
            "ts": [100, 1600, 1600, 3000, 4500, 50],
        })
        expected = [
            [1, 2, 0, 0, 0, 1, 0, 0, -1], [2, 2, 1, 1, 0, 2, 1, 0, 1.5],
            [3, 2, 0, 0, 1, 4, 1, 0, 0], [4, 3, 2, 0, 0, 3, 1, 1, 1.4],
            [5, 3, 0, 0, 1, 4, 1, 1, 1.5], [1, 0, 0, 0, 1, 1, 0, 0, -1],
        ]
        features = cross.prefix_features(data, True)
        np.testing.assert_array_equal(features, expected)
        np.testing.assert_array_equal(cross.prefix_features(data, False), features[cross.COMMON])
        self.assertEqual(cross.audit(data, features, True, samples=len(data))["exact_matches"], len(data))
        features.loc[0, "step_index"] = 5
        with self.assertRaisesRegex(AssertionError, "prefix audit"):
            cross.audit(data, features, True, samples=len(data))
        with self.assertRaisesRegex(ValueError, "timestamps"):
            cross.prefix_features(data.assign(ts=[100, 0, 0, 3000, 4500, 50]), True)
        self.assertEqual(list(cross.prefix_features(data.iloc[:0], True)), cross.ALIGNED)

    def test_platform_keys_and_action_mapping(self):
        raw = pd.Series([1, 2, 3])
        data = pd.DataFrame({"id": raw})
        self.assertTrue(set(cross.keys("otto", raw)).isdisjoint(cross.keys("rees46", raw)))
        self.assertEqual(cross.single_items(pd.Series([None, "", 4])).tolist(), [(), (), (4,)])
        with patch.object(cross, "audit"):
            a, _, items_a = cross.prepare("rees46", data, "id", "id", cross.single_items(raw), raw - 1)
            _, _, items_b = cross.prepare("otto", data, "id", "id", cross.single_items(raw), raw - 1)
        self.assertTrue(items_a.isdisjoint(items_b))
        self.assertEqual(a["test"]["group"].iloc[0], "rees46:3")
        for platform, mapping in cross.ACTION_MAPPING.items():
            self.assertEqual(cross.encode_actions(pd.Series(list(mapping)), platform).tolist(),
                             [cross.ACTIONS.index(action) for action in mapping.values()])
        with self.assertRaisesRegex(ValueError, "Unmapped"):
            cross.encode_actions(pd.Series(["unrecognized"]), "coveo")


class ComparisonTest(unittest.TestCase):
    def test_nested_complete_groups_and_exact_volume(self):
        frame = pd.DataFrame({"group": [f"p:{i}" for i in range(100) for _ in range(i % 3 + 1)]})
        sizes = cross.group_sizes(frame)
        nested = [cross.subset(frame, sizes.index[:n]) for n in (1, 10, 100)]
        self.assertTrue(set(nested[0].index) < set(nested[1].index) < set(nested[2].index))
        for part in nested:
            self.assertEqual(part.groupby("group").size().to_dict(), sizes.loc[part["group"].unique()].to_dict())
        exact = cross.volume_subset(frame, sizes, 21)
        self.assertEqual(len(exact), 21)
        self.assertEqual(exact.groupby("group").size().to_dict(), sizes.loc[exact["group"].unique()].to_dict())
        self.assertTrue(cross.volume_subset(frame, sizes, 0).empty)
        with self.assertRaisesRegex(ValueError, "Could not fill"):
            cross.volume_subset(frame, sizes, len(frame) + 1)

    def test_equal_platform_not_equal_rows(self):
        a = pd.DataFrame({"feature": [1], "exit": [1]})
        b = pd.DataFrame({"feature": [2, 3, 4], "exit": [0, 1, 1]})
        _, _, weights = cross.stacked({"a": a, "b": b}, ["feature"], "exit", True)
        self.assertAlmostEqual(weights[0], sum(weights[1:]))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            cross.stacked({}, ["feature"], "exit", True)

    def test_paired_cluster_draws(self):
        labels = np.array([True, False, True, False, False])
        groups = np.array(["a", "a", "b", "c", "c"])
        scores = {"model": np.array([.9, .9, .4, .6, .2]), "base": np.array([.3, .3, .6, .2, .9])}
        report, effects = cross.ap_bootstrap(labels, groups, scores, {"delta": cross.difference("model", "base")}, 10)
        rng = np.random.default_rng(cross.SEED)
        expected = []
        for _ in range(10):
            sampled = ["abc"[index] for index in rng.integers(3, size=3)]
            index = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
            expected.append(sum(weight * average_precision_score(labels[index], scores[key][index])
                                for key, weight in cross.difference("model", "base").items()) if labels[index].any() else 0)
        np.testing.assert_allclose(effects["delta"], expected)
        np.testing.assert_allclose(report["contrasts"]["delta"]["ci_95"], np.percentile(expected, [2.5, 97.5]))
        with self.assertRaisesRegex(ValueError, "aligned test rows"):
            cross.ap_bootstrap([], [], {}, {}, 10)

    def test_transfer_fits_and_selects_on_source_validation_only(self):
        def part(name, steps):
            return pd.DataFrame({
                **{column: steps for column in cross.COMMON},
                "exit": [0, 1], "group": [name + ":1"] * 2, "session": [name + ":1"] * 2,
            })

        data = {
            "a": {"train": part("a", [1, 2]), "validation": part("a", [3, 4])},
            "b": {"train": part("b", [5, 6]), "validation": part("b", [7, 8])},
            "target": {},
        }
        model = Mock(classes_=np.array([0, 1]))
        model.predict_proba.side_effect = lambda x: np.column_stack(
            [1 - x["step_index"].to_numpy() / 10, x["step_index"].to_numpy() / 10]
        )
        with patch.object(cross, "fit", return_value=model) as fit:
            transfers = list(cross.fit_transfers(data, "target"))
        self.assertEqual([item[0] for item in transfers], ["a", "b", "pooled_natural", "pooled_equal"])
        self.assertEqual([item[2]["threshold"] for item in transfers], [.4, .8, .4, .4])
        self.assertTrue(all("target" not in call.args[0] for call in fit.call_args_list))
        with self.assertRaisesRegex(ValueError, "Exit and Continue"):
            cross.source_threshold(np.ones(2), np.array([.3, .4]))
        points = cross.operating_points(np.array([True, False, True, False]), np.array([.8, .9, .7, .1]), .7)
        self.assertEqual(points["test_at_50pct_recall"]["threshold"], .8)
        self.assertEqual(points["source_threshold_on_test"]["recall"], 1)

    def test_action_holdout_does_not_use_target_training_or_validation(self):
        def part(name, start):
            return pd.DataFrame({
                **{column: [start, start + 1, start + 2, start + 3] for column in cross.ALIGNED},
                "exit": [0, 1, 0, 1], "next_action": [1, 0, 2, 0],
                "group": [name + ":1"] * 4, "session": [name + ":1"] * 4,
            })

        data = {name: {split: part(name, start + i * 4)
                       for i, split in enumerate(("train", "validation", "test"))}
                for name, start in (("target", 1), ("a", 13), ("b", 25))}

        def classifier(partitions, columns, label, equal=False):
            self.assertEqual(columns, cross.ALIGNED)
            model = Mock(classes_=np.array([0, 1]))
            model.predict.return_value = np.array([1, 1, 2, 2])
            model.predict_proba.side_effect = lambda x: np.column_stack(
                [1 - x["step_index"].to_numpy() / 40, x["step_index"].to_numpy() / 40]
            )
            return model

        with patch.object(cross, "fit", side_effect=classifier) as fit:
            report, _ = cross.action_experiment("target", data, resamples=10)
        for call, label in zip(fit.call_args_list[-2:], ("next_action", "exit")):
            self.assertEqual(set(call.args[0]), {"a", "b"})
            self.assertEqual(call.args[2], label)
            self.assertIs(call.kwargs["equal"], True)
            for source, rows in call.args[0].items():
                self.assertIs(rows, data[source]["train"])
        held_out = report["held_out"]
        self.assertEqual(set(held_out), {"transfer/heldout/independent", "transfer/heldout/unified"})
        self.assertTrue(all(set(entry["threshold_validation"]) == {"a", "b"} for entry in held_out.values()))
        self.assertIn("transfer/difference_in_differences", report["contrasts"])
