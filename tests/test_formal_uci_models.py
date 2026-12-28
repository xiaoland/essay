import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from scripts import formal_uci_models as models


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)


def tearDownModule():
    torch.set_num_threads(previous_threads)


class CausalPrefixTest(unittest.TestCase):
    def test_prefix_capped_at_32_and_current_only(self):
        sessions = np.repeat([1, 2, 3], [34, 3, 1])
        lengths = models.prefix_lengths(sessions, 32)
        rows = models.NeuralRows(np.arange(38)[:, None], np.zeros(38, dtype=int), np.ones(38, dtype=int), lengths)
        x, _ = rows.batch(np.array([33, 34, 36]))
        np.testing.assert_array_equal(x[0][0, :, 0], np.arange(2, 34))
        np.testing.assert_array_equal(x[0][1, :, 0], np.full(32, 34))
        np.testing.assert_array_equal(x[0][2, :3, 0], [34, 35, 36])
        np.testing.assert_array_equal(x[2], [32, 1, 3])
        np.testing.assert_array_equal(models.prefix_lengths(sessions, 1), np.ones(38))
        self.assertEqual(models.prefix_lengths([], 32).size, 0)
        with self.assertRaises(ValueError):
            models.prefix_lengths(sessions, 0)

    def test_sequence_backbones_ignore_tokens_after_current_position(self):
        numeric = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
        category = torch.tensor([[1, 2, 3, 4]])
        length = torch.tensor([2])
        for architecture in models.SEQUENCE:
            with self.subTest(architecture=architecture), torch.inference_mode():
                model = models.PrefixModel(architecture, "unified", 2).eval()
                full = model(numeric, category, length)
                truncated = model(numeric[:, :2], category[:, :2], length)
                torch.testing.assert_close(full, truncated, atol=1e-6, rtol=1e-5)


class NeuralTrainingTest(unittest.TestCase):
    def test_joint_category_loss_ignores_exit_rows_and_handles_all_exits(self):
        labels = torch.tensor([0, 2, 0, 1])
        exit_logits = torch.zeros(4, requires_grad=True)
        categories = torch.zeros(4, 4, requires_grad=True)
        losses, counts = models.loss_terms("joint", (exit_logits, categories), labels)
        self.assertEqual(counts, (4, 2))
        sum(losses).backward()
        self.assertTrue(torch.all(categories.grad[labels == 0] == 0))
        self.assertTrue(torch.all(exit_logits.grad != 0))
        losses, counts = models.loss_terms("joint", (exit_logits, categories), torch.zeros_like(labels))
        self.assertEqual(counts, (4, 0))
        self.assertEqual(losses[1].item(), 0)

    def test_fit_returns_best_epoch_and_predict_restores_row_order(self):
        rng = np.random.default_rng(4)
        labels = np.tile(np.arange(5), 3)
        rows = models.NeuralRows(rng.normal(size=(len(labels), 4)), labels, rng.integers(1, 5, len(labels)),
                                 models.prefix_lengths(np.repeat([1, 2, 3], 5), 4))
        with patch.object(models, "MAX_EPOCHS", 2):
            model, stats = models.fit_neural("gru", "joint", rows, rows)
        self.assertTrue(1 <= stats["best_epoch"] <= stats["epochs"] <= 2)
        exit_scores, category = models.predict_neural(model, rows)
        self.assertTrue(np.all((exit_scores >= 0) & (exit_scores <= 1)))
        self.assertTrue(np.isin(category, [1, 2, 3, 4]).all())
        with torch.inference_mode():
            for index in (0, 2, 4, 5):
                x, _ = rows.batch(np.array([index]))
                expected = model(*x)
                self.assertAlmostEqual(exit_scores[index], expected[0].sigmoid().item(), places=6)
                self.assertEqual(category[index], 1 + expected[1].argmax().item())
        no_continue = models.NeuralRows(np.zeros((2, 8)), np.zeros(2, dtype=int))
        with self.assertRaisesRegex(ValueError, "Validation"):
            models.fit_neural("mlp", "joint", no_continue, no_continue)

    def test_onehot_and_scaler_are_fit_on_train_only(self):
        train = pd.DataFrame([[1, 10, 1, 0, 0], [2, 20, 2, 0, 1]], columns=models.uci.FEATURES)
        test = pd.DataFrame([[4, 40, 3, 1, 1]], columns=models.uci.FEATURES)
        encoded = models.tabular_inputs(((train, [0, 1]), (test, [2]), (test, [2])))
        np.testing.assert_array_equal(encoded[0][0][:, 0], [-1, 1])
        self.assertEqual(encoded[2][0][0, 0], 5)
        np.testing.assert_array_equal(encoded[2][0][0, -2:], [0, 0])


class OperatingMetricsTest(unittest.TestCase):
    def test_fpr_uses_highest_threshold_and_keeps_tied_rows(self):
        result = models.fpr_at_half_recall(np.array([0, 1, 1, 0, 0]), np.array([.9, .8, .7, .7, .6]))
        self.assertEqual(result, {"threshold": .7, "recall": 2 / 3, "precision": .5, "fpr": 1., "fp_count": 2})
        with self.assertRaises(ValueError):
            models.fpr_at_half_recall(np.array([0]), np.array([.9]))

    def test_paired_session_ap_matches_explicit_resamples(self):
        y = np.array([0, 1, 0, 1, 0, 1, 1])
        sessions = np.array([1, 1, 2, 2, 3, 3, 3])
        scores = {
            "unified": np.array([.4, .5, .2, .4, .7, .3, .3]),
            "independent_exit": np.array([.5, .4, .8, .5, .4, .3, .2]),
            "joint": np.array([.1, .9, .5, .3, .9, .1, .6]),
        }
        ap, stats = models.clustered_ap(y, sessions, scores, resamples=20)
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(20):
            rows = np.concatenate([np.flatnonzero(sessions == i) for i in rng.integers(1, 4, size=3)])
            values = [average_precision_score(y[rows] == 0, score[rows]) for score in scores.values()]
            draws.append(np.asarray(values[1:]) - values[0])
        for index, mode in enumerate(("independent_exit", "joint")):
            result = stats["differences_vs_unified"][mode]
            self.assertEqual(result["difference"], ap[mode] - ap["unified"])
            np.testing.assert_allclose(result["ci_95"], np.percentile(draws, [2.5, 97.5], axis=0)[:, index])
        with self.assertRaises(ValueError):
            models.clustered_ap(np.array([]), np.array([]), {})


if __name__ == "__main__":
    unittest.main()
