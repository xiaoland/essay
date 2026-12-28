import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts import formal_otto as otto


class SamplingTest(unittest.TestCase):
    def test_streams_whole_sampled_sessions_and_tracks_full_file_edges(self):
        def event(aid, ts, action):
            return {"aid": aid, "ts": ts, "type": action}

        self.assertTrue(otto.is_sampled(100 * 2**32))
        self.assertFalse(otto.is_sampled(1))
        data = [
            {"session": 0, "events": [event(10, 20, "clicks"), event(11, 20, "carts")]},
            {"session": 1, "events": [event(3, 1, "clicks"), event(3, 42, "orders")]},
            {"session": 2**32, "events": [event(8, 30, "orders")]},
        ]
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "archive.zip"
            parquet = Path(directory) / "sample.parquet"

            def write(records):
                with ZipFile(archive, "w") as zipped:
                    zipped.writestr("subdir/otto-recsys-train.jsonl", "\n".join(json.dumps(row) for row in records))
                    zipped.writestr("otto-recsys-test.jsonl", "not used")

            write(data)
            stats = otto.stream_sample(archive, parquet, batch_size=1)
            self.assertEqual(stats["archive_member"], "subdir/otto-recsys-train.jsonl")
            self.assertEqual((stats["full_sessions"], stats["full_interactions"]), (3, 5))
            self.assertEqual((stats["sampled_sessions"], stats["sampled_interactions"]), (2, 3))
            self.assertEqual((stats["dataset_min_ts_ms"], stats["dataset_max_ts_ms"]), (1, 42))
            rows = pd.read_parquet(parquet)
            self.assertEqual(rows.to_records(index=False).tolist(), [
                (0, 0, 20, 10, 1), (0, 1, 20, 11, 2), (2**32, 0, 30, 8, 3),
            ])
            write(data[1:2])
            with self.assertRaisesRegex(ValueError, "No OTTO sessions"):
                otto.stream_sample(archive, parquet)
            data[0]["events"].append(event(1, 10, "clicks"))
            write(data)
            with self.assertRaisesRegex(ValueError, "not chronological"):
                otto.stream_sample(archive, parquet)


class ChronologicalSplitTest(unittest.TestCase):
    def test_keeps_timestamp_ties_together_and_drops_crossing_and_edges(self):
        rows = [(idx, ts) for idx, ts in enumerate([1, 98, 10, 20, 30, 40, 50, 60, 60, 70, 80, 90])]
        data = pd.DataFrame([*rows, (5, 60), (7, 70)], columns=["session_id", "ts"])
        retained, info = otto.chronological_split(data, 0, 100, edge_ms=2)
        self.assertEqual(info["split_timestamps_ms"], {"validation_start": 60, "test_start": 70})
        kept = retained.groupby("split")["session_id"].apply(list).tolist()
        self.assertEqual(kept, [[2, 3, 4, 6], [8], [9, 10, 11]])
        self.assertEqual(info["dropped"]["split_boundary"], {"sessions": 2, "interactions": 4})
        self.assertEqual(info["dropped"]["edge_any"], {"sessions": 2, "interactions": 2})
        self.assertEqual(info["dropped"]["any_reason"], {"sessions": 4, "interactions": 6})
        with self.assertRaisesRegex(ValueError, "enough non-edge"):
            otto.chronological_split(data, 0, 100, edge_ms=100)


class PrefixAndFirstCartTest(unittest.TestCase):
    def test_prefix_and_cart_targets_handle_equal_timestamps(self):
        rows = [
            (1, 0, 0, 10, 1), (1, 1, 500, 10, 2), (1, 2, 500, 10, 3),
            (2, 0, 0, 4, 1), (2, 1, 1000, 4, 2), (2, 2, 2000, 5, 3),
            (3, 0, 0, 5, 2), (3, 1, 400, 5, 2),
            (4, 0, 0, 8, 3), (4, 1, 100, 8, 2),
            (5, 0, 0, 8, 1),
        ]
        data = pd.DataFrame(rows, columns=otto.SCHEMA.names)
        features = otto.prefix_features(data)
        self.assertEqual(features.iloc[1].tolist(), [2, 2, 1, 1, .5, 1, 0])
        self.assertEqual(features.iloc[2].tolist(), [3, 3, 2, 2, 0, 1, 1])
        self.assertEqual(features.iloc[3].tolist(), [1, 1, 0, 0, -1, 0, 0])
        self.assertEqual(otto.next_action(data).tolist(), [2, 3, 0, 2, 3, 0, 2, 0, 2, 0, 0])
        self.assertEqual(otto.audit_prefixes(data, features, samples=len(data))["exact_matches"], len(data))
        features.loc[0, "interaction_count"] = 9
        with self.assertRaisesRegex(AssertionError, "prefix mismatch"):
            otto.audit_prefixes(data, features, samples=len(data))
        self.assertEqual(otto.first_cart_labels(data).to_dict(), {4: 0, 6: 1})
        self.assertTrue(otto.first_cart_labels(data.loc[data["action"].ne(2)]).empty)


class MetricsTest(unittest.TestCase):
    def test_fpr_uses_whole_tied_score_groups(self):
        truth = np.array([0, 1, 0, 1, 0])
        scores = np.array([.8, .8, .5, .5, .1])
        rows = otto.fpr_at_recall(truth, scores)
        self.assertEqual([x["threshold"] for x in rows], [.8, .8, .5, .1])
        self.assertEqual([x["fp_count"] for x in rows], [1, 1, 2, 2])
        self.assertEqual(rows[2]["recall"], 2 / 3)
        self.assertEqual(rows[2]["precision"], .5)
        self.assertEqual(rows[2]["fpr"], 1)
        with self.assertRaisesRegex(ValueError, "both"):
            otto.fpr_at_recall(np.array([0]), np.array([.8]))

    def test_pairwise_bootstrap_matches_explicit_resampling_and_reranking(self):
        truth = np.array([1, 0, 1, 0, 0, 1])
        sessions = np.array([19, 8, 14, 15, 3, 25])
        scores = {
            "UnifExit": np.array([.1, .7, .3, .3, .8, .1]),
            "IndepExit": np.array([.8, .9, .6, .3, .1, .2]),
            "DirectNP": np.array([.8, .3, .3, .2, .3, .9]),
        }
        n = len(truth)
        bootstrap = otto.bootstrap_cart_screening(truth, sessions, scores, resamples=30)
        rng = np.random.default_rng(42)
        groups = np.argsort(sessions)
        draws = []
        for _ in range(30):
            rows = np.sort(groups[rng.integers(n, size=n)])
            rates = {}
            for name, score in scores.items():
                ranked = rows[np.argsort(-score[rows], kind="stable")]
                rates[name] = np.array([truth[ranked[:(n * p + 99) // 100]].mean() for p in otto.CUTOFFS])
            draws.append(np.column_stack([rates[a] - rates[b] for a, b in otto.RANK_CONTRASTS]))
        expected = np.percentile(draws, [2.5, 97.5], axis=0).transpose(1, 2, 0)
        got = [[bootstrap["non_purchase_rate_differences"][str(p)][f"{a} - {b}"]["ci_95"]
                for a, b in otto.RANK_CONTRASTS] for p in otto.CUTOFFS]
        np.testing.assert_allclose(got, expected)
        with self.assertRaisesRegex(ValueError, "one row per eligible session"):
            otto.bootstrap_cart_screening(np.array([]), np.array([]), {})

    def test_factorial_runs_with_action_classes_and_cart_models(self):
        rows = []
        for split in range(3):
            for i, actions in enumerate(([1, 2, 3], [1, 2], [1, 1], [1, 3])):
                rows.extend((split * 10 + i, idx, 1000 * idx, 10, action, split) for idx, action in enumerate(actions))
        data = pd.DataFrame(rows, columns=[*otto.SCHEMA.names, "split"])
        result = otto.evaluate(data, otto.prefix_features(data), otto.next_action(data), otto.first_cart_labels(data), None)
        self.assertEqual(set(result["models"]), {"markov", "unified_argmax", "A", "B", "C", "D", "A_indiv", "D_indiv"})
        self.assertEqual(set(result["thresholds"]), {"tau_U", "tau_S", "A_indiv", "D_indiv"})
        self.assertEqual(result["paired_session_bootstrap"]["test_sessions"], 4)
        self.assertEqual(result["first_cart"]["paired_session_bootstrap"]["test_sessions"], 2)
        self.assertEqual(set(result["first_cart"]["ranking"]), {"UnifExit", "IndepExit", "DirectNP"})


if __name__ == "__main__":
    unittest.main()
