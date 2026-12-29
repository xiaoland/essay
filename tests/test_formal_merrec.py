import unittest

import numpy as np
import pandas as pd

from scripts import formal_merrec as merrec


class CoverageTest(unittest.TestCase):
    def test_complete_month_and_terminal_overlap(self):
        files = [{
            "path": f"{merrec.MONTH}/{i:012d}.parquet", "user_min": i * 10, "user_max": i * 10 + 10,
            "start": "2023-05-01 00:00:00", "end": "2023-05-31 00:00:00",
        } for i in range(4)]
        manifest = {"revision": merrec.REVISION, "files": files}
        block, next_user, lo, hi = merrec.coverage(manifest, expected=4, take=2)
        self.assertEqual(block, files[:2])
        self.assertEqual(next_user, 20)
        self.assertEqual((hi - lo) // merrec.GAP_MS, 30 * 24)
        files[-1]["user_min"] = 12
        with self.assertRaisesRegex(ValueError, "overlap"):
            merrec.coverage(manifest, expected=4, take=2)
        with self.assertRaisesRegex(ValueError, "complete pinned month"):
            merrec.coverage({**manifest, "files": []}, expected=4, take=2)


class SessionTest(unittest.TestCase):
    def test_sort_merge_exact_gap_prefix_and_labels(self):
        raw = pd.DataFrame([
            (1, "2023-05-02 11:00:00", 1, 4, 55, "item_view"),
            (1, "2023-05-02 10:00:00", 1, 3, 12, merrec.CART),
            (1, "2023-05-02 10:00:00", 0, 6, 11, merrec.START),
            (1, "2023-05-02 12:00:01", 1, 5, 55, merrec.COMPLETE),
            (2, "2023-05-02 12:00:01", 1, 6, 55, merrec.CART),
        ], columns=["user_id", "stime", "source_shard", "source_row", "session_id", "event_id"])
        raw["stime"] = pd.to_datetime(raw["stime"])
        data = merrec.reconstruct(raw.assign(item_id=[20, 20, 20, None, 20], price=1))
        self.assertEqual(data["event_index"].tolist(), [0, 1, 2, 0, 0])
        self.assertEqual(data["source_session_id"].tolist(), [11, 12, 55, 55, 55])
        self.assertEqual(data["source_shard"].tolist(), [0, 1, 1, 1, 1])
        data["action"] = [1, 2, 3, 4, 2]
        data["split"] = 0
        x = merrec.prefix_features(data, data["action"])
        self.assertEqual(x["cum_buy_start"].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(x["cum_buy_comp"].tolist(), [0, 0, 0, 1, 0])
        self.assertEqual(x["secs_since_prev"].tolist(), [-1, 0, 3600, -1, -1])
        self.assertEqual(x["repeat_item_count"].tolist(), [0, 1, 2, 0, 0])
        self.assertEqual(merrec.task_splits(data, x, data["action"])[0][1].tolist(), [2, 3, 0, 0, 0])
        self.assertEqual(merrec.audit(data, data["action"], x, samples=5)["exact_matches"], 5)
        x.loc[0, "cum_buy_comp"] = 1
        with self.assertRaisesRegex(AssertionError, "prefix audit mismatch"):
            merrec.audit(data, data["action"], x, samples=5)

    def test_cart_excludes_earlier_or_tied_completions_but_not_initiation(self):
        data = pd.DataFrame([
            (1, 1, merrec.CART), (1, 1, merrec.COMPLETE),
            (2, 1, merrec.COMPLETE), (2, 2, merrec.CART),
            (3, 1, merrec.START), (3, 2, merrec.CART), (3, 3, merrec.CART),
            (4, 1, merrec.CART), (4, 2, merrec.COMPLETE),
        ], columns=["session_id", "ts", "event_id"])
        self.assertEqual(merrec.first_cart_labels(data).to_dict(), {5: 1, 7: 0})
        self.assertTrue(merrec.first_cart_labels(data.iloc[:0]).empty)

    def test_observation_edges_and_crossing_sessions_are_excluded(self):
        gap = merrec.GAP_MS
        data = pd.DataFrame([
            (1, 1), (2, 2), (3, 3), (4, 4), (4, 6),
            (5, 5), (6, 6), (7, 7), (8, 8), (9, 9),
        ], columns=["session_id", "ts"])
        data["ts"] *= gap
        kept, info = merrec.otto.chronological_split(data, 0, 10 * gap, edge_ms=gap)
        self.assertEqual(set(kept["session_id"]), {2, 3, 5, 6, 7, 8})
        self.assertEqual(info["dropped"]["edge_any"]["sessions"], 2)
        self.assertEqual(info["dropped"]["split_boundary"]["interactions"], 2)


class CategoriesTest(unittest.TestCase):
    def test_top_ten_training_only_other_and_unknown(self):
        data = pd.DataFrame({"c0_id": [*range(1, 12), 12, None, 0, 1], "split": [0] * 11 + [2] * 4})
        codes, names, _ = merrec.category_codes(data)
        self.assertEqual(codes.tolist(), [*range(1, 11), 11, 11, 12, 12, 1])
        self.assertEqual(names[-3:], ["c0_10", "other", "unknown"])

    def test_switch_decodes_with_aligned_fallback_and_masks_current(self):
        scores = np.tile([0., .1, .8, .1], (4, 1))
        result = merrec.resolve_switch([2, 2, 2, 1], [0, 1, 2, 2], scores)
        np.testing.assert_array_equal(result, [0, 2, 1, 2])
        self.assertEqual(merrec.resolve_switch([], [], np.empty((0, 4))).size, 0)
        with self.assertRaisesRegex(ValueError, "Invalid stay/switch"):
            merrec.resolve_switch([0], [1], [[0, .5, .5]])


if __name__ == "__main__":
    unittest.main()
