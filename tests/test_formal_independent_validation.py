import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts import formal_independent_validation as formal


class IndependentValidationTests(unittest.TestCase):
    def test_streams_only_bucket_five_across_both_months(self):
        ids = np.arange(10_000)
        buckets = formal.sampler.bucket_users(ids)
        ids = np.concatenate([ids[buckets == 5][:6], ids[buckets == 4][:30]])
        keep = ids[:6]
        data = pd.DataFrame({
            "event_time": "2019-10-02 00:00:00 UTC", "event_type": "view", "product_id": ids,
            "category_code": "test", "price": 1.0, "user_id": ids, "user_session": "session",
        })
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            paths = [parent / (month + ".csv.gz") for month in ("Oct", "Nov")]
            for path in paths:
                data.to_csv(path, index=False)
            output = parent / "sample.parquet"
            summary = formal.extract_rees(paths, output, chunksize=17)
            self.assertEqual(sum(s["selected"] for s in summary.values()), 2 * len(keep))
            self.assertEqual(pd.read_parquet(output)["user_id"].tolist(), [*keep, *keep])
            data.iloc[:0].to_csv(paths[0], index=False)
            with self.assertRaisesRegex(ValueError, "No REES46 bucket 5 rows"):
                formal.extract_rees(paths[:1], output)

    def test_overlap_audit_rejects_overlap_and_empty_reference(self):
        self.assertEqual(formal.overlap_audit([5, 5, 6], [0, 1, 1]),
                         {"unseen": 2, "historical": 2, "overlap": 0})
        with self.assertRaisesRegex(ValueError, "1 overlapping"):
            formal.overlap_audit([2, 2], [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "two nonempty"):
            formal.overlap_audit([2], [])

    def test_merrec_rejects_boundary_interleaving(self):
        files = [{"user_min": a, "user_max": b} for a, b in [(1, 3), (3, 6), (6, 9), (9, 13)]]
        self.assertEqual(formal.merrec_limits(files, 1, 3), (files[1:3], 3, 9))
        files[-1]["user_min"] = 8
        with self.assertRaisesRegex(ValueError, "overlap"):
            formal.merrec_limits(files, 1, 3)

    def test_unseen_coveo_hash_window_keeps_complete_disjoint_sessions(self):
        coveo = formal.coveo
        sessions = pd.Series([f"session-{i}" for i in range(100)])
        buckets = coveo.sample_buckets(sessions)
        old = sessions[buckets.lt(100)].iloc[0]
        new = sessions[buckets.between(100, 199)].iloc[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("browsing_train.csv",
                                 f"{coveo.SESSION},{coveo.TS},{coveo.SKU},event_type,product_action\n"
                                 f"{old},1,x,event_product,detail\n{new},2,x,event_product,detail\n")
                archive.writestr("search_train.csv", f"{coveo.SESSION},{coveo.TS},clicked_skus_hash\n{new},3,ignored\n")
                archive.writestr("sku_to_content.csv", f"{coveo.SKU},category_hash,price_bucket\nx,a/b,3\n")
            historical, *_ = coveo.read_archive(path)
            unseen, *_ = coveo.read_archive(path, bucket_start=100)
            self.assertEqual(unseen["action_name"].tolist(), ["detail", "search"])
            self.assertEqual(formal.overlap_audit(unseen[coveo.SESSION], historical[coveo.SESSION])["overlap"], 0)
            with self.assertRaisesRegex(ValueError, "offset"):
                coveo.read_archive(path, bucket_start=901)

    def test_frozen_window_removes_whole_sessions_and_keeps_fixed_assignments(self):
        data = pd.DataFrame({"session_id": [1, 2, 3, 3, 4, 5, 6], "ts": [1, 15, 28, 31, 40, 85, 99]})
        result, exclusions = formal.using_frozen_cuts(data, [30, 70], 0, 100, 2)
        self.assertEqual(list(result["session_id"]), [2, 4, 5])
        self.assertEqual(list(result["split"]), [0, 1, 2])
        self.assertEqual(exclusions, {"edge": {"sessions": 2, "rows": 2},
                                      "split_crossing": {"sessions": 1, "rows": 2}})
        empty, _ = formal.using_frozen_cuts(data.iloc[:0], [30, 70], 0, 100, 2)
        self.assertTrue(empty.empty)

    def test_historical_train_and_validation_are_never_replaced_by_unseen_rows(self):
        self.assertEqual(formal.assemble(("train", "val", "test"), ("unseen train", "unseen val", "unseen test")),
                         ("train", "val", "unseen test"))
