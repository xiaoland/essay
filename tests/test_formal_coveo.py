import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts import formal_coveo as coveo


class ArchiveTest(unittest.TestCase):
    def test_complete_session_sample_unions_search_and_browsing_in_order(self):
        ids = pd.Series([f"session-{i}" for i in range(100)])
        buckets = coveo.sample_buckets(ids)
        chosen = ids.loc[buckets.lt(coveo.MAX_BUCKETS)].iloc[0]
        skipped = ids.loc[buckets.ge(coveo.MAX_BUCKETS)].iloc[0]
        self.assertEqual(coveo.sample_buckets(pd.Series([chosen])).iloc[0], buckets.loc[ids.eq(chosen)].iloc[0])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "coveo.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("train/browsing_train.csv",
                                 f"{coveo.SESSION},{coveo.TS},{coveo.SKU},event_type,product_action\n"
                                 f"{chosen},30,x,event_product,detail\n{skipped},9,,pageview,\n{chosen},20,,pageview,\n")
                archive.writestr("train/search_train.csv",
                                 f"{coveo.SESSION},{coveo.TS},clicked_skus_hash\n{chosen},20,ignored\n")
                archive.writestr("train/sku_to_content.csv",
                                 f"{coveo.SKU},category_hash,price_bucket\nx,a/b,3\n")
            with patch.object(coveo, "CHUNK", 1):
                rows, catalog, stats, sample = coveo.read_archive(path)
            self.assertEqual(rows["action_name"].tolist(), ["pageview", "search", "detail"])
            self.assertEqual(rows["event_index"].tolist(), [0, 1, 2])
            self.assertEqual(stats["browsing"]["rows"], 3)
            self.assertEqual(sample["sampled_session_timestamps_with_both_sources"], 1)
            self.assertEqual(sample["exact_session_rate"], .5)
            self.assertEqual(sample["dataset_min_ts_ms"], 9)
            self.assertEqual(catalog.loc["x", "level1"], "a")
            with ZipFile(path, "w") as archive:
                archive.writestr("train/browsing_train.csv", "")
            with self.assertRaisesRegex(ValueError, "catalog CSV"):
                coveo.read_archive(path)


class LabelsTest(unittest.TestCase):
    def test_catalog_vocabulary_is_training_only_and_partitions_unknowns(self):
        raw = pd.DataFrame({coveo.SKU: [*"ABCDEFGHIJK", "A", "conflict", "conflict"],
                            "category_hash": [f"{c}/subcategory" for c in "ABCDEFGHIJK"] + ["A/subcategory", "1", "2"],
                            "price_bucket": ["2"] * 14})
        catalog, conflicts = coveo.load_catalog(raw)
        self.assertEqual(conflicts, 1)
        data = pd.DataFrame({coveo.SKU: [*"ABCDEFGHIJ", "K", "", "", "unmapped"],
                             "split": [0] * 10 + [2] * 4,
                             "action_name": ["detail"] * 11 + ["search", "add", "detail"]})
        codes, classes, counts = coveo.category_codes(data, catalog)
        self.assertEqual(codes.tolist(), [*range(1, 11), 11, 12, 13, 13])
        self.assertEqual(classes[-3:], ["other", "non_product", "unknown"])
        self.assertEqual(counts, [1] * 10)

    def test_prefix_audit_and_first_cart_ignore_future_features_and_handle_ties(self):
        data = pd.DataFrame([
            (1, 0, 0, "x", "add", 1), (1, 1, 0, "x", "purchase", 2),
            (2, 0, 0, "x", "add", 1), (2, 1, 1, "x", "purchase", 2),
            (3, 0, 0, "", "pageview", 3), (3, 1, 1, "x", "add", 1), (3, 2, 2, "x", "add", 1),
            (4, 0, 0, "x", "purchase", 2), (4, 1, 1, "x", "add", 1),
        ], columns=["session_id", "event_index", "ts", coveo.SKU, "action_name", "action"]).assign(split=0, price=1)
        features = coveo.prefix_features(data, data["action"])
        self.assertEqual(features["repeat_sku_count"].tolist(), [0, 1, 0, 1, 0, 0, 1, 0, 1])
        self.assertEqual(features["cumulative_purchases"].tolist(), [0, 1, 0, 1, 0, 0, 0, 1, 1])
        self.assertEqual(coveo.audit_prefixes(data, data["action"], features, samples=len(data))["exact_matches"], len(data))
        features.loc[0, "cumulative_purchases"] = 2
        with self.assertRaisesRegex(AssertionError, "prefix audit mismatch"):
            coveo.audit_prefixes(data, data["action"], features, samples=len(data))
        self.assertEqual(coveo.first_cart_outcomes(data)["non_purchase"].to_dict(), {2: 0, 5: 1})
        self.assertTrue(coveo.first_cart_outcomes(data.iloc[:0]).empty)
        self.assertEqual(coveo.task_inputs(data, features, data["action"])[0][1].tolist(), [2, 0, 2, 0, 1, 1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
