import csv
import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

from scripts import sample_rees46 as sampler


class SamplingTest(unittest.TestCase):
    def sample(self, rows):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "month.csv.gz"
            with gzip.open(source, "wt", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["extra_column", *sampler.DTYPE])
                writer.writerows([["unused", *row] for row in rows])
            first, extra = (base / name for name in sampler.OUTPUT_NAMES)
            with (
                pq.ParquetWriter(first, sampler.SCHEMA) as writer_1,
                pq.ParquetWriter(extra, sampler.SCHEMA) as writer_extra,
            ):
                stats, _, _ = sampler.sample_month(source, (writer_1, writer_extra), chunksize=2)
            return stats, pq.read_table(first), pq.read_table(extra)

    def test_exact_hash_including_uint64_wraparound(self):
        user_ids = [0, 1, 11, 99, 2**32 + 1, 2**63 + 2, 2**64 - 1]
        expected = [((user_id * 2654435761) & 0xFFFFFFFF) % 100 for user_id in user_ids]
        self.assertEqual(sampler.bucket_users(pd.Series(user_ids, dtype="UInt64")).tolist(), expected)

    def test_stats_and_disjoint_bucket_outputs_across_chunks(self):
        def user_in_bucket(bucket):
            return next(i for i in range(1, 1000) if ((i * 2654435761) & 0xFFFFFFFF) % 100 == bucket)

        first_id, extra_id, excluded_id = [user_in_bucket(b) for b in (0, 4, 5)]
        time = "2019-10-01 00:00:00 UTC"
        stats, first, extra = self.sample([
            (time, "view", 4, "code", 1.5, first_id, "s1"),
            (time, "cart", 4, None, 1.5, extra_id, None),
            (time, "purchase", 4, "code", None, first_id, "s2"),
            (time, "view", 4, "code", 1.5, excluded_id, "s3"),
            (time, "remove_from_cart", 4, "code", 1.5, None, "s4"),
        ])
        self.assertEqual(stats["total_rows"], 5)
        self.assertEqual(stats["event_type_counts"], {"view": 2, "cart": 1, "purchase": 1, "remove_from_cart": 1})
        self.assertEqual(stats["missing_counts"], {"category_code": 1, "price": 1, "user_id": 1, "user_session": 1})
        self.assertEqual(stats["samples"]["1pct"], {"rows": 2, "users": 1})
        self.assertEqual(stats["samples"]["5pct"], {"rows": 3, "users": 2})
        self.assertEqual(first.schema, sampler.SCHEMA)
        self.assertEqual(first["user_id"].to_pylist(), [first_id, first_id])
        self.assertEqual(first["price"].to_pylist(), [1.5, None])
        self.assertEqual(extra["user_id"].to_pylist(), [extra_id])
        self.assertEqual(extra["user_session"].to_pylist(), [None])

    def test_header_only_yields_empty_parquet_files(self):
        stats, first, extra = self.sample([])
        self.assertEqual(stats["total_rows"], 0)
        self.assertEqual(stats["samples"]["5pct"], {"rows": 0, "users": 0})
        self.assertEqual(first.num_rows, 0)
        self.assertEqual(extra.num_rows, 0)


if __name__ == "__main__":
    unittest.main()
