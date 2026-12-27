import json
import resource
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw/rees46"
PROCESSED_DIR = ROOT / "data/processed"
MONTHS = ("2019-Oct", "2019-Nov")
CHUNKSIZE = 500_000
DTYPE = {
    "event_time": "string",
    "event_type": "string",
    "product_id": "UInt64",
    "category_code": "string",
    "price": "float64",
    "user_id": "UInt64",
    "user_session": "string",
}
SCHEMA = pa.schema([
    ("event_time", pa.string()),
    ("event_type", pa.string()),
    ("product_id", pa.uint64()),
    ("category_code", pa.string()),
    ("price", pa.float64()),
    ("user_id", pa.uint64()),
    ("user_session", pa.string()),
])
MISSING_FIELDS = ("category_code", "price", "user_id", "user_session")
OUTPUT_NAMES = ("rees46_1pct.parquet", "rees46_2to5pct.parquet")


def bucket_users(user_ids):
    values = user_ids.astype(np.uint64)
    return ((values * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) % np.uint64(100)


def sample_counts(rows, users):
    return {
        "1pct": {"rows": rows[0], "users": len(users[0])},
        "extra_4pct": {"rows": rows[1], "users": len(users[1])},
        "5pct": {"rows": sum(rows), "users": len(users[0] | users[1])},
    }


def sample_month(path, writers, chunksize=CHUNKSIZE):
    total = 0
    events = Counter({"view": 0, "cart": 0, "purchase": 0})
    missing = dict.fromkeys(MISSING_FIELDS, 0)
    sample_rows = [0, 0]
    sample_users = [set(), set()]
    with pd.read_csv(
        path, usecols=list(DTYPE), dtype=DTYPE, chunksize=chunksize, compression="gzip"
    ) as reader:
        for chunk in reader:
            total += len(chunk)
            events.update({str(key): int(value) for key, value in chunk["event_type"].value_counts().items()})
            for field in MISSING_FIELDS:
                missing[field] += int(chunk[field].isna().sum())

            known = chunk.loc[chunk["user_id"].notna()]
            buckets = bucket_users(known["user_id"])
            for i, mask in enumerate((buckets == 0, buckets.between(1, 4))):
                sample = known.loc[mask, list(DTYPE)]
                if not sample.empty:
                    writers[i].write_table(pa.Table.from_pandas(sample, schema=SCHEMA, preserve_index=False))
                    sample_rows[i] += len(sample)
                    sample_users[i].update(sample["user_id"].unique().tolist())
    return {
        "total_rows": total,
        "event_type_counts": dict(events),
        "missing_counts": missing,
        "samples": sample_counts(sample_rows, sample_users),
    }, sample_rows, sample_users


def download_metadata(month):
    source = RAW_DIR / f"{month}.csv.gz"
    metadata = json.loads((RAW_DIR / f"{month}.download.json").read_text(encoding="utf-8"))
    size = source.stat().st_size
    if metadata["http_status"] != 200 or metadata["size_bytes"] != size:
        raise ValueError(f"Download metadata does not match {source.name} ({size} bytes on disk)")
    return {
        **metadata,
        "url": f"https://data.rees46.com/datasets/marketplace/{source.name}",
    }


def print_summary(audit):
    for month, row in audit["months"].items():
        download = row["download"]
        print(f"{month}: {download['size_bytes']:,} bytes downloaded in {download['download_seconds']:.6f} s")
        print(f"  rows={row['total_rows']:,}; event_type={row['event_type_counts']}; missing={row['missing_counts']}")
        print(f"  samples: {row['samples']}")
    print(f"Both months, with users deduplicated across months: {audit['combined_samples']}")
    perf = audit["streaming"]
    print(f"Streaming + sampling: {perf['wall_seconds']:.6f} s; peak RSS {perf['peak_rss_kib']:,} KiB (ru_maxrss)")


def main():
    downloads = {month: download_metadata(month) for month in MONTHS}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    per_month = {}
    all_rows = [0, 0]
    all_users = [set(), set()]
    start = time.perf_counter()
    with TemporaryDirectory(dir=PROCESSED_DIR) as temp_dir:
        temp_paths = [Path(temp_dir) / name for name in OUTPUT_NAMES]
        with ExitStack() as stack:
            writers = [stack.enter_context(pq.ParquetWriter(path, SCHEMA)) for path in temp_paths]
            for month in MONTHS:
                stats, rows, users = sample_month(RAW_DIR / f"{month}.csv.gz", writers)
                per_month[month] = {"download": downloads[month], **stats}
                for i in range(len(OUTPUT_NAMES)):
                    all_rows[i] += rows[i]
                    all_users[i].update(users[i])
        for path in temp_paths:
            path.replace(PROCESSED_DIR / path.name)
    wall_seconds = time.perf_counter() - start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    audit = {
        "months": per_month,
        "combined_samples": sample_counts(all_rows, all_users),
        "outputs": {
            "bucket_0": {"path": f"data/processed/{OUTPUT_NAMES[0]}"},
            "buckets_1_to_4": {"path": f"data/processed/{OUTPUT_NAMES[1]}"},
        },
        "streaming": {"chunk_rows": CHUNKSIZE, "wall_seconds": wall_seconds, "peak_rss_kib": peak_rss},
    }
    output = ROOT / "results/rees46_sampling_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(audit)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
