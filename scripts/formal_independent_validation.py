import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from . import formal_coveo as coveo, formal_encoding_mechanism_v2 as v2, formal_merrec as merrec
else:
    import formal_coveo as coveo
    import formal_encoding_mechanism_v2 as v2
    import formal_merrec as merrec


cross, rees, ext, pilot = v2.cross, v2.rees, v2.ext, v2.pilot
sampler = merrec.sampler
ROOT = cross.ROOT
PROCESSED = ROOT / "data/processed"
UNSEEN = {"rees46": PROCESSED / "rees46_unseen_b5.parquet",
          "coveo": PROCESSED / "coveo_unseen.parquet",
          "merrec": PROCESSED / "merrec_unseen.parquet"}
PLAN = {
    "fit": "Only historical train rows; historical validation sets decoded thresholds; "
           "only the historical test window of the independent entities is scored.",
    "hypotheses": "Relative minus original Exit AP gain and mean stay-aligned minus conditional-random "
                  "gain are expected to be negative. Report every platform and both directions.",
    "contrasts": "1,000 session/user-paired cluster draws (seed 42); D−B relative minus D−B original "
                 "on decoded original-category Macro-F1. Use fixed Task 23 permutation seeds.",
    "stopping": "One evaluation per predetermined cohort; no seed or threshold selection on unseen rows.",
    "validation_type": "Independent entities in the original time windows; not out-of-time validation.",
}


def overlap_audit(unseen, historical):
    new = pd.Index(unseen).unique()
    old = pd.Index(historical).unique()
    if new.empty or old.empty or new.hasnans or old.hasnans:
        raise ValueError("Overlap audit needs two nonempty identifier sets with no missing IDs")
    overlap = new.intersection(old)
    if len(overlap):
        raise ValueError(f"Unseen cohort has {len(overlap)} overlapping identifiers")
    return {"unseen": len(new), "historical": len(old), "overlap": 0}


def extract_rees(paths, output, chunksize=sampler.CHUNKSIZE):
    counts = {}
    staging = output.with_suffix(".part")
    with pq.ParquetWriter(staging, sampler.SCHEMA) as writer:
        for path in paths:
            total = selected = 0
            with pd.read_csv(path, usecols=list(sampler.DTYPE), dtype=sampler.DTYPE,
                             chunksize=chunksize, compression="gzip") as reader:
                for chunk in reader:
                    total += len(chunk)
                    known = chunk.loc[chunk["user_id"].notna()]
                    sample = known.loc[sampler.bucket_users(known["user_id"]).eq(5), list(sampler.DTYPE)]
                    if len(sample):
                        writer.write_table(pa.Table.from_pandas(sample, schema=sampler.SCHEMA, preserve_index=False))
                        selected += len(sample)
            counts[path.name] = {"scanned": total, "selected": selected}
    if not sum(info["selected"] for info in counts.values()):
        raise ValueError("No REES46 bucket 5 rows")
    staging.replace(output)
    return counts


def merrec_limits(files, start=12, stop=16):
    if not 0 < start < stop < len(files):
        raise ValueError("MerRec block must be bounded by omitted shards")
    lower = max(f["user_max"] for f in files[:start])
    upper = min(f["user_min"] for f in files[stop:])
    block = files[start:stop]
    if lower > min(f["user_min"] for f in block) or upper < max(f["user_max"] for f in block) or lower >= upper:
        raise ValueError("MerRec omitted ranges overlap the unseen block interior")
    return block, lower, upper


def extract_merrec(manifest, output):
    merrec.coverage(manifest)
    block, lower, upper = merrec_limits(manifest["files"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda s: merrec.fetch_shard({"path": s["path"], "size": s["bytes"]}, merrec.RAW), block))
    retained, summary = [], []
    for i, (spec, path) in enumerate(zip(block, paths), 12):
        if merrec.digest(path) != spec["sha256"]:
            raise ValueError(f"MerRec shard checksum mismatch: {path.name}")
        data = pd.read_parquet(path, columns=merrec.COLUMNS)
        data["source_shard"], data["source_row"] = i, np.arange(len(data))
        eligible = data["user_id"].gt(lower) & data["user_id"].lt(upper)
        selected = data.loc[eligible & (sampler.bucket_users(data["user_id"].to_numpy()) < 13)]
        summary.append({**spec, "boundary_rows_removed": int((~eligible).sum()), "sampled_rows": len(selected)})
        retained.append(selected)
    sample = pd.concat(retained, ignore_index=True)
    if sample.empty:
        raise ValueError("No MerRec unseen users selected")
    sample.to_parquet(output, index=False)
    return sample, {"sha256_verified": True, "shards": summary, "excluded_user_range_endpoints": [lower, upper],
                    "user_hash_bucket_lt": 13}


def assemble(old, new):
    return (*old[:2], new[2])


def rees_cohort():
    path = UNSEEN["rees46"]
    extraction = extract_rees([sampler.RAW_DIR / f"{month}.csv.gz" for month in sampler.MONTHS], path)
    unseen = pd.read_parquet(path)
    historical, _ = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
    ids = pd.concat([pd.read_parquet(source, columns=["user_id"])["user_id"].dropna()
                     for source in (rees.PILOT, rees.CANDIDATE)], ignore_index=True)
    audit = overlap_audit(unseen["user_id"], ids)
    if not sampler.bucket_users(unseen["user_id"]).eq(5).all() or not sampler.bucket_users(ids).between(0, 4).all():
        raise ValueError("REES46 bucket membership failed")
    old = pilot.reconstruct_sessions(pilot.merge_interactions(historical)[0], 60)[0]
    new, exclusions = pilot.reconstruct_sessions(pilot.merge_interactions(unseen)[0], 60)
    vocab = pilot.category_vocab(old.loc[old["split"].eq(0), "level1"])

    def features(data):
        data = data.assign(category=pilot.map_categories(data["level1"], vocab))
        x = pilot.prefix_features(data)
        return ext.task_splits(data, x, pilot.target_labels(data).to_numpy()), x, data

    old_parts, _, _ = features(old)
    new_parts, x, new = features(new)
    groups = new.loc[new_parts[2][0].index, "user_id"].to_numpy()
    return assemble(old_parts, new_parts), ["Exit", *sorted(vocab, key=vocab.get)], groups, {
        "extraction": extraction, "overlap_audit": audit, "prefix_audit": pilot.audit_prefixes(new, x),
        "unseen_interactions": len(unseen), "exclusions": exclusions, "cluster_unit": "user_id",
    }


def using_frozen_cuts(data, cuts, lower, upper, gap):
    spans = data.groupby("session_id", sort=False)["ts"].agg(start="min", end="max", size="size")
    first = np.searchsorted(cuts, spans["start"], side="right")
    last = np.searchsorted(cuts, spans["end"], side="right")
    edges = spans["start"].le(lower + gap) | spans["end"].ge(upper - gap)
    crossing = ~edges & (first != last)
    retained = data.loc[~data["session_id"].isin(spans.index[edges | crossing])].copy()
    retained["split"] = retained["session_id"].map(pd.Series(first, index=spans.index))
    return retained, {k: {"sessions": int(m.sum()), "rows": int(spans.loc[m, "size"].sum())}
                      for k, m in (("edge", edges), ("split_crossing", crossing))}


def coveo_cohort():
    old_sample, catalog, _, historical = coveo.read_archive(coveo.ARCHIVE)
    unseen, _, _, sampling = coveo.read_archive(coveo.ARCHIVE, bucket_start=100)
    audit = overlap_audit(unseen[coveo.SESSION], old_sample[coveo.SESSION])
    unseen.to_parquet(UNSEEN["coveo"], index=False)
    start, end = (historical[key] for key in ("dataset_min_ts_ms", "dataset_max_ts_ms"))
    gap = 30 * 60_000
    old, split = coveo.otto.chronological_split(old_sample, start, end, edge_ms=gap)
    cuts = list(split["split_timestamps_ms"].values())
    new, exclusions = using_frozen_cuts(unseen, cuts, start, end, gap)
    # Category and action maps are learned by the existing pipeline on historical rows only.
    codes, names, _ = coveo.category_codes(old, catalog)
    known = old[coveo.SKU].map(catalog["level1"]).fillna("")
    top = {name: int(code) for name, code in zip(known, codes) if name and code < names.index("other")}
    actions = {name: i for i, name in enumerate(sorted(old["action_name"].unique()), 1)}
    level1 = new[coveo.SKU].map(catalog["level1"]).fillna("")
    non_product = level1.eq("") & new[coveo.SKU].eq("") & new["action_name"].isin(["pageview", "search"])
    new_codes = level1.map(top).fillna(names.index("other")).astype(int)
    new_codes.loc[level1.eq("")] = names.index("unknown")
    new_codes.loc[non_product] = names.index("non_product")

    def features(data, current):
        data = data.assign(action=data["action_name"].map(actions).fillna(0).astype(int),
                           price=data[coveo.SKU].map(catalog["price"]).fillna(-1))
        x = coveo.prefix_features(data, current)
        return coveo.task_inputs(data, x, current), x, data

    old_parts, _, _ = features(old, codes)
    new_parts, x, new = features(new, new_codes)
    groups = new.loc[new_parts[2][0].index, coveo.SESSION].to_numpy()
    return assemble(old_parts, new_parts), names, groups, {
        "sampling": sampling, "bucket_start": 100, "overlap_audit": audit, "unseen_interactions": len(unseen),
        "prefix_audit": coveo.audit_prefixes(new, new_codes, x), "exclusions": exclusions,
        "frozen_cuts_ms": cuts, "cluster_unit": coveo.SESSION,
    }


def merrec_cohort():
    manifest = json.loads(merrec.MANIFEST.read_text())
    _, _, start, end = merrec.coverage(manifest)
    unseen, sampling = extract_merrec(manifest, UNSEEN["merrec"])
    old_raw = pd.read_parquet(merrec.SAMPLE)
    audit = overlap_audit(unseen["user_id"], old_raw["user_id"])
    old, split = merrec.otto.chronological_split(merrec.reconstruct(old_raw), start, end, edge_ms=merrec.GAP_MS)
    cuts = list(split["split_timestamps_ms"].values())
    new, exclusions = using_frozen_cuts(merrec.reconstruct(unseen), cuts, start, end, merrec.GAP_MS)
    original, names, counts = merrec.category_codes(old)
    vocab = {key: i for i, key in enumerate(counts, 1)}
    ids = new["c0_id"]
    current = ids.map(vocab).fillna(names.index("other")).where(ids.gt(0), names.index("unknown")).astype(int)
    actions = {name: i for i, name in enumerate(sorted(old_raw["event_id"].unique()), 1)}

    def features(data, category):
        data = data.assign(action=data["event_id"].map(actions).fillna(0).astype(int))
        x = merrec.prefix_features(data, category)
        return merrec.task_splits(data, x, category), x, data

    old_parts, _, _ = features(old, original)
    new_parts, x, new = features(new, current)
    groups = new.loc[new_parts[2][0].index, "user_id"].to_numpy()
    return assemble(old_parts, new_parts), names, groups, {
        "sampling": sampling, "overlap_audit": audit, "unseen_interactions": len(unseen),
        "prefix_audit": merrec.audit(new, current, x), "exclusions": exclusions, "frozen_cuts_ms": cuts,
        "cluster_unit": "user_id",
    }


COHORTS = {"rees46": rees_cohort, "coveo": coveo_cohort, "merrec": merrec_cohort}


def evaluate(platform, resamples=1000):
    print(f"Extract and audit {platform}", flush=True)
    splits, names, groups, metadata = COHORTS[platform]()
    x, y = splits[0]
    independent, _ = v2.fit(x, (y == 0).astype(int))
    ind = tuple(independent.predict_proba(x)[:, 1] for x, _ in splits[1:])
    scores, reports, predictions = {"independent": ind[1]}, {}, {}
    variants = [("original", None), ("relative", None), *((kind, seed)
                for kind, seeds in v2.SEEDS.items() if kind != "global_perm" for seed in seeds)]
    for kind, seed in variants:
        key = kind if seed is None else f"{kind}/{seed}"
        print(f"{platform}: {key}", flush=True)
        reports[key], scores[key], predictions[key], _, _ = v2.scheme(splits, kind, len(names) - 1, ind, seed)
    y_test = splits[2][1]
    return {**metadata, "classes": names, "rows": dict(zip(pilot.SPLITS, map(lambda part: len(part[1]), splits))),
            "encodings": reports,
            "paired_ap": cross.ap_bootstrap(y_test == 0, groups, scores, v2.ap_contrasts(scores), resamples)[0],
            "stage2_encoding_effect": v2.stage2_interval(y_test, groups, predictions, len(names), resamples)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=COHORTS)
    args = parser.parse_args()
    start = perf_counter()
    output = ROOT / "results/formal_independent_validation.json"
    if args.platform:
        output = PROCESSED / f"task25_{args.platform}.json"
    platforms = (args.platform,) if args.platform else tuple(COHORTS)
    result = {"protocol": PLAN, "lightgbm": v2.MODEL, "platforms": {p: evaluate(p) for p in platforms},
              "wall_seconds": perf_counter() - start}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
