import json
from collections import Counter
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

if __package__:
    from . import formal_mechanism_encoding as encoding, formal_otto_sessions as visits
else:
    import formal_mechanism_encoding as encoding
    import formal_otto_sessions as visits


otto, formal, rees, ext = visits.otto, visits.formal, visits.rees, visits.ext
ARCHIVE = otto.ROOT / "data/raw/coveo/SIGIR-ecom-data-challenge.zip"
SESSION = "session_id_hash"
TS = "server_timestamp_epoch_ms"
SKU = "product_sku_hash"
BUCKETS = 1000
MAX_BUCKETS = 100
TARGET_ROWS = 450_000
CHUNK = 150_000
FILES = {
    "browsing": ("browsing_train.csv", [SESSION, TS, SKU, "event_type", "product_action"]),
    "search": ("search_train.csv", [SESSION, TS]),
    "catalog": ("sku_to_content.csv", [SKU, "category_hash", "price_bucket"]),
}


def sample_buckets(sessions):
    return pd.util.hash_pandas_object(sessions.astype(object), index=False, hash_key="coveo-sig2021-v1").mod(BUCKETS)


def load_catalog(frame):
    clean = frame.loc[frame[SKU].ne("")].copy()
    clean["level1"] = clean["category_hash"].str.split("/", n=1).str[0]
    clean["price"] = pd.to_numeric(clean["price_bucket"], errors="coerce").fillna(-1)
    unique = clean[[SKU, "level1", "price"]].drop_duplicates()
    conflicts = unique.duplicated(SKU, keep=False)
    return unique.loc[~conflicts].set_index(SKU), int(unique.loc[conflicts, SKU].nunique())


def read_archive(path, *, bucket_start=0):
    if not 0 <= bucket_start <= BUCKETS - MAX_BUCKETS:
        raise ValueError("Coveo bucket offset out of range")
    retained, inspection, full_sessions = [], {}, set()
    global_min, global_max = np.iinfo(np.int64).max, 0
    with ZipFile(path) as archive:
        names = {name: [m for m in archive.namelist() if m.rsplit("/", 1)[-1] == basename]
                 for name, (basename, _) in FILES.items()}
        for required in ("browsing", "catalog"):
            if len(names[required]) != 1:
                raise ValueError(f"Expected a single Coveo {required} CSV")
        if len(names["search"]) > 1:
            raise ValueError("Expected at most one Coveo search CSV")
        for source, matches in names.items():
            if not matches:
                continue
            member = matches[0]
            with archive.open(member) as stream:
                columns = list(pd.read_csv(stream, nrows=0).columns)
            stats = {"member": member, "columns": columns, "rows": 0,
                     "uncompressed_bytes": archive.getinfo(member).file_size}
            inspection[source] = stats
            used = FILES[source][1]
            if source == "catalog":
                if "category_hash" not in columns:
                    catalog = pd.DataFrame(columns=["level1", "price"], index=pd.Index([], name=SKU))
                    used = [SKU]
                else:
                    used = [col for col in used if col in columns]
                with archive.open(member) as stream:
                    raw = pd.read_csv(stream, usecols=used, dtype=str, keep_default_na=False)
                stats["rows"] = len(raw)
                if "category_hash" in raw:
                    if "price_bucket" not in raw:
                        raw["price_bucket"] = ""
                    catalog, conflicts = load_catalog(raw)
                    stats.update(usable_category_skus=int(catalog["level1"].ne("").sum()), conflicting_skus=conflicts)
                continue

            event_types, action_types = Counter(), Counter()
            with archive.open(member) as stream:
                for chunk in pd.read_csv(stream, usecols=used, dtype={SESSION: str, TS: "int64"},
                                         keep_default_na=False, chunksize=CHUNK):
                    if chunk[SESSION].eq("").any():
                        raise ValueError(f"Missing session ID in {member}")
                    unique = chunk[SESSION].unique()
                    full_sessions.update(unique)
                    global_min = min(global_min, int(chunk[TS].min()))
                    global_max = max(global_max, int(chunk[TS].max()))
                    if source == "browsing":
                        event_types.update(chunk["event_type"].value_counts().to_dict())
                        action_types.update(chunk["product_action"].value_counts().to_dict())
                    chunk["source_row"] = np.arange(stats["rows"], stats["rows"] + len(chunk))
                    stats["rows"] += len(chunk)
                    hashes = sample_buckets(pd.Series(unique))
                    selected = set(unique[hashes.between(bucket_start, bucket_start + MAX_BUCKETS - 1).to_numpy()])
                    chunk = chunk.loc[chunk[SESSION].isin(selected)].copy()
                    chunk["bucket"] = chunk[SESSION].map(dict(zip(unique, hashes)))
                    chunk["source"] = source
                    if source == "search":
                        chunk[SKU], chunk["product_action"] = "", "search"
                    chunk["action_name"] = chunk["product_action"].replace("", "pageview")
                    retained.append(chunk[[SESSION, TS, SKU, "source_row", "bucket", "source", "action_name"]])
            stats.update(event_types=dict(event_types) if source == "browsing" else {"search": stats["rows"]},
                         product_actions=dict(action_types))
            print(f"Inspected {member}: {stats['rows']:,} rows", flush=True)
    total = sum(inspection[key]["rows"] for key in ("browsing", "search") if key in inspection)
    if not total:
        raise ValueError("No Coveo interactions")
    cutoff = min(MAX_BUCKETS, max(1, round(TARGET_ROWS * BUCKETS / total)))
    data = pd.concat(retained, ignore_index=True)
    data = data.loc[data["bucket"].between(bucket_start, bucket_start + cutoff - 1)].sort_values(
        [SESSION, TS, "source", "source_row"], ignore_index=True,
    )
    if data.empty:
        raise ValueError("No Coveo sessions matched the deterministic sample")
    shared = data.groupby(SESSION)["source"].nunique().eq(2)
    sampling = {
        "full_interactions": total, "full_sessions": len(full_sessions), "bucket_cutoff": cutoff,
        "nominal_rate": cutoff / BUCKETS, "sampled_interactions": len(data), "sampled_sessions": len(shared),
        "exact_session_rate": len(shared) / len(full_sessions), "exact_interaction_rate": len(data) / total,
        "sampled_source_counts": data["source"].value_counts().to_dict(),
        "sampled_sessions_with_browsing_and_search": int(shared.sum()),
        "sampled_session_timestamps_with_both_sources": int(
            data.groupby([SESSION, TS])["source"].nunique().eq(2).sum()),
        "dataset_min_ts_ms": global_min, "dataset_max_ts_ms": global_max,
    }
    data["session_id"] = pd.factorize(data[SESSION], sort=False)[0]
    data["event_index"] = data.groupby("session_id", sort=False).cumcount()
    return data.rename(columns={TS: "ts"}), catalog, inspection, sampling


def category_codes(data, catalog):
    level1 = data[SKU].map(catalog["level1"]).fillna("")
    counts = level1.loc[data["split"].eq(0) & level1.ne("")].value_counts()
    top = sorted(counts.index, key=lambda name: (-counts[name], name))[:10]
    mapping = {name: i for i, name in enumerate(top, 1)}
    names = ["Exit", *(f"level1_rank_{i}" for i in range(1, len(top) + 1)), "other", "non_product", "unknown"]
    codes = level1.map(mapping).fillna(len(top) + 1).astype(int)
    codes.loc[level1.eq("") & data[SKU].eq("") & data["action_name"].isin(["pageview", "search"])] = len(top) + 2
    codes.loc[level1.eq("") & codes.ne(len(top) + 2)] = len(top) + 3
    return codes, names, [int(counts[name]) for name in top]


def prefix_features(data, category):
    grouped = data.groupby("session_id", sort=False)
    last = grouped["action"].shift()
    switches = last.notna() & data["action"].ne(last)
    sid = data["session_id"]
    return pd.DataFrame({
        "category": category, "current_action": data["action"], "interaction_count": grouped.cumcount() + 1,
        "repeat_sku_count": data.groupby(["session_id", SKU], sort=False).cumcount().where(data[SKU].ne(""), 0),
        "action_switch_count": switches.groupby(sid, sort=False).cumsum(),
        "seconds_since_previous": (grouped["ts"].diff() / 1000).fillna(-1),
        "cumulative_adds": data["action_name"].eq("add").groupby(sid, sort=False).cumsum(),
        "cumulative_purchases": data["action_name"].eq("purchase").groupby(sid, sort=False).cumsum(),
        "price_bucket": data["price"],
    }, index=data.index)


def audit_prefixes(data, category, features, samples=500):
    groups = data.groupby("session_id", sort=False).indices
    for index, sid, position in data[["session_id", "event_index"]].sample(n=samples, random_state=otto.SEED).itertuples():
        prefix = data.iloc[groups[sid]].loc[lambda rows: rows["event_index"].le(position)]
        if not prefix_features(prefix, category.loc[prefix.index]).loc[index].equals(features.loc[index]):
            raise AssertionError("Coveo prefix audit mismatch")
    return {"sampled_interactions": samples, "exact_matches": samples, "seed": otto.SEED}


def first_cart_outcomes(data):
    carts = data.loc[data["action_name"].eq("add")].drop_duplicates("session_id")
    purchase = data.loc[data["action_name"].eq("purchase")].groupby("session_id")["ts"].min()
    first_purchase = carts["session_id"].map(purchase)
    eligible = first_purchase.isna() | first_purchase.gt(carts["ts"])
    outcome = carts.loc[eligible, ["session_id", "split"]].rename(columns={"session_id": "orig_session_id"})
    outcome["non_purchase"] = first_purchase.loc[eligible].isna().astype(int)
    return outcome


def task_inputs(data, features, current):
    labels = current.groupby(data["session_id"], sort=False).shift(-1, fill_value=otto.EXIT).astype(int)
    return tuple((features.loc[data["split"].eq(i)], labels.loc[data["split"].eq(i)].to_numpy())
                 for i in range(3))


def summarize(splits, clusters, predictions, scores, thresholds, classes, resamples):
    y_test = splits[2][1]
    boot = rees.bootstrap_factorial(
        y_test, clusters, predictions, scores["A"], scores["B"], len(classes), resamples=resamples,
    )
    boot["test_sessions"] = boot.pop("test_users")
    return {
        "thresholds": thresholds,
        "models": {cell: formal.uci.evaluate(y_test, predictions[cell], scores[cell], classes)
                   for cell in ("A", "B", "C", "D", "A_indiv", "D_indiv")},
        "paired_session_bootstrap": boot,
    }


def experiments(data, catalog, resamples=1000):
    action_names = ["Exit", *sorted(data["action_name"].unique())]
    data = data.assign(action=data["action_name"].map({name: i for i, name in enumerate(action_names)}),
                       price=data[SKU].map(catalog["price"]).fillna(-1))
    action_features = prefix_features(data, data["action"]).drop(columns="current_action")
    action_splits = task_inputs(data, action_features, data["action"])
    test_index = action_splits[2][0].index
    clusters = data.loc[test_index, "session_id"].to_numpy()
    carts = first_cart_outcomes(data)
    report = {
        "next_action": {"classes": action_names, "features": list(action_features), "weights": {}},
        "first_cart_cohorts": {
            name: {"eligible_sessions": len(block), "non_purchase_sessions": int(block.sum()),
                   "baseline_rate": float(block.mean()) if len(block) else None}
            for i, name in enumerate(otto.SPLITS)
            for block in [carts.loc[carts["split"].eq(i), "non_purchase"]]
        },
    }
    audits = {"next_action": audit_prefixes(data, data["action"],
                                            prefix_features(data, data["action"]))}
    action_classes = np.arange(len(action_names))
    for mode, weight in formal.WEIGHTS.items():
        print(f"Coveo next action and first-cart: {mode}", flush=True)
        predictions, scores, thresholds = ext.fit_factorial(*action_splits, action_classes, weight)
        result = summarize(action_splits, clusters, predictions, scores, thresholds, action_classes, resamples)
        screening = visits.screen_target(carts, "non_purchase", action_features, test_index, scores, weight, resamples)
        boot = screening.pop("paired_original_sequence_bootstrap")
        boot["test_sessions"] = boot.pop("test_original_sequences")
        screening["paired_session_bootstrap"] = boot
        result["first_cart"] = screening
        report["next_action"]["weights"][mode] = result
    if not catalog["level1"].ne("").any():
        report["next_category"] = {"status": "skipped", "reason": "No usable SKU-to-category mapping"}
    else:
        print("Coveo next category: original and relative", flush=True)
        current, names, counts = category_codes(data, catalog)
        category_features = prefix_features(data, current)
        audits["next_category"] = audit_prefixes(data, current, category_features)
        splits = task_inputs(data, category_features, current)
        classes = np.arange(len(names))
        comparison, (predictions, scores, thresholds) = encoding.encoding_experiment(
            splits, classes, clusters, "session_id_hash",
        )
        report["next_category"] = {
            "classes": names, "features": list(category_features), "top_level1_train_counts": counts,
            "target_counts": {name: dict(zip(names, np.bincount(y, minlength=len(names)).tolist()))
                              for name, (_, y) in zip(otto.SPLITS, splits)},
            "original_factorial": summarize(splits, clusters, predictions, scores, thresholds, classes, resamples),
            "relative_encoding": comparison,
        }
    report["leakage_audit"] = audits
    return report


def main():
    started = perf_counter()
    sample, catalog, inspection, sampling = read_archive(ARCHIVE)
    data, split = otto.chronological_split(
        sample, sampling["dataset_min_ts_ms"], sampling["dataset_max_ts_ms"], edge_ms=30 * 60_000,
    )
    print(f"Sample: {len(sample):,} interactions; retained: {len(data):,}", flush=True)
    result = {
        "source": "Coveo SIGIR 2021 eCom Data Challenge (research release)",
        "source_url": "https://github.com/coveooss/SIGIR-ecom-data-challenge",
        "archive_bytes": ARCHIVE.stat().st_size, "inspection": inspection, "sampling": sampling, "split": split,
        "policies": {
            "sample": "Fixed pandas string hash v1; select bucket < round(450000 * 1000 / full rows), capped at 100.",
            "timeline": "Union browsing and search query rows on session and time; no deduplication or use of "
                        "follow-up search click arrays. Ties: browsing before search, then CSV order within source.",
            "splits": "Dataset-wide timestamp bounds with 30-min edge buffer; 60% and 75% start-rank cutoffs on "
                      "remaining sampled sessions; drop crossing sessions. Ties at cutoffs go to later split.",
            "actions": "Browsing action if present, pageview otherwise; one search action per query row.",
            "categories": "Frozen top ten level-1 categories by training event frequency, lexical ties. "
                          "Known categories outside top ten are other; search/pageview without SKU is non_product; "
                          "missing SKU/category for product actions and unmapped SKUs are unknown. Output only rank aliases.",
            "screening": "First add, no earlier or same-timestamp purchase. Direct model predicts no later purchase. "
                         "Exit rankers reuse next-action models. Stable score ties use session and event order.",
            "bootstrap": "1000 session-clustered paired draws; first-cart ranking reselects the ceiling Top-K.",
        },
        **experiments(data, catalog),
    }
    result["wall_seconds"] = perf_counter() - started
    output = otto.ROOT / "results/formal_coveo.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
