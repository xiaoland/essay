import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from lightgbm import LGBMClassifier
from requests.adapters import HTTPAdapter
from sklearn.metrics import f1_score
from urllib3.util.retry import Retry

if __package__:
    from . import formal_cross_platform as cross, formal_mechanism_encoding as encoding
    from . import formal_otto_sessions as visits, sample_rees46 as sampler
else:
    import formal_cross_platform as cross
    import formal_mechanism_encoding as encoding
    import formal_otto_sessions as visits
    import sample_rees46 as sampler


ROOT = cross.ROOT
REPO = "mercari-us/merrec"
REVISION = "dd2b3c6f6f19d4814bb839ee6e8ab41926a14343"
MONTH = "20230501"
SHARDS = 12
BUCKET_CUTOFF = 7
GAP_MS = 60 * 60_000
RAW = ROOT / "data/raw/merrec"
SAMPLE = ROOT / "data/processed/merrec_sample.parquet"
OUTPUT = ROOT / "results/formal_merrec.json"
BASE = "https://huggingface.co"
MANIFEST = RAW / "may_footer_ranges.json"
COLUMNS = ["user_id", "stime", "session_id", "sequence_id", "sequence_length", "event_id", "item_id", "c0_id", "price"]
CART, START, COMPLETE = "item_add_to_cart_tap", "buy_start", "buy_comp"
otto, formal, rees = visits.otto, visits.formal, visits.rees


def request_session():
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
    )))
    return session


def footer_record(spec, root):
    path = spec["path"]
    local = root / path
    n = spec["size"]
    if local.is_file() and local.stat().st_size == n:
        meta = pq.read_metadata(local)
    else:
        start = max(0, n - 65536)
        url = f"{BASE}/datasets/{REPO}/resolve/{REVISION}/{path}?download=true"
        with request_session() as session, session.get(
            url, headers={"Range": f"bytes={start}-{n - 1}"}, stream=True, timeout=35,
        ) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{n - 1}/{n}":
                raise ValueError(f"Missing exact Parquet footer range: {path}")
            raw = response.content
        if len(raw) != n - start or raw[-4:] != b"PAR1" or int.from_bytes(raw[-8:-4], "little") > len(raw) - 8:
            raise ValueError(f"Incomplete Parquet footer: {path}")
        meta = pq.read_metadata(io.BytesIO(raw))
    indices = {meta.schema.column(i).name: i for i in range(meta.num_columns)}

    def limits(name):
        stats = [meta.row_group(i).column(indices[name]).statistics for i in range(meta.num_row_groups)]
        if not stats or not all(s is not None and s.has_min_max and s.null_count == 0 for s in stats):
            raise ValueError(f"Cannot prove coverage without non-null {name} statistics: {path}")
        return min(s.min for s in stats), max(s.max for s in stats)

    lower, upper = limits("user_id")
    start, end = limits("stime")
    return {"path": path, "bytes": n, "rows": meta.num_rows, "user_min": lower, "user_max": upper,
            "start": str(start), "end": str(end), "sha256": spec["lfs"]["oid"]}


def fetch_shard(spec, root):
    path = root / spec["path"]
    if not path.is_file() or path.stat().st_size != spec["size"]:
        temp = path.with_suffix(".part")
        with request_session() as session, session.get(
            f"{BASE}/datasets/{REPO}/resolve/{REVISION}/{spec['path']}", stream=True, timeout=45,
        ) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for chunk in response.iter_content(1 << 20):
                    stream.write(chunk)
        if temp.stat().st_size != spec["size"]:
            raise ValueError(f"Incomplete MerRec shard: {spec['path']}")
        temp.replace(path)
    return path


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def remote_inputs(root=RAW):
    url = f"{BASE}/api/datasets/{REPO}/tree/{REVISION}/{MONTH}"
    with request_session() as session, session.get(url, timeout=30) as response:
        response.raise_for_status()
        if response.links.get("next"):
            raise ValueError("May manifest must include every shard")
        specs = sorted(response.json(), key=lambda item: item["path"])
    (root / MONTH).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda spec: fetch_shard(spec, root), specs[:SHARDS]))
    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(lambda spec: footer_record(spec, root), specs))
    return {"revision": REVISION, "files": records}


def coverage(manifest, expected=312, take=SHARDS):
    files = manifest["files"]
    paths = [f"{MONTH}/{i:012d}.parquet" for i in range(expected)]
    if manifest["revision"] != REVISION or [f["path"] for f in files] != paths or not 0 < take < expected:
        raise ValueError("Coverage requires the complete pinned month manifest and a contiguous file subset")
    block, omitted = files[:take], files[take:]
    left = min(f["user_min"] for f in block)
    right = max(f["user_max"] for f in block)
    next_user = min(f["user_min"] for f in omitted)
    if right > next_user:
        raise ValueError("Omitted shard user ranges overlap the selected block beyond its terminal user")
    if next_user <= left:
        raise ValueError("Coverage leaves no complete users")
    lower = pd.Timestamp(min(f["start"] for f in block))
    upper = pd.Timestamp(max(f["end"] for f in block))
    return block, next_user, lower.value // 1_000_000, upper.value // 1_000_000


def read_sample(manifest, root=RAW, cutoff=BUCKET_CUTOFF):
    block, next_user, _, _ = coverage(manifest)
    parts, shards, block_events = [], [], {}
    excluded_rows = 0
    excluded_users = set()
    for i, spec in enumerate(block):
        path = root / spec["path"]
        if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
            raise ValueError(f"Invalid MerRec shard size or SHA-256: {spec['path']}")
        parquet = pq.ParquetFile(path)
        frame = parquet.read(columns=COLUMNS).to_pandas()
        if len(frame) != spec["rows"] or frame[["user_id", "stime", "event_id", "session_id"]].isna().any().any():
            raise ValueError(f"Invalid row count or required fields: {spec['path']}")
        frame["source_shard"], frame["source_row"] = i, np.arange(len(frame))
        excluded = frame["user_id"].ge(next_user)
        excluded_rows += int(excluded.sum())
        excluded_users.update(frame.loc[excluded, "user_id"].unique())
        selected = frame.loc[~excluded & (sampler.bucket_users(frame["user_id"].to_numpy()) < cutoff)].copy()
        parts.append(selected)
        counts = frame["event_id"].value_counts().to_dict()
        for name, count in counts.items():
            block_events[name] = block_events.get(name, 0) + count
        shards.append({k: spec[k] for k in ("path", "bytes", "rows", "start", "end", "user_min", "user_max", "sha256")} | {
            "sampled_interactions": len(selected),
        })
    data = pd.concat(parts, ignore_index=True)
    if data.empty:
        raise ValueError("No MerRec interactions match the complete-user hash sample")
    schema = pq.read_schema(root / block[0]["path"])
    summary = {
        "source": f"{BASE}/datasets/{REPO}", "revision": REVISION, "license": "CC BY-NC 4.0",
        "partition": MONTH, "sha256_verified": True, "shards": shards,
        "schema": {field.name: str(field.type) for field in schema}, "inspected_partition_footers": len(manifest["files"]),
        "block_interactions": sum(s["rows"] for s in shards), "block_bytes": sum(s["bytes"] for s in shards),
        "first_omitted_user": next_user,
        "adjacent_shards_sharing_user_endpoint": sum(a["user_max"] == b["user_min"] for a, b in zip(shards, shards[1:])),
        "block_action_counts": block_events, "sampled_action_counts": data["event_id"].value_counts().to_dict(),
        "nominal_user_fraction": cutoff / 100, "sampled_users": data["user_id"].nunique(),
        "sampled_interactions": len(data), "boundary_users_removed": len(excluded_users),
        "realized_interaction_fraction": len(data) / sum(s["rows"] for s in shards),
        "boundary_user_interactions_removed": excluded_rows,
        "sampled_users_across_shards": int(data.groupby("user_id")["source_shard"].nunique().gt(1).sum()),
        "sampled_source_sessions_across_shards": int(data.groupby(["user_id", "session_id"])["source_shard"]
                                                     .nunique().gt(1).sum()),
    }
    return data, summary


def reconstruct(sample):
    data = sample.rename(columns={"session_id": "source_session_id"}).sort_values(
        ["user_id", "stime", "source_shard", "source_row"], ignore_index=True,
    )
    if data["stime"].ne(data["stime"].dt.floor("ms")).any():
        raise ValueError("Sub-millisecond timestamps require finer sessionization")
    data["ts"] = data["stime"].dt.as_unit("ms").astype("int64")
    same = data["user_id"].eq(data["user_id"].shift())
    data["session_id"] = (~same | data["ts"].diff().gt(GAP_MS)).cumsum()
    data["event_index"] = data.groupby("session_id", sort=False).cumcount()
    return data


def prefix_features(data, category, include_action=True):
    session = data["session_id"]
    groups = data.groupby("session_id", sort=False)
    previous = groups["event_id"].shift()
    switches = previous.notna() & data["event_id"].ne(previous)
    return pd.DataFrame({
        "category": category, **({"current_action": data["action"]} if include_action else {}),
        "interaction_count": groups.cumcount() + 1,
        "repeat_item_count": data.groupby(["session_id", "item_id"], sort=False).cumcount().fillna(0),
        "action_switch_count": switches.groupby(session, sort=False).cumsum(),
        "secs_since_prev": (groups["ts"].diff() / 1000).fillna(-1),
        "cum_cart": data["event_id"].eq(CART).groupby(session, sort=False).cumsum(),
        "cum_buy_start": data["event_id"].eq(START).groupby(session, sort=False).cumsum(),
        "cum_buy_comp": data["event_id"].eq(COMPLETE).groupby(session, sort=False).cumsum(),
        "price": data["price"],
    }, index=data.index)


def audit(data, category, features, samples=500, include_action=True):
    groups = data.groupby("session_id", sort=False).indices
    for index, session, position in data[["session_id", "event_index"]].sample(n=samples,
                                                                             random_state=cross.SEED).itertuples():
        prefix = data.iloc[groups[session]].iloc[:position + 1]
        if not prefix_features(prefix, category.loc[prefix.index], include_action).loc[index].equals(features.loc[index]):
            raise AssertionError("MerRec prefix audit mismatch")
    return {"sampled_interactions": samples, "exact_matches": samples, "seed": cross.SEED}


def category_codes(data):
    ids = data["c0_id"]
    known = ids.notna() & ids.gt(0)
    counts = ids.loc[data["split"].eq(0) & known].value_counts()
    top = sorted(counts.index, key=lambda key: (-counts[key], key))[:10]
    vocab = {int(key): i for i, key in enumerate(top, 1)}
    category = ids.map(vocab).fillna(len(top) + 1).where(known, len(top) + 2).astype(int)
    names = ["Exit", *[f"c0_{int(key)}" for key in top], "other", "unknown"]
    return category, names, {int(key): int(counts[key]) for key in top}


def first_cart_labels(data):
    carts = data.loc[data["event_id"].eq(CART)].drop_duplicates("session_id", keep="first")
    first_purchase = data.loc[data["event_id"].eq(COMPLETE)].groupby("session_id", sort=False)["ts"].min()
    purchase = carts["session_id"].map(first_purchase)
    eligible = purchase.isna() | purchase.gt(carts["ts"])
    return purchase.loc[eligible].isna().astype(int).rename("non_purchase")


def task_splits(data, features, category):
    labels = category.groupby(data["session_id"], sort=False).shift(-1, fill_value=0).astype(int)
    return tuple((features.loc[mask], labels.loc[mask].to_numpy())
                 for mask in (data["split"].eq(i) for i in range(3)))


MODEL = {**formal.uci.MODEL_PARAMS, "deterministic": True, "force_col_wise": True}


def fit_model(x, y, weight=None):
    if len(np.unique(y)) < 2:
        raise ValueError("MerRec model fitting requires at least two training classes")
    return LGBMClassifier(**{**MODEL, "class_weight": weight}).fit(x, y, categorical_feature=["category"])


def screen(data, features, carts, test_index, scores, weight, resamples):
    train = carts.loc[data.loc[carts.index, "split"].eq(0)]
    test = carts.loc[data.loc[carts.index, "split"].eq(2)]
    if test.empty:
        raise ValueError("MerRec first-cart screening needs eligible test sessions")
    direct = fit_model(features.loc[train.index], train.to_numpy(), weight)
    rankers = {
        "UnifExit": pd.Series(scores["A"], index=test_index).loc[test.index].to_numpy(),
        "IndepExit": pd.Series(scores["B"], index=test_index).loc[test.index].to_numpy(),
        "DirectNP": direct.predict_proba(features.loc[test.index])[:, 1],
    }
    return {**visits.screening_metrics(test.to_numpy(), rankers), "paired_user_bootstrap": rees.bootstrap_first_cart(
        test.to_numpy(), data.loc[test.index, "user_id"].to_numpy(), rankers,
        resamples=resamples, cutoffs=otto.CUTOFFS, contrasts=otto.RANK_CONTRASTS,
    )}


def action_experiment(data, features, splits, classes, resamples):
    (train, y_train), (val, y_val), (test, y_test) = splits
    if not np.array_equal(np.unique(y_train), classes):
        raise ValueError("All observed MerRec actions must occur as training targets")
    carts = first_cart_labels(data)
    report = {"first_cart_cohorts": {}, "weights": {}}
    for i, name in enumerate(otto.SPLITS):
        cohort = carts.loc[data.loc[carts.index, "split"].eq(i)]
        report["first_cart_cohorts"][name] = {"eligible_sessions": len(cohort), "non_purchase_sessions": int(cohort.sum()),
                                            "baseline_rate": float(cohort.mean()) if len(cohort) else None}
    cont = y_train != 0
    clusters = data.loc[test.index, "user_id"].to_numpy()
    for mode, weight in formal.WEIGHTS.items():
        print(f"MerRec next action and first cart: {mode}", flush=True)
        unified = fit_model(train, y_train, weight)
        binary = fit_model(train, (~cont).astype(int), weight)
        conditional = fit_model(train.loc[cont], y_train[cont], weight)

        def predict(x):
            return rees.aligned_probabilities(unified, x, len(classes)), binary.predict_proba(x)[:, 1], conditional.predict(x)

        predictions, scores, thresholds = formal.make_predictions(y_val, predict(val), predict(test), classes)
        report["weights"][mode] = {
            "thresholds": thresholds,
            "models": {name: formal.uci.evaluate(y_test, pred, scores[name], classes)
                       for name, pred in predictions.items()},
            "paired_user_bootstrap": rees.bootstrap_factorial(
                y_test, clusters, predictions, scores["A"], scores["B"], len(classes), resamples,
            ),
            "first_cart": screen(data, features, carts, test.index, scores, weight, resamples),
        }
    return report


def resolve_switch(current, states, conditional):
    current, states = np.asarray(current, dtype=int), np.asarray(states, dtype=int)
    rows = np.arange(len(current))
    masked = np.array(conditional, copy=True, dtype=float)
    if masked.ndim != 2 or masked.shape[1] < 3 or masked.shape[0] != len(rows) or current.shape != states.shape or (
        (current < 1) | (current >= masked.shape[1]) | (states < 0) | (states > 2)
    ).any():
        raise ValueError("Invalid stay/switch scores or original category")
    masked[:, 0] = -np.inf
    masked[rows, current] = -np.inf
    return np.where(states == 0, 0, np.where(states == 1, current, masked.argmax(axis=1)))


def macro_summary(labels, predictions, classes):
    return {name: float(f1_score(labels, predictions[name], labels=classes, average="macro", zero_division=0))
            for name in ("A", "B", "C", "D")}


def category_experiment(splits, clusters, classes, resamples):
    (train, y_train), (val, y_val), (test, y_test) = splits
    cont = y_train != 0
    k = len(classes) - 1
    independent = fit_model(train, (~cont).astype(int))
    original_conditional = fit_model(train.loc[cont], y_train[cont])
    all_scores, results = {}, {}
    for name, size in (("original", k + 1), ("relative", k + 1), ("stay_switch_3class", 3)):
        print(f"MerRec next category: {name}", flush=True)

        def encode(x, y):
            if name == "original":
                return y
            relative = encoding.remap(x["category"], y, k)
            if name == "relative":
                if not np.array_equal(encoding.remap(x["category"], relative, k, inverse=True), y):
                    raise AssertionError("MerRec relative category round trip failed")
                return relative
            return np.minimum(relative, 2)

        train_labels, val_labels, test_labels = (encode(x, y) for x, y in splits)
        model = fit_model(train, train_labels)
        conditional = original_conditional if name == "original" else fit_model(train.loc[cont], train_labels[cont])

        def predict(x):
            joint = rees.aligned_probabilities(model, x, size)
            return joint, independent.predict_proba(x)[:, 1], conditional.predict(x)

        raw_val, raw_test = predict(val), predict(test)
        if name == "stay_switch_3class":
            native, _, _ = formal.make_predictions(val_labels, raw_val, raw_test, np.arange(3))

        def decode(x, preds):
            joint, exit_prob, category = preds
            current = x["category"].to_numpy()
            if name == "relative":
                joint = encoding.original_probabilities(current, joint, k)
                category = encoding.remap(current, category, k, inverse=True)
            elif name == "stay_switch_3class":
                fallback = rees.aligned_probabilities(original_conditional, x, k + 1)
                rows = np.arange(len(x))
                decoded = resolve_switch(current, joint[:, 1:].argmax(axis=1) + 1, fallback)
                category = resolve_switch(current, category, fallback)
                expanded = np.zeros((len(x), k + 1))
                expanded[:, 0] = joint[:, 0]
                expanded[rows, decoded] = 1 - joint[:, 0]
                joint = expanded
            return joint, exit_prob, category

        predictions, scores, thresholds = formal.make_predictions(
            y_val, decode(val, raw_val), decode(test, raw_test), classes,
        )
        all_scores[name] = scores["A"]
        all_scores["independent"] = scores["B"]
        results[name] = {"encoded_class_counts": {
            split: np.bincount(y, minlength=size).tolist()
            for split, y in zip(otto.SPLITS, (train_labels, val_labels, test_labels))
        }, "decoded_macro_f1": macro_summary(y_test, predictions, classes), "decoded_thresholds": thresholds}
        if name == "relative":
            results[name]["round_trip_exact_rows"] = dict(zip(otto.SPLITS, map(len, (train_labels, val_labels, test_labels))))
        if name == "stay_switch_3class":
            results[name]["native_3class_macro_f1"] = macro_summary(test_labels, native, np.arange(3))
    contrasts = {f"gain/{name}": cross.difference("independent", name) for name in results}
    for name in ("relative", "stay_switch_3class"):
        contrasts[f"gain_change/{name}_minus_original"] = cross.difference("original", name)
    metrics, _ = cross.ap_bootstrap(y_test == 0, clusters, all_scores, contrasts, resamples)
    continues = y_test != 0
    return {**metrics, "continues": int(continues.sum()),
            "stay_same_share_among_continues": float(np.mean(test["category"].to_numpy()[continues] == y_test[continues])),
            "encodings": results}


def run(data, start, end, resamples=1000):
    before = reconstruct(data)
    retained, split = otto.chronological_split(before, start, end, edge_ms=GAP_MS)
    actions = ["Exit", *sorted(data["event_id"].unique())]
    retained["action"] = retained["event_id"].map({name: i for i, name in enumerate(actions)}).astype(int)
    category, names, counts = category_codes(retained)
    action_features = prefix_features(retained, retained["action"], include_action=False)
    category_features = prefix_features(retained, category)
    audits = {
        "next_action": audit(retained, retained["action"], action_features, include_action=False),
        "next_category": audit(retained, category, category_features),
    }
    action_inputs = task_splits(retained, action_features, retained["action"])
    category_inputs = task_splits(retained, category_features, category)
    return {
        "before_exclusions": {"sessions": before["session_id"].nunique(), "interactions": len(before),
                              "cross_shard_sessions": int(before.groupby("session_id")["source_shard"].nunique().gt(1).sum()),
                              "tied_user_timestamp_rows_beyond_first": int(before.duplicated(["user_id", "ts"]).sum())},
        "global_edges_ms": {"start": start, "end": end}, "split": split,
        "retained": {"sessions": retained["session_id"].nunique(), "interactions": len(retained),
                     "users": retained["user_id"].nunique(), "interaction_retention_rate": len(retained) / len(before),
                     "cross_shard_sessions": int(retained.groupby("session_id")["source_shard"].nunique().gt(1).sum())},
        "audit": audits,
        "next_action": {"classes": actions, "features": list(action_features), **action_experiment(
            retained, action_features, action_inputs, np.arange(len(actions)), resamples,
        )},
        "next_category": {"classes": names, "features": list(category_features), "top_train_counts": counts,
                          **category_experiment(category_inputs,
                                                retained.loc[category_inputs[2][0].index, "user_id"].to_numpy(),
                                                np.arange(len(names)), resamples)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Retrieve pinned file list, shard data and range metadata")
    args = parser.parse_args()
    started = perf_counter()
    if args.download:
        manifest = remote_inputs()
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    _, _, start, end = coverage(manifest)
    data, sample = read_sample(manifest)
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(SAMPLE, index=False)
    print(f"MerRec sample: {len(data):,} interactions, {sample['sampled_users']:,} users", flush=True)
    result = {
        "sampling": sample, "lightgbm": MODEL,
        "policies": {
            "coverage": "May has user-range rather than date shards. Download the first 12 and verify omitted user ranges "
                        "against all May footers. Exclude the terminal user if also present outside the block. "
                        "All released May rows for sampled users are included, not all real Mercari actions.",
            "sample": "All rows for users whose multiplicative 32-bit hash mod 100 is below 7 after range exclusion.",
            "session": "Sort by user and timestamp, then physical shard and row for ties. Reconstruct at >60 minutes, "
                       "ignoring source session/sequence boundaries; drop observation-edge and split-crossing visits.",
            "split": "Chronological 60%/75% session start ranks after edge exclusion; no crossing sessions retained.",
            "actions": "Source event_id as-is; buy_start is initiation and buy_comp is completion.",
            "category": "Training-only top ten c0_id, ties by ID; missing/nonpositive unknown, remaining known other. "
                        "Relative is invertible. For lossy decoded F1, first choose stay/switch, then resolve switch to "
                        "the most probable non-current category from a fixed original-label continuation model; "
                        "report native three-class F1 separately.",
            "screening": "First cart only; exclude prior/simultaneous buy_comp. No later buy_comp in visit is non-purchase. "
                         "Ceiling Top-K, stable ties, paired user bootstrap reranks; 1000 draws at seed 42.",
        },
        **run(data, start, end), "wall_seconds": perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
