import json
import resource
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_curve

if __package__:
    from . import formal_rees46 as rees, formal_uci as formal, pilot_rees46 as pilot
else:
    import formal_rees46 as rees
    import formal_uci as formal
    import pilot_rees46 as pilot


ROOT = formal.uci.ROOT
ARCHIVE = ROOT / "data/raw/otto/recsys-dataset.zip"
ARCHIVE_BYTES = 2_127_848_819
SAMPLE = ROOT / "data/processed/otto_1pct.parquet"
EXIT = formal.EXIT
SEED = formal.uci.SEED
ACTION_CODES = {"clicks": 1, "carts": 2, "orders": 3}
CLASS_NAMES = ["Exit", *ACTION_CODES]
CLASSES = np.arange(len(CLASS_NAMES))
FEATURES = (
    "category", "interaction_count", "repeat_aid_count", "action_switch_count",
    "seconds_since_previous", "cumulative_carts", "cumulative_orders",
)
SCHEMA = pa.schema([
    ("session_id", pa.int64()), ("event_index", pa.int32()), ("ts", pa.int64()),
    ("aid", pa.int64()), ("action", pa.int8()),
])
SPLITS = ("train", "validation", "test")
EDGE_MS = 60 * 60 * 1000
RECALL_TARGETS = (0.20, 0.30, 0.50, 0.70)
CUTOFFS = (5, 10, 20)
RANK_CONTRASTS = (("IndepExit", "UnifExit"), ("DirectNP", "IndepExit"), ("DirectNP", "UnifExit"))


def is_sampled(session_id):
    return ((session_id * 2654435761) & 0xFFFFFFFF) % 100 == 0


def stream_sample(archive_path, sample_path, batch_size=100_000):
    started = perf_counter()
    temporary = sample_path.with_suffix(".parquet.part")
    columns = [[] for _ in SCHEMA]
    full_sessions = full_interactions = sampled_sessions = sampled_interactions = 0
    min_ts = max_ts = None
    with ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if Path(name).name in ("train.jsonl", "otto-recsys-train.jsonl")]
        if len(members) != 1:
            raise ValueError("OTTO archive must contain exactly one train.jsonl")
        with archive.open(members[0]) as source, pq.ParquetWriter(temporary, SCHEMA) as writer:
            for line in source:
                record = json.loads(line)
                session, events = record["session"], record["events"]
                if not events:
                    raise ValueError(f"OTTO session {session} has no events")
                full_sessions += 1
                full_interactions += len(events)
                first_ts, last_ts = events[0]["ts"], events[-1]["ts"]
                if min_ts is None or first_ts < min_ts:
                    min_ts = first_ts
                if max_ts is None or last_ts > max_ts:
                    max_ts = last_ts
                chosen = is_sampled(session)
                sampled_sessions += chosen
                previous = first_ts
                for index, event in enumerate(events):
                    timestamp = event["ts"]
                    if timestamp < previous:
                        raise ValueError(f"OTTO session {session} is not chronological")
                    previous = timestamp
                    if chosen:
                        for column, value in zip(columns, (session, index, timestamp, event["aid"], ACTION_CODES[event["type"]])):
                            column.append(value)
                if chosen:
                    sampled_interactions += len(events)
                if len(columns[0]) >= batch_size:
                    writer.write_table(pa.Table.from_arrays(columns, schema=SCHEMA))
                    columns = [[] for _ in SCHEMA]
            if columns[0]:
                writer.write_table(pa.Table.from_arrays(columns, schema=SCHEMA))
    if not sampled_sessions:
        temporary.unlink()
        raise ValueError("No OTTO sessions matched hash bucket 0")
    temporary.replace(sample_path)
    return {
        "archive_member": members[0], "full_sessions": full_sessions, "full_interactions": full_interactions,
        "sampled_sessions": sampled_sessions, "sampled_interactions": sampled_interactions,
        "dataset_min_ts_ms": min_ts, "dataset_max_ts_ms": max_ts,
        "stream_and_write_seconds": perf_counter() - started,
    }


def chronological_split(data, global_min, global_max, edge_ms=EDGE_MS):
    spans = data.groupby("session_id", sort=False)["ts"].agg(start="min", end="max", size="size")
    left = spans["start"] <= global_min + edge_ms
    right = spans["end"] >= global_max - edge_ms
    edge = left | right
    starts = np.sort(spans.loc[~edge, "start"].to_numpy())
    if len(starts) < 3:
        raise ValueError("OTTO needs enough non-edge sessions for three chronological splits")
    cuts = starts[np.array([60, 75]) * len(starts) // 100]
    if cuts[0] == cuts[1]:
        raise ValueError("OTTO chronological split timestamps must be distinct")
    first = np.searchsorted(cuts, spans["start"], side="right")
    last = np.searchsorted(cuts, spans["end"], side="right")
    crossing = ~edge & (first != last)
    dropped = edge | crossing
    retained = data.loc[~data["session_id"].isin(spans.index[dropped])].copy()
    retained["split"] = retained["session_id"].map(pd.Series(first, index=spans.index))
    splits = {}
    for i, name in enumerate(SPLITS):
        block = retained.loc[retained["split"].eq(i)]
        if block.empty:
            raise ValueError(f"No OTTO {name} sessions after chronological exclusions")
        splits[name] = {"sessions": block["session_id"].nunique(), "interactions": len(block)}
    return retained, {
        "split_timestamps_ms": {"validation_start": int(cuts[0]), "test_start": int(cuts[1])},
        "dropped": {
            name: {"sessions": int(mask.sum()), "interactions": int(spans.loc[mask, "size"].sum())}
            for name, mask in (("left_edge", left), ("right_edge", right), ("edge_any", edge),
                               ("split_boundary", crossing), ("any_reason", dropped))
        },
        "splits": splits,
    }


def prefix_features(data):
    sessions = data.groupby("session_id", sort=False)
    previous_action = sessions["action"].shift()
    switched = previous_action.notna() & data["action"].ne(previous_action)
    return pd.DataFrame({
        "category": data["action"],
        "interaction_count": sessions.cumcount() + 1,
        "repeat_aid_count": data.groupby(["session_id", "aid"], sort=False).cumcount(),
        "action_switch_count": switched.groupby(data["session_id"], sort=False).cumsum(),
        "seconds_since_previous": (sessions["ts"].diff() / 1000).fillna(-1),
        "cumulative_carts": data["action"].eq(ACTION_CODES["carts"]).groupby(data["session_id"], sort=False).cumsum(),
        "cumulative_orders": data["action"].eq(ACTION_CODES["orders"]).groupby(data["session_id"], sort=False).cumsum(),
    }, index=data.index)


def audit_prefixes(data, full_features, samples=500):
    positions = data.groupby("session_id", sort=False).indices
    for index, session, event_index in data[["session_id", "event_index"]].sample(
        n=samples, random_state=SEED,
    ).itertuples():
        rows = data.iloc[positions[session]]
        prefix = rows.loc[rows["event_index"].le(event_index)]
        if not prefix_features(prefix).loc[index].equals(full_features.loc[index]):
            raise AssertionError(f"OTTO prefix mismatch at session {session}, event {event_index}")
    return {"sampled_interactions": samples, "exact_matches": samples, "seed": SEED}


def next_action(data):
    return data.groupby("session_id", sort=False)["action"].shift(-1, fill_value=EXIT).astype(int)


def first_cart_labels(data):
    carts = data.loc[data["action"].eq(ACTION_CODES["carts"])].drop_duplicates("session_id", keep="first")
    order_times = data.loc[data["action"].eq(ACTION_CODES["orders"])].groupby("session_id", sort=False)["ts"].min()
    first_order = carts["session_id"].map(order_times)
    eligible = first_order.isna() | first_order.gt(carts["ts"])
    return first_order.loc[eligible].isna().astype(int).rename("non_purchase")


def fpr_at_recall(labels, scores):
    actual = labels == EXIT
    if not actual.any() or actual.all():
        raise ValueError("FPR needs both Exit and Continue test rows")
    _, recall, thresholds = roc_curve(actual, scores, drop_intermediate=False)
    points = []
    for target in RECALL_TARGETS:
        threshold = thresholds[np.searchsorted(recall, target)]
        selected = scores >= threshold
        tp, fp = int((selected & actual).sum()), int((selected & ~actual).sum())
        points.append({
            "target_recall": target, "threshold": float(threshold), "fp_count": fp, "tp_count": tp,
            "recall": float(tp / actual.sum()), "precision": tp / (tp + fp), "fpr": float(fp / (~actual).sum()),
        })
    return points


def bootstrap_cart_screening(labels, sessions, scores, resamples=1000):
    unique, groups = np.unique(sessions, return_inverse=True)
    n = len(unique)
    if not n or n != len(labels) or n != len(sessions) or resamples < 1:
        raise ValueError("First-cart bootstrap requires one row per eligible session and at least one resample")
    ordered = {}
    for name, score in scores.items():
        order = np.argsort(-score, kind="stable")
        ordered[name] = labels[order], groups[order]

    def differences(weights):
        rates = {
            name: rees.weighted_top_rates(y, weights[group], CUTOFFS)
            for name, (y, group) in ordered.items()
        }
        return np.column_stack([rates[a] - rates[b] for a, b in RANK_CONTRASTS])

    rng = np.random.default_rng(SEED)
    draws = np.empty((resamples, len(CUTOFFS), len(RANK_CONTRASTS)))
    for i in range(resamples):
        draws[i] = differences(np.bincount(rng.integers(n, size=n), minlength=n))
    points = differences(np.ones(n, dtype=int))
    lower, upper = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        "test_sessions": n, "resamples": resamples, "seed": SEED,
        "non_purchase_rate_differences": {
            str(pct): {
                f"{a} - {b}": {"difference": float(points[i, j]),
                              "ci_95": [float(lower[i, j]), float(upper[i, j])]}
                for j, (a, b) in enumerate(RANK_CONTRASTS)
            } for i, pct in enumerate(CUTOFFS)
        },
    }


def screen_first_cart(data, features, carts, test_index, unified, independent, class_weight):
    periods = data.loc[carts.index, "split"]
    train, _, test = (carts.loc[periods.eq(i)] for i in range(3))
    if train.nunique() != 2 or test.empty:
        raise ValueError("OTTO first-cart needs both training outcomes and eligible test sessions")
    direct = formal.fit_model(features.loc[train.index], train.to_numpy(), class_weight)
    rankers = {
        "UnifExit": pd.Series(unified, index=test_index).loc[test.index].to_numpy(),
        "IndepExit": pd.Series(independent, index=test_index).loc[test.index].to_numpy(),
        "DirectNP": direct.predict_proba(features.loc[test.index])[:, 1],
    }
    truth = test.to_numpy()
    return {
        "test_non_purchase_rate": float(truth.mean()),
        "ranking": {name: pilot.rank_first_carts(truth, score, CUTOFFS) for name, score in rankers.items()},
        "paired_session_bootstrap": bootstrap_cart_screening(
            truth, data.loc[test.index, "session_id"].to_numpy(), rankers,
        ),
    }


def evaluate(data, features, labels, carts, class_weight):
    train, val, test = (data["split"].eq(i) for i in range(3))
    x_train, x_val, x_test = (features.loc[split] for split in (train, val, test))
    y_train, y_val, y_test = (labels.loc[split].to_numpy() for split in (train, val, test))
    if not np.array_equal(np.unique(y_train), CLASSES):
        raise ValueError("All OTTO action classes must be present in training")
    continues = y_train != EXIT
    unified = formal.fit_model(x_train, y_train, class_weight)
    independent_exit = formal.fit_model(x_train, (~continues).astype(int), class_weight)
    independent_category = formal.fit_model(x_train.loc[continues], y_train[continues], class_weight)

    def predict(x):
        return unified.predict_proba(x), independent_exit.predict_proba(x)[:, 1], independent_category.predict(x)

    predictions, scores, thresholds = formal.make_predictions(y_val, predict(x_val), predict(x_test), CLASSES)
    markov = formal.uci.markov_probabilities(x_train["category"], y_train, x_test["category"], CLASSES)
    predictions = {"markov": markov.argmax(axis=1), **predictions}
    scores["markov"] = markov[:, EXIT]
    models = {
        name: {**formal.uci.evaluate(y_test, pred, scores[name], CLASSES),
               **formal.binary_calibration(y_test, scores[name])}
        for name, pred in predictions.items()
    }
    bootstrap = rees.bootstrap_factorial(
        y_test, data.loc[test, "session_id"].to_numpy(), predictions, scores["A"], scores["B"], len(CLASSES),
    )
    bootstrap["test_sessions"] = bootstrap.pop("test_users")
    return {
        "class_weight": class_weight, "thresholds": thresholds, "models": models, "paired_session_bootstrap": bootstrap,
        "fpr_at_recall": {name: fpr_at_recall(y_test, scores[cell]) for name, cell in (("unified", "A"), ("independent", "B"))},
        "first_cart": screen_first_cart(data, features, carts, x_test.index, scores["A"], scores["B"], class_weight),
    }


def main():
    started = perf_counter()
    size = ARCHIVE.stat().st_size
    if size != ARCHIVE_BYTES:
        raise ValueError(f"Expected OTTO archive size {ARCHIVE_BYTES:,}, found {size:,}")
    print(f"Streaming OTTO archive ({size:,} bytes)", flush=True)
    sampling = stream_sample(ARCHIVE, SAMPLE)
    print(f"Sampled {sampling['sampled_sessions']:,} sessions: {sampling['sampled_interactions']:,} interactions", flush=True)
    sample = pd.read_parquet(SAMPLE).sort_values(["session_id", "event_index"], ignore_index=True)
    if sample.duplicated(["session_id", "event_index"]).any():
        raise ValueError("Duplicate OTTO session/event keys")
    data, split_info = chronological_split(sample, sampling["dataset_min_ts_ms"], sampling["dataset_max_ts_ms"])
    del sample
    print(f"Splits: {split_info['splits']}", flush=True)
    features, labels, carts = prefix_features(data), next_action(data), first_cart_labels(data)
    first_cart_counts = {}
    for i, name in enumerate(SPLITS):
        block = carts.loc[data.loc[carts.index, "split"].eq(i)]
        first_cart_counts[name] = {
            "eligible_sessions": len(block), "non_purchase_rate": float(block.mean()) if len(block) else None,
        }
        y = labels.loc[data["split"].eq(i)]
        split_info["splits"][name]["target_counts"] = {label: int(y.eq(code).sum()) for code, label in enumerate(CLASS_NAMES)}
    result = {
        "archive_bytes": size, "sampling": sampling, "split": split_info, "classes": CLASS_NAMES,
        "features": list(FEATURES), "leakage_audit": audit_prefixes(data, features),
        "first_cart_cohorts": first_cart_counts, "weights": {},
        "policies": {
            "source": "Only the OTTO public training JSONL is used; the archive's official test file is not used.",
            "sampling": "Keep all events from session hash bucket 0, approximately 1% of sessions.",
            "splits": "Remove sessions within 60 minutes of either global train.jsonl edge. "
                      "Use the 60th and 75th percentiles of the remaining sampled session-start ranks as timestamps; "
                      "equal starts stay together in the later split. Drop sessions that cross either timestamp.",
            "event_order": "Use OTTO file order within sessions, including equal timestamps. Category feature is the current action code.",
            "fpr": "Test-descriptive highest score threshold attaining each target recall, including whole score ties.",
            "first_cart": "Use the first carts event only; exclude any order at or before its timestamp. "
                          "Top-K rounds up; ties keep session-ID order. Cluster multiplicities reselect Top-K in each draw.",
        },
    }
    for mode, weight in formal.WEIGHTS.items():
        print(f"Fitting and evaluating {mode} factorial and first-cart rankings", flush=True)
        result["weights"][mode] = evaluate(data, features, labels, carts, weight)
    output = ROOT / "results/formal_otto.json"
    result["runtime"] = {"wall_seconds": perf_counter() - started, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
