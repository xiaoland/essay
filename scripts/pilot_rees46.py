import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

if __package__:
    from . import pilot_uci as uci
else:
    import pilot_uci as uci


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/rees46_1pct.parquet"
BOUNDARIES = pd.to_datetime(["2019-10-01", "2019-10-22", "2019-11-01", "2019-12-01"], utc=True)
SPLITS = ("train", "validation", "test")
SPECIAL_CATEGORIES = ("unknown", "multi_category", "other")
FLAGS = ["has_view", "has_cart", "has_purchase"]
FEATURES = [
    "category", "price", "interaction_count", "repeat_views", "category_switches",
    *FLAGS, "seconds_since_previous", "cumulative_cart_count",
]
EXIT = uci.EXIT


def merge_interactions(events):
    multi_user = events.groupby("user_session")["user_id"].nunique()
    data = events.drop_duplicates().copy()
    duplicates = len(events) - len(data)
    if data[["user_id", "event_time"]].isna().any().any():
        raise ValueError("Cannot reconstruct events with missing user_id or event_time")
    data["event_time"] = pd.to_datetime(data["event_time"], format="%Y-%m-%d %H:%M:%S UTC", utc=True)
    if not data["event_time"].between(BOUNDARIES[0], BOUNDARIES[-1], inclusive="left").all():
        raise ValueError("Found events outside the October-November observation window")
    data = data.sort_values(["user_id", "event_time"])
    data["level1"] = data["category_code"].str.split(".", n=1).str[0]
    for event_type, flag in zip(("view", "cart", "purchase"), FLAGS):
        data[flag] = data["event_type"].eq(event_type)
    grouped = data.groupby(["user_id", "event_time"], sort=False)
    interactions = grouped.agg(
        price=("price", "mean"), level1=("level1", "first"),
        category_count=("level1", "nunique"), **{flag: (flag, "any") for flag in FLAGS},
    )
    interactions["level1"] = interactions["level1"].fillna("unknown").mask(
        interactions.pop("category_count") > 1, "multi_category"
    )
    data["interaction_id"] = grouped.ngroup()
    products = data.dropna(subset=["product_id"]).drop_duplicates(["interaction_id", "product_id"])
    product_ids = products.groupby("interaction_id", sort=False)["product_id"].agg(tuple)
    interactions = interactions.reset_index()
    interactions["product_ids"] = product_ids.reindex(interactions.index).map(
        lambda ids: ids if isinstance(ids, tuple) else ()
    )
    return interactions, {
        "raw_rows": len(events),
        "original_session_ids": len(multi_user),
        "original_session_ids_with_multiple_users": int((multi_user > 1).sum()),
        "exact_duplicate_rows_removed": duplicates,
        "interactions_after_merging": len(interactions),
        "rows_collapsed_by_same_user_timestamp": len(data) - len(interactions),
    }


def reconstruct_sessions(interactions, gap_minutes):
    data = interactions.copy()
    gap = pd.Timedelta(minutes=gap_minutes)
    prev = data.groupby("user_id", sort=False)["event_time"].shift()
    starts_session = prev.isna() | ((data["event_time"] - prev) > gap)
    data["session_id"] = starts_session.cumsum()
    spans = data.groupby("session_id", sort=False)["event_time"].agg(["min", "max", "size"])
    internal_boundaries = BOUNDARIES[1:-1].to_numpy(dtype="datetime64[ns]")
    first_split = np.searchsorted(internal_boundaries, spans["min"].to_numpy(dtype="datetime64[ns]"), side="right")
    last_split = np.searchsorted(internal_boundaries, spans["max"].to_numpy(dtype="datetime64[ns]"), side="right")
    crossing = first_split != last_split
    left_edge = spans["min"] <= BOUNDARIES[0] + gap
    right_edge = spans["max"] >= BOUNDARIES[-1] - pd.Timedelta(seconds=1) - gap
    dropped = crossing | left_edge | right_edge
    exclusions = {}
    for name, mask in (("split_boundary", crossing), ("left_edge", left_edge),
                       ("right_edge", right_edge), ("any_reason", dropped)):
        exclusions[name] = {"sessions": int(mask.sum()), "interactions": int(spans.loc[mask, "size"].sum())}
    data = data.loc[~data["session_id"].isin(spans.index[dropped])].reset_index(drop=True)
    data["split"] = data["session_id"].map(pd.Series(first_split, index=spans.index))
    return data, {"sessions_before_exclusion": len(spans), "dropped": exclusions}


def category_vocab(categories, top_n=10):
    counts = categories.loc[~categories.isin(SPECIAL_CATEGORIES)].value_counts()
    top = sorted(counts.index, key=lambda name: (-counts[name], name))[:top_n]
    return {name: i for i, name in enumerate([*top, *SPECIAL_CATEGORIES], start=1)}


def map_categories(categories, vocab):
    return categories.map(vocab).fillna(vocab["other"]).astype(np.int32)


def prefix_features(data):
    sessions = data.groupby("session_id", sort=False)
    # Keep the feature computation on ordered, sessionized interactions.
    features = data[["category", "price", *FLAGS]].copy()
    features["interaction_count"] = sessions.cumcount() + 1
    previous = sessions["category"].shift()
    switches = previous.notna() & data["category"].ne(previous)
    features["category_switches"] = switches.groupby(data["session_id"], sort=False).cumsum()
    products = data["product_ids"].explode().dropna().rename("product_id").to_frame()
    products["session_id"] = data.loc[products.index, "session_id"].to_numpy()
    repeat_counts = products.groupby(["session_id", "product_id"], sort=False).cumcount()
    features["repeat_views"] = repeat_counts.groupby(level=0).sum().reindex(data.index, fill_value=0)
    features["seconds_since_previous"] = (
        sessions["event_time"].diff().dt.total_seconds().fillna(-1).astype(np.int64)
    )
    features["cumulative_cart_count"] = sessions["has_cart"].cumsum()
    return features[FEATURES]


def audit_prefixes(data, full_features, samples=500):
    session_rows = data.groupby("session_id", sort=False).indices
    for index, session_id, timestamp in data[["session_id", "event_time"]].sample(
        n=samples, random_state=uci.SEED
    ).itertuples():
        session = data.iloc[session_rows[session_id]]
        prefix = session.loc[session["event_time"] <= timestamp]
        if not prefix_features(prefix).loc[index].equals(full_features.loc[index]):
            raise AssertionError(f"Prefix mismatch at session {session_id}, timestamp {timestamp}")
    return {"sampled_interactions": samples, "exact_matches": samples, "seed": uci.SEED}


def target_labels(data):
    return data.groupby("session_id", sort=False)["category"].shift(-1).fillna(EXIT).astype(np.int32)


def first_cart_labels(data):
    sessions = data.groupby("session_id", sort=False)
    first_cart = data["has_cart"] & sessions["has_cart"].cumsum().eq(1)
    purchases_so_far = sessions["has_purchase"].cumsum()
    eligible = first_cart & purchases_so_far.eq(0)
    subsequent_purchases = sessions["has_purchase"].transform("sum") - purchases_so_far
    return subsequent_purchases.loc[eligible].eq(0).astype(int).rename("non_purchase")


def prepare(interactions, gap_minutes):
    data, exclusions = reconstruct_sessions(interactions, gap_minutes)
    vocab = category_vocab(data.loc[data["split"].eq(0), "level1"])
    data["category"] = map_categories(data["level1"], vocab)
    features = prefix_features(data)
    prefix_audit = audit_prefixes(data, features)
    labels = target_labels(data)
    carts = first_cart_labels(data)
    split_stats = {}
    for i, name in enumerate(SPLITS):
        split = data["split"].eq(i)
        cart_labels = carts.loc[split.loc[carts.index]]
        split_stats[name] = {
            "interactions": int(split.sum()),
            "sessions": data.loc[split, "session_id"].nunique(),
            "users": data.loc[split, "user_id"].nunique(),
            "exit_rate": float(labels.loc[split].eq(EXIT).mean()),
            "eligible_first_cart_sessions": len(cart_labels),
            "first_cart_non_purchase_rate": float(cart_labels.mean()) if len(cart_labels) else None,
        }
    return data[["user_id", "split"]], features, labels, carts, {
        "gap_minutes": gap_minutes,
        **exclusions,
        "sessions_after_exclusion": data["session_id"].nunique(),
        "interactions_after_exclusion": len(data),
        "exit_rate": float(labels.eq(EXIT).mean()),
        "eligible_first_cart_sessions": len(carts),
        "category_vocab": vocab,
        "leakage_audit": prefix_audit,
        "splits": split_stats,
    }


def grouped_ap_inputs(is_exit, scores, user_groups):
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    starts = np.r_[0, np.flatnonzero(scores[:-1] != scores[1:]) + 1]
    return is_exit[order], user_groups[order], starts


def weighted_ap(prepared, user_weights):
    is_exit, groups, starts = prepared
    weights = user_weights[groups]
    all_counts = np.add.reduceat(weights, starts).cumsum()
    exit_counts = np.add.reduceat(weights * is_exit, starts)
    total_exits = exit_counts.sum()
    if not total_exits:
        return 0.0
    precision = np.divide(
        exit_counts.cumsum(), all_counts,
        out=np.zeros(len(all_counts)), where=all_counts != 0,
    )
    return float(np.sum(exit_counts * precision) / total_exits)


def bootstrap_exit_ap(labels, users, unified, two_stage, resamples=1000):
    unique, user_groups = np.unique(users, return_inverse=True)
    n = len(unique)
    if not n or resamples < 1:
        raise ValueError("Bootstrap needs at least one test user and resample")
    is_exit = labels == EXIT
    prepared_unified = grouped_ap_inputs(is_exit, unified, user_groups)
    prepared_two_stage = grouped_ap_inputs(is_exit, two_stage, user_groups)
    rng = np.random.default_rng(uci.SEED)
    differences = np.empty(resamples)
    for draw in range(resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        differences[draw] = weighted_ap(prepared_two_stage, weights) - weighted_ap(prepared_unified, weights)
    return {
        "delta_exit_ap": float(average_precision_score(is_exit, two_stage) - average_precision_score(is_exit, unified)),
        "ci_95": np.percentile(differences, [2.5, 97.5]).tolist(),
        "user_count": n,
        "resamples": resamples,
        "seed": uci.SEED,
    }


def evaluate_transitions(metadata, features, labels, classes, sensitivity_only=False):
    train, val, test = (metadata["split"].eq(i) for i in range(3))
    x_train, y_train = features.loc[train], labels.loc[train].to_numpy()
    x_val, y_val = features.loc[val], labels.loc[val].to_numpy()
    x_test, y_test = features.loc[test], labels.loc[test].to_numpy()
    if any(len(np.unique(y == EXIT)) != 2 for y in (y_train, y_val, y_test)):
        raise ValueError("Every transition split needs both exits and continuations")

    unified = uci.fit_lightgbm(x_train, y_train)
    stage1 = uci.fit_lightgbm(x_train, (y_train == EXIT).astype(int))
    exit_unified = unified.predict_proba(x_test)
    exit_unified_test = exit_unified[:, unified.classes_ == EXIT].ravel()
    exit_stage_test = stage1.predict_proba(x_test)[:, 1]
    exit_scores = pd.DataFrame({"unified": exit_unified_test, "two_stage": exit_stage_test}, index=x_test.index)
    if sensitivity_only:
        ap = {key: float(average_precision_score(y_test == EXIT, scores)) for key, scores in exit_scores.items()}
        return {"exit_ap": ap, "delta_exit_ap": ap["two_stage"] - ap["unified"]}

    continue_columns = unified.classes_ != EXIT
    continue_classes = unified.classes_[continue_columns]
    unified_val = unified.predict_proba(x_val)
    unified_threshold = uci.tune_threshold(
        y_val, unified_val[:, ~continue_columns].ravel(),
        continue_classes[unified_val[:, continue_columns].argmax(axis=1)], classes,
    )
    stage2 = uci.fit_lightgbm(x_train.loc[y_train != EXIT], y_train[y_train != EXIT])
    stage_threshold = uci.tune_threshold(y_val, stage1.predict_proba(x_val)[:, 1], stage2.predict(x_val), classes)
    unified_pred = uci.apply_threshold(
        exit_unified_test, continue_classes[exit_unified[:, continue_columns].argmax(axis=1)],
        unified_threshold["threshold"],
    )
    stage_pred = uci.apply_threshold(exit_stage_test, stage2.predict(x_test), stage_threshold["threshold"])
    markov = uci.markov_probabilities(x_train["category"], y_train, x_test["category"], classes)
    results = {
        "markov": uci.evaluate(y_test, markov.argmax(axis=1), markov[:, EXIT], classes),
        "unified_argmax": uci.evaluate(y_test, unified.classes_[exit_unified.argmax(axis=1)], exit_unified_test, classes),
        "unified_threshold": {
            **uci.evaluate(y_test, unified_pred, exit_unified_test, classes), **unified_threshold,
        },
        "two_stage": {**uci.evaluate(y_test, stage_pred, exit_stage_test, classes), **stage_threshold},
    }
    bootstrap = bootstrap_exit_ap(y_test, metadata.loc[test, "user_id"].to_numpy(), exit_unified_test, exit_stage_test)
    return results, bootstrap, exit_scores


def rank_first_carts(labels, scores, percentages=(5, 10, 20)):
    labels = np.asarray(labels)
    if not len(labels):
        return {str(pct): {"selected_sessions": 0, "non_purchase_rate": None,
                           "extra_non_purchases_per_100": None} for pct in percentages}
    baseline = labels.mean()
    ordered = labels[np.argsort(-np.asarray(scores), kind="stable")]
    results = {}
    for pct in percentages:
        count = (len(labels) * pct + 99) // 100
        rate = ordered[:count].mean()
        results[str(pct)] = {
            "selected_sessions": count,
            "non_purchase_rate": float(rate),
            "extra_non_purchases_per_100": float(100 * (rate - baseline)),
        }
    return results


def evaluate_first_cart(metadata, features, labels, carts, exit_scores):
    cart_splits = metadata.loc[carts.index, "split"]
    y_train, y_test = carts.loc[cart_splits.eq(0)], carts.loc[cart_splits.eq(2)]
    if y_train.nunique() != 2 or y_test.empty:
        raise ValueError("First-cart training needs both outcomes and test must contain eligible sessions")
    direct = uci.fit_lightgbm(features.loc[y_train.index], y_train)
    scores = exit_scores.loc[y_test.index].copy()
    exit_truth = labels.loc[y_test.index].eq(EXIT)
    ap = {name: float(average_precision_score(exit_truth, score)) for name, score in scores.items()}
    scores["direct_non_purchase"] = direct.predict_proba(features.loc[y_test.index])[:, 1]
    return {
        "test_exit_rate": float(exit_truth.mean()),
        "test_exit_ap": ap,
        "test_baseline_non_purchase_rate": float(y_test.mean()),
        "rankings": {name: rank_first_carts(y_test, score) for name, score in scores.items()},
    }


def print_summary(result):
    print(f"Data quality: {result['data_quality']}")
    for name in ("primary", "sensitivity"):
        row = result[name]
        print(f"{row['gap_minutes']} min: {row['sessions_after_exclusion']:,} sessions, "
              f"exit rate {row['exit_rate']:.2%}, first carts {row['eligible_first_cart_sessions']:,}, "
              f"excluded {row['dropped']['any_reason']}, prefix audit {row['leakage_audit']['exact_matches']}/500")
        for split, stats in row["splits"].items():
            print(f"  {split}: {stats['interactions']:,} interactions, {stats['sessions']:,} sessions, "
                  f"{stats['eligible_first_cart_sessions']:,} first carts, "
                  f"non-purchase rate {stats['first_cart_non_purchase_rate']:.2%}")
    print("Model                 Exit AP    Exit P    Exit R    Exit F1   Macro F1")
    for name, m in result["models"].items():
        print(f"{name:<20} {m['exit_ap']:8.4f} {m['exit_precision']:9.4f} {m['exit_recall']:9.4f}"
              f" {m['exit_f1']:10.4f} {m['macro_f1']:10.4f}")
    boot = result["paired_user_bootstrap"]
    print(f"Exit AP delta (two-stage - unified): {boot['delta_exit_ap']:+.4f}; "
          f"95% CI [{boot['ci_95'][0]:+.4f}, {boot['ci_95'][1]:+.4f}] "
          f"({boot['resamples']:,} user-level resamples)")
    print(f"30-min test Exit AP: {result['sensitivity']['exit_ap']}; "
          f"delta={result['sensitivity']['delta_exit_ap']:+.4f}")
    carts = result["first_cart"]
    print(f"First-cart test Exit AP: {carts['test_exit_ap']}; "
          f"baseline non-purchase rate {carts['test_baseline_non_purchase_rate']:.2%}")
    for name, cutoffs in carts["rankings"].items():
        summary = ", ".join(
            f"top {pct}%: {m['non_purchase_rate']:.2%} ({m['extra_non_purchases_per_100']:+.2f}/100)"
            for pct, m in cutoffs.items()
        )
        print(f"  {name}: {summary}")
    perf = result["performance"]
    print(f"Wall time: {perf['wall_seconds']:.6f} s; peak RSS {perf['peak_rss_kib']:,} KiB (ru_maxrss)")


def main():
    start = time.perf_counter()
    interactions, quality = merge_interactions(pd.read_parquet(INPUT))
    print(f"Reconstructed {len(interactions):,} interactions; starting 60-min pilot", flush=True)
    data, features, labels, carts, primary = prepare(interactions, 60)
    classes = np.arange(len(primary["category_vocab"]) + 1)
    models, bootstrap, exit_scores = evaluate_transitions(data, features, labels, classes)
    first_cart = evaluate_first_cart(data, features, labels, carts, exit_scores)
    del data, features, labels, carts, exit_scores

    print("60-min pilot complete; starting 30-min sensitivity check", flush=True)
    data, features, labels, _, sensitivity = prepare(interactions, 30)
    classes = np.arange(len(sensitivity["category_vocab"]) + 1)
    sensitivity.update(evaluate_transitions(data, features, labels, classes, sensitivity_only=True))
    sensitivity["change_in_delta_vs_60min"] = sensitivity["delta_exit_ap"] - bootstrap["delta_exit_ap"]

    result = {
        "input": str(INPUT.relative_to(ROOT)),
        "data_quality": quality,
        "split_boundaries_utc": [value.isoformat() for value in BOUNDARIES],
        "features": FEATURES,
        "feature_definitions": {
            "level1": "Use known prefixes; unknown if none, multi_category if more than one.",
            "repeat_views": "Sum prior interaction counts for each distinct product in the current interaction.",
            "category_switches": "Count changes in mapped category.",
            "cumulative_cart_count": "Count cart-flagged interactions through the current interaction.",
        },
        "lightgbm_parameters": uci.MODEL_PARAMS,
        "primary": primary,
        "sensitivity": sensitivity,
        "models": models,
        "paired_user_bootstrap": bootstrap,
        "first_cart": first_cart,
        "first_cart_ranking_policy": "Ceiling of N times cutoff; break tied scores by user/time order.",
        "performance": {
            "wall_seconds": time.perf_counter() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    }
    output = ROOT / "results/pilot_rees46.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
