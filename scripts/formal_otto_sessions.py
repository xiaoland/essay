import json
from time import perf_counter

import numpy as np
import pandas as pd

if __package__:
    from . import formal_otto as otto, formal_rees46_extensions as ext
else:
    import formal_otto as otto
    import formal_rees46_extensions as ext


MINUTE_MS = 60_000
DAY_MS = 24 * 60 * MINUTE_MS
GAPS = (60, 30)
TARGETS = ("visit_non_purchase", "window_24h_non_purchase")
formal, rees = otto.formal, otto.rees


def reconstruct_visits(sample, gap_minutes):
    if gap_minutes <= 0:
        raise ValueError("Visit gap must be positive")
    ordered = sample.sort_values(["session_id", "event_index"], ignore_index=True)
    if ordered.duplicated(["session_id", "event_index"]).any():
        raise ValueError("Duplicate OTTO session/event keys")
    ordered = ordered.rename(columns={"session_id": "orig_session_id"})
    same_session = ordered["orig_session_id"].eq(ordered["orig_session_id"].shift())
    gaps = ordered["ts"].diff().where(same_session)
    if gaps.lt(0).any():
        raise ValueError("OTTO original sequence is not chronological")
    ordered["session_id"] = (~same_session | gaps.gt(gap_minutes * MINUTE_MS)).cumsum()
    return ordered


def visit_stats(data):
    lengths = data.groupby("session_id", sort=False).size()
    return {
        "visits": len(lengths), "interactions": len(data), "original_sequences": data["orig_session_id"].nunique(),
        "singleton_visits": int(lengths.eq(1).sum()),
        "length": {"min": int(lengths.min()), "p50": float(lengths.quantile(.5)),
                   "p90": float(lengths.quantile(.9)), "p99": float(lengths.quantile(.99)),
                   "max": int(lengths.max()), "mean": float(lengths.mean())} if len(lengths) else None,
        "same_timestamp_adjacencies": int(data.groupby("session_id", sort=False)["ts"].diff().eq(0).sum()),
    }


def first_cart_outcomes(data, original, split_end_ms):
    visit_target = otto.first_cart_labels(data)
    carts = data.loc[visit_target.index, ["orig_session_id", "event_index", "session_id", "ts", "split"]].copy()
    carts[TARGETS[0]] = visit_target
    last_event = data.groupby("session_id", sort=False)["event_index"].max()
    carts["continued_after_cart"] = carts["event_index"].lt(carts["session_id"].map(last_event))
    deadline = carts["ts"].to_numpy() + DAY_MS
    observed = deadline <= carts["split"].map(dict(enumerate(split_end_ms))).to_numpy()
    carts[TARGETS[1]] = pd.array([pd.NA] * len(carts), dtype="Int8")
    orders = original.loc[original["action"].eq(otto.ACTION_CODES["orders"]), ["orig_session_id", "ts"]]
    next_orders = pd.merge_asof(
        carts[["orig_session_id", "ts"]].assign(cart_index=carts.index).sort_values("ts"),
        orders.assign(order_ts=orders["ts"]).sort_values("ts"),
        on="ts", by="orig_session_id", direction="forward", allow_exact_matches=False,
    ).set_index("cart_index")["order_ts"].reindex(carts.index)
    carts.loc[observed, TARGETS[1]] = (~next_orders.le(deadline)).loc[observed].astype("int8")
    return carts


def cart_cohorts(carts):
    cohorts = {}
    for i, name in enumerate(otto.SPLITS):
        block = carts.loc[carts["split"].eq(i)]
        visit_np = block[TARGETS[0]].eq(1)
        observed = block[TARGETS[1]].notna()
        cohorts[name] = {
            "eligible_visits": len(block), "window_24h_excluded_visits": int((~observed).sum()),
            "continue_no_order_visits": int((visit_np & block["continued_after_cart"]).sum()),
            "continue_no_order_rate": float(block.loc[visit_np, "continued_after_cart"].mean())
            if visit_np.any() else None,
            "targets": {target: {"visits": int(block[target].count()), "non_purchase_visits": int(block[target].sum()),
                                 "baseline_rate": float(block[target].mean()) if block[target].count() else None}
                        for target in TARGETS},
        }
    return cohorts


def screening_metrics(truth, scores):
    order = {name: np.argsort(-score, kind="stable") for name, score in scores.items()}
    baseline = float(truth.mean()) if len(truth) else None
    tables, overlap = {}, {}
    for pct in otto.CUTOFFS:
        count = (pct * len(truth) + 99) // 100
        selections = {name: indices[:count] for name, indices in order.items()}
        tables[str(pct)] = {}
        for name, indices in selections.items():
            hits = int(truth[indices].sum())
            rate = hits / count if count else None
            tables[str(pct)][name] = {"selected_visits": count, "hits": hits, "non_purchase_rate": rate,
                                      "extra_hits_per_100": 100 * (rate - baseline) if count else None}
        overlap[str(pct)] = {f"{a} vs {b}": len(np.intersect1d(selections[a], selections[b]))
                              for a, b in otto.RANK_CONTRASTS}
    return {"baseline_rate": baseline, "ranking": tables, "selected_overlap_counts": overlap}


def screen_target(carts, target, features, test_index, scores, class_weight, resamples):
    train = carts.loc[carts["split"].eq(0), target].dropna()
    test = carts.loc[carts["split"].eq(2), target].dropna()
    if train.nunique() != 2 or test.empty:
        raise ValueError(f"{target}: first-cart screening requires both training outcomes and eligible test visits")
    direct = formal.fit_model(features.loc[train.index], train.to_numpy(dtype=int), class_weight)
    rankers = {
        "UnifExit": pd.Series(scores["A"], index=test_index).loc[test.index].to_numpy(),
        "IndepExit": pd.Series(scores["B"], index=test_index).loc[test.index].to_numpy(),
        "DirectNP": direct.predict_proba(features.loc[test.index])[:, 1],
    }
    truth = test.to_numpy(dtype=int)
    bootstrap = rees.bootstrap_first_cart(
        truth, carts.loc[test.index, "orig_session_id"].to_numpy(), rankers,
        resamples=resamples, cutoffs=otto.CUTOFFS, contrasts=otto.RANK_CONTRASTS,
    )
    bootstrap["test_original_sequences"] = bootstrap.pop("test_users")
    return {"eligible_test_visits": len(test), **screening_metrics(truth, rankers),
            "paired_original_sequence_bootstrap": bootstrap}


def evaluate(data, features, labels, carts, class_weight, resamples=1000):
    splits = tuple((features.loc[data["split"].eq(i)], labels.loc[data["split"].eq(i)].to_numpy()) for i in range(3))
    if not np.array_equal(np.unique(splits[0][1]), otto.CLASSES):
        raise ValueError("All OTTO action classes must be present in training")
    predictions, scores, thresholds = ext.fit_factorial(*splits, otto.CLASSES, class_weight)
    x_test, truth = splits[2]
    bootstrap = rees.bootstrap_factorial(
        truth, data.loc[x_test.index, "orig_session_id"].to_numpy(), predictions,
        scores["A"], scores["B"], len(otto.CLASSES), resamples=resamples,
    )
    bootstrap["test_original_sequences"] = bootstrap.pop("test_users")
    return {
        "class_weight": class_weight, "thresholds": thresholds,
        "models": {cell: formal.uci.evaluate(truth, predictions[cell], scores[cell], otto.CLASSES)
                   for cell in ("A", "B", "C", "D", "A_indiv", "D_indiv")},
        "paired_original_sequence_bootstrap": bootstrap,
        "first_cart": {target: screen_target(carts, target, features, x_test.index, scores, class_weight, resamples)
                       for target in TARGETS},
    }


def run_gap(sample, gap, global_min, global_max):
    visits = reconstruct_visits(sample, gap)
    data, split = otto.chronological_split(visits, global_min, global_max, edge_ms=gap * MINUTE_MS)
    cuts = split["split_timestamps_ms"]
    ends = [cuts["validation_start"] - 1, cuts["test_start"] - 1, global_max]
    features, labels = otto.prefix_features(data), otto.next_action(data)
    carts = first_cart_outcomes(data, visits, ends)
    for i, name in enumerate(otto.SPLITS):
        mask = data["split"].eq(i)
        split["splits"][name] = {**visit_stats(data.loc[mask]), "inclusive_end_ts_ms": ends[i],
                                  "target_counts": {action: int(labels.loc[mask].eq(code).sum())
                                                    for code, action in enumerate(otto.CLASS_NAMES)}}
    for dropped in split["dropped"].values():
        dropped["visits"] = dropped.pop("sessions")
    before, retained = visit_stats(visits), visit_stats(data)
    result = {
        "gap_minutes": gap, "before_exclusions": before, "retained": retained, "split": split,
        "retention_rate": {key: retained[key] / before[key] for key in ("visits", "interactions")},
        "leakage_audit": otto.audit_prefixes(data, features), "first_cart_cohorts": cart_cohorts(carts),
        "weights": {},
    }
    for mode, weight in formal.WEIGHTS.items():
        print(f"OTTO {gap} min {mode}: {len(data):,} retained interactions", flush=True)
        result["weights"][mode] = evaluate(data, features, labels, carts, weight)
    return result


def main():
    started = perf_counter()
    previous = otto.ROOT / "results/formal_otto.json"
    sampling = json.loads(previous.read_text(encoding="utf-8"))["sampling"]
    sample = pd.read_parquet(otto.SAMPLE)
    if (len(sample) != sampling["sampled_interactions"]
            or sample["session_id"].nunique() != sampling["sampled_sessions"]
            or not otto.is_sampled(sample["session_id"]).all()):
        raise ValueError("OTTO Parquet does not match the original 1% sample counts and hash bucket")
    bounds = (sampling["dataset_min_ts_ms"], sampling["dataset_max_ts_ms"])
    result = {
        "sample": str(otto.SAMPLE.relative_to(otto.ROOT)), "full_dataset_edges_source": str(previous.relative_to(otto.ROOT)),
        "dataset_min_ts_ms": bounds[0], "dataset_max_ts_ms": bounds[1], "primary_gap_minutes": GAPS[0],
        "classes": otto.CLASS_NAMES, "features": list(otto.FEATURES),
        "policies": {
            "visits": "Split strictly above the gap, retaining original event order, including timestamp ties.",
            "splits": "Drop visits within the gap of global dataset edges. Use 60%/75% start-rank cutoffs "
                      "of remaining visits, assign equal starts to the later split and drop crossing visits.",
            "first_cart": "First cart only; exclude prior/simultaneous within-visit orders. The 24-hour label checks "
                          "(cart, cart+24h] across the original sequence, even in excluded visits. Exclude carts "
                          "whose deadline exceeds the inclusive split end.",
            "ranking": "Stable score ties use original sequence ID and event index. Top-K uses ceiling and "
                       "is recalculated with whole original-sequence cluster multiplicities in each resample.",
            "scope": "Does not link distinct OTTO sequences or observe behavior beyond the source training file.",
        },
        "gaps": {str(gap): run_gap(sample, gap, *bounds) for gap in GAPS},
    }
    output = otto.ROOT / "results/formal_otto_sessions.json"
    result["wall_seconds"] = perf_counter() - started
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
