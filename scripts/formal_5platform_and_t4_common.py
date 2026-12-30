import json
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

if __package__:
    from . import formal_cross_platform as cross, formal_encoding_mechanism_v2 as v2
    from . import formal_merrec as merrec, formal_rees46_t4_aligned as aligned
else:
    import formal_cross_platform as cross
    import formal_encoding_mechanism_v2 as v2
    import formal_merrec as merrec
    import formal_rees46_t4_aligned as aligned


rees, ext, pilot, visits = aligned.rees, aligned.ext, aligned.pilot, aligned.visits
otto = visits.otto
MODEL = {**v2.MODEL, "class_weight": None}
fit = partial(cross.fit, params=MODEL)


def common_carts(carts):
    mask = carts[list(visits.TARGETS)].notna().all(axis=1)
    return carts.loc[mask].copy()


def ranking_similarity(independent, direct):
    independent, direct = np.asarray(independent), np.asarray(direct)
    if independent.ndim != 1 or independent.shape != direct.shape:
        raise ValueError("Expected aligned one-dimensional cart scores")
    count = (len(independent) + 9) // 10
    a = np.argsort(-independent, kind="stable")[:count]
    b = np.argsort(-direct, kind="stable")[:count]
    overlap = len(np.intersect1d(a, b))
    correlation = (float(spearmanr(independent, direct).statistic)
                   if len(np.unique(independent)) > 1 and len(np.unique(direct)) > 1 else None)
    return {"candidates": len(independent), "selected_per_list": count, "intersection": overlap,
            "intersection_over_k": overlap / count if count else None, "spearman": correlation}


def evaluate_common(data, features, y, carts, unit, resamples=1000):
    eligible = common_carts(carts)
    train = eligible.loc[eligible["split"].eq(0)]
    test = eligible.loc[eligible["split"].eq(2)]
    if train.empty or test.empty:
        raise ValueError("Same-candidate T4 requires nonempty common train and test carts")
    if any(train[target].nunique() != 2 for target in visits.TARGETS):
        raise ValueError("Same-candidate T4 requires both training outcomes for each target")
    full_train = data["split"].eq(0)
    x, x_cart = features.loc[full_train], features.loc[test.index]
    b, _ = v2.fit(x, (y[full_train] == 0).astype(int))
    u, _ = v2.fit(x, y[full_train])
    shared = {"UnifExit": cross.exit_scores(u, x_cart, "next_action"),
              "IndepExit": cross.exit_scores(b, x_cart, "exit")}
    results = {}
    continuation = test["continued_after_cart"].to_numpy()
    for target in visits.TARGETS:
        direct, _ = v2.fit(features.loc[train.index], train[target].to_numpy(dtype=int))
        rankers = {**shared, "DirectNP": cross.exit_scores(direct, x_cart, "exit")}
        truth = test[target].to_numpy(dtype=int)
        results[target] = {**visits.screening_metrics(truth, rankers), "paired_cluster_bootstrap": rees.bootstrap_first_cart(
            truth, test[unit].to_numpy(), rankers, resamples=resamples, cutoffs=(10,), contrasts=otto.RANK_CONTRASTS,
        ), "continued_cart_score_similarity": {
            **ranking_similarity(shared["IndepExit"][continuation], rankers["DirectNP"][continuation]),
            "clusters": test.loc[continuation, unit].nunique(),
        }}
    return {"candidate_counts": {
        name: {"eligible_visit": int(carts["split"].eq(i).sum()), "common": int(eligible["split"].eq(i).sum())}
        for i, name in enumerate(pilot.SPLITS)
    }, "common_test_contingency": pd.crosstab(
        test[visits.TARGETS[0]].astype(int), test[visits.TARGETS[1]].astype(int),
    ).to_dict(),
        "cluster_unit": unit, "targets": results}


def t4():
    print("T4 same candidates: REES46", flush=True)
    events, _ = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
    orig, _ = pilot.merge_interactions(events)
    del events
    data, _ = pilot.reconstruct_sessions(orig, 60)
    vocab = pilot.category_vocab(data.loc[data["split"].eq(0), "level1"])
    data["category"] = pilot.map_categories(data["level1"], vocab)
    result = {"rees46": evaluate_common(data, pilot.prefix_features(data), ext.next_action(data, ext.current_action(data)),
                                       aligned.first_cart_outcomes(data, orig), "user_id")}
    del data, orig
    print("T4 same candidates: OTTO", flush=True)
    bounds = cross.previous("formal_otto")["sampling"]
    orig = visits.reconstruct_visits(pd.read_parquet(otto.SAMPLE), 60)
    data, info = otto.chronological_split(
        orig, bounds["dataset_min_ts_ms"], bounds["dataset_max_ts_ms"], edge_ms=60 * 60_000,
    )
    cuts = info["split_timestamps_ms"]
    ends = [cuts["validation_start"] - 1, cuts["test_start"] - 1, bounds["dataset_max_ts_ms"]]
    result["otto"] = evaluate_common(data, otto.prefix_features(data), otto.next_action(data),
                                     visits.first_cart_outcomes(data, orig, ends), "orig_session_id")
    return result


def merrec_cohort():
    _, _, start, end = merrec.coverage(json.loads(merrec.MANIFEST.read_text()))
    sample = pd.read_parquet(merrec.SAMPLE)
    data, info = otto.chronological_split(merrec.reconstruct(sample), start, end, edge_ms=merrec.GAP_MS)
    actions = cross.encode_actions(data["event_id"], "merrec")
    parts, report, items = cross.prepare("merrec", data, "session_id", "user_id", cross.single_items(data["item_id"]),
                                         data["split"], actions, data["ts"])
    return "merrec", parts, {**report, "exclusions": info, "interaction_retention_rate": len(data) / len(sample),
                             "raw_action_counts": data["event_id"].value_counts().to_dict(),
                             "item_definition": "Non-null item_id; E13 60-minute sessions"}, items


def transfer_matrix(results):
    return {source: {
        target: None if source == target else {
            "exit_ap": report["exit_ap"][f"transfer/{source}"],
            **report["contrasts"][f"transfer/{source}_minus_local100"],
        } for target, report in results.items()
    } for source in (*results, "pooled_natural", "pooled_equal")}


def cohorts():
    yield from cross.cohorts()
    yield merrec_cohort()


def cross_platform():
    data, audits = {}, {}
    seen = {name: set() for name in ("session", "group", "item")}
    for name, parts, report, items in cohorts():
        keys = {kind: {key for part in parts.values() for key in part[kind].unique()} for kind in ("session", "group")}
        keys["item"] = items
        for kind, values in keys.items():
            if seen[kind] & values:
                raise AssertionError(f"Cross-platform {kind} ID collision")
            seen[kind].update(values)
        data[name], audits[name] = parts, report
        print(f"Audit {name}: {report['prefix_audit']}", flush=True)
    common, common_effects, action, action_effects = {}, [], {}, []
    for target in data:
        common[target], effect = cross.common_experiment(
            target, data, cross.fit_transfers(data, target, fitter=fit), fitter=fit,
        )
        common_effects.append(effect)
    aligned_data = {name: parts for name, parts in data.items() if name != "uci"}
    for target in aligned_data:
        action[target], effect = cross.action_experiment(target, aligned_data, fitter=fit)
        action_effects.append(effect)
    return {"cohorts": audits, "cross_platform_id_collisions": dict.fromkeys(seen, 0),
            "common_features": cross.COMMON, "action_aligned_features": cross.ALIGNED,
            "action_mapping": {**cross.ACTION_MAPPING, "merrec": cross.MERREC_ACTION_MAPPING},
            "common_exit": common, "common_exit_equal_platform_mean": cross.platform_average(
                list(common.values()), common_effects,
            ), "transfer_matrix_source_to_target": transfer_matrix(common), "action_aligned": action,
            "action_equal_platform_mean": cross.platform_average(list(action.values()), action_effects),
            "action_transfer_drops": {key: {k: v for k, v in result["contrasts"].items() if k.startswith("transfer/")}
                                      for key, result in action.items()}}


def main():
    start = perf_counter()
    result = {"lightgbm": MODEL, "policies": {
        "t4": "Both target-specific direct heads train and test on the same eligible carts with complete 24h windows. "
              "Shared Exit heads are next-action models fit on all train prefixes. Compare continued visits (not "
              "deduplicated users); report distinct users/original sequences in this subset. Stable ties for top lists.",
        "transfer": "Task 18 protocols with original MerRec E13 as fifth domain and unchanged common features. "
                    "Entire target platform held out of fitting and thresholding. Session/user/year definitions are "
                    "not harmonized; these are historical domain transfers, not future forecasting.",
        "bootstrap": "1000 paired cluster draws, seed 42; platform means weight each target equally.",
    }, "same_candidate_t4": t4(), "five_platform": cross_platform(), "wall_seconds": perf_counter() - start}
    output = cross.ROOT / "results/formal_5platform_and_t4_common.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
