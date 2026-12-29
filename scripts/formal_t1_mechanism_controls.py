import json
from time import perf_counter

import numpy as np

if __package__:
    from . import formal_coveo as coveo, formal_cross_platform as cross
    from . import formal_mechanism_encoding as encoding, formal_rees46_extensions as ext
else:
    import formal_coveo as coveo
    import formal_cross_platform as cross
    import formal_mechanism_encoding as encoding
    import formal_rees46_extensions as ext


formal, rees, pilot = ext.formal, ext.rees, ext.pilot
EXIT = 0
PERMUTATION_SEED = 123
ENCODINGS = ("original", "global_perm", "relative", "stay_switch_3class")


def encoded_targets(current, next_category, k):
    current, next_category = np.asarray(current), np.asarray(next_category)
    relative = encoding.remap(current, next_category, k)
    perm = np.r_[EXIT, np.random.default_rng(PERMUTATION_SEED).permutation(np.arange(1, k + 1))]
    return {
        "original": next_category, "global_perm": perm[next_category], "relative": relative,
        "stay_switch_3class": np.minimum(relative, 2),
    }, perm


def stratified_ap(labels, groups, scores, special, names, resamples):
    contrasts = {
        **{f"gain/{name}": cross.difference("independent", name) for name in ENCODINGS},
        **{f"gain_change/{name}_minus_original": cross.difference("original", name)
           for name in ENCODINGS[1:]},
    }
    result = {}
    strata = {"all": np.ones(len(labels), dtype=bool), names[0]: ~special, names[1]: special}
    for name, mask in strata.items():
        y = labels[mask]
        support = {"test_interactions": len(y), "exits": int(y.sum()),
                   "test_groups": len(np.unique(groups[mask]))}
        if not (y.any() and (~y).any()):
            result[name] = {**support, "status": "not_estimable_without_both_outcomes"}
            continue
        result[name], _ = cross.ap_bootstrap(
            y, groups[mask], {key: value[mask] for key, value in scores.items()}, contrasts, resamples,
        )
        result[name].update(support)
    return result


def experiment(splits, classes, clusters, cluster_unit, special, next_special, names, resamples=1000):
    k = len(classes) - 1
    (train, y_train), (_, _), (test, y_test) = splits
    binary = formal.fit_model(train, (y_train == EXIT).astype(int), None)
    scores = {"independent": binary.predict_proba(test)[:, 1]}
    counts, round_trip = {}, {}
    for split, (x, y) in zip(pilot.SPLITS, splits):
        current = x["category"].to_numpy()
        targets, perm = encoded_targets(current, y, k)
        if not (np.array_equal(np.argsort(perm)[targets["global_perm"]], y)
                and np.array_equal(encoding.remap(current, targets["relative"], k, inverse=True), y)):
            raise AssertionError("Category encoding failed lossless round trip")
        round_trip[split] = len(y)
        counts[split] = {name: np.bincount(values, minlength=3 if name == "stay_switch_3class" else k + 1).tolist()
                         for name, values in targets.items()}
        if split == "train":
            for name, target in targets.items():
                model = formal.fit_model(train, target, None)
                scores[name] = rees.aligned_probabilities(model, test, int(target.max()) + 1)[:, EXIT]
    exits = y_test == EXIT
    continues = ~exits
    both = int(np.count_nonzero(continues & special & next_special))
    return {
        "features": list(train), "classes_original": classes, "exit_class": EXIT,
        "global_permutation": perm.tolist(), "global_permutation_seed": PERMUTATION_SEED,
        "lossless_rows_each_encoding": round_trip, "target_counts_by_encoded_id": counts,
        "cluster_unit": cluster_unit, "continues": int(continues.sum()), "special_to_special_count": both,
        "special_to_special_share_among_continues": both / int(continues.sum()) if continues.any() else None,
        "stay_same_share_among_continues": float(np.mean(test["category"].to_numpy()[continues] == y_test[continues]))
        if continues.any() else None,
        "test": stratified_ap(exits, clusters, scores, special, names, resamples),
    }


def rees_control():
    events, cohort = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
    interactions, quality = pilot.merge_interactions(events)
    del events
    data, exclusions = pilot.reconstruct_sessions(interactions, 60)
    vocab = pilot.category_vocab(data.loc[data["split"].eq(0), "level1"])
    data["category"] = pilot.map_categories(data["level1"], vocab)
    features = pilot.prefix_features(data)
    labels = pilot.target_labels(data).to_numpy()
    splits = ext.task_splits(data, features, labels)
    mask = data["split"].eq(2).to_numpy()
    special = data["category"].to_numpy() == vocab["unknown"]
    result = experiment(splits, ["Exit", *vocab], data.loc[mask, "user_id"].to_numpy(), "user_id",
                        special[mask], labels[mask] == vocab["unknown"], ("known_curr", "unknown_curr"))
    return {**result, "cohort": cohort, "merge": quality, "exclusions": exclusions,
            "prefix_audit": pilot.audit_prefixes(data, features)}


def browsing_only(data):
    browsing = data.loc[data["source"].eq("browsing")].copy()
    browsing["event_index"] = browsing.groupby("session_id", sort=False).cumcount()
    return browsing


def coveo_control(data, catalog, label):
    current, names, counts = coveo.category_codes(data, catalog)
    data = data.assign(action=data["action_name"].map({name: i for i, name in enumerate(sorted(data["action_name"].unique()), 1)}),
                       price=data[coveo.SKU].map(catalog["price"]).fillna(-1))
    features = coveo.prefix_features(data, current)
    splits = coveo.task_inputs(data, features, current)
    test = data["split"].eq(2)
    special = data[coveo.SKU].eq("")
    next_special = special.groupby(data["session_id"], sort=False).shift(-1, fill_value=False)
    print(f"T1 Coveo {label}: {len(data):,} interactions", flush=True)
    result = experiment(splits, names, data.loc[test, "session_id"].to_numpy(), "session_id_hash",
                        special.loc[test].to_numpy(), next_special.loc[test].to_numpy(),
                        ("product_curr", "non_product_curr"))
    return {**result, "top_level1_train_counts": counts,
            "prefix_audit": coveo.audit_prefixes(data, current, features)}


def main():
    started = perf_counter()
    print("T1 REES46 bucket 1", flush=True)
    rees_result = rees_control()
    sample, catalog, _, sampling = coveo.read_archive(coveo.ARCHIVE)
    data, split = coveo.otto.chronological_split(
        sample, sampling["dataset_min_ts_ms"], sampling["dataset_max_ts_ms"], edge_ms=30 * 60_000,
    )
    result = {
        "policies": {
            "cohort": "REES46 formal bucket 1 / 60 min and Coveo formal 1.2% sample and chronological split.",
            "estimation": "Unweighted LightGBM; one shared binary model per cohort. Positive gain is independent minus unified.",
            "strata": "REES46 unknown is the exact unknown category, not other or multi_category. "
                      "Coveo non-product means missing SKU, including search and missing-SKU product actions. "
                      "AP is recomputed within each stratum; subgroup APs are not an additive decomposition of overall AP.",
            "browsing_only": "Remove search rows after freezing the formal split and edge exclusions. Rebuild prefix "
                             "features, train vocabulary and next-browsing-event labels. Search-only sessions disappear. "
                             "Refit all models, including the shared binary head. Not a same-target causal contrast.",
            "bootstrap": "1000 paired cluster resamples (REES46 user; Coveo session) within each reported subset, seed 42.",
        },
        "rees46": rees_result,
        "coveo": {"sampling": sampling, "split": split, "full": coveo_control(data, catalog, "full"),
                  "browsing_only": coveo_control(browsing_only(data), catalog, "browsing only")},
        "wall_seconds": perf_counter() - started,
    }
    output = cross.ROOT / "results/formal_t1_mechanism_controls.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
