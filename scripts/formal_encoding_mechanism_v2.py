import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score

if __package__:
    from . import formal_coveo as coveo, formal_cross_platform as cross, formal_merrec as merrec
    from . import formal_mechanism_encoding as prior
else:
    import formal_coveo as coveo
    import formal_cross_platform as cross
    import formal_merrec as merrec
    import formal_mechanism_encoding as prior


formal, rees, ext, pilot = prior.formal, prior.rees, prior.ext, prior.pilot
ROOT = cross.ROOT
CELLS = prior.CELLS
PLATFORMS = ("uci", "rees46", "coveo", "merrec")
SEEDS = {"global_perm": (101, 102, 103), "cond_random_perm": (201, 202, 203),
         "stay_aligned_cond_perm": (301, 302, 303)}
MODEL = {k: v for k, v in formal.uci.MODEL_PARAMS.items() if k not in ("n_jobs", "class_weight")}
MODEL.update(deterministic=True, force_col_wise=True, num_threads=4)


def codec(k, kind, seed=None):
    if k < 1 or kind not in ("original", "relative", *SEEDS) or (kind in SEEDS and seed is None):
        raise ValueError("Invalid category vocabulary, encoding or seed")
    base = np.arange(1, k + 1)
    current = base[:, None]
    rng = np.random.default_rng(seed)
    if kind == "original":
        matrix = np.tile(base, (k, 1))
    elif kind == "relative":
        matrix = 1 + (base - current) % k
    elif kind == "global_perm":
        matrix = np.tile(rng.permutation(base), (k, 1))
    elif kind == "cond_random_perm":
        matrix = np.stack([rng.permutation(base) for _ in base])
    else:
        matrix = np.empty((k, k), dtype=int)
        for i in range(k):
            matrix[i, i] = 1
            matrix[i, np.arange(k) != i] = rng.permutation(base[1:])
    forward = np.column_stack([np.zeros(k, dtype=int), matrix])
    return forward, forward.argsort(axis=1)


def controlled_vocab(splits, names):
    k = len(names) - 1
    counts = np.bincount(splits[0][1], minlength=k + 1)
    active = np.flatnonzero(counts)
    active = active[active != 0]
    missing = np.setdiff1d(np.arange(1, k + 1), active)
    if len(active) == k:
        return None
    other = names.index("other") if "other" in names else -1
    if len(active) < 2 or other < 0:
        raise ValueError("Count-control requires other and at least two continuing classes")
    controlled_names = [names[i] for i in np.r_[0, active]]
    donor = None
    if other not in active:
        candidates = [i for i in active if names[i] not in ("unknown", "non_product", "multi_category")]
        if not candidates:
            raise ValueError("Inactive other requires a train-active product category to absorb")
        other = min(candidates, key=lambda i: (counts[i], i))
        donor = names[other]
        controlled_names[list(active).index(other) + 1] = "other"
    mapping = np.zeros(k + 1, dtype=int)
    mapping[active] = np.arange(1, len(active) + 1)
    mapping[missing] = mapping[other]
    return [(x, mapping[y]) for x, y in splits], controlled_names, mapping, [names[i] for i in missing], donor


def cohort(platform):
    if platform == "uci":
        uci = formal.uci
        data, _ = uci.load_data(uci.download_data())
        data, _ = uci.exclude_cross_month_sessions(data)
        x = uci.prefix_features(data)
        splits, _ = uci.split_data(data, x, uci.next_category(data))
        splits = tuple(splits[name] for name in pilot.SPLITS)
        names = ["Exit", *[f"category_{i}" for i in uci.CLASSES[1:]]]
    elif platform == "rees46":
        events, _ = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
        merged, _ = pilot.merge_interactions(events)
        del events
        data, _ = pilot.reconstruct_sessions(merged, 60)
        del merged
        vocab = pilot.category_vocab(data.loc[data["split"].eq(0), "level1"])
        names = ["Exit", *sorted(vocab, key=vocab.get)]
        x, y = ext.category_data(data, vocab)
        splits = ext.task_splits(data, x, y)
    elif platform == "coveo":
        sample, catalog, _, meta = coveo.read_archive(coveo.ARCHIVE)
        data, _ = coveo.otto.chronological_split(
            sample, meta["dataset_min_ts_ms"], meta["dataset_max_ts_ms"], edge_ms=30 * 60_000,
        )
        del sample
        current, names, _ = coveo.category_codes(data, catalog)
        actions = {name: i for i, name in enumerate(sorted(data["action_name"].unique()), 1)}
        data = data.assign(action=data["action_name"].map(actions),
                           price=data[coveo.SKU].map(catalog["price"]).fillna(-1))
        splits = coveo.task_inputs(data, coveo.prefix_features(data, current), current)
    elif platform == "merrec":
        _, _, start, end = merrec.coverage(json.loads(merrec.MANIFEST.read_text()))
        raw = merrec.reconstruct(pd.read_parquet(merrec.SAMPLE))
        data, _ = merrec.otto.chronological_split(raw, start, end, edge_ms=merrec.GAP_MS)
        actions = {name: i for i, name in enumerate(sorted(raw["event_id"].unique()), 1)}
        data["action"] = data["event_id"].map(actions)
        current, names, _ = merrec.category_codes(data)
        splits = merrec.task_splits(data, merrec.prefix_features(data, current), current)
    else:
        raise ValueError(f"Unknown category platform: {platform}")
    index = splits[2][0].index
    unit = "user_id" if platform in ("rees46", "merrec") else "session_id"
    non_product = data.loc[index, coveo.SKU].eq("").to_numpy() if platform == "coveo" else None
    return splits, names, data.loc[index, unit].to_numpy(), unit, non_product


def fit(x, y, seed=42):
    start = perf_counter()
    model = lightgbm.LGBMClassifier(**{**MODEL, "random_state": seed}).fit(x, y, categorical_feature=["category"])
    return model, perf_counter() - start


def predict_timed(model, x, size):
    start = perf_counter()
    result = rees.aligned_probabilities(model, x, size)
    return result, perf_counter() - start


def train_audit(y, k, model):
    counts = np.bincount(y, minlength=k + 1)
    cont = counts[1:]
    active = cont[cont > 0]
    return {"K_total": k, "active_continuing_classes": len(active), "counts_including_exit": counts.tolist(),
            "active_count_min": int(active.min()), "active_count_median": float(np.median(active)),
            "active_count_max": int(active.max()), "zero_frequency_codes": (1 + np.flatnonzero(cont == 0)).tolist(),
            "model_n_classes": int(model.n_classes_), "model_output_codes": model.classes_.tolist()}


def target_transform(splits, forward, inverse, current_map):
    current = [current_map[x["category"].to_numpy(dtype=int)] - 1 for x, _ in splits]
    encoded = [forward[c, y] for c, (_, y) in zip(current, splits)]
    for c, z, (_, y) in zip(current, encoded, splits):
        if not np.array_equal(inverse[c, z], y):
            raise AssertionError("Category encoding round trip failed")
    return current, encoded


def scheme(splits, kind, k, independent_predictions=None, permutation_seed=None, seed=42, current_map=None):
    forward, inverse = codec(k, kind, permutation_seed)
    if current_map is None:
        current_map = np.arange(k + 1)
    current, encoded = target_transform(splits, forward, inverse, current_map)
    x, y = splits[0]
    joint, cost = fit(x, encoded[0], seed)
    output = {"round_trip_exact_rows": dict(zip(pilot.SPLITS, map(len, encoded))), "permutation_seed": permutation_seed,
              "codec": forward.tolist(), "unified_audit": train_audit(encoded[0], k, joint),
              "fit_seconds": {"unified": cost}, "test_inference_seconds": {}}
    if independent_predictions is None:
        proba, cost = predict_timed(joint, splits[2][0], k + 1)
        output["test_inference_seconds"]["unified"] = cost
        return output, proba[:, 0].copy(), None, joint, proba
    cont = y != 0
    conditional, cost = fit(x.loc[cont], encoded[0][cont], seed)
    output["conditional_audit"] = train_audit(encoded[0][cont], k, conditional)
    output["fit_seconds"]["conditional"] = cost
    inputs = []
    full_test_output = None
    for i, (part, independent) in enumerate(zip(splits[1:], independent_predictions), 1):
        joint_scores, joint_cost = predict_timed(joint, part[0], k + 1)
        cond_scores, cond_cost = predict_timed(conditional, part[0], k + 1)
        start = perf_counter()
        joint_scores = np.take_along_axis(joint_scores, forward[current[i]], axis=1)
        codes = cond_scores[:, 1:].argmax(axis=1) + 1
        inputs.append((joint_scores, independent, inverse[current[i], codes]))
        if i == 2:
            full_test_output = joint_scores
            output["test_inference_seconds"].update(unified=joint_cost, conditional=cond_cost,
                                                    decoding=perf_counter() - start)
    classes = np.arange(k + 1)
    val, test = splits[1][1], splits[2][1]
    predictions, scores, thresholds = formal.make_predictions(val, *inputs, classes)
    output["thresholds"] = thresholds
    output["cells"] = {}
    for cell in CELLS:
        f1 = f1_score(test, predictions[cell], labels=classes, average=None, zero_division=0)
        tau = thresholds["tau_U" if cell in ("A", "C") else "tau_S"]["threshold"]
        output["cells"][cell] = {**formal.uci.evaluate(test, predictions[cell], scores[cell], classes),
                                 "decoded_per_class_f1": f1.tolist(),
                                 **cross.operating_points(test == 0, scores[cell], tau)}
    return output, scores["A"].copy(), predictions, joint, full_test_output


def stage2_interval(y, groups, predictions, n_classes, resamples):
    _, codes = np.unique(groups, return_inverse=True)
    if len(y) != len(codes) or not len(y) or resamples < 1:
        raise ValueError("Stage-2 bootstrap needs aligned nonempty clustered results")
    shapes = (4, n_classes, n_classes)
    cells = [predictions[name][cell] for name in ("original", "relative") for cell in ("B", "D")]
    flat = np.concatenate([(i * n_classes + y) * n_classes + pred for i, pred in enumerate(cells)])
    n = int(codes.max()) + 1
    clusters = csr_matrix((np.ones(len(flat)), (flat, np.tile(codes, 4))), shape=(np.prod(shapes), n))
    rng = np.random.default_rng(cross.SEED)

    def diff(weights):
        cm = (clusters @ weights).reshape(shapes)
        den = cm.sum(axis=1) + cm.sum(axis=2)
        f1 = np.divide(2 * cm.diagonal(axis1=1, axis2=2), den, out=np.zeros_like(den), where=den > 0).mean(axis=1)
        return float((f1[3] - f1[2]) - (f1[1] - f1[0]))

    draws = [diff(np.bincount(rng.integers(n, size=n), minlength=n)) for _ in range(resamples)]
    return {"difference": diff(np.ones(n)), "ci_95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "test_groups": n, "resamples": resamples, "seed": cross.SEED}


def ap_contrasts(scores):
    variants = [name for name in scores if name != "independent"]
    contrasts = {f"gain/{name}": cross.difference("independent", name) for name in variants}
    contrasts["relative_minus_original_gain"] = cross.difference("original", "relative")
    for kind, seeds in SEEDS.items():
        keys = [f"{kind}/{seed}" for seed in seeds]
        if all(key in scores for key in keys):
            contrasts[f"mean_gain/{kind}"] = {"independent": 1, **{key: -1 / len(keys) for key in keys}}
    if all(f"mean_gain/{kind}" in contrasts for kind in ("cond_random_perm", "stay_aligned_cond_perm")):
        contrasts["stay_alignment_mean_gain_minus_conditional_random"] = {
            f"{kind}/{seed}": sign / len(SEEDS[kind])
            for kind, sign in (("cond_random_perm", 1), ("stay_aligned_cond_perm", -1)) for seed in SEEDS[kind]
        }
    return contrasts


def strata(splits, names, non_product, groups, scores, resamples):
    y = splits[2][1]
    current = splits[2][0]["category"].to_numpy()
    counts = np.bincount(splits[0][1], minlength=len(names))
    rare = np.flatnonzero((counts > 0) & (counts < 50))
    masks = {f"current_rare/{names[i]}": current == i for i in rare if i}
    masks["current_rare_any"] = np.isin(current, rare[rare != 0])
    masks["current_train_zero"] = np.isin(current, np.flatnonzero(counts[1:] == 0) + 1)
    if "unknown" in names:
        masks["current_unknown"] = current == names.index("unknown")
        masks["current_not_unknown"] = ~masks["current_unknown"]
    if non_product is not None:
        masks["current_no_sku"], masks["current_has_sku"] = non_product, ~non_product
    out = {}
    for name, m in masks.items():
        target = y[m] == 0
        out[name] = {"rows": int(m.sum()), "exits": int(target.sum()),
                     "original_next_count_by_class": np.bincount(y[m], minlength=len(names)).tolist(),
                     "test_groups": int(np.unique(groups[m]).size)}
        if target.any() and (~target).any():
            out[name].update(cross.ap_bootstrap(target, groups[m], {k: v[m] for k, v in scores.items()},
                                               ap_contrasts(scores), resamples)[0])
    return out


def bitwise_search(splits, k, original):
    repeat_info, _, _, repeat, probs = scheme(splits, "original", k)
    model, first_probs = original
    text_a, text_b = model.booster_.model_to_string(), repeat.booster_.model_to_string()
    identical = text_a == text_b and first_probs.dtype == probs.dtype and first_probs.tobytes() == probs.tobytes()
    if not identical:
        raise AssertionError("Deterministic Coveo repeat-fit failed")
    check = {"exact_model_text_and_full_test_probabilities": identical,
             "model_sha256": hashlib.sha256(text_a.encode()).hexdigest(),
             "probabilities_sha256": hashlib.sha256(probs.tobytes()).hexdigest(),
             "test_probability_shape": list(probs.shape), "repeat_fit_seconds": repeat_info["fit_seconds"]["unified"]}
    return check


def experiment(platform, resamples=1000):
    started = perf_counter()
    splits, names, groups, unit, no_sku = cohort(platform)
    x, y = splits[0]
    test_y = splits[2][1]
    k = len(names) - 1
    independent, independent_cost = fit(x, (y == 0).astype(int))
    ind_val, _ = predict_timed(independent, splits[1][0], 2)
    ind_test, ind_cost = predict_timed(independent, splits[2][0], 2)
    ind = (ind_val[:, 1].copy(), ind_test[:, 1].copy())
    scores, outputs, predictions = {"independent": ind[1]}, {}, {}
    variants = [("original", None), ("relative", None), *((kind, seed) for kind, seeds in SEEDS.items() for seed in seeds)]
    result = {"classes": names, "features": list(x), "cluster_unit": unit,
              "split_rows": dict(zip(pilot.SPLITS, [len(z) for _, z in splits])),
              "stay_same_share_among_continues": float(np.mean(
                  test_y[test_y != 0] == splits[2][0]["category"].to_numpy()[test_y != 0])),
              "independent": {"fit_seconds": independent_cost, "test_inference_seconds": ind_cost}}
    for kind, seed in variants:
        key = kind if seed is None else f"{kind}/{seed}"
        print(f"{platform}: {key}", flush=True)
        base = kind in ("original", "relative")
        outputs[key], scores[key], pred, model, proba = scheme(splits, kind, k, ind if base else None, seed)
        if base:
            predictions[key] = pred
        if platform == "coveo" and kind == "original":
            result["repeat_fit"] = bitwise_search(splits, k, (model, proba))
    ap = cross.ap_bootstrap(test_y == 0, groups, scores, ap_contrasts(scores), resamples)[0]
    result.update({"encodings": outputs, "paired_ap": ap, "stage2_encoding_effect": stage2_interval(
        test_y, groups, predictions, len(names), resamples), "stratified_ap": strata(
        splits, names, no_sku, groups, {k: scores[k] for k in ("independent", "original", "relative")}, resamples)})
    controlled = controlled_vocab(splits, names)
    if outputs["relative"]["unified_audit"]["active_continuing_classes"] != outputs["original"]["unified_audit"]["active_continuing_classes"]:
        if controlled is None:
            raise ValueError("Unequal active counts without remappable original labels")
        c_splits, c_names, mapping, missing, donor = controlled
        print(f"{platform}: active class control", flush=True)
        controls = {kind: scheme(c_splits, kind, len(c_names) - 1, ind, current_map=mapping)
                    for kind in ("original", "relative")}
        reports = {kind: row[0] for kind, row in controls.items()}
        if any(row["unified_audit"]["active_continuing_classes"] != len(c_names) - 1 for row in reports.values()):
            raise AssertionError("Active-count control did not equalize training classes")
        c_scores = {"independent": ind[1], **{kind: row[1] for kind, row in controls.items()}}
        result["active_count_control"] = {"classes": c_names, "mapped_to_other": missing,
                                          "active_category_absorbed_into_other": donor, "encodings": reports,
                                          "paired_ap": cross.ap_bootstrap(
                                              test_y == 0, groups, c_scores, ap_contrasts(c_scores), resamples)[0]}
    if platform == "coveo":
        result["seed_sensitivity"] = {}
        for kind in ("original", "relative"):
            print(f"{platform}: seed sweep {kind}", flush=True)
            values = {42: ap["exit_ap"][kind]}
            for seed in (43, 44):
                _, score, _, _, _ = scheme(splits, kind, k, seed=seed)
                values[seed] = float(sklearn.metrics.average_precision_score(test_y == 0, score))
            result["seed_sensitivity"][kind] = {"unified_exit_ap": values,
                                                "std_across_three_seeds": float(np.std(list(values.values())))}
    result["wall_seconds"] = perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    started = perf_counter()
    if args.jobs == 1:
        results = [experiment(platform) for platform in PLATFORMS]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(experiment, PLATFORMS))
    path = ROOT / "results/formal_encoding_mechanism_v2.json"
    result = {"software": {m.__name__: m.__version__ for m in (lightgbm, np, pd, sklearn)},
              "model": MODEL, "permutation_seeds": SEEDS, "concurrent_platform_jobs": args.jobs,
              "policies": {
                  "control": "Same number of original train-active categories per encoding. Map original zero-train labels "
                             "(including current lookup context) to other before encoding. If other is itself inactive, "
                             "merge it with the rarest active product category (ties by ID) to keep the active count. Hold the "
                             "model feature matrix and exit labels unchanged. Vocabulary and AP contrast are "
                             "within-control, not an unchanged-label comparison across control and main runs.",
                  "paired_ap": "Gain is shared independent AP minus unified AP. Mean contrasts average AP over "
                               "fixed permutations, not prediction ensembles. Bootstrap conditions on fitted models.",
                  "stage2": "(D-B) relative minus (D-B) original, with decoded original-category Macro-F1.",
                  "rarity": "Rare means 1 to 49 original next-category training labels; stratify on currently "
                            "visible category, including original zero-train classes, not future target availability.",
                  "timing": "Fit and test batch-model inference in seconds, with shared independent cost reported "
                            "once; original/relative also report a separate joint and conditional decoding cost.",
              },
              "platforms": dict(zip(PLATFORMS, results)), "wall_seconds": perf_counter() - started}
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
