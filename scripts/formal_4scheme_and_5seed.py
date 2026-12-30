import json
from time import perf_counter

import lightgbm
import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, f1_score

if __package__:
    from . import formal_mechanism_encoding as encoding, formal_uci_models as models
    from . import formal_uci_info_tiers as tiers
else:
    import formal_mechanism_encoding as encoding
    import formal_uci_models as models
    import formal_uci_info_tiers as tiers


uci, formal = models.uci, models.formal
CLASSICAL = models.TABULAR[:3]
NEURAL = ("mlp", *models.SEQUENCE)
SEEDS = (42, 43, 44, 45, 46)
EPOCHS = 8
K = models.NUM_CLASSES - 1
EXIT = uci.EXIT
ENCODINGS = ("original", "relative")
MODEL = {key: value for key, value in uci.MODEL_PARAMS.items() if key not in ("n_jobs", "class_weight")}
MODEL.update(deterministic=True, force_col_wise=True, num_threads=4)


def relative_targets(splits):
    targets = []
    for x, y in splits:
        rel = encoding.remap(x["category"], y, K)
        if not np.array_equal(encoding.remap(x["category"], rel, K, inverse=True), y):
            raise AssertionError("Relative UCI labels failed lossless round trip")
        targets.append(rel)
    return tuple(targets)


def fit_classical(architecture, mode, x, y):
    if architecture != "lightgbm":
        return models.fit_tabular(architecture, mode, (x, y))
    if mode == "independent_category":
        keep = y != EXIT
        x, y = x.loc[keep], y[keep]
    elif mode == "independent_exit":
        y = (y == EXIT).astype(int)
    return lightgbm.LGBMClassifier(**MODEL).fit(x, y, categorical_feature=["category"])


def score_comparison(y, sessions, scores, resamples=1000):
    return encoding.compare_ap(y, sessions, scores["original"], scores["relative"],
                               scores["independent"], resamples=resamples)


def classical_run(architecture, splits, rel, sessions):
    print(f"{architecture}: four schemes", flush=True)
    start = perf_counter()
    arrays = splits if architecture == "lightgbm" else models.tabular_inputs(splits)
    prepare_seconds = perf_counter() - start
    x_train = arrays[0][0]
    val_x, test_x = (part[0] for part in arrays[1:])
    val_y, test_y = (part[1] for part in splits[1:])
    current = [part[0]["category"].to_numpy() for part in splits[1:]]
    timings = {}

    def fit_predict(name, mode, target):
        start = perf_counter()
        model = fit_classical(architecture, mode, x_train, target)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        test = models.predict_tabular(model, mode, test_x)
        timings[name] = {"fit_seconds": fit_seconds, "test_inference_seconds": perf_counter() - start}
        return models.predict_tabular(model, mode, val_x), test

    independent = fit_predict("shared_independent_exit", "independent_exit", splits[0][1])
    output, scores = {}, {"independent": independent[1]}
    for variant, target in zip(ENCODINGS, (splits[0][1], rel[0])):
        joint = fit_predict(f"{variant}_unified", "unified", target)
        conditional = fit_predict(f"{variant}_independent_category", "independent_category", target)
        if variant == "relative":
            start = perf_counter()
            decoded_joint = encoding.original_probabilities(current[1], joint[1], K)
            decoded_cond = encoding.remap(current[1], conditional[1], K, inverse=True)
            timings["relative_decoding"] = {"test_inference_seconds": perf_counter() - start}
            joint = (encoding.original_probabilities(current[0], joint[0], K), decoded_joint)
            conditional = (encoding.remap(current[0], conditional[0], K, inverse=True), decoded_cond)
        pred, _, thresholds = formal.make_predictions(val_y, (joint[0], independent[0], conditional[0]),
                                                      (joint[1], independent[1], conditional[1]))
        scores[variant] = joint[1][:, EXIT]
        output[variant] = {"validation_thresholds": thresholds, "decoded_macro_f1": {
            cell: float(f1_score(test_y, pred[cell], labels=uci.CLASSES, average="macro", zero_division=0))
            for cell in "ABCD"
        }, "fpr_at_50pct_recall": models.fpr_at_half_recall(test_y, scores[variant])}
    return {"encodings": output, "shared_exit_fpr_at_50pct_recall": models.fpr_at_half_recall(test_y, independent[1]),
            "paired_ap": score_comparison(test_y, sessions, scores), "input_prepare_seconds": prepare_seconds,
            "timings": timings}


def ap_points(y, scores):
    original, relative, independent = [
        float(average_precision_score(y == EXIT, scores[name])) for name in ("original", "relative", "independent")
    ]
    return {"unified_orig_ap": original, "unified_rel_ap": relative, "independent_ap": independent,
            "gain_orig": independent - original, "gain_rel": independent - relative,
            "gain_rel_minus_orig": original - relative}


def seed_statistics(points):
    if not points:
        raise ValueError("Seed statistics require at least one run")
    return {key: {"mean": float(values.mean()), "sd": float(values.std(ddof=0)),
                  "min": float(values.min()), "max": float(values.max())}
            for key in points[0] for values in [np.array([row[key] for row in points])]}


def average_predictions(runs):
    if not runs:
        raise ValueError("Prediction averaging requires at least one run")
    return {name: np.mean(np.stack([run[name] for run in runs]), axis=0, dtype=np.float64) for name in runs[0]}


def replace_targets(rows, labels):
    return models.NeuralRows(rows.numeric, labels, rows.category, rows.lengths)


def neural_run(architecture, splits, rel, sessions):
    start = perf_counter()
    if architecture == "mlp":
        rows = tuple(models.NeuralRows(x, y) for x, y in models.tabular_inputs(splits))
        tier = "current_plus_stats"
    else:
        rows = models.sequence_inputs(splits, sessions, models.MAX_PREFIX)
        tier = "full_prefix_seq"
    rel_rows = tuple(replace_targets(row, y) for row, y in zip(rows[:2], rel))
    prepare_seconds = perf_counter() - start
    runs, predictions = {}, []
    test_y = splits[2][1]
    for seed in SEEDS:
        print(f"{architecture}: seed {seed}", flush=True)
        scores, timings = {}, {}
        for name, mode, training in (("original", "unified", rows[:2]), ("relative", "unified", rel_rows),
                                     ("independent", "independent_exit", rows[:2])):
            start = perf_counter()
            model, info = models.fit_neural(architecture, mode, *training, seed=seed, max_epochs=EPOCHS)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            test = models.predict_neural(model, rows[2])
            timings[name] = {**info, "fit_seconds": fit_seconds, "test_inference_seconds": perf_counter() - start}
            scores[name] = test[:, EXIT].copy() if mode == "unified" else test
        predictions.append(scores)
        runs[str(seed)] = {"ap": ap_points(test_y, scores), "timings": timings}
    return {"tier": tier, "input_prepare_seconds": prepare_seconds, "seeds": runs,
            "training_seed_fluctuation": seed_statistics([row["ap"] for row in runs.values()]),
            "paired_ap_seed_42": score_comparison(test_y, sessions[2], predictions[0]),
            "paired_ap_seed_average_predictions": score_comparison(
                test_y, sessions[2], average_predictions(predictions),
            )}


def main():
    start = perf_counter()
    torch.set_num_threads(models.THREADS)
    data, counts = uci.load_data(uci.download_data())
    data, exclusions = uci.exclude_cross_month_sessions(data)
    x = uci.prefix_features(data)
    splits, split_counts = uci.split_data(data, x, uci.next_category(data))
    audit = uci.audit_prefixes(data, x)
    truncation = tiers.truncation(splits)
    arrays = tuple(splits.values())
    sessions = tuple(data.loc[part.index, "session_id"].to_numpy() for part, _ in arrays)
    rel = relative_targets(arrays)
    result = {
        "data": counts, "cross_month_exclusions": exclusions, "formal_splits": split_counts,
        "leakage_audit": audit, "full_prefix_truncation": truncation,
        "relative_round_trip_exact_rows": dict(zip(splits, map(len, rel))), "class_weight": None,
        "features": uci.FEATURES, "seeds": SEEDS,
        "software": {"lightgbm": lightgbm.__version__, "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__, "pytorch": torch.__version__},
        "lightgbm": MODEL,
        "neural": {"device": "cpu", "threads": models.THREADS, "max_len": models.MAX_PREFIX,
                   "batch_size": models.BATCH_SIZE, "max_epochs": EPOCHS, "patience": models.PATIENCE},
        "policies": {
            "scope": "Exploratory on the previously evaluated UCI test sessions, with fixed train-only preprocessing.",
            "classical_scheme_cells": "A Unified Exit + Unified continue; B Independent Exit + Unified continue; "
                                      "C Unified Exit + Independent continue; D both Independent. Decode before "
                                      "choosing shared A/C and B/D thresholds on original-label validation Macro-F1.",
            "uncertainty": "Seed SD is descriptive population SD across five fixed seeds. Test uncertainty uses "
                           "1000 paired session bootstrap resamples conditional on the fitted models, on seed 42 "
                           "and on arithmetic mean row-level Exit scores across seeds, not on mean seed AP.",
            "fpr": "Test operating point at the highest threshold giving at least 50% recall, keeping ties.",
            "timing": "CPU wall seconds per head: fit includes early stopping when applicable; batch test inference "
                      "excludes validation prediction and input preparation. Classical relative decoding timed separately.",
        },
        "classical_architectures": {name: classical_run(name, arrays, rel, sessions[2]) for name in CLASSICAL},
        "neural_architectures": {name: neural_run(name, arrays, rel, sessions) for name in NEURAL},
    }
    result["wall_seconds"] = perf_counter() - start
    output = uci.ROOT / "results/formal_4scheme_and_5seed.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
