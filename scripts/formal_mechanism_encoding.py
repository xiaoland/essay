import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

if __package__:
    from . import formal_rees46 as rees, formal_rees46_extensions as ext, formal_uci as formal, pilot_rees46 as pilot
else:
    import formal_rees46 as rees
    import formal_rees46_extensions as ext
    import formal_uci as formal
    import pilot_rees46 as pilot


EXIT = formal.EXIT
CELLS = ("A", "B", "C", "D")


def remap(current, labels, k, inverse=False):
    current, labels = np.asarray(current), np.asarray(labels)
    if k < 1 or current.shape != labels.shape or not (
        ((current >= 1) & (current <= k)).all() and ((labels >= 0) & (labels <= k)).all()
    ):
        raise ValueError("Expected aligned labels in 0..K and current categories in 1..K")
    mapped = (current + labels - 2 if inverse else labels - current) % k + 1
    return np.where(labels == EXIT, EXIT, mapped)


def original_probabilities(current, relative, k):
    current = np.broadcast_to(np.asarray(current)[:, None], relative.shape)
    indices = remap(current, np.broadcast_to(np.arange(k + 1), relative.shape), k)
    return np.take_along_axis(relative, indices, axis=1)


def compare_ap(labels, clusters, unified_original, unified_relative, independent, resamples=1000):
    unique, groups = np.unique(clusters, return_inverse=True)
    n = len(unique)
    if not n or len(labels) != len(groups) or resamples < 1:
        raise ValueError("AP bootstrap needs aligned rows, clusters and at least one resample")
    actual = labels == EXIT
    vectors = (unified_original, unified_relative, independent)
    original, relative, binary = (float(average_precision_score(actual, score)) for score in vectors)
    prepared = [pilot.grouped_ap_inputs(actual, score, groups) for score in vectors]
    rng = np.random.default_rng(formal.uci.SEED)
    draws = np.empty((resamples, 3))
    for i in range(resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        orig, rel, indep = (pilot.weighted_ap(values, weights) for values in prepared)
        draws[i] = indep - orig, indep - rel, orig - rel
    ci = np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()
    return {
        "original": {"unified_exit_ap": original, "independent_exit_ap": binary,
                     "exit_ap_gain": binary - original, "gain_ci_95": ci[0]},
        "relative": {"unified_exit_ap": relative, "independent_exit_ap": binary,
                     "exit_ap_gain": binary - relative, "gain_ci_95": ci[1]},
        "gain_relative_minus_original": {"difference": original - relative, "ci_95": ci[2]},
        "bootstrap": {"resamples": resamples, "seed": formal.uci.SEED, "test_clusters": n},
    }


def fit_predictions(splits, classes, binary, relative=False):
    (x_train, y_train), (x_val, y_val), (x_test, _) = splits
    k = len(classes) - 1
    target = remap(x_train["category"], y_train, k) if relative else y_train
    continues = y_train != EXIT
    unified = formal.fit_model(x_train, target, None)
    category = formal.fit_model(x_train.loc[continues], target[continues], None)

    def predict(features):
        joint = rees.aligned_probabilities(unified, features, len(classes))
        conditional = category.predict(features)
        if relative:
            joint = original_probabilities(features["category"], joint, k)
            conditional = remap(features["category"], conditional, k, inverse=True)
        return joint, binary.predict_proba(features)[:, 1], conditional

    return formal.make_predictions(y_val, predict(x_val), predict(x_test), classes)


def encoding_experiment(splits, classes, clusters, cluster_unit):
    k = len(classes) - 1
    round_trip = {}
    for name, (features, labels) in zip(pilot.SPLITS, splits):
        current = features["category"]
        encoded = remap(current, labels, k)
        decoded = remap(current, encoded, k, inverse=True)
        if not np.array_equal(decoded, labels):
            raise AssertionError(f"Round trip failed on {name}")
        round_trip[name] = {"rows": len(labels), "exact_matches": len(labels)}
    x_train, y_train = splits[0]
    x_test, y_test = splits[2]
    binary = formal.fit_model(x_train, (y_train == EXIT).astype(int), None)
    original, relative = (fit_predictions(splits, classes, binary, variant) for variant in (False, True))
    if not np.array_equal(original[1]["B"], relative[1]["B"]):
        raise AssertionError("Independent Exit predictions must not change with encoding")
    report = compare_ap(y_test, clusters, original[1]["A"], relative[1]["A"], original[1]["B"])
    continues = y_test != EXIT
    stay = int(np.count_nonzero(continues & (y_test == x_test["category"].to_numpy())))
    report.update(
        round_trip=round_trip, cluster_unit=cluster_unit, test_continue_rows=int(continues.sum()),
        test_stay_same_rows=stay, test_stay_same_rate=stay / int(continues.sum()),
    )
    for name, (predictions, _, thresholds) in zip(("original", "relative"), (original, relative)):
        report[name].update(thresholds=thresholds, macro_f1={
            cell: float(f1_score(y_test, predictions[cell], labels=classes, average="macro", zero_division=0))
            for cell in CELLS
        })
    return report, original


def stage2_errors(labels, predictions, class_names):
    result = ext.category_errors(labels, predictions, class_names)
    classes = np.arange(len(class_names))
    for cell in ("B", "D"):
        confusion = confusion_matrix(labels, predictions[cell], labels=classes)
        for cls, row in enumerate(result["classes"]):
            key = cell.lower()
            row[f"predicted_count_{key}"] = int(confusion[:, cls].sum())
            row[f"true_positive_count_{key}"] = int(confusion[cls, cls])
            row[f"confusion_counts_{key}"] = {
                name: int(count) for name, count in zip(class_names, confusion[cls])
            }
            if cls == EXIT:
                target = int(confusion[cls, 1:].argmax()) + 1
                count = int(confusion[cls, target])
                row[f"top_confusion_{key}"] = {"target": class_names[target], "count": count} if count else None
    return result


def uci_experiment():
    uci = formal.uci
    data, _ = uci.load_data(uci.download_data())
    data, _ = uci.exclude_cross_month_sessions(data)
    features = uci.prefix_features(data)
    splits, counts = uci.split_data(data, features, uci.next_category(data))
    ordered = tuple(splits[name] for name in pilot.SPLITS)
    cluster = data.loc[ordered[2][0].index, "session_id"].to_numpy()
    report, _ = encoding_experiment(ordered, uci.CLASSES, cluster, "session_id")
    return {**report, "splits": counts}


def rees_experiments():
    events, cohort = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
    interactions, _ = pilot.merge_interactions(events)
    del events
    data, _ = pilot.reconstruct_sessions(interactions, 60)
    del interactions
    train_mask, test_mask = data["split"].eq(0), data["split"].eq(2)
    vocab = pilot.category_vocab(data.loc[train_mask, "level1"])
    class_names = ["Exit", *sorted(vocab, key=vocab.get)]
    classes = np.arange(len(class_names))
    features, labels = ext.category_data(data, vocab)
    train, validation, test = ext.task_splits(data, features, labels)
    cluster = data.loc[test_mask, "user_id"].to_numpy()
    train_users = data.loc[train_mask, "user_id"].nunique()
    del data, features, labels
    print("REES46 original vs relative encoding (bucket 1)", flush=True)
    encoding, (predictions, _, thresholds) = encoding_experiment(
        (train, validation, test), classes, cluster, "user_id",
    )
    encoding.update(cohort=cohort, category_vocab=vocab)
    scales = {}

    def record(buckets, predictions, thresholds):
        scales[f"{len(buckets)}x"] = {
            "train_buckets": list(buckets), "train_interactions": len(train[1]), "train_users": train_users,
            "validation_interactions": len(validation[1]), "test_interactions": len(test[1]),
            "tau_S": thresholds["tau_S"]["threshold"],
            **stage2_errors(test[1], predictions, class_names),
        }

    buckets = [1]
    record(buckets, predictions, thresholds)
    for bucket, extra, extra_users in ext.additional_training(rees.CANDIDATE, (2, 3, 4), vocab):
        buckets.append(bucket)
        train = pd.concat((train[0], extra[0]), ignore_index=True), np.concatenate((train[1], extra[1]))
        train_users += extra_users
        print(f"REES46 stage-2 diagnosis {len(buckets)}x ({len(train[1]):,} training interactions)", flush=True)
        predictions, _, thresholds = ext.fit_factorial(train, validation, test, classes, None)
        record(buckets, predictions, thresholds)
    return encoding, scales


def main():
    print("UCI original vs relative encoding", flush=True)
    uci = uci_experiment()
    rees46, diagnosis = rees_experiments()
    result = {
        "policy": {
            "class_weight": None,
            "relative_labels": "Exit=0; STAY_SAME=1; otherwise 1 plus cyclic offset in the formal category-code order.",
            "thresholds": "Decode conditional predictions before shared validation threshold tuning and test evaluation.",
            "bootstrap": "Paired percentile cluster bootstrap with the same draws for both gains and their difference.",
            "scaling": "Original encoding. Freeze bucket-1 validation, test and training vocabulary; add only training rows.",
        },
        "encoding_comparison": {"uci": uci, "rees46": rees46},
        "rees46_stage2_diagnosis": diagnosis,
    }
    output = rees.ROOT / "results/formal_mechanism_encoding.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
