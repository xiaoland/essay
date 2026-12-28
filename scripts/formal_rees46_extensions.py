import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix

if __package__:
    from . import formal_rees46 as rees, formal_uci as formal, pilot_rees46 as pilot, sample_rees46 as sampler
else:
    import formal_rees46 as rees
    import formal_uci as formal
    import pilot_rees46 as pilot
    import sample_rees46 as sampler


EXIT = formal.EXIT
RECALL_TARGETS = (0.20, 0.30, 0.50, 0.70)
ACTIONS = ("Exit", "view", "cart", "purchase")


def recall_operating_points(labels, scores, targets=RECALL_TARGETS):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Recall analysis requires aligned 1-D labels and finite scores")
    actual_exit = labels == EXIT
    positives = int(actual_exit.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Recall analysis requires both exits and continuations")
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ends = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    tp = actual_exit[order].cumsum()[ends]
    recall = tp / positives
    points = []
    for target in targets:
        if not 0 < target <= 1:
            raise ValueError("Recall targets must be in (0, 1]")
        i = np.searchsorted(recall, target)
        selected = int(ends[i]) + 1
        fp = selected - int(tp[i])
        points.append({
            "target_recall": target, "threshold": float(ordered_scores[ends[i]]),
            "recall": float(recall[i]), "precision": float(tp[i] / selected),
            "fpr": fp / negatives, "fp_count": fp, "tp_count": int(tp[i]),
        })
    return points


def recall_analysis(labels, unified, independent):
    return {
        "actual_exit": int(np.count_nonzero(labels == EXIT)),
        "actual_continue": int(np.count_nonzero(labels != EXIT)),
        "unified": recall_operating_points(labels, unified),
        "independent": recall_operating_points(labels, independent),
    }


def category_errors(labels, predictions, class_names):
    classes = np.arange(len(class_names))
    matrices = {cell: confusion_matrix(labels, predictions[cell], labels=classes) for cell in ("B", "D")}
    support = matrices["B"].sum(axis=1)
    f1 = {}
    for cell, matrix in matrices.items():
        denominator = support + matrix.sum(axis=0)
        f1[cell] = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(len(classes)), where=denominator != 0)

    def top_confusion(matrix, cls):
        if cls == EXIT:
            return None
        errors = matrix[cls].copy()
        errors[cls] = 0
        target = errors.argmax()
        return {"target": class_names[target], "count": int(errors[target])} if errors[target] else None

    rows = []
    for cls, name in enumerate(class_names):
        delta = float(f1["D"][cls] - f1["B"][cls])
        rows.append({
            "class": name, "support": int(support[cls]), "f1_b": float(f1["B"][cls]), "f1_d": float(f1["D"][cls]),
            "f1_difference_d_minus_b": delta, "macro_f1_contribution": delta / len(classes),
            "top_confusion_b": top_confusion(matrices["B"], cls),
            "top_confusion_d": top_confusion(matrices["D"], cls),
        })
    return {"macro_f1_difference_d_minus_b": float((f1["D"] - f1["B"]).mean()), "classes": rows}


def fit_exit_heads(train, class_weight):
    x_train, y_train = train
    unified = formal.fit_model(x_train, y_train, class_weight)
    independent = formal.fit_model(x_train, (y_train == EXIT).astype(int), class_weight)
    return unified, independent


def fit_factorial(train, validation, test, classes, class_weight):
    x_train, y_train = train
    x_val, y_val = validation
    x_test, _ = test
    unified, independent_exit = fit_exit_heads(train, class_weight)
    continues = y_train != EXIT
    independent_category = formal.fit_model(x_train.loc[continues], y_train[continues], class_weight)

    def predict(features):
        return (
            rees.aligned_probabilities(unified, features, len(classes)),
            independent_exit.predict_proba(features)[:, 1],
            independent_category.predict(features),
        )

    return formal.make_predictions(y_val, predict(x_val), predict(x_test), classes)


def uci_recall_analysis():
    uci = formal.uci
    data, _ = uci.load_data(uci.download_data())
    data, _ = uci.exclude_cross_month_sessions(data)
    splits, _ = uci.split_data(data, uci.prefix_features(data), uci.next_category(data))
    x_test, y_test = splits["test"]
    results = {}
    for mode, weight in formal.WEIGHTS.items():
        unified, independent = fit_exit_heads(splits["train"], weight)
        results[mode] = recall_analysis(y_test, unified.predict_proba(x_test)[:, EXIT], independent.predict_proba(x_test)[:, 1])
    return results


def current_action(data):
    return np.select([data["has_purchase"], data["has_cart"]], [3, 2], default=1)


def next_action(data, actions):
    return pd.Series(actions, index=data.index).groupby(data["session_id"], sort=False).shift(
        -1, fill_value=EXIT,
    ).to_numpy()


def task_splits(data, features, labels):
    return tuple((features.loc[mask], labels[mask]) for mask in (data["split"].eq(i) for i in range(3)))


def evaluate_action(splits, train_actions, test_actions, test_users, class_weight):
    classes = np.arange(len(ACTIONS))
    predictions, scores, thresholds = fit_factorial(*splits, classes, class_weight)
    y_train, y_test = splits[0][1], splits[2][1]
    markov = formal.uci.markov_probabilities(train_actions, y_train, test_actions, classes)
    predictions = {"markov": markov.argmax(axis=1), **predictions}
    scores["markov"] = markov[:, EXIT]
    metrics = {
        cell: {**formal.uci.evaluate(y_test, pred, scores[cell], classes),
               **formal.binary_calibration(y_test, scores[cell])}
        for cell, pred in predictions.items()
    }
    return {
        "class_weight": class_weight, "thresholds": thresholds, "models": metrics,
        "paired_user_bootstrap": rees.bootstrap_factorial(
            y_test, test_users, predictions, scores["A"], scores["B"], len(classes),
        ),
    }


def category_data(data, vocab):
    data = data.assign(category=pilot.map_categories(data["level1"], vocab))
    return pilot.prefix_features(data), pilot.target_labels(data).to_numpy()


def additional_training(candidate_path, buckets, vocab):
    parts = {bucket: [] for bucket in buckets}
    for batch in pq.ParquetFile(candidate_path).iter_batches():
        ids = batch.column("user_id")
        if ids.null_count:
            raise ValueError("Missing user ID in candidate sample")
        memberships = sampler.bucket_users(ids.to_numpy())
        for bucket, batches in parts.items():
            selected = batch.filter(pa.array(memberships == bucket))
            if selected.num_rows:
                batches.append(selected)

    for bucket, batches in parts.items():
        if not batches:
            raise ValueError(f"No bucket-{bucket} rows found")
        events = pa.Table.from_batches(batches).to_pandas()
        interactions, _ = pilot.merge_interactions(events)
        data, _ = pilot.reconstruct_sessions(interactions, 60)
        train = data.loc[data["split"].eq(0)]
        if train.empty:
            raise ValueError(f"No bucket-{bucket} training interactions found")
        yield bucket, category_data(train, vocab), train["user_id"].nunique()


def scaling_result(train, validation, test, train_users, test_users, buckets, predictions, scores, thresholds, classes):
    _, y_test = test
    metrics = {
        cell: formal.uci.evaluate(y_test, predictions[cell], scores[cell], classes)
        for cell in ("A", "B", "C", "D")
    }
    bootstrap = pilot.bootstrap_exit_ap(y_test, test_users, scores["A"], scores["B"])
    return {
        "train_buckets": list(buckets), "train_interactions": len(train[1]), "train_users": train_users,
        "validation_interactions": len(validation[1]), "test_interactions": len(y_test),
        "thresholds": thresholds, "unified_exit_ap": metrics["A"]["exit_ap"],
        "independent_exit_ap": metrics["B"]["exit_ap"], "paired_user_exit_ap_bootstrap": bootstrap,
        "macro_f1": {cell: row["macro_f1"] for cell, row in metrics.items()},
        "macro_f1_differences": {
            f"{a} - {b}": metrics[a]["macro_f1"] - metrics[b]["macro_f1"]
            for a, b in (("B", "A"), ("D", "B"), ("D", "A"))
        },
    }


def rees_analyses(result):
    events, cohort = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
    interactions, quality = pilot.merge_interactions(events)
    del events
    data, exclusions = pilot.reconstruct_sessions(interactions, 60)
    del interactions
    train_mask, test_mask = data["split"].eq(0), data["split"].eq(2)
    test_users = data.loc[test_mask, "user_id"].to_numpy()
    train_users = data.loc[train_mask, "user_id"].nunique()
    vocab = pilot.category_vocab(data.loc[train_mask, "level1"])
    class_names = ["Exit", *vocab]
    classes = np.arange(len(class_names))
    features, labels = category_data(data, vocab)
    train, validation, test = task_splits(data, features, labels)
    actions = current_action(data)
    action_splits = task_splits(data, features, next_action(data, actions))
    result["rees46_protocol"] = {
        "cohort": cohort, "data_quality": quality, "sessionization": exclusions, "gap_minutes": 60,
        "split_boundaries_utc": [boundary.isoformat() for boundary in pilot.BOUNDARIES],
        "category_vocab": vocab, "validation_bucket": 1, "test_bucket": 1,
        "validation_users": data.loc[data["split"].eq(1), "user_id"].nunique(),
        "test_users": int(np.unique(test_users).size),
    }
    result["next_action"]["test_support"] = {
        name: int((action_splits[2][1] == i).sum()) for i, name in enumerate(ACTIONS)
    }
    for mode, weight in formal.WEIGHTS.items():
        print(f"REES46 category {mode} (bucket 1)", flush=True)
        predictions, scores, thresholds = fit_factorial(train, validation, test, classes, weight)
        result["multi_recall_fpr"]["rees46"][mode] = recall_analysis(test[1], scores["A"], scores["B"])
        if mode == "unweighted":
            result["category_error_decomposition"] = {
                "tau_S": thresholds["tau_S"]["threshold"], **category_errors(test[1], predictions, class_names),
            }
            result["training_size_scaling"]["scales"]["1x"] = scaling_result(
                train, validation, test, train_users, test_users, [1], predictions, scores, thresholds, classes,
            )
        print(f"REES46 next action {mode}", flush=True)
        result["next_action"]["weights"][mode] = evaluate_action(
            action_splits, actions[train_mask], actions[test_mask], test_users, weight,
        )

    del data, features, labels, action_splits
    buckets = [1]
    for bucket, extra, extra_users in additional_training(rees.CANDIDATE, (2, 3, 4), vocab):
        buckets.append(bucket)
        train = pd.concat((train[0], extra[0]), ignore_index=True), np.concatenate((train[1], extra[1]))
        train_users += extra_users
        scale = f"{len(buckets)}x"
        print(f"REES46 scaling {scale}: {len(train[1]):,} training interactions", flush=True)
        predictions, scores, thresholds = fit_factorial(train, validation, test, classes, None)
        result["training_size_scaling"]["scales"][scale] = scaling_result(
            train, validation, test, train_users, test_users, buckets, predictions, scores, thresholds, classes,
        )


def main():
    print("UCI exact recall operating points", flush=True)
    result = {
        "multi_recall_fpr": {
            "policy": "On test, select the highest threshold with achievable recall at or above target. "
                      "Predict Exit for score >= threshold, including whole score ties. Descriptive, not deployment thresholds.",
            "uci": uci_recall_analysis(), "rees46": {},
        },
        "next_action": {
            "classes": list(ACTIONS), "current_action_priority": ["purchase", "cart", "view"],
            "policy": "Keep the same prefix features as next-category. Markov conditions on current action.",
            "weights": {},
        },
        "training_size_scaling": {
            "policy": "Sessionize each user before selecting periods. Append October 1–21 training rows only. "
                      "Freeze the bucket-1 training vocabulary, bucket-1 validation/test rows, and class weighting (none). "
                      "Retune thresholds on the fixed validation set at each scale.",
            "scales": {},
        },
    }
    rees_analyses(result)
    output = rees.ROOT / "results/formal_rees46_extensions.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
