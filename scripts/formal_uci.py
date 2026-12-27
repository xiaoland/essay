import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

if __package__:
    from . import pilot_uci as uci
else:
    import pilot_uci as uci


WEIGHTS = {"unweighted": None, "balanced": "balanced"}
DEPTHS = (("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, np.inf))
CONTRASTS = (
    ("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"), ("D", "A"), ("D_indiv", "A_indiv"),
)
EXIT = uci.EXIT
N_CLASSES = len(uci.CLASSES)


def fit_model(features, labels, class_weight):
    model = LGBMClassifier(**{**uci.MODEL_PARAMS, "class_weight": class_weight})
    return model.fit(features, labels, categorical_feature=["category"])


def tune_joint_threshold(labels, scores, category_predictions, classes=uci.CLASSES):
    if not len(labels) or not category_predictions:
        raise ValueError("Threshold tuning requires validation rows and category predictions")
    order = np.argsort(-scores, kind="stable")
    truth, ordered_scores = labels[order], scores[order]
    ends = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    thresholds = np.r_[np.nextafter(ordered_scores[0], np.inf), ordered_scores[ends]]
    curves = {}
    for name, category in category_predictions.items():
        predicted = category[order]
        f1 = []
        for cls in classes:
            actual = truth == cls
            before = predicted == cls
            change = np.ones(len(truth), dtype=int) if cls == EXIT else -before.astype(int)
            predicted_counts = before.sum() + np.r_[0, np.cumsum(change)[ends]]
            true_positives = (before & actual).sum() + np.r_[0, np.cumsum(change * actual)[ends]]
            denominator = actual.sum() + predicted_counts
            f1.append(np.divide(2 * true_positives, denominator, out=np.zeros(len(denominator)), where=denominator > 0))
        curves[name] = np.mean(f1, axis=0)
    objective = np.mean(list(curves.values()), axis=0)
    best = int(objective.argmax())
    return {
        "threshold": float(thresholds[best]),
        "validation_mean_macro_f1": float(objective[best]),
        "validation_macro_f1_by_cell": {name: float(curve[best]) for name, curve in curves.items()},
    }


def make_predictions(y_val, val, test, classes=uci.CLASSES):
    unified_val, independent_exit_val, independent_category_val = val
    unified_test, independent_exit_test, independent_category_test = test
    unified_category_val = unified_val[:, 1:].argmax(axis=1) + 1
    unified_category_test = unified_test[:, 1:].argmax(axis=1) + 1
    thresholds = {
        "tau_U": tune_joint_threshold(
            y_val, unified_val[:, EXIT], {"A": unified_category_val, "C": independent_category_val}, classes,
        ),
        "tau_S": tune_joint_threshold(
            y_val, independent_exit_val, {"B": unified_category_val, "D": independent_category_val}, classes,
        ),
        "A_indiv": tune_joint_threshold(y_val, unified_val[:, EXIT], {"A_indiv": unified_category_val}, classes),
        "D_indiv": tune_joint_threshold(y_val, independent_exit_val, {"D_indiv": independent_category_val}, classes),
    }
    scores_by_cell = {
        "unified_argmax": unified_test[:, EXIT],
        "A": unified_test[:, EXIT], "C": unified_test[:, EXIT], "A_indiv": unified_test[:, EXIT],
        "B": independent_exit_test, "D": independent_exit_test, "D_indiv": independent_exit_test,
    }
    category_by_cell = {
        "A": unified_category_test, "B": unified_category_test, "A_indiv": unified_category_test,
        "C": independent_category_test, "D": independent_category_test, "D_indiv": independent_category_test,
    }
    threshold_by_cell = {
        "A": "tau_U", "C": "tau_U", "B": "tau_S", "D": "tau_S",
        "A_indiv": "A_indiv", "D_indiv": "D_indiv",
    }
    predictions = {"unified_argmax": unified_test.argmax(axis=1)}
    for name, key in threshold_by_cell.items():
        predictions[name] = uci.apply_threshold(
            scores_by_cell[name], category_by_cell[name], thresholds[key]["threshold"],
        )
    return predictions, scores_by_cell, thresholds


def binary_calibration(labels, scores, bins=10):
    actual = np.asarray(labels) == EXIT
    scores = np.asarray(scores)
    if not len(actual) or bins < 1:
        raise ValueError("Calibration requires test rows and at least one bin")
    upper_edges = np.arange(1, bins) / bins
    indices = np.searchsorted(upper_edges, scores, side="right")
    residuals = np.bincount(indices, weights=actual - scores, minlength=bins)
    return {
        "exit_brier": float(np.mean((actual - scores) ** 2)),
        "exit_ece": float(np.abs(residuals).sum() / len(actual)),
    }


def pr_coordinates(labels, scores, points=101):
    precision, recall, _ = precision_recall_curve(labels == EXIT, scores)
    grid = np.linspace(0, 1, points)
    ascending = recall[::-1]
    indices = np.searchsorted(ascending, grid, side="left")
    return {
        "recall_grid": grid.tolist(),
        "recall": ascending[indices].tolist(),
        "precision": precision[::-1][indices].tolist(),
    }


def benchmark(splits):
    x_train, y_train = splits["train"]
    x_val, y_val = splits["validation"]
    x_test, y_test = splits["test"]
    x_train = pd.concat([x_train, x_val])
    y_train = np.r_[y_train, y_val]
    markov = uci.markov_probabilities(x_train["category"], y_train, x_test["category"])

    def benchmark_metrics(probabilities):
        preds = probabilities.argmax(axis=1)
        metrics = uci.evaluate(y_test, preds, probabilities[:, EXIT])
        del metrics["continue_breakdown"]
        return {**metrics, "accuracy": float(np.mean(preds == y_test))}

    return {
        "train_months": [4, 5, 6],
        "test_months": [7, 8],
        "train_clicks": len(y_train),
        "test_clicks": len(y_test),
        "markov": benchmark_metrics(markov),
        "unified_argmax": {
            name: benchmark_metrics(fit_model(x_train, y_train, weight).predict_proba(x_test))
            for name, weight in WEIGHTS.items()
        },
    }


def macro_f1_from_counts(confusion):
    denominators = confusion.sum(axis=0) + confusion.sum(axis=1)
    return float(np.divide(
        2 * confusion.diagonal(), denominators, out=np.zeros(N_CLASSES), where=denominators != 0,
    ).mean())


def paired_bootstrap(labels, sessions, predictions, unified_exit, independent_exit, resamples=1000):
    unique_sessions, groups = np.unique(sessions, return_inverse=True)
    n = len(unique_sessions)
    if not n or resamples < 1:
        raise ValueError("Bootstrap requires test sessions and at least one resample")
    is_exit = labels == EXIT
    relevant = dict.fromkeys(name for pair in CONTRASTS for name in pair)
    cells = {name: labels * N_CLASSES + predictions[name] for name in relevant}

    def differences(weights=None):
        macro_f1 = {
            name: macro_f1_from_counts(
                np.bincount(cell, weights=weights, minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES),
            )
            for name, cell in cells.items()
        }
        return [
            average_precision_score(is_exit, independent_exit, sample_weight=weights)
            - average_precision_score(is_exit, unified_exit, sample_weight=weights),
            *(macro_f1[a] - macro_f1[b] for a, b in CONTRASTS),
        ]

    rng = np.random.default_rng(uci.SEED)
    draws = np.empty((resamples, 1 + len(CONTRASTS)))
    for i in range(resamples):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        draws[i] = differences(counts[groups])
    bounds = np.percentile(draws, [2.5, 97.5], axis=0).T
    estimates = [
        {"difference": float(point), "ci_95": interval.tolist()}
        for point, interval in zip(differences(), bounds)
    ]
    return {
        "resamples": resamples,
        "seed": uci.SEED,
        "test_sessions": n,
        "exit_ap_independent_minus_unified": estimates[0],
        "macro_f1_differences": {f"{a} - {b}": estimate for (a, b), estimate in zip(CONTRASTS, estimates[1:])},
    }


def subgroup_metrics(group, labels, predictions, unified_exit, independent_exit):
    n = int(group.sum())
    is_exit = labels[group] == EXIT
    has_exits = is_exit.any()
    ap_u = float(average_precision_score(is_exit, unified_exit[group])) if has_exits else None
    ap_s = float(average_precision_score(is_exit, independent_exit[group])) if has_exits else None
    actual_continue = group & (labels != EXIT)
    conditional = {}
    for a, b in (("A", "C"), ("B", "D")):
        rows = actual_continue & (predictions[a] != EXIT)
        if not np.array_equal(rows, actual_continue & (predictions[b] != EXIT)):
            raise AssertionError(f"Cells {a} and {b} have different continue decisions")
        conditional[f"{a} vs {b}"] = {
            "actual_and_predicted_continue": int(rows.sum()),
            a: float(np.mean(labels[rows] == predictions[a][rows])) if rows.any() else None,
            b: float(np.mean(labels[rows] == predictions[b][rows])) if rows.any() else None,
        }
    return {
        "samples": n,
        "exit_rate": float(is_exit.mean()) if n else None,
        "unified_exit_ap": ap_u,
        "independent_exit_ap": ap_s,
        "exit_ap_difference": ap_s - ap_u if has_exits else None,
        "conditional_category_accuracy": conditional,
    }


def depth_analysis(depth, labels, predictions, unified_exit, independent_exit):
    return {
        name: subgroup_metrics((depth >= low) & (depth <= high), labels, predictions, unified_exit, independent_exit)
        for name, low, high in DEPTHS
    }


def factorial(splits, test_sessions, class_weight):
    x_train, y_train = splits["train"]
    x_val, y_val = splits["validation"]
    x_test, y_test = splits["test"]
    unified = fit_model(x_train, y_train, class_weight)
    is_exit = y_train == EXIT
    independent_exit = fit_model(x_train, is_exit.astype(int), class_weight)
    independent_category = fit_model(x_train.loc[~is_exit], y_train[~is_exit], class_weight)

    def predict(x):
        return unified.predict_proba(x), independent_exit.predict_proba(x)[:, 1], independent_category.predict(x)

    predictions, scores, thresholds = make_predictions(y_val, predict(x_val), predict(x_test))
    markov = uci.markov_probabilities(x_train["category"], y_train, x_test["category"])
    predictions = {"markov": markov.argmax(axis=1), **predictions}
    scores["markov"] = markov[:, EXIT]
    metrics = {
        name: {**uci.evaluate(y_test, pred, scores[name]), **binary_calibration(y_test, scores[name])}
        for name, pred in predictions.items()
    }
    bootstrap = paired_bootstrap(y_test, test_sessions, predictions, scores["A"], scores["B"])
    depth = depth_analysis(x_test["interaction_count"].to_numpy(), y_test, predictions, scores["A"], scores["B"])
    return {
        "class_weight": class_weight, "thresholds": thresholds, "models": metrics,
        "paired_session_bootstrap": bootstrap, "browsing_depth": depth,
        "pr_curves": {name: pr_coordinates(y_test, scores[cell]) for name, cell in (("unified", "A"), ("independent", "B"))},
    }


def print_summary(result):
    baseline = result["benchmark_replication"]
    print("Benchmark (April–June train, July–August test)")
    for name, row in {"markov": baseline["markov"], **baseline["unified_argmax"]}.items():
        print(f"  {name:<12} accuracy={row['accuracy']:.4f} macro-F1={row['macro_f1']:.4f} Exit AP={row['exit_ap']:.4f}")
    for name, run in result["factorial"].items():
        print(f"Factorial ({name})")
        for model, row in run["models"].items():
            print(f"  {model:<14} Exit AP={row['exit_ap']:.4f} Exit F1={row['exit_f1']:.4f} "
                  f"Macro-F1={row['macro_f1']:.4f} Brier={row['exit_brier']:.4f} ECE={row['exit_ece']:.4f}")
        boot = run["paired_session_bootstrap"]
        comparisons = {"Exit AP (independent - unified)": boot["exit_ap_independent_minus_unified"],
                       **{f"Macro-F1 {key}": val for key, val in boot["macro_f1_differences"].items()}}
        for contrast, delta in comparisons.items():
            lo, hi = delta["ci_95"]
            print(f"  {contrast}: {delta['difference']:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}])")
        print("  Exit AP difference by depth: " + ", ".join(
            f"{name}: {row['exit_ap_difference']:+.4f}" if row["exit_ap_difference"] is not None else f"{name}: n/a"
            for name, row in run["browsing_depth"].items()
        ))


def main():
    data, counts = uci.load_data(uci.download_data())
    data, exclusions = uci.exclude_cross_month_sessions(data)
    features = uci.prefix_features(data)
    audit = uci.audit_prefixes(data, features)
    splits, dates = uci.split_data(data, features, uci.next_category(data))
    test_sessions = data.loc[splits["test"][0].index, "session_id"].to_numpy()
    result = {
        "data": counts,
        "cross_month_exclusions": exclusions,
        "features": uci.FEATURES,
        "leakage_audit": audit,
        "formal_splits": dates,
        "primary_class_weighting": "unweighted",
        "lightgbm_parameters_except_class_weight": {k: v for k, v in uci.MODEL_PARAMS.items() if k != "class_weight"},
        "threshold_policy": "Maximize mean validation Macro-F1 of cells sharing an Exit score; highest threshold breaks ties.",
        "calibration_policy": "Raw Exit probability; ECE uses 10 equal-width bins.",
        "pr_curve_policy": "Use the first empirical PR point at or above each recall grid value.",
        "benchmark_replication": benchmark(splits),
        "factorial": {},
    }
    for name, weight in WEIGHTS.items():
        print(f"Running {name} factorial", flush=True)
        result["factorial"][name] = factorial(splits, test_sessions, weight)
    output = Path(__file__).resolve().parents[1] / "results/formal_uci.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
