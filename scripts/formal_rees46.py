import json
import resource
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score

if __package__:
    from . import formal_uci as formal, pilot_rees46 as pilot, sample_rees46 as sampler
    from .formal_uci import pr_coordinates
else:
    import formal_uci as formal
    import pilot_rees46 as pilot
    import sample_rees46 as sampler
    from formal_uci import pr_coordinates


ROOT = pilot.ROOT
CANDIDATE = ROOT / "data/processed/rees46_2to5pct.parquet"
PILOT = pilot.INPUT
EXIT = formal.EXIT
SEED = formal.uci.SEED
CUTOFFS = (5, 10, 20)
RANK_CONTRASTS = (
    ("IndepExit", "UnifExit"), ("DirectNP", "IndepExit"), ("DirectNP", "UnifExit"), ("Hybrid", "DirectNP"),
)


def load_cohort(candidate_path, pilot_path):
    parts = []
    candidate_data = pq.ParquetFile(candidate_path)
    for batch in candidate_data.iter_batches():
        users = batch.column("user_id")
        if users.null_count:
            raise ValueError("Missing user ID in candidate sample")
        bucket = sampler.bucket_users(users.to_numpy())
        parts.append(batch.filter(pa.array(bucket == 1)))
    if not any(part.num_rows for part in parts):
        raise ValueError("No bucket-1 rows found")
    fresh = pa.Table.from_batches(parts).to_pandas()
    fresh_users = fresh["user_id"].unique()
    pilot_users = pd.read_parquet(pilot_path, columns=["user_id"])["user_id"]
    if pilot_users.isna().any():
        raise ValueError("Missing user ID in pilot sample")
    pilot_users = pilot_users.unique()
    overlap = np.intersect1d(fresh_users, pilot_users)
    if len(overlap):
        raise AssertionError(f"Formal and pilot cohorts overlap by {len(overlap)} users")
    if not (sampler.bucket_users(pilot_users) == 0).all():
        raise ValueError("Pilot sample contains users outside bucket 0")
    return fresh, {
        "bucket": 1, "raw_rows": len(fresh), "unique_users": len(fresh_users),
        "pilot_bucket": 0, "pilot_unique_users": len(pilot_users), "overlapping_users": len(overlap),
    }


def aligned_probabilities(model, features, n_classes):
    probabilities = np.zeros((len(features), n_classes))
    probabilities[:, model.classes_.astype(int)] = model.predict_proba(features)
    return probabilities


def contrast_points(metrics):
    return {
        "exit_ap_independent_minus_unified": metrics["B"]["exit_ap"] - metrics["A"]["exit_ap"],
        "macro_f1_differences": {
            f"{a} - {b}": metrics[a]["macro_f1"] - metrics[b]["macro_f1"] for a, b in formal.CONTRASTS
        },
    }


def bootstrap_factorial(labels, users, predictions, unified, independent, n_classes, resamples=1000):
    unique, groups = np.unique(users, return_inverse=True)
    n_users = len(unique)
    if not n_users or resamples < 1:
        raise ValueError("Factorial bootstrap needs at least one test user and resample")
    is_exit = labels == EXIT
    ap_u = pilot.grouped_ap_inputs(is_exit, unified, groups)
    ap_s = pilot.grouped_ap_inputs(is_exit, independent, groups)
    cells = tuple(dict.fromkeys(name for pair in formal.CONTRASTS for name in pair))
    cell_lookup = {name: i for i, name in enumerate(cells)}
    left, right = np.array([(cell_lookup[a], cell_lookup[b]) for a, b in formal.CONTRASTS]).T
    confusion_groups = np.concatenate([
        i * n_classes**2 + labels * n_classes + predictions[name] for i, name in enumerate(cells)
    ])
    counts = csr_matrix(
        (np.ones(len(confusion_groups), dtype=np.int64), (confusion_groups, np.tile(groups, len(cells)))),
        shape=(len(cells) * n_classes**2, n_users),
    )

    def differences(weights):
        matrix = (counts @ weights).reshape(len(cells), n_classes, n_classes)
        denominator = matrix.sum(axis=1) + matrix.sum(axis=2)
        f1 = np.divide(
            2 * matrix.diagonal(axis1=1, axis2=2), denominator,
            out=np.zeros_like(denominator, dtype=float), where=denominator != 0,
        ).mean(axis=1)
        return [pilot.weighted_ap(ap_s, weights) - pilot.weighted_ap(ap_u, weights), *(f1[left] - f1[right])]

    rng = np.random.default_rng(SEED)
    draws = np.empty((resamples, 1 + len(formal.CONTRASTS)))
    for i in range(resamples):
        weights = np.bincount(rng.integers(n_users, size=n_users), minlength=n_users)
        draws[i] = differences(weights)
    pairs = zip(differences(np.ones(n_users, dtype=np.int64)), np.percentile(draws, [2.5, 97.5], axis=0).T)
    estimates = [{"difference": float(point), "ci_95": interval.tolist()} for point, interval in pairs]
    return {
        "test_users": n_users, "resamples": resamples, "seed": SEED,
        "exit_ap_independent_minus_unified": estimates[0],
        "macro_f1_differences": {f"{a} - {b}": row for (a, b), row in zip(formal.CONTRASTS, estimates[1:])},
    }


def action_analysis(features, labels, predictions, unified_exit, independent_exit):
    purchase = features["has_purchase"].to_numpy(dtype=bool)
    cart = features["has_cart"].to_numpy(dtype=bool) & ~purchase
    return {
        name: formal.subgroup_metrics(mask, labels, predictions, unified_exit, independent_exit)
        for name, mask in (("purchase", purchase), ("cart", cart), ("view", ~(purchase | cart)))
    }


def feature_gain(model):
    gains = model.booster_.feature_importance(importance_type="gain")
    return [
        {"feature": name, "gain": float(gain)}
        for name, gain in sorted(zip(model.booster_.feature_name(), gains), key=lambda pair: -pair[1])
    ]


def factorial(metadata, features, labels, carts, classes, class_weight, sensitivity=False):
    train, val, test = (metadata["split"].eq(i) for i in range(3))
    x_train, y_train = features.loc[train], labels.loc[train].to_numpy()
    x_val, y_val = features.loc[val], labels.loc[val].to_numpy()
    x_test, y_test = features.loc[test], labels.loc[test].to_numpy()
    continues = y_train != EXIT
    if any(len(np.unique(y == EXIT)) != 2 for y in (y_train, y_val, y_test)):
        raise ValueError("Each split must contain both exits and continuations")
    unified = formal.fit_model(x_train, y_train, class_weight)
    independent_exit = formal.fit_model(x_train, (~continues).astype(int), class_weight)
    independent_category = formal.fit_model(x_train.loc[continues], y_train[continues], class_weight)

    def predict(x):
        return (
            aligned_probabilities(unified, x, len(classes)),
            independent_exit.predict_proba(x)[:, 1],
            independent_category.predict(x),
        )

    val_scores, test_scores = predict(x_val), predict(x_test)
    predictions, scores, thresholds = formal.make_predictions(y_val, val_scores, test_scores, classes)
    if not sensitivity:
        markov = formal.uci.markov_probabilities(x_train["category"], y_train, x_test["category"], classes)
        predictions = {"markov": markov.argmax(axis=1), **predictions}
        scores["markov"] = markov[:, EXIT]
    metrics = {
        name: {**formal.uci.evaluate(y_test, pred, scores[name], classes), **formal.binary_calibration(y_test, scores[name])}
        for name, pred in predictions.items()
    }
    result = {"class_weight": class_weight, "thresholds": thresholds, "models": metrics}
    if sensitivity:
        return {**result, **contrast_points(metrics)}

    result["paired_user_bootstrap"] = bootstrap_factorial(
        y_test, metadata.loc[test, "user_id"].to_numpy(), predictions, scores["A"], scores["B"], len(classes),
    )
    result["pr_curves"] = {name: pr_coordinates(y_test, scores[cell]) for name, cell in (("unified", "A"), ("independent", "B"))}
    result["browsing_depth"] = formal.depth_analysis(
        x_test["interaction_count"].to_numpy(), y_test, predictions, scores["A"], scores["B"],
    )
    result["current_action"] = action_analysis(x_test, y_test, predictions, scores["A"], scores["B"])
    result["first_cart"], direct = first_cart_evaluation(
        metadata, features, labels, carts, val, test, val_scores, test_scores, class_weight,
    )
    result["feature_importance_gain"] = {
        "independent_exit": feature_gain(independent_exit), "direct_non_purchase": feature_gain(direct),
    }
    return result


def select_hybrid_alpha(labels, direct, independent):
    if not len(labels):
        raise ValueError("Hybrid tuning requires eligible validation first-cart sessions")
    candidates = np.arange(11) / 10
    rates = [
        pilot.rank_first_carts(labels, alpha * direct + (1 - alpha) * independent, percentages=(10,))["10"]
        ["non_purchase_rate"] for alpha in candidates
    ]
    best = max(range(len(candidates)), key=lambda i: (rates[i], candidates[i]))
    return {
        "alpha": float(candidates[best]),
        "validation_top_10_non_purchase_rates": {f"{alpha:.1f}": rate for alpha, rate in zip(candidates, rates)},
    }


def weighted_top_rates(ordered_labels, ordered_weights, cutoffs=CUTOFFS):
    # Fixed scores preserve the order; their resampled multiplicities change both the cutoffs and selected rows.
    cumulative = ordered_weights.cumsum()
    selected = (cumulative[-1] * np.asarray(cutoffs) + 99) // 100
    boundary = np.searchsorted(cumulative, selected)
    positives = (ordered_labels * ordered_weights).cumsum()
    return (positives[boundary] - (cumulative[boundary] - selected) * ordered_labels[boundary]) / selected


def bootstrap_first_cart(labels, users, scores, resamples=1000, cutoffs=CUTOFFS, contrasts=RANK_CONTRASTS):
    labels = np.asarray(labels)
    unique, groups = np.unique(users, return_inverse=True)
    n = len(unique)
    if not n or resamples < 1:
        raise ValueError("First-cart bootstrap needs at least one test user and resample")
    ordered = {}
    for name, score in scores.items():
        order = np.argsort(-np.asarray(score), kind="stable")
        ordered[name] = labels[order], groups[order]

    def differences(user_weights):
        rates = {
            name: weighted_top_rates(sorted_labels, user_weights[sorted_groups], cutoffs)
            for name, (sorted_labels, sorted_groups) in ordered.items()
        }
        return np.column_stack([rates[a] - rates[b] for a, b in contrasts])

    rng = np.random.default_rng(SEED)
    draws = np.empty((resamples, len(cutoffs), len(contrasts)))
    for draw in range(resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        draws[draw] = differences(weights)
    points = differences(np.ones(n, dtype=np.int64))
    lower, upper = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        "test_users": n, "resamples": resamples, "seed": SEED,
        "non_purchase_rate_differences": {
            str(pct): {
                f"{a} - {b}": {"difference": float(points[i, j]),
                              "ci_95": [float(lower[i, j]), float(upper[i, j])]}
                for j, (a, b) in enumerate(contrasts)
            } for i, pct in enumerate(cutoffs)
        },
    }


def first_cart_evaluation(metadata, features, labels, carts, val, test, val_scores, test_scores, class_weight):
    cart_period = metadata.loc[carts.index, "split"]
    y_train, y_val, y_test = (carts.loc[cart_period.eq(i)] for i in range(3))
    if y_train.nunique() != 2 or y_val.empty or y_test.empty:
        raise ValueError("First-cart needs both training outcomes and nonempty validation/test periods")
    direct_model = formal.fit_model(features.loc[y_train.index], y_train, class_weight)
    val_independent = pd.Series(val_scores[1], index=features.index[val]).loc[y_val.index].to_numpy()
    val_direct = direct_model.predict_proba(features.loc[y_val.index])[:, 1]
    hybrid = select_hybrid_alpha(y_val.to_numpy(), val_direct, val_independent)
    x_test_cart = features.loc[y_test.index]
    unified, independent, _ = test_scores
    index = features.index[test]
    test_rankers = {
        "UnifExit": pd.Series(unified[:, EXIT], index=index).loc[y_test.index].to_numpy(),
        "IndepExit": pd.Series(independent, index=index).loc[y_test.index].to_numpy(),
        "DirectNP": direct_model.predict_proba(x_test_cart)[:, 1],
    }
    alpha = hybrid["alpha"]
    test_rankers["Hybrid"] = alpha * test_rankers["DirectNP"] + (1 - alpha) * test_rankers["IndepExit"]
    test_exit = labels.loc[y_test.index].eq(EXIT).to_numpy()
    return {
        "splits": {
            name: {"eligible_sessions": len(rows), "non_purchase_rate": float(rows.mean())}
            for name, rows in zip(pilot.SPLITS, (y_train, y_val, y_test))
        },
        "test_exit_rate": float(test_exit.mean()),
        "test_exit_ap": {
            name: float(average_precision_score(test_exit, test_rankers[name])) for name in ("UnifExit", "IndepExit")
        },
        "hybrid": hybrid,
        "rankings": {name: pilot.rank_first_carts(y_test, score, CUTOFFS) for name, score in test_rankers.items()},
        "paired_user_bootstrap": bootstrap_first_cart(
            y_test, metadata.loc[y_test.index, "user_id"].to_numpy(), test_rankers,
        ),
    }, direct_model


def run_gap(interactions, gap, sensitivity=False):
    metadata, features, labels, carts, stats = pilot.prepare(interactions, gap)
    classes = np.arange(len(stats["category_vocab"]) + 1)
    results = {}
    for name, class_weight in formal.WEIGHTS.items():
        print(f"Running {gap}-min {name} factorial", flush=True)
        results[name] = factorial(metadata, features, labels, carts, classes, class_weight, sensitivity)
    return {**stats, "weights": results}


def print_summary(result):
    print(f"Cohort: {result['cohort']}")
    for gap in ("primary", "sensitivity"):
        stats = result[gap]
        print(f"{stats['gap_minutes']} min: {stats['sessions_after_exclusion']:,} sessions; "
              f"dropped {stats['dropped']['any_reason']}; audit {stats['leakage_audit']['exact_matches']}/500")
        for name, run in stats["weights"].items():
            if gap == "sensitivity":
                print(f"  {name}: Exit AP delta {run['exit_ap_independent_minus_unified']:+.4f}; "
                      f"Macro-F1 D - A {run['macro_f1_differences']['D - A']:+.4f}")
                continue
            boot = run["paired_user_bootstrap"]
            delta = boot["exit_ap_independent_minus_unified"]
            print(f"  {name}: Exit AP {run['models']['A']['exit_ap']:.4f} → {run['models']['B']['exit_ap']:.4f}, "
                  f"delta {delta['difference']:+.4f} CI [{delta['ci_95'][0]:+.4f}, {delta['ci_95'][1]:+.4f}]; "
                  f"Macro-F1 D - A {boot['macro_f1_differences']['D - A']['difference']:+.4f}")
            carts = run["first_cart"]
            print(f"  first-cart Exit AP {carts['test_exit_ap']}; alpha={carts['hybrid']['alpha']:.1f}; "
                  f"test baseline {carts['splits']['test']['non_purchase_rate']:.2%}")
            print("  first-cart Top 10%: " + ", ".join(
                f"{ranker} {top['10']['non_purchase_rate']:.2%}"
                for ranker, top in carts["rankings"].items()
            ))
    perf = result["performance"]
    print(f"Wall time {perf['wall_seconds']:.6f} s, peak RSS {perf['peak_rss_kib']:,} KiB")


def main():
    start = time.perf_counter()
    fresh, cohort = load_cohort(CANDIDATE, PILOT)
    interactions, quality = pilot.merge_interactions(fresh)
    del fresh
    primary = run_gap(interactions, 60)
    sensitivity = run_gap(interactions, 30, sensitivity=True)
    result = {
        "cohort": {**cohort, "source": str(CANDIDATE.relative_to(ROOT)), "pilot_source": str(PILOT.relative_to(ROOT))},
        "data_quality": quality,
        "split_boundaries_utc": [value.isoformat() for value in pilot.BOUNDARIES],
        "primary_class_weighting": "unweighted",
        "features": pilot.FEATURES,
        "lightgbm_parameters_except_class_weight": {
            name: value for name, value in formal.uci.MODEL_PARAMS.items() if name != "class_weight"
        },
        "threshold_policy": "Maximize mean validation Macro-F1 for cells sharing an Exit score; ties favor highest threshold.",
        "calibration_policy": "Raw Exit probability; ECE uses 10 equal-width bins.",
        "pr_curve_policy": "Use the first empirical PR point at or above each recall grid value.",
        "first_cart_policy": "Top-K uses ceiling; score ties follow user/time order. Validation alpha ties favor larger alpha.",
        "primary": primary,
        "sensitivity": sensitivity,
        "performance": {
            "wall_seconds": time.perf_counter() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    }
    output = ROOT / "results/formal_rees46.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
