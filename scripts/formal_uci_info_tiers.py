import json
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score

if __package__:
    from . import formal_uci_models as models
else:
    import formal_uci_models as models


uci = models.uci
SEEDS = (42, 43)
MAX_EPOCHS = 8
TIERS = {
    "current_only": (uci.FEATURES[:2], 1),
    "current_plus_stats": (uci.FEATURES, 1),
    "full_prefix_seq": (uci.FEATURES, models.MAX_PREFIX),
}
HEADS = ("unified", "independent_exit")


def select_features(splits, tier):
    columns, _ = TIERS[tier]
    return tuple((x.loc[:, columns], y) for x, y in splits)


def truncation(arrays):
    def summarize(x):
        n = len(x)
        affected = int(x["interaction_count"].gt(models.MAX_PREFIX).sum())
        return {"interactions": n, "truncated_interactions": affected, "truncation_rate": affected / n if n else None}

    report = {name: summarize(x) for name, (x, _) in arrays.items()}
    n = sum(row["interactions"] for row in report.values())
    affected = sum(row["truncated_interactions"] for row in report.values())
    return {**report, "overall": {"interactions": n, "truncated_interactions": affected,
                                  "truncation_rate": affected / n if n else None}}


def compare_tiers(labels, sessions, scores, resamples=1000):
    unique, groups = np.unique(sessions, return_inverse=True)
    if not len(unique) or len(groups) != len(labels) or resamples < 1 or not scores:
        raise ValueError("AP bootstrap needs aligned rows, sessions, scores and resamples")
    actual = labels == uci.EXIT
    tiers = list(scores)
    vectors = [np.asarray(scores[tier][head]) for tier in tiers for head in HEADS]
    ap = np.array([average_precision_score(actual, score) for score in vectors]).reshape(-1, 2)
    prepared = [models.clustered.grouped_ap_inputs(actual, score, groups) for score in vectors]
    rng = np.random.default_rng(uci.SEED)
    draws = np.empty((resamples, len(tiers)))
    for i in range(resamples):
        weights = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        estimates = np.array([models.clustered.weighted_ap(values, weights) for values in prepared])
        draws[i] = estimates[1::2] - estimates[::2]
    gains = ap[:, 1] - ap[:, 0]
    ci = np.percentile(draws, [2.5, 97.5], axis=0).T
    contrasts = np.percentile(np.diff(draws, axis=1), [2.5, 97.5], axis=0).T
    return {
        "by_tier": {tier: {"unified": float(a), "independent_exit": float(b), "gain": float(gain),
                           "gain_ci_95": interval.tolist()}
                    for tier, (a, b), gain, interval in zip(tiers, ap, gains, ci)},
        "gain_differences": {
            f"{after}_minus_{before}": {"difference": float(delta), "ci_95": interval.tolist()}
            for before, after, delta, interval in zip(tiers, tiers[1:], np.diff(gains), contrasts)
        },
        "bootstrap": {"seed": uci.SEED, "resamples": resamples, "test_sessions": len(unique)},
    }


def validation_operating_point(y_val, val_scores, val_categories, y_test, test_scores):
    threshold = models.formal.tune_joint_threshold(
        y_val, np.asarray(val_scores, dtype=float), {"cell": val_categories},
    )
    flagged = np.asarray(test_scores, dtype=float) >= threshold["threshold"]
    continues = y_test != uci.EXIT
    fp = int(np.count_nonzero(flagged & continues))
    n = int(continues.sum())
    exits = len(y_test) - n
    return {
        "threshold": threshold["threshold"], "validation_macro_f1": threshold["validation_mean_macro_f1"],
        "test_false_positives": fp, "test_actual_continue": n, "test_fpr": fp / n if n else None,
        "test_recall": int(np.count_nonzero(flagged & ~continues)) / exits if exits else None,
    }


def train_heads(architecture, rows, seed, y_val, y_test):
    fit_details, validation, test = {}, {}, {}
    for head in HEADS:
        start = perf_counter()
        if architecture == "lightgbm":
            model = models.fit_tabular(architecture, head, rows[0])
            info = {}

            def predict(split):
                return models.predict_tabular(model, head, split[0])
        else:
            model, info = models.fit_neural(architecture, head, *rows[:2], seed=seed, max_epochs=MAX_EPOCHS)

            def predict(split):
                return models.predict_neural(model, split)

        info["fit_seconds"] = perf_counter() - start
        start = perf_counter()
        test[head] = predict(rows[2])
        info["test_inference_seconds"] = perf_counter() - start
        validation[head] = predict(rows[1])
        fit_details[head] = info
    categories = validation["unified"][:, 1:].argmax(axis=1) + 1
    validation["unified"] = validation["unified"][:, uci.EXIT]
    test["unified"] = test["unified"][:, uci.EXIT]
    points = {head: validation_operating_point(y_val, validation[head], categories, y_test, test[head])
              for head in HEADS}
    return test, {"training": fit_details, "validation_thresholds": points}


def run_architecture(architecture, arrays, sessions):
    tiers = tuple(TIERS) if architecture in models.SEQUENCE else tuple(TIERS)[:2]
    seeds = (uci.SEED,) if architecture == "lightgbm" else SEEDS
    y_val, y_test = arrays[1][1], arrays[2][1]
    runs = {str(seed): {"by_tier": {}} for seed in seeds}
    scores = {seed: {} for seed in seeds}
    for tier in tiers:
        start = perf_counter()
        selected = select_features(arrays, tier)
        columns, limit = TIERS[tier]
        if architecture == "lightgbm":
            rows = selected
        elif architecture == "mlp":
            rows = tuple(models.NeuralRows(x, y) for x, y in models.tabular_inputs(selected, columns[1:]))
        else:
            rows = models.sequence_inputs(selected, sessions, limit, columns[1:])
        preparation = perf_counter() - start
        for seed in seeds:
            print(f"{architecture} {tier} seed={seed}", flush=True)
            scores[seed][tier], detail = train_heads(architecture, rows, seed, y_val, y_test)
            runs[str(seed)]["by_tier"][tier] = {**detail, "input_preparation_seconds": preparation}
    for seed in seeds:
        run = runs[str(seed)]
        ap = compare_tiers(y_test, sessions[2], scores[seed])
        for tier, point in ap["by_tier"].items():
            run["by_tier"][tier]["exit_ap"] = point
        run.update(gain_differences=ap["gain_differences"], bootstrap=ap["bootstrap"])
    return {"seeds": runs, "seed_43_minus_42_exit_ap": {
        tier: {key: runs["43"]["by_tier"][tier]["exit_ap"][key] - runs["42"]["by_tier"][tier]["exit_ap"][key]
               for key in (*HEADS, "gain")}
        for tier in tiers
    } if len(seeds) > 1 else None}


def main():
    torch.set_num_threads(models.THREADS)
    data, counts = uci.load_data(uci.download_data())
    data, exclusions = uci.exclude_cross_month_sessions(data)
    features = uci.prefix_features(data)
    audit = uci.audit_prefixes(data, features)
    splits, split_counts = uci.split_data(data, features, uci.next_category(data))
    arrays = tuple(splits.values())
    sessions = tuple(data.loc[x.index, "session_id"].to_numpy() for x, _ in arrays)
    result = {
        "data": counts, "cross_month_exclusions": exclusions, "formal_splits": split_counts,
        "leakage_audit": audit, "class_weight": None, "primary_seed": SEEDS[0],
        "tiers": {name: {"features": columns, "sequence_length": length} for name, (columns, length) in TIERS.items()},
        "full_prefix_truncation": truncation(splits),
        "pytorch": {"version": torch.__version__, "device": "cpu", "threads": models.THREADS,
                    "batch_size": models.BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": models.PATIENCE,
                    "losses": {"unified": "mean cross entropy", "independent_exit": "mean binary cross entropy"}},
        "policies": {
            "thresholds": "Maximize each head's validation multiclass Macro-F1 with the same unified continue "
                          "categories (A vs B); highest threshold wins ties. Apply unchanged on test.",
            "bootstrap": "Reuse 1000 paired session draws for all within-seed AP gains and gain differences.",
            "timing": "Fit includes early stopping. Input preparation, fit and test inference are timed separately.",
            "scope": "Exploratory on the previously evaluated formal test sessions.",
        },
        "architectures": {name: run_architecture(name, arrays, sessions)
                          for name in ("lightgbm", "mlp", *models.SEQUENCE)},
    }
    output = uci.ROOT / "results/formal_uci_info_tiers.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
