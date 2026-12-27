import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
UCI_DIR = ROOT / "data/raw/uci"
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/553/clickstream+data+for+online+shopping.zip"
)
CSV_NAME = "e-shop clothing 2008.csv"
DESCRIPTION_NAME = "e-shop clothing 2008 data description.txt"
MONTHS = {"train": (4, 5), "validation": (6,), "test": (7, 8)}
CLASSES = np.arange(5)
EXIT = 0
SEED = 42
FEATURES = ["category", "price", "interaction_count", "repeat_views", "category_switches"]
MODEL_PARAMS = {
    "n_estimators": 200,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 50,
    "random_state": SEED,
    "verbosity": -1,
    "n_jobs": 4,
    "class_weight": "balanced",
}


def download_data():
    UCI_DIR.mkdir(parents=True, exist_ok=True)
    archive = UCI_DIR / "uci553.zip"
    if not archive.exists():
        with urlopen(UCI_URL, timeout=60) as response:
            payload = response.read()
        tmp = archive.with_suffix(".part")
        tmp.write_bytes(payload)
        with ZipFile(tmp) as zipped:
            for name in (CSV_NAME, DESCRIPTION_NAME):
                zipped.getinfo(name)
        tmp.replace(archive)
    with ZipFile(archive) as zipped:
        for name in (CSV_NAME, DESCRIPTION_NAME):
            if not (UCI_DIR / name).exists():
                zipped.extract(name, UCI_DIR)
    return UCI_DIR / CSV_NAME


def load_data(csv_path):
    data = pd.read_csv(csv_path, sep=";").rename(
        columns={
            "session ID": "session_id",
            "page 1 (main category)": "category",
            "page 2 (clothing model)": "model",
        }
    )[["session_id", "month", "order", "category", "model", "price"]]
    counts = {
        "clicks": len(data),
        "sessions": data["session_id"].nunique(),
        "main_categories": sorted(int(c) for c in data["category"].dropna().unique()),
    }
    expected = {"clicks": 165474, "sessions": 24026, "main_categories": [1, 2, 3, 4]}
    if counts != expected:
        raise ValueError(f"UCI verification failed: got {counts}, expected {expected}")
    if data.isna().any().any() or data.duplicated(["session_id", "order"]).any():
        raise ValueError("UCI input contains missing values or duplicate session/order keys")
    return data.sort_values(["session_id", "order"], ignore_index=True), counts


def exclude_cross_month_sessions(data):
    month_counts = data.groupby("session_id")["month"].nunique()
    spans_months = data["session_id"].isin(month_counts[month_counts > 1].index)
    return data.loc[~spans_months].reset_index(drop=True), {
        "sessions_dropped": int((month_counts > 1).sum()),
        "clicks_dropped": int(spans_months.sum()),
    }


def prefix_features(data):
    ordered = data.sort_values(["session_id", "order"])
    sessions = ordered.groupby("session_id", sort=False)
    previous = sessions["category"].shift(1)
    switches = previous.notna() & ordered["category"].ne(previous)
    features = ordered[["category", "price"]].copy()
    features["interaction_count"] = sessions.cumcount() + 1
    features["repeat_views"] = ordered.groupby(["session_id", "model"], sort=False).cumcount()
    features["category_switches"] = switches.groupby(ordered["session_id"], sort=False).cumsum()
    return features


def audit_prefixes(data, full_features, samples=500):
    session_rows = data.groupby("session_id", sort=False).indices
    records = data.sample(n=samples, random_state=SEED)
    for index, session_id, order in records[["session_id", "order"]].itertuples():
        session = data.iloc[session_rows[session_id]]
        truncated = session.loc[session["order"] <= order]
        recomputed = prefix_features(truncated).loc[index, FEATURES]
        if not recomputed.equals(full_features.loc[index, FEATURES]):
            raise AssertionError(f"Prefix feature mismatch: session {session_id}, order {order}")
    return {"sampled_records": len(records), "exact_matches": len(records), "seed": SEED}


def next_category(data):
    return data.groupby("session_id", sort=False)["category"].shift(-1).fillna(EXIT).astype(int)


def split_data(data, features, labels):
    if not data["month"].isin([m for months in MONTHS.values() for m in months]).all():
        raise ValueError("UCI input has months outside the formal split")
    splits, counts = {}, {}
    for name, months in MONTHS.items():
        mask = data["month"].isin(months)
        target = labels.loc[mask].to_numpy()
        if not np.array_equal(np.unique(target), CLASSES):
            raise ValueError(f"Formal {name} split must contain all five target classes")
        splits[name] = (features.loc[mask], target)
        counts[name] = {
            "months": list(months),
            "clicks": int(mask.sum()),
            "sessions": data.loc[mask, "session_id"].nunique(),
            "target_counts": {str(c): int((target == c).sum()) for c in CLASSES},
        }
    return splits, counts


def markov_probabilities(train_category, train_target, test_category, classes=CLASSES):
    transitions = np.zeros((len(classes), len(classes)), dtype=float)
    np.add.at(transitions, (np.asarray(train_category), train_target), 1)
    totals = transitions.sum(axis=1, keepdims=True)
    prior = np.bincount(train_target, minlength=len(classes)) / len(train_target)
    probabilities = np.divide(
        transitions, totals, out=np.tile(prior, (len(classes), 1)), where=totals != 0
    )
    return probabilities[np.asarray(test_category)]


def fit_lightgbm(features, labels):
    model = LGBMClassifier(**MODEL_PARAMS)
    return model.fit(features, labels, categorical_feature=["category"])


def apply_threshold(exit_score, continue_category, threshold):
    return np.where(exit_score >= threshold, EXIT, continue_category)


def tune_threshold(labels, exit_score, continue_category, classes=CLASSES):
    if not len(labels):
        raise ValueError("Cannot tune an exit threshold on an empty validation set")
    order = np.argsort(-exit_score, kind="stable")
    truth, cont, score = labels[order], continue_category[order], exit_score[order]
    boundary = np.flatnonzero(np.r_[score[:-1] != score[1:], True])
    thresholds = np.r_[np.nextafter(score[0], np.inf), score[boundary]]
    f1_by_class = []
    for cls in classes:
        predicted = cont == cls
        actual = truth == cls
        delta = np.ones(len(labels), dtype=int) if cls == EXIT else -predicted.astype(int)
        pred_count = predicted.sum() + np.r_[0, np.cumsum(delta)[boundary]]
        tp = (actual & predicted).sum() + np.r_[0, np.cumsum(delta * actual)[boundary]]
        denom = actual.sum() + pred_count
        f1_by_class.append(np.divide(2 * tp, denom, out=np.zeros(denom.shape), where=denom != 0))
    macro_f1 = np.mean(f1_by_class, axis=0)
    best = int(macro_f1.argmax())
    return {"threshold": float(thresholds[best]), "validation_macro_f1": float(macro_f1[best])}


def evaluate(labels, predictions, exit_score, classes=CLASSES):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[EXIT], zero_division=0
    )
    actual_continue = labels != EXIT
    truth, pred = labels[actual_continue], predictions[actual_continue]
    breakdown = {
        "actual_continue_rows": len(truth),
        "misclassified_as_exit_pct": None,
        "wrong_category_pct": None,
        "correct_category_pct": None,
    }
    if len(truth):
        breakdown.update(
            misclassified_as_exit_pct=float(100 * np.mean(pred == EXIT)),
            wrong_category_pct=float(100 * np.mean((pred != EXIT) & (pred != truth))),
            correct_category_pct=float(100 * np.mean(pred == truth)),
        )
    return {
        "exit_ap": float(average_precision_score(labels == EXIT, exit_score)),
        "exit_precision": float(precision[0]),
        "exit_recall": float(recall[0]),
        "exit_f1": float(f1[0]),
        "macro_f1": float(f1_score(labels, predictions, labels=classes, average="macro", zero_division=0)),
        "continue_breakdown": breakdown,
    }


def paired_bootstrap(labels, sessions, unified_score, two_stage_score, resamples=1000):
    unique_sessions, groups = np.unique(sessions, return_inverse=True)
    n_sessions = len(unique_sessions)
    if not n_sessions or resamples < 1:
        raise ValueError("Bootstrap needs test sessions and at least one resample")
    rng = np.random.default_rng(SEED)
    is_exit = labels == EXIT
    differences = np.empty(resamples)
    for i in range(resamples):
        sampled = rng.integers(n_sessions, size=n_sessions)
        weights = np.bincount(sampled, minlength=n_sessions)[groups]
        differences[i] = average_precision_score(
            is_exit, two_stage_score, sample_weight=weights
        ) - average_precision_score(is_exit, unified_score, sample_weight=weights)
    return {
        "delta_exit_ap": float(
            average_precision_score(is_exit, two_stage_score)
            - average_precision_score(is_exit, unified_score)
        ),
        "ci_95": np.percentile(differences, [2.5, 97.5]).tolist(),
        "resamples": resamples,
        "session_count": n_sessions,
        "seed": SEED,
    }


def run_models(splits, test_sessions):
    x_train, y_train = splits["train"]
    x_val, y_val = splits["validation"]
    x_test, y_test = splits["test"]

    markov = markov_probabilities(x_train["category"], y_train, x_test["category"])
    unified = fit_lightgbm(x_train, y_train)
    unified_val = unified.predict_proba(x_val)
    unified_test = unified.predict_proba(x_test)

    exit_model = fit_lightgbm(x_train, (y_train == EXIT).astype(int))
    continues = y_train != EXIT
    category_model = fit_lightgbm(x_train.loc[continues], y_train[continues])
    stage_exit_val = exit_model.predict_proba(x_val)[:, 1]
    stage_exit_test = exit_model.predict_proba(x_test)[:, 1]
    stage_category_val = category_model.predict(x_val)
    stage_category_test = category_model.predict(x_test)

    unified_threshold = tune_threshold(y_val, unified_val[:, EXIT], unified_val[:, 1:].argmax(axis=1) + 1)
    stage_threshold = tune_threshold(y_val, stage_exit_val, stage_category_val)
    unified_pred = apply_threshold(
        unified_test[:, EXIT], unified_test[:, 1:].argmax(axis=1) + 1, unified_threshold["threshold"]
    )
    stage_pred = apply_threshold(stage_exit_test, stage_category_test, stage_threshold["threshold"])

    return {
        "markov": evaluate(y_test, markov.argmax(axis=1), markov[:, EXIT]),
        "unified_argmax": evaluate(y_test, unified_test.argmax(axis=1), unified_test[:, EXIT]),
        "unified_threshold": {
            **evaluate(y_test, unified_pred, unified_test[:, EXIT]),
            **unified_threshold,
        },
        "two_stage": {**evaluate(y_test, stage_pred, stage_exit_test), **stage_threshold},
    }, paired_bootstrap(y_test, test_sessions, unified_test[:, EXIT], stage_exit_test)


def print_summary(results):
    print(f"Raw: {results['data']}; cross-month exclusions: {results['cross_month_exclusions']}")
    for name, counts in results["splits"].items():
        print(f"{name}: {counts['clicks']:,} clicks, {counts['sessions']:,} sessions")
    audit = results["leakage_audit"]
    print(f"Prefix audit: {audit['exact_matches']}/{audit['sampled_records']} exact matches")
    print("LightGBM class_weight: balanced")
    print(f"{'Model':<20} {'Exit AP':>8} {'Exit P':>8} {'Exit R':>8} {'Exit F1':>8} {'Macro F1':>9}"
          f" {'As exit %':>10} {'Wrong %':>9} {'Correct %':>10}")
    for name, row in results["models"].items():
        cont = row["continue_breakdown"]
        print(f"{name:<20} {row['exit_ap']:8.4f} {row['exit_precision']:8.4f} "
              f"{row['exit_recall']:8.4f} {row['exit_f1']:8.4f} {row['macro_f1']:9.4f} "
              f"{cont['misclassified_as_exit_pct']:10.2f} {cont['wrong_category_pct']:9.2f} "
              f"{cont['correct_category_pct']:10.2f}")
    ci = results["paired_session_bootstrap"]
    print(f"Exit AP delta (two-stage - unified): {ci['delta_exit_ap']:+.4f}; "
          f"95% CI [{ci['ci_95'][0]:+.4f}, {ci['ci_95'][1]:+.4f}] "
          f"({ci['resamples']:,} session-level resamples)")


def main():
    data, counts = load_data(download_data())
    data, exclusions = exclude_cross_month_sessions(data)
    features = prefix_features(data)
    audit = audit_prefixes(data, features)
    splits, split_counts = split_data(data, features, next_category(data))
    test_sessions = data.loc[data["month"].isin(MONTHS["test"]), "session_id"].to_numpy()
    models, bootstrap = run_models(splits, test_sessions)
    results = {
        "dataset_url": UCI_URL,
        "data": counts,
        "cross_month_exclusions": exclusions,
        "splits": split_counts,
        "features": FEATURES,
        "leakage_audit": audit,
        "lightgbm_parameters": MODEL_PARAMS,
        "threshold_tie_break": "highest threshold among maximum validation macro-F1 scores",
        "models": models,
        "paired_session_bootstrap": bootstrap,
    }
    output = ROOT / "results/pilot_uci.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(results)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
