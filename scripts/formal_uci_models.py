import json
from time import perf_counter

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_curve
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import formal_uci as formal, pilot_rees46 as clustered
else:
    import formal_uci as formal
    import pilot_rees46 as clustered


uci = formal.uci
EXIT = uci.EXIT
SEED = uci.SEED
NUMERIC = uci.FEATURES[1:]
TABULAR = ("logistic_regression", "random_forest", "lightgbm", "mlp")
SEQUENCE = ("gru", "lstm", "causal_transformer")
HEADS = ("unified", "independent_exit", "independent_category")
NUM_CLASSES = len(uci.CLASSES)
BATCH_SIZE = 512
MAX_EPOCHS = 10
PATIENCE = 2
MAX_PREFIX = 32
THREADS = 8


def prefix_lengths(sessions, limit):
    if limit < 1:
        raise ValueError("Prefix limit must be positive")
    sessions = np.asarray(sessions)
    if not len(sessions):
        return np.empty(0, dtype=np.int64)
    indices = np.arange(len(sessions))
    starts = np.where(np.r_[True, sessions[1:] != sessions[:-1]], indices, 0)
    return np.minimum(indices - np.maximum.accumulate(starts) + 1, limit)


class NeuralRows:
    def __init__(self, numeric, labels, category=None, lengths=None):
        self.numeric = torch.as_tensor(numeric, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.category = torch.as_tensor(category, dtype=torch.long) if category is not None else None
        self.lengths = np.ones(len(labels), dtype=np.int64) if lengths is None else lengths

    def batches(self, rng=None, continuing_only=False):
        indices = np.flatnonzero(self.labels.numpy() != EXIT) if continuing_only else np.arange(len(self.labels))
        batches = []
        for cap in (1, 2, 4, 8, 16, MAX_PREFIX):
            rows = indices[(self.lengths[indices] > cap // 2) & (self.lengths[indices] <= cap)]
            if rng is not None:
                rng.shuffle(rows)
            batches.extend(rows[i:i + BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE))
        order = range(len(batches)) if rng is None else rng.permutation(len(batches))
        for i in order:
            yield batches[i]

    def batch(self, indices):
        if self.category is None:
            return (self.numeric[indices],), self.labels[indices]
        lengths = torch.from_numpy(self.lengths[indices])
        offsets = torch.arange(int(lengths.max()))
        prefix = torch.from_numpy(indices)[:, None] - lengths[:, None] + 1 + offsets
        prefix = torch.minimum(prefix, torch.from_numpy(indices)[:, None])
        return (self.numeric[prefix], self.category[prefix], lengths), self.labels[indices]


class PrefixModel(nn.Module):
    def __init__(self, architecture, mode, numeric_size):
        super().__init__()
        self.architecture = architecture
        self.mode = mode
        if architecture == "mlp":
            self.backbone = nn.Sequential(
                nn.Linear(numeric_size, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
            )
        else:
            self.category_embedding = nn.Embedding(NUM_CLASSES, 8)
            if architecture in ("gru", "lstm"):
                recurrent = nn.GRU if architecture == "gru" else nn.LSTM
                self.backbone = recurrent(numeric_size + 8, 64, num_layers=1, batch_first=True)
            elif architecture == "causal_transformer":
                self.projection = nn.Linear(numeric_size + 8, 64)
                self.position = nn.Embedding(MAX_PREFIX, 64)
                layer = nn.TransformerEncoderLayer(64, 4, dim_feedforward=128, batch_first=True)
                self.backbone = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
                self.register_buffer("causal_mask", torch.ones(MAX_PREFIX, MAX_PREFIX, dtype=torch.bool).triu(1))
            else:
                raise ValueError(f"Unknown neural architecture: {architecture}")
        if mode == "unified":
            self.unified_head = nn.Linear(64, NUM_CLASSES)
        if mode in ("independent_exit", "joint"):
            self.exit_head = nn.Linear(64, 1)
        if mode in ("independent_category", "joint"):
            self.category_head = nn.Linear(64, NUM_CLASSES - 1)

    def encode(self, numeric, category=None, lengths=None):
        if self.architecture == "mlp":
            return self.backbone(numeric)
        inputs = torch.cat((numeric, self.category_embedding(category)), dim=-1)
        if self.architecture == "causal_transformer":
            width = inputs.shape[1]
            inputs = self.projection(inputs) + self.position(torch.arange(width))
            states = self.backbone(inputs, mask=self.causal_mask[:width, :width], is_causal=True)
        else:
            states, _ = self.backbone(inputs)
        return states[torch.arange(len(states)), lengths - 1]

    def forward(self, *inputs):
        state = self.encode(*inputs)
        if self.mode == "unified":
            return self.unified_head(state)
        if self.mode == "independent_exit":
            return self.exit_head(state).squeeze(-1)
        if self.mode == "independent_category":
            return self.category_head(state)
        return self.exit_head(state).squeeze(-1), self.category_head(state)


def loss_terms(mode, output, labels):
    if mode == "unified":
        return (F.cross_entropy(output, labels, reduction="sum"),), (len(labels),)
    if mode == "independent_exit":
        return (F.binary_cross_entropy_with_logits(output, (labels == EXIT).float(), reduction="sum"),), (len(labels),)
    continues = labels != EXIT
    category = output if mode == "independent_category" else output[1]
    category_loss = F.cross_entropy(category[continues], labels[continues] - 1, reduction="sum")
    category_count = int(continues.sum())
    if mode == "independent_category":
        return (category_loss,), (category_count,)
    exit_loss = F.binary_cross_entropy_with_logits(output[0], (~continues).float(), reduction="sum")
    return (exit_loss, category_loss), (len(labels), category_count)


def fit_neural(architecture, mode, train, validation, *, seed=SEED, max_epochs=None):
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PrefixModel(architecture, mode, train.numeric.shape[1])
    optimizer = torch.optim.Adam(model.parameters())
    continued = mode == "independent_category"
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for indices in train.batches(rng, continued):
            x, y = train.batch(indices)
            optimizer.zero_grad()
            losses, counts = loss_terms(mode, model(*x), y)
            sum(loss / max(count, 1) for loss, count in zip(losses, counts)).backward()
            optimizer.step()
        model.eval()
        sums = np.zeros(2 if mode == "joint" else 1)
        totals = np.zeros_like(sums)
        with torch.inference_mode():
            for indices in validation.batches(continuing_only=continued):
                x, y = validation.batch(indices)
                losses, counts = loss_terms(mode, model(*x), y)
                sums += [part.item() for part in losses]
                totals += counts
        if not totals.all():
            raise ValueError("Validation must include rows for every trained head")
        val_loss = (sums / totals).sum()
        if val_loss < best_loss:
            best_loss, best_epoch = float(val_loss), epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_state is None:
        raise ValueError("No finite neural validation loss")
    model.load_state_dict(best_state)
    return model, {"epochs": epoch, "best_epoch": best_epoch, "best_validation_loss": best_loss}


def predict_neural(model, rows):
    mode = model.mode
    width = NUM_CLASSES if mode == "unified" else 2 if mode == "joint" else 1
    result = np.empty((len(rows.labels), width), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for indices in rows.batches():
            x, _ = rows.batch(indices)
            output = model(*x)
            if mode == "unified":
                result[indices] = output.softmax(dim=1).numpy()
            elif mode == "independent_exit":
                result[indices, 0] = output.sigmoid().numpy()
            elif mode == "independent_category":
                result[indices, 0] = (output.argmax(dim=1) + 1).numpy()
            else:
                result[indices, 0] = output[0].sigmoid().numpy()
                result[indices, 1] = (output[1].argmax(dim=1) + 1).numpy()
    if mode == "joint":
        return result[:, 0], result[:, 1].astype(int)
    if mode == "independent_category":
        return result[:, 0].astype(int)
    return result if mode == "unified" else result[:, 0]


def tabular_inputs(splits, numeric=NUMERIC):
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["category"]),
    ])
    preprocessing.fit(splits[0][0])
    return tuple((preprocessing.transform(x), y) for x, y in splits)


def sequence_inputs(splits, sessions, limit, numeric=NUMERIC):
    scaler = StandardScaler().fit(splits[0][0][numeric])
    return tuple(
        NeuralRows(scaler.transform(x[numeric]), y, x["category"].to_numpy(), prefix_lengths(ids, limit))
        for (x, y), ids in zip(splits, sessions)
    )


def fit_tabular(architecture, mode, train):
    x, y = train
    if mode == "independent_exit":
        y = (y == EXIT).astype(int)
    elif mode == "independent_category":
        mask = y != EXIT
        x, y = x[mask], y[mask]
    if architecture == "lightgbm":
        return formal.fit_model(x, y, None)
    if architecture == "logistic_regression":
        model = LogisticRegression(max_iter=500, random_state=SEED)
    else:
        model = RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=20, n_jobs=-1, random_state=SEED,
        )
    return model.fit(x, y)


def predict_tabular(model, mode, features):
    if mode == "independent_category":
        return model.predict(features)
    probabilities = model.predict_proba(features)
    return probabilities if mode == "unified" else probabilities[:, 1]


def clustered_ap(labels, sessions, scores, resamples=1000):
    unique, groups = np.unique(sessions, return_inverse=True)
    n = len(unique)
    if not n or resamples < 1:
        raise ValueError("AP bootstrap needs test sessions and at least one resample")
    is_exit = labels == EXIT
    ap = {mode: float(average_precision_score(is_exit, values)) for mode, values in scores.items()}
    prepared = [clustered.grouped_ap_inputs(is_exit, score, groups) for score in scores.values()]
    rng = np.random.default_rng(SEED)
    draws = np.empty((resamples, len(ap) - 1))
    for i in range(resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        estimate = np.array([clustered.weighted_ap(inputs, weights) for inputs in prepared])
        draws[i] = estimate[1:] - estimate[0]
    return ap, {
        "resamples": resamples, "seed": SEED, "test_sessions": n,
        "differences_vs_unified": {
            mode: {"difference": ap[mode] - ap["unified"], "ci_95": interval.tolist()}
            for mode, interval in zip(list(ap)[1:], np.percentile(draws, [2.5, 97.5], axis=0).T)
        },
    }


def fpr_at_half_recall(labels, scores):
    actual = labels == EXIT
    if not actual.any() or actual.all():
        raise ValueError("FPR requires both Exit and Continue test rows")
    _, recall, thresholds = roc_curve(actual, scores, drop_intermediate=False)
    threshold = thresholds[np.searchsorted(recall, 0.5)]
    predicted = scores >= threshold
    fp = int(np.count_nonzero(predicted & ~actual))
    tp = int(np.count_nonzero(predicted & actual))
    return {
        "threshold": float(threshold), "recall": float(tp / actual.sum()),
        "precision": tp / (tp + fp), "fpr": float(fp / (~actual).sum()), "fp_count": fp,
    }


def evaluate(architecture, splits, y_val, y_test, test_sessions, control=False):
    neural = isinstance(splits[0], NeuralRows)
    modes = HEADS[:2] if control else (*HEADS, "joint") if neural else HEADS
    val_outputs, test_outputs, runtimes = {}, {}, {}
    for mode in modes:
        print(f"{architecture}{' seq_len=1' if control else ''}: {mode}", flush=True)
        started = perf_counter()
        if neural:
            model, training = fit_neural(architecture, mode, splits[0], splits[1])
        else:
            model, training = fit_tabular(architecture, mode, splits[0]), {}
        train_seconds = perf_counter() - started
        if not control:
            val_outputs[mode] = (
                predict_neural(model, splits[1]) if neural else predict_tabular(model, mode, splits[1][0])
            )
        started = perf_counter()
        test_outputs[mode] = (
            predict_neural(model, splits[2]) if neural else predict_tabular(model, mode, splits[2][0])
        )
        runtimes[mode] = {**training, "train_seconds": train_seconds, "test_inference_seconds": perf_counter() - started}

    scores = {"unified": test_outputs["unified"][:, EXIT], "independent_exit": test_outputs["independent_exit"]}
    if "joint" in test_outputs:
        scores["joint"] = test_outputs["joint"][0]
    ap, bootstrap = clustered_ap(y_test, test_sessions, scores)
    result = {"exit_ap": ap, "paired_session_ap_bootstrap": bootstrap, "runtime_by_fit": runtimes}
    if control:
        return result
    predictions, _, thresholds = formal.make_predictions(
        y_val, tuple(val_outputs[mode] for mode in HEADS), tuple(test_outputs[mode] for mode in HEADS),
    )
    if "joint" in scores:
        val_exit, val_category = val_outputs["joint"]
        thresholds["joint"] = formal.tune_joint_threshold(y_val, val_exit, {"joint": val_category})
        predictions["joint"] = uci.apply_threshold(scores["joint"], test_outputs["joint"][1],
                                                   thresholds["joint"]["threshold"])
    result["thresholds"] = thresholds
    result["macro_f1"] = {
        name: float(f1_score(y_test, pred, labels=uci.CLASSES, average="macro", zero_division=0))
        for name, pred in predictions.items()
    }
    result["at_target_exit_recall_0_50"] = {name: fpr_at_half_recall(y_test, score) for name, score in scores.items()}
    return result


def main():
    torch.set_num_threads(THREADS)
    data, counts = uci.load_data(uci.download_data())
    data, exclusions = uci.exclude_cross_month_sessions(data)
    features = uci.prefix_features(data)
    audit = uci.audit_prefixes(data, features)
    splits, split_counts = uci.split_data(data, features, uci.next_category(data))
    arrays = tuple(splits[name] for name in ("train", "validation", "test"))
    sessions = tuple(data.loc[x.index, "session_id"].to_numpy() for x, _ in arrays)
    y_val, y_test = arrays[1][1], arrays[2][1]
    test_sessions = sessions[2]
    result = {
        "data": counts, "cross_month_exclusions": exclusions, "formal_splits": split_counts,
        "features": uci.FEATURES, "leakage_audit": audit, "class_weight": None, "seed": SEED,
        "policies": {
            "joint": "Neural architectures only: shared learned backbone, binary Exit head, and conditional "
                     "category head; sum of the per-task mean losses. Unavailable for the three classical estimators.",
            "fpr": "Test-set descriptive operating point: highest threshold attaining at least 50% recall, "
                   "including all tied scores at threshold.",
            "thresholds": "Formal shared validation Macro-F1 thresholds for A/C and B/D. Joint independently "
                          "maximizes validation Macro-F1. Highest threshold breaks ties.",
            "timing": "Fit includes neural validation/early stopping. Test inference includes gathering neural "
                      "batches. Times exclude common preprocessing, separate validation scoring, and bootstrapping.",
            "control": "One token per example, with the same per-token prefix features as the full sequence "
                       "(including engineered cumulative features). Tests the addition of earlier tokens.",
        },
        "pytorch": {"version": torch.__version__, "threads": THREADS, "batch_size": BATCH_SIZE,
                    "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "max_prefix": MAX_PREFIX},
        "architectures": {},
    }
    encoded = tabular_inputs(arrays)
    mlp_rows = tuple(NeuralRows(x, y) for x, y in encoded)
    full_prefix = sequence_inputs(arrays, sessions, MAX_PREFIX)
    current_only = sequence_inputs(arrays, sessions, 1)
    for architecture in (*TABULAR, *SEQUENCE):
        if architecture == "lightgbm":
            inputs = arrays
        elif architecture == "mlp":
            inputs = mlp_rows
        elif architecture in SEQUENCE:
            inputs = full_prefix
        else:
            inputs = encoded
        run = evaluate(architecture, inputs, y_val, y_test, test_sessions)
        if architecture in SEQUENCE:
            control = evaluate(architecture, current_only, y_val, y_test, test_sessions, control=True)
            run["current_interaction_only"] = control
            gain = run["paired_session_ap_bootstrap"]["differences_vs_unified"]["independent_exit"]["difference"]
            control_gain = control["paired_session_ap_bootstrap"]["differences_vs_unified"]["independent_exit"]["difference"]
            run["change_in_independent_exit_ap_gain_full_minus_control"] = gain - control_gain
        result["architectures"][architecture] = run
    output = uci.ROOT / "results/formal_uci_models.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
