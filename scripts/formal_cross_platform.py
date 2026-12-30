import json
from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

if __package__:
    from . import formal_coveo as coveo, formal_otto_sessions as visits, pilot_rees46 as pilot, pilot_uci as uci
else:
    import formal_coveo as coveo
    import formal_otto_sessions as visits
    import pilot_rees46 as pilot
    import pilot_uci as uci


ROOT = uci.ROOT
SEED = 42
PERCENTAGES = (1, 10, 100)
COMMON = ["step_index", "n_unique_items", "item_repeat_count", "consecutive_same_item", "is_non_product"]
ALIGNED = COMMON + ["current_action", "cum_cart_count", "cum_purchase_count", "secs_since_prev"]
ACTIONS = ["Exit", "view", "cart", "purchase", "other"]
ACTION_MAPPING = {
    "rees46": {"view": "view", "cart": "cart", "purchase": "purchase", "no recognized flag": "other"},
    "otto": {"clicks": "view", "carts": "cart", "orders": "purchase"},
    "coveo": {"detail": "view", "pageview": "view", "add": "cart", "purchase": "purchase",
              "remove": "other", "search": "other"},
}
MERREC_ACTION_MAPPING = {
    "item_view": "view", "item_add_to_cart_tap": "cart", "buy_comp": "purchase",
    "buy_start": "other", "item_like": "other", "offer_make": "other",
}
PARAMS = {**uci.MODEL_PARAMS, "class_weight": None}


def prefix_features(data, aligned):
    x = np.zeros((len(data), len(ALIGNED) if aligned else len(COMMON)), dtype=np.float64)
    previous_session = None
    columns = ["session", "items"] + (["action", "ts"] if aligned else [])
    for i, (session, items, *rest) in enumerate(data[columns].itertuples(index=False, name=None)):
        if session != previous_session:
            seen, previous = Counter(), set()
            step = carts = purchases = 0
            previous_ts = None
        step += 1
        current = set(items)
        repeat = sum(seen[item] for item in current)
        seen.update(current)
        x[i, :5] = step, len(seen), repeat, bool(current & previous), not current
        if aligned:
            action, ts = rest
            if previous_ts is not None and ts < previous_ts:
                raise ValueError("Interaction timestamps must be nondecreasing within a session")
            carts += action == 2
            purchases += action == 3
            x[i, 5:] = action, carts, purchases, -1 if previous_ts is None else (ts - previous_ts) / 1000
            previous_ts = ts
        previous, previous_session = current, session
    columns = ALIGNED if aligned else COMMON
    return pd.DataFrame(x, index=data.index, columns=columns)


def audit(data, features, aligned, samples=500):
    positions = data.groupby("session", sort=False).indices
    for index, row in data.sample(n=samples, random_state=SEED).iterrows():
        prefix = data.iloc[positions[row["session"]]].loc[:index]
        if not prefix_features(prefix, aligned).loc[index].equals(features.loc[index]):
            raise AssertionError("Cross-platform prefix audit failed")
    return {"sampled_interactions": samples, "exact_matches": samples}


def keys(platform, raw):
    return platform + ":" + raw.astype(str)


def single_items(values):
    return values.map(lambda item: (item,) if pd.notna(item) and item != "" else ())


def split_report(part, aligned):
    lengths = part.groupby("session", sort=False).size()
    report = {
        "interactions": len(part), "sessions": len(lengths), "groups": part["group"].nunique(),
        "exit_rate": len(lengths) / len(part),
        "mean_session_length": float(lengths.mean()), "median_session_length": float(lengths.median()),
        "non_product_interactions": int(part["items"].map(len).eq(0).sum()),
    }
    if aligned:
        report["current_action_counts"] = {name: int(part["action"].eq(i).sum())
                                           for i, name in enumerate(ACTIONS) if i}
    return report


def prepare(platform, data, session, group, items, split, actions=None, timestamps=None):
    if data[[session, group]].isna().any().any() or not split.isin(range(3)).all():
        raise ValueError("Missing identifiers or invalid split")
    raw_items = {item for values in items for item in values}
    item_keys = {(platform, item) for item in raw_items}
    items = items.map(lambda values: tuple((platform, item) for item in values))
    frame = pd.DataFrame({"session": keys(platform, data[session]), "group": keys(platform, data[group]),
                          "items": items, "split": split}).reset_index(drop=True)
    aligned = actions is not None
    if aligned:
        frame["action"], frame["ts"] = np.asarray(actions), np.asarray(timestamps)
    if frame["session"].nunique() != (frame["session"] != frame["session"].shift()).sum():
        raise ValueError("Sessions must be contiguous")
    if frame.groupby("session")[["split", "group"]].nunique().gt(1).any().any():
        raise ValueError("Session is divided across groups or splits")
    features = prefix_features(frame, aligned)
    report = {"prefix_audit": audit(frame, features, aligned), "splits": {}}
    exit_labels = ~frame["session"].eq(frame["session"].shift(-1))
    target = frame["action"].shift(-1, fill_value=0).where(~exit_labels, 0) if aligned else exit_labels.astype(int)
    parts = {}
    for i, name in enumerate(pilot.SPLITS):
        mask = frame["split"].eq(i)
        rows = frame.loc[mask, ["session", "group"]].join(features.loc[mask])
        rows["exit"] = exit_labels.loc[mask].astype(np.int8)
        rows["next_action"] = target.loc[mask].astype(np.int8)
        parts[name] = rows
        report["splits"][name] = split_report(frame.loc[mask], aligned)
        if aligned:
            report["splits"][name]["next_action_counts"] = {
                action: int(rows["next_action"].eq(code).sum()) for code, action in enumerate(ACTIONS)
            }
    return parts, report, item_keys


def previous(name):
    return json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))


def encode_actions(raw, platform):
    mapping = MERREC_ACTION_MAPPING if platform == "merrec" else ACTION_MAPPING[platform]
    mapped = raw.map(mapping).map({name: i for i, name in enumerate(ACTIONS)})
    if mapped.isna().any():
        raise ValueError(f"Unmapped {platform} actions: {sorted(raw.loc[mapped.isna()].unique())}")
    return mapped


def cohorts():
    data, counts = uci.load_data(uci.download_data())
    data, excluded = uci.exclude_cross_month_sessions(data)
    split = data["month"].map({month: i for i, months in enumerate(uci.MONTHS.values()) for month in months})
    parts, report, items = prepare("uci", data, "session_id", "session_id", single_items(data["model"]), split)
    yield "uci", parts, {**report, "source_counts": counts, "exclusions": excluded,
                         "interaction_retention_rate": len(data) / counts["clicks"],
                         "item_definition": "Documented clothing product code (217 observed codes); no timestamps"}, items

    rees = visits.rees
    events, counts = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
    raw_actions = events["event_type"].fillna("<missing>").value_counts().to_dict()
    interactions, quality = pilot.merge_interactions(events)
    del events
    data, exclusions = pilot.reconstruct_sessions(interactions, 60)
    actions = np.select([data["has_purchase"], data["has_cart"], data["has_view"]], [3, 2, 1], default=4)
    parts, report, items = prepare("rees46", data, "session_id", "user_id", data["product_ids"], data["split"], actions,
                            data["event_time"].dt.as_unit("ms").astype("int64"))
    yield "rees46", parts, {**report, "source_counts": counts, "merge": quality, "exclusions": exclusions,
                            "interaction_retention_rate": len(data) / len(interactions),
                            "item_definition": "Set of non-null product IDs at merged user timestamp",
                            "action_priority": "purchase > cart > view > other",
                            "raw_action_counts": raw_actions}, items

    otto = visits.otto
    bounds = previous("formal_otto")["sampling"]
    sample = pd.read_parquet(otto.SAMPLE)
    if len(sample) != bounds["sampled_interactions"] or not otto.is_sampled(sample["session_id"]).all():
        raise ValueError("OTTO sample does not match the formal sample")
    reconstructed = visits.reconstruct_visits(sample, 60)
    data, split = otto.chronological_split(
        reconstructed, bounds["dataset_min_ts_ms"], bounds["dataset_max_ts_ms"], edge_ms=60 * 60_000,
    )
    actions = encode_actions(data["action"].map({v: k for k, v in otto.ACTION_CODES.items()}), "otto")
    parts, report, items = prepare("otto", data, "session_id", "orig_session_id", single_items(data["aid"]),
                            data["split"], actions, data["ts"])
    yield "otto", parts, {**report, "exclusions": split, "interaction_retention_rate": len(data) / len(sample),
                          "source_counts": bounds, "item_definition": "aid; 60-minute reconstructed visits"}, items
    del sample, reconstructed, data

    sample, _, _, sampling = coveo.read_archive(coveo.ARCHIVE)
    data, split = otto.chronological_split(
        sample, sampling["dataset_min_ts_ms"], sampling["dataset_max_ts_ms"], edge_ms=30 * 60_000,
    )
    parts, report, items = prepare("coveo", data, coveo.SESSION, coveo.SESSION, single_items(data[coveo.SKU]),
                            data["split"], encode_actions(data["action_name"], "coveo"), data["ts"])
    yield "coveo", parts, {**report, "exclusions": split, "source_counts": sampling,
                           "interaction_retention_rate": len(data) / len(sample),
                           "raw_action_counts": data["action_name"].value_counts().to_dict(),
                           "item_definition": "Browsing SKU; no item for search queries"}, items


def group_sizes(frame):
    sizes = frame.groupby("group", sort=True).size()
    hashed = pd.util.hash_pandas_object(sizes.index, index=False, hash_key="T6-group-seed042")
    return sizes.iloc[np.argsort(hashed.to_numpy(), kind="stable")]


def subset(frame, groups):
    return frame.loc[frame["group"].isin(groups)]


def volume_subset(frame, sizes, budget):
    if budget < 0:
        raise ValueError("Volume budget must be nonnegative")
    cumulative = sizes.cumsum().to_numpy()
    count = int(np.searchsorted(cumulative, budget, side="right"))
    groups = sizes.index[:count]
    remaining = budget - (int(cumulative[count - 1]) if count else 0)
    tail = sizes.iloc[count:]
    exact_group = tail[tail.eq(remaining)].index[:1]
    fillers = tail[tail.eq(1)].index[:remaining] if remaining and exact_group.empty else exact_group
    selected = subset(frame, groups.append(fillers))
    if len(selected) != budget:
        raise ValueError(f"Could not fill exact volume budget {budget} with complete groups")
    return selected


def stacked(partitions, columns, target, equal):
    if not partitions or any(part.empty for part in partitions.values()):
        raise ValueError("Training and validation sources must be nonempty")
    x = pd.concat([part[columns] for part in partitions.values()], ignore_index=True)
    y = np.concatenate([part[target].to_numpy() for part in partitions.values()])
    if not equal:
        return x, y, None
    total = len(y)
    weights = np.concatenate([np.full(len(part), total / (len(partitions) * len(part)))
                              for part in partitions.values()])
    return x, y, weights


def fit(partitions, columns, target, equal=False, *, params=None):
    x, y, weights = stacked(partitions, columns, target, equal)
    if len(np.unique(y)) < 2:
        raise ValueError("Model fitting needs at least two target classes")
    categorical = ["current_action"] if "current_action" in columns else []
    return LGBMClassifier(**(PARAMS if params is None else params)).fit(
        x, y, sample_weight=weights, categorical_feature=categorical,
    )


def exit_scores(model, data, target):
    exit_class = 1 if target == "exit" else 0
    index = np.flatnonzero(model.classes_ == exit_class)
    return model.predict_proba(data)[:, index[0]] if len(index) else np.zeros(len(data))


def source_threshold(labels, scores, weights=None):
    if not np.any(labels) or np.all(labels):
        raise ValueError("Source threshold selection requires Exit and Continue rows")
    precision, recall, thresholds = precision_recall_curve(labels, scores, sample_weight=weights)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros(len(thresholds)), where=denominator > 0)
    best = len(f1) - 1 - np.argmax(f1[::-1])
    return {"threshold": float(thresholds[best]), "validation_exit_f1": float(f1[best])}


def operating_points(labels, scores, threshold):
    if not labels.any() or labels.all():
        raise ValueError("Operating points require Exit and Continue rows")

    def at(value):
        positive = scores >= value
        tp = int(np.count_nonzero(positive & labels))
        fp = int(np.count_nonzero(positive & ~labels))
        return {"threshold": float(value), "tp": tp, "fp": fp, "recall": tp / int(labels.sum()),
                "fpr": fp / int((~labels).sum())}

    _, recall, thresholds = precision_recall_curve(labels, scores)
    at_half = thresholds[np.flatnonzero(recall[:-1] >= .5)[-1]]
    return {"source_threshold_on_test": at(threshold), "test_at_50pct_recall": at(at_half)}


def fit_summary(partitions):
    return {name: {"interactions": len(part), "groups": part["group"].nunique(),
                   "sessions": part["session"].nunique()} for name, part in partitions.items()}


def ap_bootstrap(labels, groups, scores, contrasts, resamples=1000):
    unique, codes = np.unique(groups, return_inverse=True)
    if not len(unique) or not len(scores) or resamples < 1 or len(labels) != len(codes):
        raise ValueError("Bootstrap needs aligned test rows, groups, scores and resamples")
    points = {name: float(average_precision_score(labels, score)) for name, score in scores.items()}
    prep = [pilot.grouped_ap_inputs(labels, score, codes) for score in scores.values()]
    rng = np.random.default_rng(SEED)
    draws = np.empty((resamples, len(prep)))
    for i in range(resamples):
        weights = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        draws[i] = [pilot.weighted_ap(values, weights) for values in prep]
    indices = {name: j for j, name in enumerate(scores)}
    reports, effects = {}, {}
    for name, terms in contrasts.items():
        effect = sum(weight * draws[:, indices[key]] for key, weight in terms.items())
        estimate = sum(weight * points[key] for key, weight in terms.items())
        reports[name] = {"difference": estimate, "ci_95": np.percentile(effect, [2.5, 97.5]).tolist()}
        effects[name] = effect
    return {"exit_ap": points, "contrasts": reports, "test_groups": len(unique),
            "resamples": resamples, "seed": SEED}, effects


def difference(a, b):
    return {a: 1, b: -1}


def common_experiment(target, data, transfers, resamples=1000, *, fitter=None):
    fitter = fit if fitter is None else fitter
    train, test = data[target]["train"], data[target]["test"]
    test_x, y = test[COMMON], test["exit"].to_numpy(dtype=bool)
    sources = {name: splits["train"] for name, splits in data.items() if name != target}
    sizes = group_sizes(train)
    scores, details, contrasts = {}, {}, {}

    def run(key, partitions, equal=False):
        model = fitter(partitions, COMMON, "exit", equal)
        scores[key] = exit_scores(model, test_x, "exit")
        details[key] = {"fitting": fit_summary(partitions), "platform_weight": "equal" if equal else "natural"}

    for pct in PERCENTAGES:
        print(f"T6 common {target} {pct}%", flush=True)
        selected = sizes.index[:(len(sizes) * pct + 99) // 100]
        local = subset(train, selected)
        base = f"{pct}/local"
        run(base, {target: local})
        for mode in ("natural", "equal"):
            key = f"{pct}/pooled_{mode}"
            run(key, {target: local, **sources}, equal=mode == "equal")
            contrasts[key + "_minus_local"] = difference(key, base)
        if pct < 100:
            budget = len(train) // 10 // len(sources) * len(sources)
            extra_local = volume_subset(train, sizes.iloc[len(selected):], budget)
            local_key, external_key = f"{pct}/equal_volume_local", f"{pct}/equal_volume_external"
            q = budget // len(sources)
            external = {name: volume_subset(part, group_sizes(part), q) for name, part in sources.items()}
            run(local_key, {target: pd.concat([local, extra_local])})
            run(external_key, {target: local, **external})
            details[local_key].update(added_interaction_budget=budget, added_interactions=len(extra_local))
            details[external_key].update(added_interaction_budget=budget,
                                         added_interactions=sum(map(len, external.values())))
            contrasts[local_key + "_minus_local"] = difference(local_key, base)
            contrasts[external_key + "_minus_local"] = difference(external_key, base)
            contrasts[external_key + "_minus_equal_volume_local"] = difference(external_key, local_key)
            for mode in ("natural", "equal"):
                key = f"{pct}/pooled_{mode}"
                contrasts[key + "_minus_equal_volume_local"] = difference(key, local_key)

    heldout = {}
    for name, model, provenance in transfers:
        key = f"transfer/{name}"
        scores[key] = exit_scores(model, test_x, "exit")
        contrasts[key + "_minus_local100"] = difference(key, "100/local")
        heldout[key] = {**provenance, **operating_points(y, scores[key], provenance["threshold"])}
    metrics, effects = ap_bootstrap(y, test["group"].to_numpy(), scores, contrasts, resamples)
    return {"training": details, "held_out": heldout, **metrics}, effects


def fit_transfers(data, target, *, fitter=None):
    fitter = fit if fitter is None else fitter
    sources = {name: parts for name, parts in data.items() if name != target}
    configurations = [(name, {name: parts}, False) for name, parts in sources.items()]
    configurations.extend((f"pooled_{mode}", sources, mode == "equal") for mode in ("natural", "equal"))
    for name, source, equal in configurations:
        print(f"T7 common {name} -> {target}", flush=True)
        train = {key: part["train"] for key, part in source.items()}
        val = {key: part["validation"] for key, part in source.items()}
        model = fitter(train, COMMON, "exit", equal)
        x, y, weight = stacked(val, COMMON, "exit", equal)
        threshold = source_threshold(y, exit_scores(model, x, "exit"), weight)
        yield name, model, {"fitting": fit_summary(train), "threshold_validation": fit_summary(val),
                            "platform_weight": "equal" if equal else "natural", **threshold}


def action_experiment(target, data, resamples=1000, *, fitter=None):
    fitter = fit if fitter is None else fitter
    local, test = data[target]["train"], data[target]["test"]
    x, y = test[ALIGNED], test["exit"].to_numpy(dtype=bool)
    sources = {name: parts["train"] for name, parts in data.items() if name != target}
    source_val = {name: parts["validation"] for name, parts in data.items() if name != target}
    target_val = data[target]["validation"]
    conditional = local.loc[local["exit"].eq(0)]
    started = perf_counter()
    second = fitter({target: conditional}, ALIGNED, "next_action")
    second_seconds = perf_counter() - started
    test_continue = second.predict(x)
    scores, details, contrasts, hybrid, heldout = {}, {}, {}, {}, {}
    for pct in (*PERCENTAGES, "transfer"):
        print(f"T6/T7 action {target} {pct}", flush=True)
        if pct == "transfer":
            configurations = {"heldout": sources}
        else:
            sizes = group_sizes(local)
            selected = subset(local, sizes.index[:(len(sizes) * pct + 99) // 100])
            configurations = {"local": {target: selected}, "pooled": {target: selected, **sources}}
        for mode, partitions in configurations.items():
            prefix = f"{pct}/{mode}"
            details[prefix] = fit_summary(partitions)
            for kind, label in (("unified", "next_action"), ("independent", "exit")):
                started = perf_counter()
                model = fitter(partitions, ALIGNED, label, equal=mode != "local")
                elapsed = perf_counter() - started
                key = f"{prefix}/{kind}"
                scores[key] = exit_scores(model, x, label)
                if mode == "heldout":
                    vx, vy, weight = stacked(source_val, ALIGNED, label, equal=True)
                    point = source_threshold(vy == (0 if kind == "unified" else 1),
                                             exit_scores(model, vx, label), weight)
                    heldout[key] = {**point, "threshold_validation": fit_summary(source_val),
                                    **operating_points(y, scores[key], point["threshold"])}
                elif kind == "independent":
                    threshold = source_threshold(target_val["exit"].to_numpy(dtype=bool),
                                                 exit_scores(model, target_val[ALIGNED], label))
                    pred = np.where(scores[key] >= threshold["threshold"], 0, test_continue)
                    truth = test["next_action"].to_numpy()
                    f1 = f1_score(truth, pred, labels=np.arange(len(ACTIONS)), average=None, zero_division=0)
                    hybrid[key] = {**threshold, "macro_f1": float(f1.mean()),
                                   "class_f1": dict(zip(ACTIONS, f1.tolist())), "exit_fit_seconds": elapsed}
        if pct == "transfer":
            a, b = "transfer/heldout", "100/local"
            contrasts["transfer_independent_minus_unified"] = difference(a + "/independent", a + "/unified")
        else:
            a, b = f"{pct}/pooled", f"{pct}/local"
        uni = difference(a + "/unified", b + "/unified")
        indep = difference(a + "/independent", b + "/independent")
        contrasts[f"{pct}/unified"] = uni
        contrasts[f"{pct}/independent"] = indep
        contrasts[f"{pct}/difference_in_differences"] = {**indep, **{key: -v for key, v in uni.items()}}
    report, effects = ap_bootstrap(y, test["group"].to_numpy(), scores, contrasts, resamples)
    return {**report, "training": details, "held_out": heldout, "fixed_local_stage2": {
        "training": fit_summary({target: conditional}), "fit_seconds": second_seconds,
        "validation": fit_summary({target: target_val}), "results": hybrid,
    }}, effects


def platform_average(reports, effects):
    ap_keys = set.intersection(*(set(report["exit_ap"]) for report in reports))
    contrasts = set.intersection(*(set(effect) for effect in effects))
    return {
        "exit_ap": {key: float(np.mean([report["exit_ap"][key] for report in reports])) for key in sorted(ap_keys)},
        "contrasts": {
            key: {
                "difference": float(np.mean([report["contrasts"][key]["difference"] for report in reports])),
                "ci_95": np.percentile(np.mean([effect[key] for effect in effects], axis=0), [2.5, 97.5]).tolist(),
            } for key in sorted(contrasts)
        },
    }


def main():
    started = perf_counter()
    data, audits, seen, seen_items, seen_sessions = {}, {}, set(), set(), set()
    for name, parts, report, items in cohorts():
        print(f"Audit {name}: {report['prefix_audit']}", flush=True)
        identifiers = {key for part in parts.values() for key in part["group"].unique()}
        sessions = {key for part in parts.values() for key in part["session"].unique()}
        if seen & identifiers or seen_items & items or seen_sessions & sessions:
            raise AssertionError("Cross-platform group, item or session key collision")
        seen.update(identifiers)
        seen_items.update(items)
        seen_sessions.update(sessions)
        report.update(distinct_retained_items=len(items), distinct_retained_groups=len(identifiers),
                      distinct_retained_sessions=len(sessions))
        data[name], audits[name] = parts, report
    common, common_effects, action, action_effects = {}, [], {}, []
    for target in data:
        common[target], effects = common_experiment(target, data, fit_transfers(data, target))
        common_effects.append(effects)
    aligned_data = {name: data[name] for name in ACTION_MAPPING}
    for target in aligned_data:
        action[target], effects = action_experiment(target, aligned_data)
        action_effects.append(effects)
    result = {
        "cohorts": audits, "cross_platform_id_collisions": {"group": 0, "item": 0, "session": 0},
        "common_features": COMMON,
        "action_aligned_features": ALIGNED, "actions": ACTIONS, "action_mapping": ACTION_MAPPING,
        "lightgbm": PARAMS,
        "policies": {
            "prefix": "Current items count toward diversity; repeat counts prior occurrences of distinct current items. "
                      "Consecutive means overlap with the immediately previous interaction. Empty item sets never match.",
            "sampling": "Fixed seeded pandas group-key hash order. Ceil group fractions, nested within target training only. "
                        "Volume control uses 10% of full target training interactions rounded down to a multiple of the "
                        "source count. Take whole groups in hash order and fill the remainder with whole groups. "
                        "Added volumes match exactly and are equal among sources.",
            "weights": "No class reweighting. Equal domain weight sets total row weight equal across training platforms.",
            "transfer": "Source only for fit and threshold (max source validation Exit F1; highest threshold breaks ties). "
                        "No fitted preprocessing; action mapping fixed. Report 50% recall descriptively on target test.",
            "time": "Historical domain transfer, not future prediction: UCI 2008, REES46 2019, Coveo shifted 2019 timestamps, "
                    "OTTO 2022. Coveo real-time ordering versus REES46 is not knowable from shifted dates.",
            "bootstrap": "1000 paired cluster resamples, seed 42. Aggregate intervals use independent platform draws.",
            "scope": "Exploratory reuse of formal test windows; single training seed; MerRec not included.",
        },
        "common_exit": common, "common_exit_equal_platform_mean": platform_average(list(common.values()), common_effects),
        "action_aligned": action, "action_equal_platform_mean": platform_average(list(action.values()), action_effects),
        "wall_seconds": perf_counter() - started,
    }
    output = ROOT / "results/formal_cross_platform.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
