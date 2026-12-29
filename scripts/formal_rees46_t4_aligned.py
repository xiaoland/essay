import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

if __package__:
    from . import formal_otto_sessions as visits, formal_rees46_extensions as ext
else:
    import formal_otto_sessions as visits
    import formal_rees46_extensions as ext


formal, rees, pilot = ext.formal, ext.rees, ext.pilot
GAPS = visits.GAPS
TARGETS = visits.TARGETS
DAY = pd.Timedelta(hours=24)
SPLIT_ENDS = tuple(boundary - pd.Timedelta(seconds=1) for boundary in pilot.BOUNDARIES[1:])


def first_cart_outcomes(data, original, split_ends=SPLIT_ENDS):
    visit_labels = pilot.first_cart_labels(data)
    carts = data.loc[visit_labels.index, ["user_id", "session_id", "event_time", "split"]].copy()
    carts[TARGETS[0]] = visit_labels
    ends = data.groupby("session_id", sort=False)["event_time"].max()
    carts["continued_after_cart"] = carts["event_time"].lt(carts["session_id"].map(ends))
    deadline = carts["event_time"] + DAY
    observed = deadline.le(carts["split"].map(dict(enumerate(split_ends))))
    orders = original.loc[original["has_purchase"], ["user_id", "event_time"]].rename(
        columns={"event_time": "purchase_time"}
    )
    next_order = pd.merge_asof(
        carts[["user_id", "event_time"]].assign(cart_index=carts.index).sort_values("event_time"),
        orders.sort_values("purchase_time"), left_on="event_time", right_on="purchase_time",
        by="user_id", direction="forward", allow_exact_matches=False,
    ).set_index("cart_index")["purchase_time"].reindex(carts.index)
    carts[TARGETS[1]] = (~next_order.le(deadline)).where(observed).astype("Int8")
    return carts


def fitted_scores(data, features, category_labels, action_labels, weight):
    fit, test = data["split"].eq(0), data["split"].eq(2)
    exits = category_labels == 0
    if not np.array_equal(exits, action_labels == 0):
        raise AssertionError("Next-action and next-category must share the Exit label")
    x_train, x_test = features.loc[fit], features.loc[test]
    binary = formal.fit_model(x_train, exits[fit].astype(int), weight)
    models = {"IndepExit": binary.predict_proba(x_test)[:, 1]}
    for task, labels in (("next_action", action_labels), ("next_category", category_labels)):
        model = formal.fit_model(x_train, labels[fit], weight)
        models[task] = rees.aligned_probabilities(model, x_test, int(labels[fit].max()) + 1)[:, 0]
    scores = {name: pd.Series(values, index=x_test.index) for name, values in models.items()}
    metrics = {name: float(average_precision_score(exits[test], values)) for name, values in models.items()}
    return scores, metrics


def screen_target(carts, features, scores, target, weight, resamples=1000):
    train = carts.loc[carts["split"].eq(0), target].dropna()
    test = carts.loc[carts["split"].eq(2), target].dropna()
    if train.nunique() != 2 or test.empty:
        raise ValueError(f"{target}: screening requires both training outcomes and eligible test visits")
    direct = formal.fit_model(features.loc[train.index], train.to_numpy(dtype=int), weight)
    direct_scores = direct.predict_proba(features.loc[test.index])[:, 1]
    truth = test.to_numpy(dtype=int)
    users = carts.loc[test.index, "user_id"].to_numpy()
    results = {}
    for task in ("next_action", "next_category"):
        rankers = {
            "UnifExit": scores[task].loc[test.index].to_numpy(),
            "IndepExit": scores["IndepExit"].loc[test.index].to_numpy(),
            "DirectNP": direct_scores,
        }
        results[task] = {**visits.screening_metrics(truth, rankers), "paired_user_bootstrap": rees.bootstrap_first_cart(
            truth, users, rankers, resamples=resamples, cutoffs=visits.otto.CUTOFFS, contrasts=visits.otto.RANK_CONTRASTS,
        )}
    return {"eligible_train_visits": len(train), "eligible_test_visits": len(test), **results}


def run_gap(interactions, gap):
    data, exclusions = pilot.reconstruct_sessions(interactions, gap)
    vocab = pilot.category_vocab(data.loc[data["split"].eq(0), "level1"])
    data["category"] = pilot.map_categories(data["level1"], vocab)
    features = pilot.prefix_features(data)
    category_labels = pilot.target_labels(data).to_numpy()
    action_labels = ext.next_action(data, ext.current_action(data))
    carts = first_cart_outcomes(data, interactions)
    report = {
        "exclusions": exclusions, "features": list(features), "category_vocab": vocab,
        "prefix_audit": pilot.audit_prefixes(data, features), "cart_cohorts": visits.cart_cohorts(carts),
        "splits": {}, "weights": {},
    }
    for i, name in enumerate(pilot.SPLITS):
        block = data.loc[data["split"].eq(i)]
        mask = data["split"].eq(i).to_numpy()
        report["splits"][name] = {
            "visits": block["session_id"].nunique(), "interactions": len(block),
            "users": block["user_id"].nunique(), "end_inclusive_utc": SPLIT_ENDS[i].isoformat(),
            "next_action_counts": dict(zip(ext.ACTIONS, np.bincount(action_labels[mask], minlength=len(ext.ACTIONS)).tolist())),
        }
    for mode, weight in formal.WEIGHTS.items():
        print(f"T4 REES46 {gap}m {mode}", flush=True)
        scores, metrics = fitted_scores(data, features, category_labels, action_labels, weight)
        report["weights"][mode] = {"test_exit_ap": metrics, "first_cart": {
            target: screen_target(carts, features, scores, target, weight) for target in TARGETS
        }}
    return report


def main():
    started = perf_counter()
    events, cohort = rees.load_cohort(rees.CANDIDATE, rees.PILOT)
    interactions, quality = pilot.merge_interactions(events)
    del events
    result = {
        "cohort": cohort, "merge": quality, "primary_gap_minutes": 60,
        "policies": {
            "input": "Formal REES46 bucket 1 and prefix features. Two label spaces on identical rows and features. "
                     "Independent Exit is shared because both tasks have identical Exit labels.",
            "sessionization": "Merge same-user same-second rows before reconstructing visits at gaps strictly above "
                              "the stated threshold; use formal REES46 calendar splits and discard edge/crossing visits.",
            "eligibility": "First cart interaction of each retained visit with no purchase earlier or at the same second.",
            "window": "Follow the same user across all original merged interactions, including visits removed from scoring. "
                      "Purchase at +24h counts; exclude carts whose deadline is beyond the inclusive split end. "
                      "Coverage is limited to purchases observed on the platform.",
            "ranking": "Separate Direct NP per gap, target and class weight, shared across label spaces. "
                       "Ceiling Top-K; fixed score ties follow retained input order. "
                       "1000 paired user-cluster resamples reselect Top-K; seed 42.",
        },
        "gaps": {str(gap): run_gap(interactions, gap) for gap in GAPS},
        "wall_seconds": perf_counter() - started,
    }
    output = rees.ROOT / "results/formal_rees46_t4_aligned.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
