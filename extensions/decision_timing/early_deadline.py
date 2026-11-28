#!/usr/bin/env python3
"""Exploratory comparison of usable minute-five and minute-ten persistence gates.

The historical specification preceded these fits, after the historical outcomes
had informed earlier study components. Its digest is retained in
provenance/specification_lineage.csv; specifications/early_deadline.md is the
current scientific description. This is not a holdout evaluation.
Both deadlines are refitted on one feature-complete population without requiring
a forecast; its crosswalk to the earlier matched cohort is retained. Existing
scientific references and the protected prospective protocol are never modified.

Run with --fit to refit and evaluate; omit --fit to evaluate saved probabilities.
Choose a new output directory outside reference directories.
"""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse
import hashlib
import itertools
import json
import sys
import time
import warnings
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd

DEADLINES = (5, 10)
VARIANTS = ("default", "round_trip")
LEARNERS = ("boost", "logit")
RATIOS = (1, 4, 10, 14, 16, 20, 25, 50)
ORDERINGS = ("score_first", "event_first")
POLICIES = ("raw", "timing5", "timing10", "history5", "history10", "price5", "local5", "price10", "local10")
ELEMENTARY = ("raw", "timing5", "timing10")
SIMPLE = ELEMENTARY + ("history5", "history10")
FITTED = ("price5", "local5", "price10", "local10")
DAYS = pd.date_range("2026-01-01", "2026-11-01", inclusive="left", freq="D", tz="UTC")
BASE_FEATURES = ("price", "absolute_price", "quote_gap", "price_range", "distance100")
LOCAL_FEATURES = BASE_FEATURES + ("si", "momentum", "ace")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(frame, path):
    frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0} if str(path).endswith(".gz") else None)


def inputs(repo):
    ext = repo / "extensions/decision_timing"
    return {"panel": repo / "data/quarters.csv.gz",
            "histories": ext / "event_histories/event_histories_2025_2026.csv.gz",
            "plan": repo / "specifications/early_deadline.md"}


def verify_prediction_inputs(repo, fit_receipt):
    """Verify data directly and distinguish a historical plan from its successor.

    A saved fit receipt retains the digest of the document actually used for
    that fit. Editorial normalization must never rewrite that historical digest.
    Fresh refits instead record the current specification's digest.
    """
    import csv
    current = {key: sha(path) for key, path in inputs(repo).items()}
    recorded = fit_receipt["input_sha256"]
    assert set(recorded) == set(current)
    assert all(recorded[key] == current[key] for key in ("panel", "histories"))
    entries = list(csv.DictReader((repo / "provenance/specification_lineage.csv").open()))
    matches = [row for row in entries if row["current_path"] == "specifications/early_deadline.md"]
    assert len(matches) == 1
    entry = matches[0]
    assert entry["current_sha256"] == current["plan"]
    assert recorded["plan"] in (entry["historical_sha256"], current["plan"])
    assert fit_receipt["plan_sha256"] == recorded["plan"]
    return {"recorded_fit_inputs": recorded, "current_evaluation_inputs": current,
            "historical_path": entry["historical_path"], "current_path": entry["current_path"],
            "specification_role": "historical_fit_record" if recorded["plan"] != current["plan"] else "current_refit_record",
            "data_hashes_match": True,
            "scope": "The fit record preserves its original plan hash. The current specification is separately authenticated; editorial changes do not create a new preregistration."}


def prepare(repo, variant):
    files = inputs(repo)
    panel = pd.read_csv(files["panel"], parse_dates=["quarter"],
                        float_precision="round_trip" if variant == "round_trip" else None).set_index("quarter").sort_index()
    histories = pd.read_csv(files["histories"], parse_dates=["quarter"], float_precision="round_trip")
    histories = histories.loc[histories.lag.eq(0)].set_index("quarter").sort_index()
    assert histories.index.min() == pd.Timestamp("2025-01-01", tz="UTC")
    assert histories.index.max() == pd.Timestamp("2026-10-31 23:45", tz="UTC")
    panel = panel.reindex(histories.index)
    x = {}
    for d in DEADLINES:
        v = pd.DataFrame(index=panel.index)
        v["price"] = panel[f"price{d}"]
        v["absolute_price"] = abs(v.price)
        v["quote_gap"] = panel[f"gap{d}"]
        v["price_range"] = panel[f"range{d}"]
        v["distance100"] = abs(v.price - 100)
        for field in ("si", "momentum", "ace"):
            v[field] = np.arcsinh(panel[f"{field}{d}"] / 50)
        x[d] = v
    complete = histories.complete_history & histories.validated_outcome
    feature_complete = np.isfinite(x[5]).all(axis=1) & np.isfinite(x[10]).all(axis=1)
    eligible = complete & feature_complete
    common = histories.loc[eligible].copy()
    assert panel.loc[common.index, "final_status"].eq("validated").all()
    assert np.array_equal(panel.loc[common.index, "final_price"].gt(100).to_numpy(),
                          common.persistent_100.to_numpy().astype(bool))
    test = common.loc[common.index.year == 2026].copy()
    assert test.index.is_unique and test.index.is_monotonic_increasing
    assert test.first_bin_100.ge(0).all()
    return panel, histories, x, common, test


def cohort_records(histories, common, test):
    historical = histories.loc[histories.index.year == 2026]
    old = historical.loc[historical.original_matched]
    broad = historical.loc[historical.complete_history & historical.validated_outcome]
    both = test.loc[test.index.isin(old.index)]
    populations = {"common_price_local": test, "original_matched": old,
                   "common_and_original_matched": both, "broad_complete_validated": broad}
    rows = []
    for population, frame in populations.items():
        events = frame.loc[frame.first_bin_100.gt(0)]
        y = events.persistent_100.astype(bool)
        for ordering, d in itertools.product(ORDERINGS, DEADLINES):
            open_ = events.first_bin_100.ge(d) if ordering == "score_first" else events.first_bin_100.gt(d)
            rows.append(dict(population=population, ordering=ordering, deadline=d, eligible_quarters=len(frame),
                             no_event_quarters=int(frame.first_bin_100.eq(0).sum()), first_events=len(events),
                             transient=int((~y).sum()), persistent=int(y.sum()), open_events=int(open_.sum()),
                             open_transient=int((open_ & ~y).sum()), open_persistent=int((open_ & y).sum())))
    flow = [
        ("calendar_2026", len(historical)),
        ("complete_price_histories_2026", int(historical.complete_history.sum())),
        ("complete_validated_2026", len(broad)),
        ("common_price_local_2026", len(test)),
        ("original_matched_2026", len(old)),
        ("common_and_original_matched", len(both)),
        ("new_common_only", int((~test.index.isin(old.index)).sum())),
        ("original_matched_only", int((~old.index.isin(test.index)).sum())),
        ("common_price_local_2025", int((common.index.year == 2025).sum())),
    ]
    return pd.DataFrame(rows), pd.DataFrame(flow, columns=["population_step", "quarters"])


def fit(repo, out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    import sklearn
    started = time.monotonic()
    plan_before = sha(inputs(repo)["plan"])
    frames, windows, members, convergence = [], [], [], []
    fixed_test = None
    for variant in VARIANTS:
        panel, histories, x, common, test = prepare(repo, variant)
        if fixed_test is None:
            fixed_test = test.index
            cohorts, flow = cohort_records(histories, common, test)
            save(cohorts, out / "early_cohorts.csv")
            save(flow, out / "early_cohort_flow.csv")
            saved_cohort = test[["first_bin_100", "persistent_100", "original_matched"]].rename(
                columns={"first_bin_100": "first_bin", "persistent_100": "persistent"}).reset_index()
            save(saved_cohort, out / "early_cohort_quarters.csv.gz")
        else:
            assert fixed_test.equals(test.index)
        for d in DEADLINES:
            training_eligible = common.loc[common.first_bin_100.ge(d)]
            for learner in LEARNERS:
                prediction = pd.DataFrame(index=test.index)
                prediction.index.name = "quarter"
                prediction["variant"], prediction["learner"], prediction["deadline"] = variant, learner, d
                for month in sorted(test.index.strftime("%Y-%m").unique()):
                    T = pd.Timestamp(month + "-01", tz="UTC")
                    C = T - pd.DateOffset(months=1)
                    left, right = C - pd.Timedelta(days=180), C - pd.Timedelta(days=30)
                    train = training_eligible.loc[(training_eligible.index >= left) & (training_eligible.index < right)]
                    te = test.index[test.index.strftime("%Y-%m") == month]
                    assert len(train) > 0 and len(te) > 0
                    assert train.index.max() < right < C < T <= te.min()
                    y = train.persistent_100.astype(int)
                    frequency = float(y.mean())
                    prediction.loc[te, "p_history"] = frequency
                    prediction.loc[te, "train_events"] = len(train)
                    prediction.loc[te, "train_transient"] = int((1-y).sum())
                    if learner == LEARNERS[0]:
                        members.append(pd.DataFrame({"quarter": train.index, "variant": variant, "deadline": d,
                                                     "test_month": month, "persistent": y.to_numpy()}))
                    member_sha = hashlib.sha256(("\n".join(train.index.astype(str)) + "\n").encode()).hexdigest()
                    for arm, cols in (("price", BASE_FEATURES), ("local", LOCAL_FEATURES)):
                        single = y.nunique() < 2
                        if single:
                            prob = np.repeat(frequency, len(te))
                        else:
                            if learner == "boost":
                                model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=12,
                                    min_samples_leaf=50, l2_regularization=1, learning_rate=.06,
                                    early_stopping=False, random_state=2511)
                            else:
                                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always", ConvergenceWarning)
                                model.fit(x[d].loc[train.index, list(cols)], y)
                            for warning in caught:
                                if issubclass(warning.category, ConvergenceWarning):
                                    convergence.append(dict(variant=variant, learner=learner, deadline=d, month=month,
                                                            arm=arm, warning=str(warning.message)))
                            assert np.array_equal(model.classes_, [0, 1])
                            prob = model.predict_proba(x[d].loc[te, list(cols)])[:, 1]
                        assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
                        prediction.loc[te, "p_" + arm] = prob
                        windows.append(dict(variant=variant, learner=learner, deadline=d, arm=arm, month=month,
                            training_events=len(train), training_transient=int((1-y).sum()), training_persistent=int(y.sum()),
                            planned_start=str(left), planned_end_exclusive=str(right), maturity_boundary=str(C),
                            actual_start=str(train.index.min()), actual_end=str(train.index.max()),
                            test_start=str(te.min()), test_end=str(te.max()), test_quarters=len(te),
                            history_probability=frequency, single_class_fallback=single, membership_sha256=member_sha))
                frames.append(prediction.reset_index())
                print("fit", variant, d, learner, flush=True)
    assert len(windows) == 160
    probabilities = pd.concat(frames, ignore_index=True)
    assert len(probabilities) == len(fixed_test) * 8
    assert probabilities.notna().all().all()
    save(probabilities, out / "early_predictions.csv.gz")
    save(pd.DataFrame(windows), out / "early_fit_windows.csv")
    save(pd.concat(members, ignore_index=True), out / "early_training_events.csv.gz")
    assert sha(inputs(repo)["plan"]) == plan_before
    receipt = dict(status="PASS", fits=160, prediction_rows=len(probabilities), evaluation_quarters=len(fixed_test),
                   plan_sha256=plan_before, input_sha256={k:sha(p) for k,p in inputs(repo).items()},
                   prediction_sha256=sha(out / "early_predictions.csv.gz"), cohorts_sha256=sha(out / "early_cohort_quarters.csv.gz"),
                   sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, python=sys.version.split()[0],
                   convergence_warnings=convergence, single_class_fallbacks=int(pd.DataFrame(windows).single_class_fallback.sum()),
                   max_outcome="2026-10-31", feature_sets={"price":BASE_FEATURES, "local":LOCAL_FEATURES},
                   seconds=round(time.monotonic()-started, 3),
                   scope="Exploratory refits of both deadlines on one complete-history price/local cohort; no forecast-completeness requirement; fixed earlier training dates and no tuning.")
    (out / "early_fit_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def bootstrap_weights(block, draws):
    generator = np.random.default_rng(261126440 + block)
    n = len(DAYS)
    starts = generator.integers(n, size=(draws, (n + block - 1) // block))
    sampled = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    weights = np.zeros((draws, n), dtype=float)
    np.add.at(weights, (np.arange(draws)[:, None], sampled), 1)
    return weights


def display_tables(out, counts, contrasts, windows, cohorts):
    # Complete penalty grid, with a separate panel for each learner; parsers and
    # event-first ordering remain in the comprehensive scientific result tables.
    label = {"raw":"Forward every original alert", "timing5":"Suppress all still-open alerts at minute 5",
             "timing10":"Suppress all still-open alerts at minute 10", "history5":"Historical frequency at minute 5",
             "history10":"Historical frequency at minute 10", "price5":"Price-only model at minute 5",
             "local5":"Current-local model at minute 5", "price10":"Price-only model at minute 10",
             "local10":"Current-local model at minute 10"}
    c = cohorts.query('population == "common_price_local"').copy()
    c = c[["ordering", "deadline", "eligible_quarters", "first_events", "transient", "persistent", "open_transient", "open_persistent"]]
    save(c, out / "Table_S57A_Deadline_Cohort.csv")
    w = windows.query('variant == "default" and learner == "boost" and arm == "price"')
    w = w.pivot(index="month", columns="deadline", values=["training_events", "training_transient"])
    w.columns = [f"{field}_d{d}" for field,d in w.columns]
    save(w.reset_index(), out / "Table_S57B_Deadline_Training.csv")
    primary = counts.query('variant == "default" and ordering == "score_first"')
    rows = []
    for learner in LEARNERS:
        for policy in POLICIES:
            g = primary.loc[primary.learner.eq(learner) & primary.policy.eq(policy)].set_index("ratio")
            rows.append({"learner":learner, "policy":label[policy],
                         **{f"r_{r}":f"{g.loc[r,'gain_over_elementary_per1000']:.3f}" for r in RATIOS}})
    save(pd.DataFrame(rows), out / "Table_S58_Deadline_Policy_Gains.csv")
    # The ratio20 illustration and these contrasts were fixed in the plan;
    # both learners are shown regardless of direction or uncertainty.
    selected = [("local5","local10"), ("price5","price10"), ("local5","price5"), ("local10","price10"),
                ("local5","raw"), ("local5","timing5"), ("local5","timing10"),
                ("local10","raw"), ("local10","timing5"), ("local10","timing10")]
    display = []
    for learner, (a,b) in itertools.product(LEARNERS, selected):
        part = contrasts.query('variant == "default" and ordering == "score_first" and ratio == 20 and learner == @learner and block_days == 7')
        direct = part.loc[part.policy_a.eq(a) & part.policy_b.eq(b)]
        sign = 1
        if len(direct) == 0:
            direct = part.loc[part.policy_a.eq(b) & part.policy_b.eq(a)]
            sign = -1
        assert len(direct) == 1
        r = direct.iloc[0]
        lo, hi = (r.pointwise_lo, r.pointwise_hi) if sign == 1 else (-r.pointwise_hi, -r.pointwise_lo)
        slo, shi = (r.simultaneous_lo, r.simultaneous_hi) if sign == 1 else (-r.simultaneous_hi, -r.simultaneous_lo)
        display.append(dict(learner=learner, comparison=f"{label[a]} minus {label[b]}",
                            advantage=f"{sign*r.gain_a_minus_b_per1000:.3f}",
                            pointwise_95=f"[{lo:.3f}, {hi:.3f}]", simultaneous_95=f"[{slo:.3f}, {shi:.3f}]"))
    save(pd.DataFrame(display), out / "Table_S59_Deadline_Contrasts_r20.csv")


def focused_diagnostics(cohort, calculator, counts):
    """Exact time exclusion and declared post-result concentration diagnostic.

    No new models, ratios or inferential claims are selected. The concentration
    check was added after observing the ratio20 logistic result; it conditions
    on the same actions and reports every month omission for two comparators.
    """
    exclusion, concentration, monthly, leave_month = [], [], [], []
    for ordering in ORDERINGS:
        primary = counts.query('variant == "default" and learner == "boost" and ratio == 20 and ordering == @ordering').set_index("policy")
        early_t, early_p = int(primary.loc["timing5", "blocked_transient"]), int(primary.loc["timing5", "blocked_persistent"])
        late_t = int(primary.loc["timing10", "blocked_transient"])
        difference = early_t - late_t
        assert difference > 0
        threshold = Fraction(early_p, difference)
        exclusion.append(dict(ordering=ordering, early_deadline=5, late_deadline=10,
                              early_open_transient=early_t, early_open_persistent=early_p, late_open_transient=late_t,
                              extra_transient_reach=difference, ratio_exact=str(threshold), ratio=float(threshold),
                              strict_exclusion_condition="r > ratio", equality="Early timing ties the late oracle at the boundary",
                              assumptions="positive persistent-event penalty; zero elementary and candidate costs; same fixed complete cohort"))
        for variant in VARIANTS:
            ev = calculator.loc[calculator.variant.eq(variant) & calculator.learner.eq("logit")].copy()
            y = ev.persistent.to_numpy(bool)
            first = ev.first_bin.to_numpy()
            open_ = first >= 5 if ordering == "score_first" else first > 5
            local = open_ & (ev.p_local5.to_numpy() < 20/21)
            price = open_ & (ev.p_price5.to_numpy() < 20/21)
            month = ev.quarter.dt.strftime("%Y-%m")
            for comparator, blocked in (("timing5",open_), ("price5",price)):
                contribution = (local.astype(int)-blocked.astype(int))*np.where(y, -1, 20)
                nonzero = contribution != 0
                daily = pd.DataFrame({"day":ev.quarter.dt.normalize(),"contribution":contribution}).groupby("day").contribution.sum()
                by_month = pd.DataFrame({"month":month,"contribution":contribution}).groupby("month").contribution.sum().reindex(
                    [f"2026-{m:02d}" for m in range(1,11)], fill_value=0)
                key = dict(variant=variant, learner="logit", ordering=ordering, ratio=20, policy="local5", comparator=comparator)
                total = int(contribution.sum())
                concentration.append(dict(**key, total_gain=total, gain_per1000=1000*total/len(cohort),
                    affected_quarters=int(nonzero.sum()), affected_days=int(daily.ne(0).sum()), affected_months=int(by_month.ne(0).sum()),
                    beneficial_quarters=int((contribution>0).sum()), adverse_quarters=int((contribution<0).sum()),
                    persistent_saved=int(((~local)&blocked&y).sum()), extra_transient_forwarded=int(((~local)&blocked&~y).sum()),
                    largest_day_gain=int(daily.max()), largest_month_gain=int(by_month.max()),
                    largest_month_share=float(by_month.max()/total) if total else np.nan))
                for mo,value in by_month.items():
                    monthly.append(dict(**key, month=mo, gain=int(value)))
                    remaining_n=int((cohort.index.strftime("%Y-%m") != mo).sum())
                    remaining_gain=total-int(value)
                    leave_month.append(dict(**key, omitted_month=mo, remaining_quarters=remaining_n,
                                            remaining_gain=remaining_gain, remaining_gain_per1000=1000*remaining_gain/remaining_n))
    return {
        "early_oracle_exclusion.csv":pd.DataFrame(exclusion),
        "early_r20_logit_concentration.csv":pd.DataFrame(concentration),
        "early_r20_logit_monthly.csv":pd.DataFrame(monthly),
        "early_r20_logit_leave_month.csv":pd.DataFrame(leave_month),
    }


def evaluate(repo, predictions_dir, out, draws=12000):
    start = time.monotonic()
    fit_receipt = json.loads((predictions_dir / "early_fit_receipt.json").read_text())
    input_lineage = verify_prediction_inputs(repo, fit_receipt)
    (out / "early_input_lineage.json").write_text(json.dumps(input_lineage, indent=2) + "\n")
    assert sha(predictions_dir / "early_predictions.csv.gz") == fit_receipt["prediction_sha256"]
    scores = pd.read_csv(predictions_dir / "early_predictions.csv.gz", parse_dates=["quarter"], float_precision="round_trip")
    cohort = pd.read_csv(predictions_dir / "early_cohort_quarters.csv.gz", parse_dates=["quarter"]).set_index("quarter")
    assert sha(predictions_dir / "early_cohort_quarters.csv.gz") == fit_receipt["cohorts_sha256"]
    _, histories, _, common, independently_prepared = prepare(repo, "default")
    assert cohort.index.equals(independently_prepared.index)
    assert np.array_equal(cohort.first_bin, independently_prepared.first_bin_100)
    assert np.array_equal(cohort.persistent, independently_prepared.persistent_100)
    regenerated_cohorts, regenerated_flow = cohort_records(histories, common, independently_prepared)
    assert not scores.duplicated(["quarter", "deadline", "variant", "learner"]).any()
    assert len(scores) == len(cohort) * 8
    n = len(cohort)
    events = cohort.loc[cohort.first_bin.gt(0)].copy()
    y = events.persistent.to_numpy(bool)
    event_day = (events.index.normalize()-DAYS[0]).days.to_numpy()
    day_den = np.bincount((cohort.index.normalize()-DAYS[0]).days.to_numpy(), minlength=len(DAYS))
    assert day_den.sum() == n
    nt, npersist = int((~y).sum()), int(y.sum())
    rows, daily, individual, quality, calculators, ceilings = [], [], [], [], [], []
    for variant, learner in itertools.product(VARIANTS, LEARNERS):
        sc = {}
        calculator = events.reset_index().copy()
        calculator["variant"], calculator["learner"] = variant, learner
        for d in DEADLINES:
            sc[d] = scores.loc[scores.variant.eq(variant) & scores.learner.eq(learner) & scores.deadline.eq(d)].set_index("quarter").loc[events.index]
            for arm in ("history", "price", "local"):
                calculator[f"p_{arm}{d}"] = sc[d]["p_"+arm].to_numpy()
        calculators.append(calculator)
        for ordering in ORDERINGS:
            opening = {d:(events.first_bin.to_numpy() >= d if ordering == "score_first" else events.first_bin.to_numpy() > d) for d in DEADLINES}
            wide = events.reset_index().copy()
            wide["variant"], wide["learner"], wide["ordering"] = variant, learner, ordering
            for d, arm in itertools.product(DEADLINES, ("history", "price", "local")):
                mask = opening[d]
                p = sc[d]["p_"+arm].to_numpy()[mask]
                actual = y[mask]
                clipped = np.clip(p, 1e-15, 1-1e-15)
                quality.append(dict(variant=variant, learner=learner, ordering=ordering, deadline=d, arm=arm,
                                    open_events=int(mask.sum()), transient=int((mask & ~y).sum()), persistent=int((mask & y).sum()),
                                    mean_probability=float(p.mean()), observed_persistence=float(actual.mean()),
                                    brier=float(np.mean((p-actual)**2)),
                                    log_loss=float(-np.mean(actual*np.log(clipped)+(1-actual)*np.log(1-clipped)))))
            for ratio in RATIOS:
                threshold = ratio/(ratio+1)
                context_rows = []
                for policy in POLICIES:
                    if policy == "raw":
                        d = 0
                        blocked = np.zeros(len(events), dtype=bool)
                    else:
                        d = 10 if policy.endswith("10") else 5
                        if policy.startswith("timing"):
                            blocked = opening[d].copy()
                        else:
                            arm = policy[:-len(str(d))]
                            blocked = opening[d] & (sc[d]["p_"+arm].to_numpy() < threshold)
                    bt, bp = blocked & ~y, blocked & y
                    btrans, bpersist = int(bt.sum()), int(bp.sum())
                    key = dict(variant=variant, learner=learner, ordering=ordering, ratio=ratio, policy=policy)
                    net = ratio*btrans-bpersist
                    open_ = np.ones(len(events), bool) if d == 0 else opening[d]
                    record = dict(**key, deadline=d, eligible_quarters=n, first_events=len(events),
                                  total_transient=nt, total_persistent=npersist,
                                  open_transient=int((open_ & ~y).sum()), open_persistent=int((open_ & y).sum()),
                                  blocked_transient=btrans, blocked_persistent=bpersist,
                                  delivered_transient=nt-btrans, delivered_persistent=npersist-bpersist,
                                  loss=ratio*(nt-btrans)+bpersist, net_gain_over_forwarding=net,
                                  net_gain_per1000=1000*net/n)
                    context_rows.append(record)
                    dt = np.bincount(event_day, weights=bt, minlength=len(DAYS)).astype(int)
                    dp = np.bincount(event_day, weights=bp, minlength=len(DAYS)).astype(int)
                    daily.append(pd.DataFrame({"day":DAYS, "blocked_transient":dt, "blocked_persistent":dp,
                                               "net_gain":ratio*dt-dp, **key}))
                    wide[f"keep_r{ratio}_{policy}"] = (~blocked).astype(np.uint8)
                elementary = max(r["net_gain_over_forwarding"] for r in context_rows if r["policy"] in ELEMENTARY)
                simple = max(r["net_gain_over_forwarding"] for r in context_rows if r["policy"] in SIMPLE)
                for record in context_rows:
                    record.update(elementary_envelope_gain=elementary, simple_envelope_gain=simple,
                                  gain_over_elementary=record["net_gain_over_forwarding"]-elementary,
                                  gain_over_elementary_per1000=1000*(record["net_gain_over_forwarding"]-elementary)/n,
                                  gain_over_simple=record["net_gain_over_forwarding"]-simple,
                                  gain_over_simple_per1000=1000*(record["net_gain_over_forwarding"]-simple)/n)
                rows.extend(context_rows)
            individual.append(wide)
    counts = pd.DataFrame(rows)
    daily_frame = pd.concat(daily, ignore_index=True)
    assert len(counts) == 576 and len(daily_frame) == 576*304
    for ordering in ORDERINGS:
        open_ = {d:(events.first_bin.ge(d) if ordering == "score_first" else events.first_bin.gt(d)) for d in DEADLINES}
        at = {d:int((open_[d] & ~events.persistent.astype(bool)).sum()) for d in DEADLINES}
        ap = {d:int((open_[d] & events.persistent.astype(bool)).sum()) for d in DEADLINES}
        for ratio, d in itertools.product(RATIOS, DEADLINES):
            elementary = max(0, ratio*at[5]-ap[5], ratio*at[10]-ap[10])
            bound = ratio*at[d]-elementary
            ceilings.append(dict(ordering=ordering, ratio=ratio, candidate_deadline=d,
                                 open_transient=at[d], open_persistent=ap[d], elementary_envelope_gain=elementary,
                                 oracle_gain_over_forwarding=ratio*at[d], oracle_gain_over_both_deadline_baselines=bound,
                                 oracle_gain_over_both_deadline_baselines_per1000=1000*bound/n,
                                 candidate_cost=0, eligible_quarters=n))
            chosen = counts.loc[counts.ordering.eq(ordering) & counts.ratio.eq(ratio) & counts.deadline.eq(d)]
            assert (chosen.gain_over_elementary <= bound).all()
    order_columns = ["variant", "learner", "ordering", "ratio", "policy"]
    data = daily_frame.pivot(index="day", columns=order_columns, values="net_gain").reindex(DAYS)
    lookup = {tuple(k):i for i,k in enumerate(data.columns)}
    point = data.sum().to_numpy()*1000/n
    pairing, pair_indices = [], []
    for variant, learner, ordering, ratio in itertools.product(VARIANTS, LEARNERS, ORDERINGS, RATIOS):
        for a,b in itertools.combinations(POLICIES, 2):
            ia,ib = lookup[(variant,learner,ordering,ratio,a)], lookup[(variant,learner,ordering,ratio,b)]
            pairing.append(dict(variant=variant, learner=learner, ordering=ordering, ratio=ratio,
                                policy_a=a, policy_b=b, gain_a_minus_b_per1000=point[ia]-point[ib]))
            pair_indices.append((ia,ib))
    assert len(pairing) == 2304
    pair_indices = np.array(pair_indices)
    center = np.array([p["gain_a_minus_b_per1000"] for p in pairing])
    interval_rows = []
    for block in (7,14):
        weights = bootstrap_weights(block, draws)
        denominator = weights @ day_den
        assert (denominator > 0).all()
        samples = 1000*(weights @ data.to_numpy())/denominator[:,None]
        sd, lo, hi = (np.zeros(len(pairing)) for _ in range(3))
        max_deviation = np.zeros(draws)
        for left in range(0, len(pairing), 128):
            right = min(left+128, len(pairing))
            pa,pb = pair_indices[left:right].T
            delta = samples[:,pa]-samples[:,pb]
            sd[left:right] = delta.std(axis=0, ddof=1)
            lo[left:right], hi[left:right] = np.quantile(delta, [.025,.975], axis=0)
            live = sd[left:right] > 1e-14
            if live.any():
                z = abs((delta[:,live]-center[left:right][live])/sd[left:right][live])
                max_deviation = np.maximum(max_deviation, z.max(axis=1))
        critical = float(np.quantile(max_deviation, .95))
        for j, row in enumerate(pairing):
            interval_rows.append(dict(**row, block_days=block, draws=draws,
                                      pointwise_lo=lo[j], pointwise_hi=hi[j], bootstrap_sd=sd[j],
                                      simultaneous_lo=center[j]-critical*sd[j], simultaneous_hi=center[j]+critical*sd[j],
                                      simultaneous_critical=critical, family_size=len(pairing)))
        print("evaluated paired family", block, len(pairing), "critical", critical, flush=True)
    contrasts = pd.DataFrame(interval_rows)
    joint = []
    for key, part in contrasts.groupby(["variant", "learner", "ordering", "ratio", "block_days"], sort=True):
        for policy in FITTED:
            decision = dict(zip(["variant", "learner", "ordering", "ratio", "block_days"], key))
            decision["policy"] = policy
            for name, comparators in (("elementary",ELEMENTARY), ("simple",SIMPLE)):
                points, pointwise, simultaneous = [], [], []
                for comparator in comparators:
                    direct = part.loc[part.policy_a.eq(policy) & part.policy_b.eq(comparator)]
                    reverse = part.loc[part.policy_a.eq(comparator) & part.policy_b.eq(policy)]
                    assert len(direct)+len(reverse) == 1
                    if len(direct):
                        r = direct.iloc[0]
                        points.append(r.gain_a_minus_b_per1000)
                        pointwise.append(r.pointwise_lo)
                        simultaneous.append(r.simultaneous_lo)
                    else:
                        r = reverse.iloc[0]
                        points.append(-r.gain_a_minus_b_per1000)
                        pointwise.append(-r.pointwise_hi)
                        simultaneous.append(-r.simultaneous_hi)
                decision[f"beats_all_{name}_point"] = bool(min(points) > 0)
                decision[f"beats_all_{name}_pointwise"] = bool(min(pointwise) > 0)
                decision[f"beats_all_{name}_simultaneous"] = bool(min(simultaneous) > 0)
            joint.append(decision)
    frames = {
        "early_cohorts.csv":regenerated_cohorts,
        "early_cohort_flow.csv":regenerated_flow,
        "early_cohort_quarters.csv.gz":independently_prepared[["first_bin_100", "persistent_100", "original_matched"]].rename(
            columns={"first_bin_100":"first_bin", "persistent_100":"persistent"}).reset_index(),
        "early_action_counts.csv":counts,
        "early_daily_actions.csv.gz":daily_frame,
        "early_individual_actions.csv.gz":pd.concat(individual, ignore_index=True),
        "early_probability_quality.csv":pd.DataFrame(quality),
        "early_calculator_events.csv":pd.concat(calculators, ignore_index=True),
        "early_oracle_ceiling.csv":pd.DataFrame(ceilings),
        "early_contrasts.csv":contrasts,
        "early_joint_decisions.csv":pd.DataFrame(joint),
    }
    frames.update(focused_diagnostics(cohort, frames["early_calculator_events.csv"], counts))
    for name,frame in frames.items():
        save(frame, out / name)
    windows = pd.read_csv(predictions_dir / "early_fit_windows.csv")
    cohorts = pd.read_csv(predictions_dir / "early_cohorts.csv")
    display_tables(out, counts, contrasts, windows, cohorts)
    metadata = dict(eligible_quarters=n, first_events=len(events), no_event_quarters=int(cohort.first_bin.eq(0).sum()),
                    total_transient=nt, total_persistent=npersist, threshold=100, nominal_clock="bin_end",
                    first_event_bins=[1,14], deadlines=DEADLINES, orderings=ORDERINGS,
                    penalties="Nonnegative per-event units; all costs total over the same eligible cohort; raw incremental cost zero.",
                    cache_rule="Cache each probability at its deadline. Earlier original first events always forward; compare only the first event without retry.",
                    forward_rule="For cT+cP>0, forward eligible events if p>=cT/(cT+cP); equality forwards. Both penalties zero also forwards.",
                    net_gain="cT*blocked_transient - cP*blocked_persistent - candidate_cost",
                    comparison="Every candidate against raw, timing at both deadlines, history at both deadlines and both fitted feature sets at both deadlines.")
    (out / "early_calculator_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = dict(status="PASS", evaluation_quarters=n, first_events=len(events), fits_performed_in_evaluation=0,
                   draws=draws, block_days=[7,14], seeds={"7":261126447,"14":261126454},
                   ratios=RATIOS, policies=POLICIES, pairwise_family_size=2304,
                   rows={name:len(frame) for name,frame in frames.items()},
                   prediction_sha256=sha(predictions_dir / "early_predictions.csv.gz"),
                   input_sha256=fit_receipt["input_sha256"],
                   scope="Conditional paired circular-day inference holding scores and ratio-specific actions fixed. Includes all new pairwise comparisons; excludes fitting and specification-selection uncertainty.",
                   added_concentration_diagnostic="Added after inspecting ratio20 logistic result: both parsers/orderings, timing5 and price5 comparators, all ten month omissions; descriptive fixed actions, no new fits or inferential selection.",
                   seconds=round(time.monotonic()-start, 3))
    (out / "early_evaluation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    print(counts.query('variant=="default" and ordering=="score_first" and ratio==20')[["learner","policy","blocked_transient","blocked_persistent","gain_over_elementary"]].to_string(index=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--predictions-dir", type=Path)
    cli.add_argument("--fit", action="store_true")
    cli.add_argument("--draws", type=int, default=12000)
    args = cli.parse_args()
    repo, out = args.repository.resolve(), args.output_dir.resolve()
    if repo == out or (repo in out.parents and repo / "outputs" not in out.parents):
        cli.error("Use an external output directory or a new subdirectory of repository/outputs.")
    if out.exists() and any(out.iterdir()):
        cli.error("The output directory must be empty to preserve existing results.")
    if args.draws < 2:
        cli.error("At least two bootstrap draws are required.")
    out.mkdir(parents=True, exist_ok=True)
    if args.fit:
        if args.predictions_dir is not None:
            cli.error("--fit writes its own probabilities; omit --predictions-dir.")
        fit(repo, out)
        prediction_dir = out
    else:
        prediction_dir = (args.predictions_dir or repo / "extensions/decision_timing/reference_early_deadline").resolve()
    evaluate(repo, prediction_dir, out, args.draws)


if __name__ == "__main__":
    main()
