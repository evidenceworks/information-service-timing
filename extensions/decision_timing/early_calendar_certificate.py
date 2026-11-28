#!/usr/bin/env python3
"""Conservative full-calendar exclusion of minute-ten first-event gates.

This deterministic certificate was added after the earlier-deadline experiment.
It uses no fitted score, resampling or new outcome. Each excluded quarter can
contribute at most one original first event. Shared endpoints may reduce the
set of compatible completions; the certificate deliberately allows a larger
set and makes no sharpness or joint-attainment claim.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd

RATIOS = (1, 4, 10, 14, 16, 20, 25, 50)
ORDERINGS = ("score_first", "event_first")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calculate(repo, early_reference, out):
    history_path = repo / "extensions/decision_timing/event_histories/event_histories_2025_2026.csv.gz"
    cohort_path = early_reference / "early_cohort_quarters.csv.gz"
    histories = pd.read_csv(history_path, parse_dates=["quarter"], float_precision="round_trip")
    calendar = histories.loc[histories.lag.eq(0) & histories.quarter.dt.year.eq(2026)].set_index("quarter").sort_index()
    expected = pd.date_range("2026-01-01", "2026-11-01", inclusive="left", freq="15min", tz="UTC")
    assert calendar.index.is_unique and calendar.index.equals(expected)
    known = calendar.loc[calendar.complete_history & calendar.validated_outcome]
    cohort = pd.read_csv(cohort_path, parse_dates=["quarter"], float_precision="round_trip").set_index("quarter").sort_index()
    assert cohort.index.is_unique and cohort.index.equals(known.index)
    assert np.array_equal(cohort.first_bin.to_numpy(), known.first_bin_100.to_numpy())
    assert np.array_equal(cohort.persistent.to_numpy(), known.persistent_100.to_numpy())
    assert known.first_bin_100.between(0, 14).all()
    assert known.persistent_100.isin([0, 1]).all()
    assert len(calendar) == 29184 and len(known) == 29003
    excluded = len(calendar) - len(known)
    events = known.loc[known.first_bin_100.gt(0)]
    persistent = events.persistent_100.astype(bool)
    coefficients, grid = [], []
    atomic_states_checked = 0
    for ordering in ORDERINGS:
        early = events.first_bin_100.ge(5) if ordering == "score_first" else events.first_bin_100.gt(5)
        late = events.first_bin_100.ge(10) if ordering == "score_first" else events.first_bin_100.gt(10)
        assert (late <= early).all()
        early_t, late_t = int((early & ~persistent).sum()), int((late & ~persistent).sum())
        early_p = int((early & persistent).sum())
        transient_difference = early_t - late_t
        assert transient_difference > 0
        upper_p = early_p + excluded
        exact = Fraction(upper_p, transient_difference)
        # A first-event service has no event or one first bin. Check both final
        # classifications for every bin. This verifies only the contribution
        # inequalities, without asserting that all states are jointly feasible.
        for first_bin in range(15):
            for final_persistent in (False, True):
                open5 = first_bin >= 5 if ordering == "score_first" else first_bin > 5
                open10 = first_bin >= 10 if ordering == "score_first" else first_bin > 10
                dp = int(open5 and final_persistent)
                dm = int(open5 and not final_persistent) - int(open10 and not final_persistent)
                assert dp in (0, 1) and dm in (0, 1)
                assert dp == 0 or dm == 0
                atomic_states_checked += 1
        coefficients.append(dict(
            ordering=ordering, early_deadline=5, candidate_deadline=10,
            calendar_quarters=len(calendar), known_quarters=len(known), excluded_quarters=excluded,
            known_early_transient=early_t, known_late_transient=late_t,
            known_early_persistent=early_p, full_calendar_early_persistent_upper=upper_p,
            full_calendar_extra_transient_lower=transient_difference,
            ratio_numerator=upper_p, ratio_denominator=transient_difference,
            sufficient_ratio_exact=str(exact), sufficient_ratio=float(exact),
            strict_exclusion_condition="cP > 0 and cT/cP > sufficient_ratio",
            at_boundary="The upper bound is zero; equality of actual services is not asserted",
            formula="candidate_minus_early <= persistent_upper*cP - extra_transient_lower*cT - candidate_cost",
            baseline_cost=0, minimum_candidate_cost=0,
            scope="Every compatible completion; sufficient outer bound, not asserted sharp"))
        for ratio in RATIOS:
            upper = upper_p - transient_difference * ratio
            grid.append(dict(
                ordering=ordering, ratio=ratio, calendar_quarters=len(calendar),
                known_quarters=len(known), excluded_quarters=excluded,
                persistent_penalty=1, transient_penalty=ratio,
                baseline_cost=0, minimum_candidate_cost=0,
                late_candidate_advantage_upper=upper,
                late_candidate_advantage_upper_per1000=1000*upper/len(calendar),
                late_candidate_strictly_dominated_for_every_completion=bool(upper < 0),
                late_candidate_cannot_strictly_improve_for_every_completion=bool(upper <= 0)))
    tables = {"early_calendar_exclusion.csv":pd.DataFrame(coefficients),
              "early_calendar_exclusion_grid.csv":pd.DataFrame(grid)}
    for name, frame in tables.items():
        frame.to_csv(out / name, index=False)
    receipt = dict(
        status="PASS", calendar_quarters=len(calendar), complete_validated_quarters=len(known),
        complete_histories=int(calendar.complete_history.sum()), excluded_quarters=excluded,
        excluded_incomplete_history=int((~calendar.complete_history).sum()),
        excluded_complete_but_unvalidated=int((calendar.complete_history & ~calendar.validated_outcome).sum()),
        source_cohort_exact=True, atomic_first_event_states_checked=atomic_states_checked,
        rows={name:len(frame) for name,frame in tables.items()},
        input_sha256={"histories":digest(history_path), "early_common_cohort":digest(cohort_path)},
        premises=[
            "One original first crossing per quarter is acted on once, without retry.",
            "The minute-ten open set is contained in the minute-five open set under either ordering.",
            "Complete validated histories retain their recorded first bin and final classification.",
            "All 181 excluded quarters may have any compatible first event and final classification.",
            "Transient and persistent penalties are nonnegative, the early elementary rule is free, and candidate cost is nonnegative."],
        derivation=[
            "For any completed calendar, the late oracle gain over forwarding is cT*AT10; every late candidate has no larger gain before its cost.",
            "Subtract the early elementary gain cT*AT5-cP*AP5 to obtain cP*AP5-cT*(AT5-AT10)-Cj.",
            "Each excluded quarter adds at most one to AP5, and cannot reduce AT5-AT10 because the open sets are nested.",
            "Thus AP5 <= known_AP5+181 and AT5-AT10 >= known_difference, giving the displayed upper bound.",
            "Shared endpoints constrain completions further, so allowing these outer bounds independently is conservative.",
            "The best elementary action is at least as good as the early rule; the same upper bound applies against that envelope."],
        zero_penalty_cases={
            "cP_zero_cT_positive":"The upper bound is strictly negative because the observed transient difference is positive.",
            "both_zero":"The upper bound is minus candidate cost; strict dominance requires positive candidate cost."},
        inference="Deterministic sensitivity certificate, not a confidence interval or a new bootstrap-family claim.",
        sharpness="No sharpness, witness completion, endpoint equality or simultaneous attainability is asserted.",
        max_outcome="2026-10-31")
    (out / "early_calendar_certificate_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    print(tables["early_calendar_exclusion.csv"][["ordering", "sufficient_ratio_exact", "sufficient_ratio"]].to_string(index=False))
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--early-reference", type=Path)
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    repo, out = args.repository.resolve(), args.output_dir.resolve()
    if repo == out or (repo in out.parents and repo / "outputs" not in out.parents):
        cli.error("Use an external output directory or a new subdirectory of repository/outputs.")
    if out.exists() and any(out.iterdir()):
        cli.error("The output directory must be empty to preserve existing results.")
    out.mkdir(parents=True, exist_ok=True)
    reference = (args.early_reference or repo / "extensions/decision_timing/reference_early_deadline").resolve()
    calculate(repo, reference, out)


if __name__ == "__main__":
    main()
